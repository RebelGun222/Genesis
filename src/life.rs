//! An attention policy and a bounded closed loop over the existing learner.
use crate::{
    motivation::Choice,
    plasticity::Regulation,
    regions::{AdaptiveRegion, RegionId},
    runtime::{self, SubmitError},
    storage,
    world::{topic, Budget, Plan, Reflection, Transition, WorldError, ACTIONS, DIM, STATES},
    Brain, InputError,
};

/// Initial rules, independent of any task names or preferred actions.
pub struct Genome {
    pub learning_rate: f32,
    pub curiosity_gain: f64,
    pub specialization_after: usize,
}
pub const GENOME: Genome = Genome {
    learning_rate: 0.12,
    curiosity_gain: 0.25,
    specialization_after: 3,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelfState {
    pub mean_error: f64,
    pub progress: f64,
    pub observations: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Specialist {
    pub action: u8,
    pub support: usize,
    pub expected_error: f32,
    pub weights: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Bid {
    pub action: u8,
    pub expected_return: Option<f64>,
    pub drive_bonus: f64,
    pub local_bonus: f64,
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub regulation: Regulation,
    pub depth: u8,
    pub active_branches: usize,
    pub bids: Vec<Bid>,
    pub action: u8,
    pub state: SelfState,
    pub inquiry: Choice,
    pub inquiry_action: u8,
    pub bonus: f64,
    pub specialists: Vec<Specialist>,
    pub forecast: Option<Plan>,
}

impl Brain {
    pub fn self_state(&self) -> SelfState {
        let mut errors = [0.; 16];
        let tail = self.memory().episodes().iter().rev().take(errors.len());
        let n = tail.len();
        for (error, e) in errors.iter_mut().zip(tail) {
            *error = (f64::from(e.observation) - f64::from(e.expectation)).abs() / 2.;
        }
        let mean_error = errors.iter().sum::<f64>() / n.max(1) as f64;
        let half = n / 2;
        let progress = if half == 0 {
            0.
        } else {
            (errors[n - half..n].iter().sum::<f64>() - errors[..half].iter().sum::<f64>())
                / half as f64
        };
        SelfState {
            mean_error,
            progress,
            observations: n,
        }
    }

    /// Rebuild short-lived local error predictors from bounded episode history.
    /// No label from the current decision is available during replay.
    fn specialist(&self, action: u8, key: &str) -> Option<Specialist> {
        let mut node = AdaptiveRegion::new(RegionId::Evaluation, 3, GENOME.learning_rate);
        let mut features = [0.; 3];
        let mut support = 0;
        for e in self
            .memory()
            .episodes()
            .iter()
            .rev()
            .take(crate::memory::WINDOW)
            .rev()
            .filter(|e| e.event == key)
        {
            let err = (e.observation - e.expectation).abs() / 2.;
            if support > 0 {
                node.learn(&features, err);
            }
            features = [err, e.observation, e.expectation];
            support += 1;
        }
        (support >= GENOME.specialization_after).then(|| Specialist {
            action,
            support,
            expected_error: node.score(&features).clamp(0., 1.),
            weights: node.weights().to_vec(),
        })
    }

    /// Empty available list discovers the current options from measured actions.
    pub fn decide(
        &self,
        start: u8,
        available: &[u8],
        budget: Budget,
    ) -> Result<Decision, WorldError> {
        if self.dimension() != DIM {
            return Err(InputError::Dimension.into());
        }
        if available.len() > ACTIONS as usize {
            return Err(WorldError::Actions);
        }
        let mut mask = 0u8;
        for &a in available {
            if a >= ACTIONS || mask & (1 << a) != 0 {
                return Err(WorldError::Actions);
            }
            mask |= 1 << a;
        }
        let regulation = self.world().regulation();
        let budget = regulation.regulate(budget)?;
        let forecast = match self.world().search(
            start,
            crate::world::Goal::Return,
            budget,
            if mask == 0 { u8::MAX } else { mask },
            true,
        ) {
            Ok(p) => Some(p),
            Err(WorldError::Unknown) if mask != 0 => None,
            Err(e) => return Err(e),
        };
        let options = forecast
            .as_ref()
            .map_or(&[][..], |p| p.alternatives.as_slice());
        let actions: Vec<_> = (0..ACTIONS)
            .filter(|&a| {
                mask & (1 << a) != 0 || (mask == 0 && options.iter().any(|x| x.action == a))
            })
            .collect();
        let names: Vec<_> = actions.iter().map(|&a| topic(start, a)).collect();
        let topics: Vec<_> = names.iter().map(String::as_str).collect();
        let inquiry = self.choose(&topics).map_err(|_| WorldError::Actions)?;
        let inquiry_action = actions[inquiry.position];
        let state = self.self_state();
        let specialists: Vec<_> = actions
            .iter()
            .zip(topics)
            .filter_map(|(&a, key)| self.specialist(a, key))
            .collect();
        let readiness =
            (1. - state.mean_error + state.progress).clamp(0., 1.) * regulation.exploration_scale();
        let strength = inquiry.scores.iter().copied().fold(0f32, f32::max);
        let bonus = GENOME.curiosity_gain * readiness * f64::from(strength.min(1.));
        let mut bids = Vec::new();
        let mut winner = None;
        for &a in &actions {
            let known = options.iter().find(|x| x.action == a);
            // Give an unmeasured action one trial. Amortize local uncertainty
            // over visits to avoid spending the whole budget on noisy rewards.
            let uncertainty = specialists.iter().find(|s| s.action == a).map_or(0., |s| {
                f64::from(s.expected_error) / (s.support as f64).sqrt()
            });
            let expected_return = known.map(|x| x.score);
            let drive_bonus = if a == inquiry_action { bonus } else { 0. };
            let local_bonus = GENOME.curiosity_gain * readiness * uncertainty;
            let score = expected_return.unwrap_or_default() + drive_bonus + local_bonus;
            bids.push(Bid {
                action: a,
                expected_return,
                drive_bonus,
                local_bonus,
                score,
            });
            let rank = (known.is_none(), score);
            if winner.is_none_or(|(old, _)| rank > old) {
                winner = Some((rank, a))
            }
        }
        let action = winner.ok_or(WorldError::Unknown)?.1;
        Ok(Decision {
            regulation,
            depth: budget.depth,
            active_branches: self.world().branches().len(),
            bids,
            action,
            state,
            inquiry,
            inquiry_action,
            bonus,
            forecast,
            specialists,
        })
    }
}

/// A simulation must be reproducible from state or manage its own snapshot.
pub trait Environment {
    fn start(&self) -> u8;
    /// Bit i denotes a currently available action. Zero ends this run.
    fn available(&self, state: u8) -> u8;
    fn outcome(&self, state: u8, action: u8) -> Outcome;
}
pub struct Outcome {
    pub next: u8,
    pub reward: f32,
    pub terminal: bool,
}
#[derive(Debug)]
pub struct Cycle {
    pub decision: Decision,
    pub observation: Transition,
    pub reflection: Reflection,
}

#[derive(Debug, thiserror::Error)]
pub enum RunError {
    #[error(transparent)]
    Storage(#[from] storage::Error),
    #[error(transparent)]
    Submission(#[from] SubmitError),
    #[error("invalid simulation budget or start state")]
    Invalid,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Stop {
    Terminal,
    NoAction,
    Work,
    Steps,
}
#[derive(Debug)]
pub struct Run {
    pub cycles: Vec<Cycle>,
    pub stop: Stop,
    pub evaluations: usize,
}

/// Resume at the last committed next state, or reset after a terminal outcome.
/// The work cap covers all plans in the run. Each real step commits separately.
pub async fn live(
    path: impl AsRef<std::path::Path>,
    env: &impl Environment,
    steps: u8,
    budget: Budget,
) -> Result<Run, RunError> {
    let initial = env.start();
    if initial >= STATES || !(1..=64).contains(&steps) || budget.validate().is_err() {
        return Err(RunError::Invalid);
    }
    let (tx, worker) = runtime::spawn_persistent(path, DIM, 1).await?;
    let result = run(&tx, env, initial, steps, budget).await;
    drop(tx);
    worker.await.map_err(storage::Error::Worker)??;
    Ok(result?)
}

async fn run(
    tx: &runtime::Sender,
    env: &impl Environment,
    initial: u8,
    steps: u8,
    mut budget: Budget,
) -> Result<Run, SubmitError> {
    let mut state = tx
        .last_transition()
        .await?
        .filter(|t| !t.terminal)
        .map_or(initial, |t| t.next);
    let mut report = Run {
        cycles: Vec::new(),
        stop: Stop::Steps,
        evaluations: 0,
    };
    for _ in 0..steps {
        let mask = env.available(state);
        if mask == 0 {
            report.stop = Stop::NoAction;
            break;
        }
        if budget.work == 0 {
            report.stop = Stop::Work;
            break;
        }
        let actions = (0..ACTIONS).filter(|a| mask & (1 << a) != 0).collect();
        let decision = match tx.decide(state, actions, budget).await {
            Ok(d) => d,
            Err(SubmitError::World(WorldError::Exhausted(n))) => {
                report.evaluations += n;
                report.stop = Stop::Work;
                break;
            }
            Err(e) => return Err(e),
        };
        let work = decision.forecast.as_ref().map_or(0, |p| p.evaluations);
        budget.work -= work;
        report.evaluations += work;
        let action = decision.action;
        let Outcome {
            next,
            reward,
            terminal,
        } = env.outcome(state, action);
        let observation = Transition {
            state,
            action,
            next,
            reward,
            terminal,
        };
        let reflection = tx.step(observation).await?;
        report.cycles.push(Cycle {
            decision,
            observation,
            reflection,
        });
        if terminal {
            report.stop = Stop::Terminal;
            break;
        }
        state = next;
    }
    Ok(report)
}

/// An internally proposed experiment. No outcome is added to memory by proposing it.
#[derive(Debug, Clone, PartialEq)]
pub struct Intent {
    pub inquiry: Choice,
    pub target: u8,
    pub test_action: u8,
    pub first_action: u8,
    pub route: Plan,
}

impl Brain {
    /// Select what to recheck across states. The route horizon excludes the
    /// final probe. Abstain if this goal is unsupported within the budget.
    pub fn intent(&self, start: u8, budget: Budget) -> Result<Intent, WorldError> {
        budget.validate()?;
        if start >= STATES {
            return Err(WorldError::Index);
        }
        let mut candidates = Vec::new();
        for t in self.world().recent.values().rev() {
            let pair = (t.state, t.action);
            if !candidates.contains(&pair) {
                candidates.push(pair)
            }
        }
        if candidates.is_empty() {
            return Err(WorldError::Unknown);
        }
        let labels: Vec<_> = candidates.iter().map(|&(s, a)| topic(s, a)).collect();
        let topics: Vec<_> = labels.iter().map(String::as_str).collect();
        let inquiry = self.choose(&topics).map_err(|_| WorldError::Actions)?;
        let (target, test_action) = candidates[inquiry.position];
        let route = self.world().adaptive_plan(
            start,
            crate::world::Goal::Reach(target),
            self.world().regulation().regulate(budget)?,
        )?;
        let first_action = route.action.unwrap_or(test_action);
        Ok(Intent {
            inquiry,
            target,
            test_action,
            first_action,
            route,
        })
    }
}
