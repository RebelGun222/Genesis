//! Single-writer asynchronous driver for an ordered online learner.
use crate::consolidation::Review;
use crate::life::Decision;
use crate::motivation::{Choice, ChoiceError, MAX_TOPICS};
use crate::world::{Budget, Goal, Plan, Reflection, Transition, WorldError, ACTIONS};
use crate::{
    storage::{Error, Store},
    Brain, BrainReport, InputError, Origin,
};
use std::path::Path;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

enum Request {
    Last(oneshot::Sender<Option<Transition>>),
    Step(Transition, oneshot::Sender<Result<Reflection, SubmitError>>),
    Plan(u8, Goal, Budget, oneshot::Sender<Result<Plan, SubmitError>>),
    Decide(
        u8,
        Vec<u8>,
        Budget,
        oneshot::Sender<Result<Decision, SubmitError>>,
    ),
    Choose {
        topics: Vec<String>,
        result: oneshot::Sender<Result<Choice, SubmitError>>,
    },
    Observe {
        event: String,
        input: Vec<f32>,
        observation: f32,
        result: oneshot::Sender<Result<BrainReport, SubmitError>>,
    },
    Derive {
        key: String,
        parents: Vec<usize>,
        result: oneshot::Sender<Result<usize, SubmitError>>,
    },
    Evidence {
        belief: usize,
        source: String,
        strength: f32,
        result: oneshot::Sender<Result<(), SubmitError>>,
    },
    Consolidate(oneshot::Sender<Result<Vec<Review>, SubmitError>>),
    Flush(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct Sender(mpsc::Sender<Request>);

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum SubmitError {
    #[error(transparent)]
    World(#[from] WorldError),
    #[error(transparent)]
    Choice(#[from] ChoiceError),
    #[error("worker closed")]
    Closed,
    #[error("could not save state: {0}")]
    Storage(String),
    #[error(transparent)]
    Invalid(InputError),
    #[error("consolidation requires a persistent archive")]
    NoArchive,
    #[error("invalid evidence")]
    InvalidEvidence,
    #[error("unknown belief")]
    UnknownBelief,
}

impl Sender {
    pub async fn last_transition(&self) -> Result<Option<Transition>, SubmitError> {
        self.submit(Request::Last).await
    }
    pub async fn step(&self, transition: Transition) -> Result<Reflection, SubmitError> {
        self.submit(|result| Request::Step(transition, result))
            .await?
    }
    pub async fn plan(&self, start: u8, goal: Goal, budget: Budget) -> Result<Plan, SubmitError> {
        self.submit(|result| Request::Plan(start, goal, budget, result))
            .await?
    }
    pub async fn decide(
        &self,
        start: u8,
        available: Vec<u8>,
        budget: Budget,
    ) -> Result<Decision, SubmitError> {
        if available.len() > ACTIONS as usize {
            return Err(WorldError::Actions.into());
        }
        self.submit(|result| Request::Decide(start, available, budget, result))
            .await?
    }

    async fn submit<T>(
        &self,
        build: impl FnOnce(oneshot::Sender<T>) -> Request,
    ) -> Result<T, SubmitError> {
        let (result, reply) = oneshot::channel();
        self.0
            .send(build(result))
            .await
            .map_err(|_| SubmitError::Closed)?;
        reply.await.map_err(|_| SubmitError::Closed)
    }

    /// Wait for capacity. Dropping the reply does not cancel an accepted request.
    pub async fn observe(
        &self,
        event: String,
        input: Vec<f32>,
        observation: f32,
    ) -> Result<BrainReport, SubmitError> {
        self.submit(|result| Request::Observe {
            event,
            input,
            observation,
            result,
        })
        .await?
    }

    pub async fn derive(&self, key: String, parents: Vec<usize>) -> Result<usize, SubmitError> {
        self.submit(|result| Request::Derive {
            key,
            parents,
            result,
        })
        .await?
    }

    /// Use the identity of the primary source. The volatile queue acknowledges
    /// enqueueing a revision. The persistent queue first commits the revised graph.
    pub async fn evidence(
        &self,
        belief: usize,
        source: String,
        strength: f32,
    ) -> Result<(), SubmitError> {
        self.submit(|result| Request::Evidence {
            belief,
            source,
            strength,
            result,
        })
        .await?
    }

    /// Rank candidate event keys in queue order. The selected label is supplied
    /// later by the caller through observe, only when it has actually been obtained.
    pub async fn choose(&self, topics: Vec<String>) -> Result<Choice, SubmitError> {
        if topics.is_empty() || topics.len() > MAX_TOPICS {
            return Err(ChoiceError::Size.into());
        }
        self.submit(|result| Request::Choose { topics, result })
            .await?
    }

    /// Review at most one batch, without inserting new observations.
    pub async fn consolidate(&self) -> Result<Vec<Review>, SubmitError> {
        self.submit(Request::Consolidate).await?
    }

    /// Wait until all revisions triggered by previous requests have been applied.
    pub async fn flush(&self) -> Result<(), SubmitError> {
        self.submit(Request::Flush).await
    }
}

async fn settle(brain: &mut Brain) {
    while brain.knowledge().pending() > 0 {
        brain.knowledge_mut().revise(16);
        tokio::task::yield_now().await;
    }
}

/// Call inside a Tokio runtime with positive capacity. Drop all senders and
/// await the handle to recover the brain after all accepted work has completed.
pub fn spawn(mut brain: Brain, capacity: usize) -> (Sender, JoinHandle<Brain>) {
    let (tx, mut rx) = mpsc::channel::<Request>(capacity);
    let task = tokio::spawn(async move {
        loop {
            if brain.knowledge().pending() > 0 {
                brain.knowledge_mut().revise(16);
                tokio::task::yield_now().await;
                if rx.is_empty() {
                    continue;
                }
            }
            let Some(request) = rx.recv().await else {
                break;
            };
            if matches!(request, Request::Flush(_)) {
                settle(&mut brain).await;
            }
            dispatch(request, &mut brain, None).expect("no storage in volatile mode");
        }
        settle(&mut brain).await;
        brain
    });
    (Sender(tx), task)
}

fn finish<T>(
    answer: Result<T, SubmitError>,
    reply: oneshot::Sender<Result<T, SubmitError>>,
    brain: &mut Brain,
    store: Option<&mut Store>,
) -> Result<(), Error> {
    if let (Ok(_), Some(db)) = (&answer, store) {
        if let Err(error) = db.commit(brain) {
            let _ = reply.send(Err(SubmitError::Storage(error.to_string())));
            return Err(error);
        }
    }
    let _ = reply.send(answer);
    Ok(())
}

fn dispatch(request: Request, brain: &mut Brain, store: Option<&mut Store>) -> Result<(), Error> {
    let count = brain.knowledge().beliefs().len();
    match request {
        Request::Last(reply) => {
            let _ = reply.send(brain.world().last());
            Ok(())
        }
        Request::Step(step, result) => {
            let answer = brain.learn_transition(step).map_err(SubmitError::World);
            finish(answer, result, brain, store)
        }
        Request::Plan(start, goal, budget, result) => {
            let _ = result.send(
                brain
                    .world()
                    .plan(start, goal, budget)
                    .map_err(SubmitError::World),
            );
            Ok(())
        }
        Request::Decide(start, available, budget, result) => {
            let _ = result.send(
                brain
                    .decide(start, &available, budget)
                    .map_err(SubmitError::World),
            );
            Ok(())
        }
        Request::Choose { topics, result } => {
            let names: Vec<_> = topics.iter().map(String::as_str).collect();
            let _ = result.send(brain.choose(&names).map_err(SubmitError::Choice));
            Ok(())
        }
        Request::Observe {
            event,
            input,
            observation,
            result,
        } => {
            let answer = brain
                .try_experience(&event, &input, observation)
                .map_err(SubmitError::Invalid);
            finish(answer, result, brain, store)
        }
        Request::Derive {
            key,
            parents,
            result,
        } => {
            let answer = if parents.is_empty() || parents.iter().any(|&i| i >= count) {
                Err(SubmitError::UnknownBelief)
            } else {
                Ok(brain
                    .knowledge_mut()
                    .remember(&key, Origin::Derived(parents)))
            };
            finish(answer, result, brain, store)
        }
        Request::Evidence {
            belief,
            source,
            strength,
            result,
        } => {
            let answer = if belief >= count {
                Err(SubmitError::UnknownBelief)
            } else if source.trim().is_empty() || !(-1.0..=1.0).contains(&strength) {
                Err(SubmitError::InvalidEvidence)
            } else {
                brain.knowledge_mut().evidence(belief, &source, strength);
                Ok(())
            };
            finish(answer, result, brain, store)
        }
        Request::Consolidate(reply) => {
            let Some(db) = store else {
                let _ = reply.send(Err(SubmitError::NoArchive));
                return Ok(());
            };
            match db.consolidate(brain) {
                Ok(reports) => {
                    let _ = reply.send(Ok(reports));
                }
                Err(error) => {
                    let _ = reply.send(Err(SubmitError::Storage(error.to_string())));
                    return Err(error);
                }
            }
            Ok(())
        }
        Request::Flush(done) => {
            let _ = done.send(());
            Ok(())
        }
    }
}

/// Open or initialize a durable single-writer queue. A successful response means
/// the model, revised graph and episode changes committed together. Database
/// errors terminate this writer. Reopen to read the last committed version.
pub async fn spawn_persistent(
    path: impl AsRef<Path>,
    dimension: usize,
    capacity: usize,
) -> Result<(Sender, JoinHandle<Result<Brain, Error>>), Error> {
    open_queue(path.as_ref(), dimension, capacity, None).await
}

/// With a Tokio timer enabled, review a batch after each quiet interval. Once
/// caught up the task sleeps until new traffic. Closing all senders stops it.
pub async fn spawn_consolidating(
    path: impl AsRef<Path>,
    dimension: usize,
    capacity: usize,
    quiet: Duration,
) -> Result<(Sender, JoinHandle<Result<Brain, Error>>), Error> {
    if quiet.is_zero() {
        return Err(Error::Invalid("zero idle interval"));
    }
    open_queue(path.as_ref(), dimension, capacity, Some(quiet)).await
}

async fn open_queue(
    path: &Path,
    dimension: usize,
    capacity: usize,
    quiet: Option<Duration>,
) -> Result<(Sender, JoinHandle<Result<Brain, Error>>), Error> {
    if capacity == 0 {
        return Err(Error::Invalid("zero queue capacity"));
    }
    let path = path.to_owned();
    let mut state = tokio::task::spawn_blocking(move || Store::open(&path, dimension)).await??;
    let (tx, mut rx) = mpsc::channel::<Request>(capacity);
    let task = tokio::spawn(async move {
        let mut pending = state.1.memory.total() > 0;
        loop {
            let request = if let Some(delay) = quiet.filter(|_| pending) {
                match tokio::time::timeout(delay, rx.recv()).await {
                    Ok(request) => request,
                    Err(_) => {
                        (state, pending) = tokio::task::spawn_blocking(move || {
                            let (db, brain) = &mut state;
                            let more = db.consolidate(brain)?.len() == crate::storage::REVIEW_BATCH;
                            Ok::<_, Error>((state, more))
                        })
                        .await??;
                        continue;
                    }
                }
            } else {
                rx.recv().await
            };
            let Some(request) = request else {
                break;
            };
            pending |= matches!(request, Request::Observe { .. } | Request::Step(..));
            state = tokio::task::spawn_blocking(move || {
                let (store, brain) = &mut state;
                dispatch(request, brain, Some(store))?;
                Ok::<_, Error>(state)
            })
            .await??;
        }
        let (_, mut brain) = state;
        brain.memory.dirty = None;
        brain.knowledge.dirty = None;
        Ok(brain)
    });
    Ok((Sender(tx), task))
}
