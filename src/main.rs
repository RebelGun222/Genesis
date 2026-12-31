use genesis::{
    runtime, storage,
    world::{self, Budget, Goal, Transition},
    Brain,
};
mod lab;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "genesis                                      demo in data/demo.sqlite3
genesis --state PATH core-fit|core-read FILE UPDATES [SEED]
genesis --state PATH core-eval|core-score FILE
genesis --state PATH core-info
genesis --state PATH core-next WORDS...
genesis --state PATH chat
genesis --state PATH train FILE [LIMIT]
genesis --state PATH evaluate FILE
genesis --state PATH priorities
genesis --state PATH observe EVENT TARGET X1 [X2 ...]
genesis --state PATH predict X1 [X2 ...]
genesis --state PATH live STEPS left|right
genesis --state PATH step STATE ACTION NEXT REWARD done|continue
genesis --state PATH plan|adaptive STATE DEPTH [TARGET]
genesis --state PATH plasticity
genesis --state PATH decide STATE [ACTION ...]
genesis --state PATH intent STATE
genesis --state PATH recall X1 [X2 ...]
genesis --state PATH focus [TOPIC ...] | audit
genesis --state PATH inspect | verify | rest | idle | reviews | review EPISODE_ID";

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Genesis: {e}");
            ExitCode::FAILURE
        }
    }
}

fn numbers(args: &[String]) -> Result<Vec<f32>> {
    args.iter()
        .map(|s| {
            let v = s.parse::<f32>()?;
            if !(-1.0..=1.0).contains(&v) {
                return Err("numbers must be finite and in [-1,1]".into());
            }
            Ok(v)
        })
        .collect()
}

fn run() -> Result<()> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()?;
    let args: Vec<_> = std::env::args_os()
        .skip(1)
        .map(|a| a.into_string().map_err(|_| "arguments must be Unicode"))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    match args.as_slice() {
        [] => {
            std::fs::create_dir_all("data")?;
            rt.block_on(demo(Path::new("data/demo.sqlite3")))?;
        }
        [help] if help == "--help" || help == "-h" => println!("{USAGE}"),
        [flag, path, cmd, rest @ ..] if flag == "--state" && !path.is_empty() => {
            match cmd.as_str() {
                name if name.starts_with("core-") => core_cmd(Path::new(path), name, rest)?,
                "chat" if rest.is_empty() => chat(Path::new(path))?,
                "train" if (1..=2).contains(&rest.len()) => {
                    let limit = rest
                        .get(1)
                        .map(|s| s.parse())
                        .transpose()?
                        .unwrap_or(storage::training::MAX_BATCH);
                    let report =
                        storage::training::train(Path::new(path), Path::new(&rest[0]), limit)?;
                    let done = report.skipped + report.online.count;
                    println!(
                        "Обучено {done}/{}. Пропущено уже сохранённых {}. Новых {}. Осталось {}.",
                        report.total,
                        report.skipped,
                        report.online.count,
                        report.total - done
                    );
                    metrics("Прогноз до обновления", report.online);
                }
                "evaluate" if rest.len() == 1 => {
                    let (actual, zero) =
                        storage::training::evaluate(Path::new(path), Path::new(&rest[0]))?;
                    metrics("Модель", actual);
                    metrics("Нулевой прогноз", zero);
                }
                "priorities" if rest.is_empty() => {
                    let brain = storage::load_active(path)?;
                    let mut entries: Vec<_> = brain.priorities().collect();
                    entries.sort_by(|a, b| b.1.skill.total_cmp(&a.1.skill));
                    println!("Тем с долговременной оценкой {}", entries.len());
                    for (topic, p) in entries {
                        println!(
                            "{topic:?}   наблюдений {}   оценка {:+.4}   множитель {:.4}",
                            p.observations,
                            p.skill,
                            p.multiplier()
                        );
                    }
                }
                "live" if rest.len() == 2 => {
                    let side = match rest[1].as_str() {
                        "left" => 0,
                        "right" => 1,
                        _ => return Err(USAGE.into()),
                    };
                    rt.block_on(lab::simulate(path, rest[0].parse()?, side))?;
                }
                "step" if rest.len() == 5 => {
                    let t = Transition {
                        state: rest[0].parse()?,
                        action: rest[1].parse()?,
                        next: rest[2].parse()?,
                        reward: rest[3].parse()?,
                        terminal: match rest[4].as_str() {
                            "done" => true,
                            "continue" => false,
                            _ => return Err(USAGE.into()),
                        },
                    };
                    t.validate()?;
                    rt.block_on(async {
                        let (tx, worker) = runtime::spawn_persistent(path, world::DIM, 8).await?;
                        let r = tx.step(t).await?;
                        drop(tx);
                        worker.await??;
                        println!(
                            "episode={} expected_reward={:?} p_outcome={:?} adaptive_reward={:?} adaptive_p={:?} branch={:?} prediction={} error={}",
                            r.episode.episode_id,
                            r.predicted_reward,
                            r.outcome_probability,r.adaptive_reward,r.adaptive_probability,r.change,
                            r.episode.prediction,
                            r.episode.error
                        );
                        Ok::<(), Box<dyn std::error::Error>>(())
                    })?;
                }
                "plasticity" if rest.is_empty() => {
                    let brain = storage::load_active(path)?;
                    let world = brain.world();
                    let regulation = world.regulation();
                    println!(
                        "Изменчивость {:.1}%. Сравнений {}. Глубина {}. Временных ветвей {}.",
                        regulation.pressure * 100.,
                        regulation.comparisons,
                        regulation.regulate(Budget::default())?.depth,
                        world.branches().len()
                    );
                    for ((s, a), branch) in world.branches() {
                        println!(
                            "Состояние {s}, действие {a}. Наблюдений {}. Снижение ошибки {:.3}.",
                            branch.support, branch.gain
                        );
                    }
                }
                "plan" | "adaptive" if (2..=3).contains(&rest.len()) => {
                    let goal = match rest.get(2) {
                        Some(t) => Goal::Reach(t.parse()?),
                        None => Goal::Return,
                    };
                    let budget = Budget {
                        depth: rest[1].parse()?,
                        ..Default::default()
                    };
                    let brain = storage::load_active(path)?;
                    let start = rest[0].parse()?;
                    let plan = if cmd == "plan" {
                        brain.world().plan(start, goal, budget)?
                    } else {
                        brain.world().adaptive_plan(start, goal, budget)?
                    };
                    println!("{plan:#?}");
                }
                "decide" if (1..=9).contains(&rest.len()) => {
                    let actions = rest[1..]
                        .iter()
                        .map(|x| x.parse())
                        .collect::<std::result::Result<Vec<u8>, _>>()?;
                    let decision = storage::load_active(path)?.decide(
                        rest[0].parse()?,
                        &actions,
                        Budget::default(),
                    )?;
                    lab::explain(&decision);
                }
                "intent" if rest.len() == 1 => {
                    let b = storage::load_active(path)?;
                    let intent = b.intent(rest[0].parse()?, Budget::default())?;
                    println!("Перепроверить действие {} в состоянии {}. Первый шаг {}. Оценка вероятности добраться до состояния {:.3}.",intent.test_action,intent.target,intent.first_action,intent.route.value);
                }
                "focus" => {
                    let brain = storage::load_active(path)?;
                    let choice = if rest.is_empty() {
                        brain.focus()
                    } else {
                        let topics: Vec<_> = rest.iter().map(String::as_str).collect();
                        Some(brain.choose(&topics)?)
                    };
                    if let Some(c) = choice {
                        print_choice(&c);
                    } else {
                        println!("no topics");
                    }
                }
                "audit" if rest.is_empty() => {
                    if let Some(a) = storage::last_audit(path)? {
                        print_choice(&a.choice);
                        println!(
                            "revision={} episode={} counterexample={:?} gap={:.4}",
                            a.revision, a.episode, a.counterexample, a.gap
                        );
                    } else {
                        println!("no audit");
                    }
                }
                "inspect" if rest.is_empty() => summary(&storage::load_active(path)?),
                "verify" if rest.is_empty() => summary(&storage::load(path)?),
                "recall" if !rest.is_empty() => {
                    if let Some(hit) = storage::search(path, &numbers(rest)?)? {
                        println!(
                            "episode={} event={:?} similarity={} outcome={:?}",
                            hit.episode.id, hit.episode.event, hit.similarity, hit.episode.outcome
                        );
                    } else {
                        println!("no match");
                    }
                }
                "review" if rest.len() == 1 => {
                    if let Some(review) = storage::review(path, rest[0].parse()?)? {
                        print_review(&review);
                    } else {
                        println!("not reviewed");
                    }
                }
                "rest" | "idle" | "reviews" if rest.is_empty() => {
                    if cmd != "reviews" {
                        let dim = storage::load_active(path)?.dimension();
                        rt.block_on(async {
                            let (tx, worker) = if cmd == "idle" {
                                runtime::spawn_consolidating(
                                    path,
                                    dim,
                                    8,
                                    std::time::Duration::from_secs(2),
                                )
                                .await?
                            } else {
                                runtime::spawn_persistent(path, dim, 8).await?
                            };
                            if cmd == "idle" {
                                println!("Consolidating while idle. Press Enter to stop.");
                                tokio::task::spawn_blocking(|| {
                                    std::io::stdin().read_line(&mut String::new())
                                })
                                .await??;
                            } else {
                                println!("new_reviews={}", tx.consolidate().await?.len());
                            }
                            drop(tx);
                            worker.await??;
                            Ok::<_, Box<dyn std::error::Error>>(())
                        })?;
                    }
                    let (count, reviews) = storage::reviews(path)?;
                    println!("reviewed={count}");
                    for review in reviews {
                        print_review(&review);
                    }
                }
                "predict" if !rest.is_empty() => {
                    let x = numbers(rest)?;
                    let y = storage::load_active(path)?.predict(&x)?;
                    println!("prediction={y}");
                }
                "observe" if rest.len() >= 3 => {
                    let event = rest[0].clone();
                    let values = numbers(&rest[1..])?;
                    let target = values[0];
                    let x = values[1..].to_vec();
                    rt.block_on(async {
                        let (tx, worker) = runtime::spawn_persistent(path, x.len(), 8).await?;
                        let r = tx.observe(event, x, target).await?;
                        drop(tx);
                        let brain = worker.await??;
                        println!(
                            "episode={} prediction={} error={} recalled={:?}",
                            r.episode_id, r.prediction, r.error, r.recalled
                        );
                        summary(&brain);
                        Ok::<(), Box<dyn std::error::Error>>(())
                    })?;
                }
                _ => return Err(USAGE.into()),
            }
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn print_choice(c: &genesis::motivation::Choice) {
    println!(
        "topic={:?} drive={:?} overdue={} scores={:.3?} gates={:.3?}",
        c.topic, c.drive, c.overdue, c.scores, c.gates
    );
}

fn print_review(review: &genesis::consolidation::Review) {
    println!(
        "episode={} abs_error_then={:.6} abs_error_now={:.6} related={:?} revision={}",
        review.episode_id,
        review.original_abs_error,
        review.current_abs_error,
        review.related_episode,
        review.revision
    );
}

fn summary(brain: &Brain) {
    println!(
        "dimension={} episodes={} tick={} beliefs={} resident={}",
        brain.dimension(),
        brain.memory().total(),
        brain.memory().tick(),
        brain.knowledge().beliefs().len(),
        brain.memory().resident()
    );
}

async fn demo(path: &Path) -> Result<()> {
    let (tx, worker) = runtime::spawn_persistent(path, 3, 8).await?;
    let first = tx
        .observe("rain + clouds".into(), vec![1., 1., 0.], 0.8)
        .await?;
    let pair = first.hypotheses[0];
    let child = tx.derive("forecast candidate".into(), vec![pair]).await?;
    for _ in 0..8 {
        tx.observe("rain + clouds".into(), vec![1., 1., 0.], 0.8)
            .await?;
    }
    let probe = tx.observe("rain".into(), vec![1., 0., 0.], 0.6).await?;
    println!(
        "state={} first_prediction={:.6} recall={:?} association={:.3}",
        path.display(),
        first.prediction,
        probe.recalled,
        probe.signals[1].features[1]
    );
    tx.evidence(pair, "station-1".into(), 1.).await?;
    tx.evidence(pair, "station-1".into(), -1.).await?;
    drop(tx);
    let brain = worker.await??;
    let beliefs = brain.knowledge().beliefs();
    let history = &beliefs[child].history;
    println!(
        "coactivations={} recent_scores={:?}",
        beliefs[pair].repetitions,
        &history[history.len().saturating_sub(3)..]
    );
    summary(&brain);
    Ok(())
}

fn metrics(label: &str, m: storage::training::Metrics) {
    if let (Some(mae), Some(rmse)) = (m.mae(), m.rmse()) {
        println!("{label}   n={}   MAE={mae:.6}   RMSE={rmse:.6}", m.count);
    }
}

fn chat(path: &Path) -> Result<()> {
    use genesis::language::{Dialogue, Error};
    use std::io::{self, BufRead, IsTerminal, Read, Write};
    let mut dialogue = Dialogue::open(path)?;
    let terminals = io::stdin().is_terminal();
    let mut reader = io::stdin().lock();
    println!(
        "Genesis • Языковая память • Эпизодов {}. /помощь • /выход",
        dialogue.episodes()
    );
    let mut line = String::new();
    loop {
        if terminals {
            print!("› ");
            io::stdout().flush()?;
        }
        line.clear();
        // One overlong input must never be split into several assertions.
        if reader.by_ref().take(515).read_line(&mut line)? == 0 {
            break;
        }
        if line.len() >= 515 {
            return Err("Слишком длинная строка. Ввод остановлен.".into());
        }
        let input = line.trim_end_matches(['\r', '\n']);
        if input.trim() == "/выход" || input.trim() == "/exit" {
            break;
        }
        if input.is_empty() {
            continue;
        }
        match dialogue.respond(input) {
            Ok(response) => println!("{response}"),
            Err(e @ (Error::Storage(_) | Error::Closed)) => return Err(e.into()),
            Err(e) => println!("{e}"),
        }
    }
    Ok(())
}

fn core_cmd(path: &Path, cmd: &str, args: &[String]) -> Result<()> {
    use genesis::core_net::{self, Corpus};
    let model = match (cmd, args) {
        ("core-info", []) => core_net::load(path)?,
        ("core-fit" | "core-read", [file, steps, rest @ ..]) if rest.len() <= 1 => {
            let data = Corpus::read(file, cmd == "core-read")?;
            core_net::fit(
                path,
                &data,
                steps.parse()?,
                rest.first().map(|s| s.parse()).transpose()?,
            )?
        }
        ("core-eval" | "core-score", [file]) => {
            let model = core_net::load(path)?;
            let data = Corpus::read(file, cmd == "core-score")?;
            let (s, _) = model.evaluate(&data, false)?;
            println!("hits={}/{} nll={:.6}", s.hits, s.count, s.mean_loss);
            return Ok(());
        }
        ("core-next", words) if !words.is_empty() => {
            let model = core_net::load(path)?;
            let (word, p) = model.predict(words)?;
            println!("{word}  p={p:.6}");
            return Ok(());
        }
        _ => return Err(USAGE.into()),
    };
    println!(
        "updates={} vocab={} parameters={}",
        model.steps(),
        model.vocab(),
        model.parameters()
    );
    Ok(())
}
