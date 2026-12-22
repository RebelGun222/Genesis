use genesis::{runtime, storage, Brain};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "genesis                                      demo in data/demo.sqlite3
genesis --state PATH observe EVENT TARGET X1 [X2 ...]
genesis --state PATH predict X1 [X2 ...]
genesis --state PATH inspect";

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
    let rt = tokio::runtime::Builder::new_current_thread().build()?;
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
                "inspect" if rest.is_empty() => summary(&storage::load(path)?),
                "predict" if !rest.is_empty() => {
                    let x = numbers(rest)?;
                    let y = storage::load(path)?.predict(&x)?;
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
                            "episode={} prediction={} error={}",
                            r.episode_id, r.prediction, r.error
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

fn summary(brain: &Brain) {
    println!(
        "dimension={} episodes={} tick={} beliefs={}",
        brain.dimension(),
        brain.memory().episodes().len(),
        brain.memory().tick(),
        brain.knowledge().beliefs().len()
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
