use genesis::{runtime, Brain};

fn main() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    rt.block_on(demo());
}

async fn demo() {
    let (tx, worker) = runtime::spawn(Brain::new(3), 8);
    let first = tx
        .observe("rain + clouds".into(), vec![1., 1., 0.], 0.8)
        .await
        .unwrap();
    let pair = first.hypotheses[0];
    let child = tx
        .derive("forecast candidate".into(), vec![pair])
        .await
        .unwrap();
    for _ in 0..8 {
        tx.observe("rain + clouds".into(), vec![1., 1., 0.], 0.8)
            .await
            .unwrap();
    }
    let probe = tx
        .observe("rain".into(), vec![1., 0., 0.], 0.6)
        .await
        .unwrap();
    println!(
        "probe prediction={:.3} recall={:?} association={:.3}",
        probe.prediction, probe.recalled, probe.signals[1].features[1]
    );
    // Synthetic external measurements, distinct from the learner's own predictions.
    tx.evidence(pair, "station-1".into(), 1.).await.unwrap();
    tx.flush().await.unwrap();
    tx.evidence(pair, "station-1".into(), -1.).await.unwrap();
    drop(tx);
    let brain = worker.await.unwrap();
    let graph = brain.knowledge();
    println!(
        "episodes={} coactivations={} dependent score history={:?}",
        brain.memory().episodes().len(),
        graph.beliefs()[pair].repetitions,
        graph.beliefs()[child].history
    );
}
