use genesis::{Brain, InputError, Origin};

#[test]
fn the_answer_is_only_available_after_prediction() {
    let mut a = Brain::new(3);
    let mut b = Brain::new(3);
    let left = a.experience("left", &[0.3, -0.5, 0.8], 1.0);
    let right = b.experience("right", &[0.3, -0.5, 0.8], -1.0);
    assert_eq!(left.prediction, right.prediction);
    assert_eq!(left.estimated_error, right.estimated_error);
    assert_ne!(left.reflection, right.reflection);
    assert!(a.predict(&[0.3, -0.5, 0.8]).unwrap() > b.predict(&[0.3, -0.5, 0.8]).unwrap());
}

#[test]
fn recall_does_not_count_as_evidence() {
    let mut brain = Brain::new(3);
    let study = brain.experience("study", &[1., 1., 0.], 0.6);
    let h = study.hypotheses[0];
    assert!(brain.associations().link_weight(0, 1).is_some());
    let cue = brain.experience("cue", &[1., 0., 0.], 0.0);
    assert!(cue.signals[1].features[1] > 0.0);
    assert_eq!(cue.recalled, Some(study.episode_id));
    assert!(cue.hypotheses.is_empty());
    assert_eq!(brain.memory().episodes()[0].hypotheses, vec![h]);
    for _ in 0..40 {
        let r = brain.experience("same", &[1., 1., 0.], 0.6);
        assert_eq!(r.hypotheses, vec![h]);
    }
    let belief = &brain.knowledge().beliefs()[h];
    assert_eq!(belief.confidence, 0.5);
    assert_eq!(belief.repetitions, 41);
    assert_eq!(belief.origins.len(), 1);
    let key = belief.key.clone();
    let observed = brain.experience(&key, &[0., 0., 1.], 0.1);
    assert_eq!(observed.belief_id, h);
    assert_eq!(brain.knowledge().beliefs()[h].origins.len(), 2);
    let k = brain.knowledge_mut();
    let other = k.remember("derived", Origin::Derived(vec![h]));
    k.evidence(h, "measurement", 1.0);
    k.revise(100);
    assert!(k.beliefs()[other].confidence > 0.5);
    k.evidence(h, "measurement", -1.0);
    brain.experience("another", &[0., 0., 1.], 0.0);
    assert!(brain.knowledge().beliefs()[other].confidence < 0.5);
}

#[test]
fn identical_probe_depends_on_preceding_cue() {
    let mut brain = Brain::new(3);
    let mut state = 1234567u32;
    let mut total = 0.0;
    for step in 0..600 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let side = (state >> 31) as usize;
        let mut cue = [0.; 3];
        cue[side] = 1.;
        brain.experience("cue", &cue, 0.);
        let y = if side == 0 { -0.8 } else { 0.8 };
        let report = brain.experience("probe", &[0., 0., 1.], y);
        if step >= 100 {
            total += report.error.abs();
        }
    }
    assert!(total / 500. < 0.15, "MAE = {}", total / 500.);
}

#[test]
fn invalid_inputs_leave_memory_and_predictions_untouched() {
    let mut b = Brain::new(2);
    b.experience("known", &[0., 1.], 0.4);
    let p = b.predict(&[0., 1.]).unwrap();
    assert_eq!(b.predict(&[]), Err(InputError::Dimension));
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(b.try_experience("bad", &[v, 0.], 0.).is_err());
        assert!(b.try_experience("bad", &[0., 1.], v).is_err());
    }
    assert_eq!(b.memory().episodes().len(), 1);
    assert_eq!(b.predict(&[0., 1.]).unwrap(), p);
    assert_eq!(b.knowledge().beliefs().len(), 1);
}

#[test]
fn revising_a_parent_changes_recall_without_rewriting_history() {
    fn trained() -> Brain {
        let mut b = Brain::new(2);
        let k = b.knowledge_mut();
        let a = k.remember("A", Origin::Hypothesis);
        k.remember("B", Origin::Derived(vec![a]));
        for _ in 0..10 {
            b.experience("B", &[1., 0.], 0.7);
        }
        b
    }
    let mut b = trained();
    let before = b.predict(&[1., 0.]).unwrap();
    let k = b.knowledge_mut();
    let a = k.find("A").unwrap();
    k.evidence(a, "measurement", -1.0);
    k.revise(16);
    let after = b.predict(&[1., 0.]).unwrap();
    assert!((before - after).abs() > 1e-6);
    assert_eq!(b.memory().episodes().len(), 10);
    assert!(b.memory().episodes().iter().all(|e| e.observation == 0.7));
}

#[test]
fn high_dimensional_dense_cues_have_bounded_fan_out_and_work() {
    let mut b = Brain::new(512);
    for step in 0..128 {
        let mut input = [0.8; 512];
        input[0] = 1.;
        input[step + 1] = 1.;
        let r = b.experience("dense", &input, 0.25);
        assert!(r.hypotheses.len() <= 15);
        assert!(r
            .signals
            .iter()
            .flat_map(|x| &x.features)
            .all(|v| v.is_finite()));
        assert!((0.0..=1.0).contains(&r.context_weight));
    }
    assert!(
        (0..512)
            .filter(|&j| b.associations().link_weight(0, j).is_some())
            .count()
            <= 12
    );
}

#[test]
fn pair_interactions_learn_parity_and_updates_are_reproducible() {
    let mut first = Brain::new(2);
    let mut second = Brain::new(2);
    let mut random = 62145u32;
    let mut total = 0.0;
    for step in 0..600 {
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = if random & (1 << 31) != 0 { 1. } else { -1. };
        let y = if random & (1 << 30) != 0 { 1. } else { -1. };
        let target = 0.75 * x * y;
        let p = first.predict(&[x, y]).unwrap();
        let a = first.experience("query", &[x, y], target);
        let b = second.experience("query", &[x, y], target);
        assert_eq!(p, a.prediction);
        assert_eq!(a.prediction, b.prediction);
        if step >= 100 {
            total += a.error.abs();
        }
    }
    assert!(total / 500. < 0.15);
}
