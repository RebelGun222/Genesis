use genesis::Brain;

fn main() {
    let mut brain = Brain::new(3);
    for step in 0..8 {
        let result = brain.experience("novel light stimulus", &[0.3, 0.7, 0.2], 0.8);
        println!(
            "cycle={step} predicted={:.3} observed={:.3} error={:.3} episodes={}",
            result.prediction, result.observation, result.error, brain.memory().episodes().len()
        );
    }
    println!("Prototype complete. No claim of consciousness or subjective experience.");
}
