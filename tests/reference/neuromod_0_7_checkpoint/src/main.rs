use neuromod::{NeuroModulators, SeedableRng, SpikingNetwork, StdRng};
use std::fs;

const STARTING_CHECKPOINT: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../neuromod_0_7_checkpoint.json");
const REPLAY_ORACLE: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../neuromod_0_7_replay_oracle.json");

fn write_network(network: &SpikingNetwork, output: &str) {
    let json = serde_json::to_string_pretty(network).expect("serialize fixture") + "\n";
    fs::write(output, json).expect("write fixture");
    println!("wrote {output}");
}

fn generate(output: &str) {
    let mut network = SpikingNetwork::with_dimensions(3, 2, 4);
    for neuron in &mut network.neurons {
        neuron.weights = vec![0.25; 4];
    }

    let modulators = NeuroModulators::default();
    let stimuli = [1.0_f32, 0.0, 1.0, 0.0];
    for _ in 0..2 {
        network
            .step(&stimuli, &modulators)
            .expect("0.7.0 fixture generation step");
    }

    assert_eq!(network.neurons.len(), 3);
    assert_eq!(network.iz_neurons.len(), 2);
    write_network(&network, output);
}

fn replay_oracle(input: &str, output: &str) {
    let checkpoint = fs::read_to_string(input).expect("read starting checkpoint");
    let mut network: SpikingNetwork =
        serde_json::from_str(&checkpoint).expect("deserialize starting checkpoint");
    let modulators = NeuroModulators::default();
    let stimuli = [0.75_f32, 0.0, 0.5, 0.0];
    let mut rng = StdRng::seed_from_u64(0xC0FF_EE07);

    for _ in 0..4 {
        network
            .step_with_rng(&stimuli, &modulators, &mut rng)
            .expect("0.7.0 replay oracle step");
    }

    write_network(&network, output);
}

fn main() {
    generate(STARTING_CHECKPOINT);
    replay_oracle(STARTING_CHECKPOINT, REPLAY_ORACLE);
}
