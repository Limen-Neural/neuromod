use neuromod::{NeuroModulators, SpikingNetwork};
use std::env;
use std::fs;

fn main() {
    let output = env::args()
        .nth(1)
        .expect("usage: neuromod-070-checkpoint-generator <output.json>");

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

    let json = serde_json::to_string_pretty(&network).expect("serialize fixture") + "\n";
    fs::write(&output, json).expect("write fixture");
    println!("wrote {output}");
}
