use neuromod::{NeuroModulators, SeedableRng, SpikingNetwork, StdRng, StepError, StimulusMode};

const FIXTURE: &str = include_str!("reference/neuromod_0_7_checkpoint.json");

fn replay(seed: u64) -> (Vec<Vec<usize>>, Vec<f32>, Vec<i64>, Vec<f32>) {
    let mut network = load_fixture();
    let modulators = NeuroModulators::default();
    let stimuli = [0.75_f32, 0.0, 0.5, 0.0];
    let mut rng = StdRng::seed_from_u64(seed);
    let mut spikes = Vec::new();

    for _ in 0..4 {
        spikes.push(
            network
                .step_with_rng(&stimuli, &modulators, &mut rng)
                .expect("restored 0.7.0 checkpoint should keep stepping"),
        );
    }

    (
        spikes,
        network
            .neurons
            .iter()
            .map(|neuron| neuron.membrane_potential)
            .collect(),
        network.input_spike_times.clone(),
        network.neurons[0].weights.clone(),
    )
}

fn load_fixture() -> SpikingNetwork {
    serde_json::from_str(FIXTURE).expect("published 0.7.0 JSON checkpoint should deserialize")
}

#[test]
fn published_0_7_checkpoint_loads_with_documented_0_8_defaults() {
    let network = load_fixture();

    assert_eq!(network.neurons.len(), 3);
    assert_eq!(network.iz_neurons.len(), 2);
    assert_eq!(network.num_channels, 4);
    assert_eq!(network.global_step, 2);
    assert_eq!(network.stimulus_mode, StimulusMode::Magnitude);
    assert_eq!(network.inhibition_strength, 0.05);
    assert!(network.stdp_config.renormalize_weights);
    assert!(network.neurons.iter().all(|neuron| !neuron.pinned));
    assert!(
        network
            .neurons
            .iter()
            .all(|neuron| neuron.refractory_steps == 0)
    );
    assert!(
        network
            .neurons
            .iter()
            .all(|neuron| neuron.refractory_remaining == 0)
    );

    assert_eq!(network.neurons[0].weights, vec![0.5; 4]);
    assert_eq!(network.input_spike_times, vec![2, -1, 2, -1]);
}

#[test]
fn published_0_7_checkpoint_replays_deterministically_with_caller_rng() {
    let first = replay(0xC0FF_EE07);
    let second = replay(0xC0FF_EE07);
    assert_eq!(first, second);
    assert_eq!(
        first,
        (
            vec![vec![0, 1, 2], vec![0, 1, 2], vec![0, 1, 2], vec![0, 1, 2]],
            vec![0.0, 0.0, 0.0],
            vec![6, -1, 5, -1],
            vec![0.5, 0.5, 0.5, 0.5]
        )
    );
}

#[test]
fn invalid_channel_shape_from_checkpoint_fails_before_mutation() {
    let mut network = load_fixture();
    network.predictive_state.pop();
    let before = serde_json::to_string(&network).expect("serialize mutated fixture");
    let modulators = NeuroModulators::default();

    let result = network.step(&[0.5; 4], &modulators);

    assert!(matches!(
        result,
        Err(StepError::CheckpointShapeMismatch { .. })
    ));
    assert_eq!(
        serde_json::to_string(&network).expect("serialize unchanged network"),
        before
    );
}
