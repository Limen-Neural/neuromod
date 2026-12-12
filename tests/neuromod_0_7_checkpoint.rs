use neuromod::{NeuroModulators, SeedableRng, SpikingNetwork, StdRng, StepError, StimulusMode};
use serde_json::Value;
use std::collections::BTreeSet;

const FIXTURE: &str = include_str!("reference/neuromod_0_7_checkpoint.json");
const REPLAY_ORACLE: &str = include_str!("reference/neuromod_0_7_replay_oracle.json");

fn replay(seed: u64) -> SpikingNetwork {
    let mut network = load_fixture();
    let modulators = NeuroModulators::default();
    let stimuli = [0.75_f32, 0.0, 0.5, 0.0];
    let mut rng = StdRng::seed_from_u64(seed);

    for _ in 0..4 {
        network
            .step_with_rng(&stimuli, &modulators, &mut rng)
            .expect("restored 0.7.0 checkpoint should keep stepping");
    }

    network
}

fn load_fixture() -> SpikingNetwork {
    serde_json::from_str(FIXTURE).expect("published 0.7.0 JSON checkpoint should deserialize")
}

fn canonical_json(network: &SpikingNetwork) -> Value {
    let mut value = serde_json::to_value(network).expect("serialize replayed network");
    let object = value
        .as_object_mut()
        .expect("network serializes as an object");
    object.remove("stimulus_mode");
    object.remove("inhibition_strength");

    if let Some(stdp_config) = object.get_mut("stdp_config").and_then(Value::as_object_mut) {
        stdp_config.remove("renormalize_weights");
    }

    if let Some(neurons) = object.get_mut("neurons").and_then(Value::as_array_mut) {
        for neuron in neurons.iter_mut().filter_map(Value::as_object_mut) {
            neuron.remove("pinned");
            neuron.remove("refractory_steps");
            neuron.remove("refractory_remaining");
        }
    }

    value
}

fn first_difference(expected: &Value, actual: &Value, path: &str) -> Option<String> {
    match (expected, actual) {
        (Value::Object(expected), Value::Object(actual)) => {
            let keys: BTreeSet<&String> = expected.keys().chain(actual.keys()).collect();
            for key in keys {
                let child_path = format!("{path}.{key}");
                match (expected.get(key), actual.get(key)) {
                    (Some(expected), Some(actual)) => {
                        if let Some(diff) = first_difference(expected, actual, &child_path) {
                            return Some(diff);
                        }
                    }
                    (expected, actual) => {
                        return Some(format!(
                            "{child_path}: expected {}, actual {}",
                            optional_value(expected),
                            optional_value(actual)
                        ));
                    }
                }
            }
            None
        }
        (Value::Array(expected), Value::Array(actual)) => {
            if expected.len() != actual.len() {
                return Some(format!(
                    "{path}: expected array length {}, actual {}",
                    expected.len(),
                    actual.len()
                ));
            }
            for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
                if let Some(diff) = first_difference(expected, actual, &format!("{path}[{index}]"))
                {
                    return Some(diff);
                }
            }
            None
        }
        (Value::Number(expected), Value::Number(actual)) => {
            let integer_equal = (expected.is_i64() || expected.is_u64())
                && (actual.is_i64() || actual.is_u64())
                && expected == actual;
            if integer_equal {
                return None;
            }

            let expected_bits =
                (expected.as_f64().expect("JSON number converts to f64") as f32).to_bits();
            let actual_bits =
                (actual.as_f64().expect("JSON number converts to f64") as f32).to_bits();
            if expected_bits == actual_bits {
                None
            } else {
                Some(format!(
                    "{path}: expected {expected} (f32 bits {expected_bits:#010x}), actual {actual} (f32 bits {actual_bits:#010x})"
                ))
            }
        }
        _ if expected == actual => None,
        _ => Some(format!("{path}: expected {expected}, actual {actual}")),
    }
}

fn optional_value(value: Option<&Value>) -> String {
    value.map_or_else(|| "<missing>".to_string(), ToString::to_string)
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
fn published_0_7_checkpoint_replay_matches_the_published_0_7_oracle() {
    let oracle: Value =
        serde_json::from_str(REPLAY_ORACLE).expect("published 0.7.0 replay oracle is valid JSON");
    let first = canonical_json(&replay(0xC0FF_EE07));
    let second = canonical_json(&replay(0xC0FF_EE07));

    assert_eq!(first, second, "same-seed caller-owned RNG replay diverged");
    if let Some(diff) = first_difference(&oracle, &first, "$") {
        panic!("first 0.7.0-to-0.8.0 replay divergence at {diff}");
    }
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
