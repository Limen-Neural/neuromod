use neuromod::{NeuroModulators, SeedableRng, SpikingNetwork, StdRng, StepError, StimulusMode};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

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

fn flatten_json(value: &Value, path: String, flattened: &mut BTreeMap<String, Value>) {
    match value {
        Value::Object(object) => {
            flattened.insert(
                path.clone(),
                Value::from(format!("object:{}", object.len())),
            );
            for (key, child) in object {
                flatten_json(child, format!("{path}.{key}"), flattened);
            }
        }
        Value::Array(items) => {
            flattened.insert(path.clone(), Value::from(format!("array:{}", items.len())));
            for (index, child) in items.iter().enumerate() {
                flatten_json(child, format!("{path}[{index}]"), flattened);
            }
        }
        Value::Number(number) if number.is_i64() || number.is_u64() => {
            flattened.insert(path, Value::from(format!("int:{number}")));
        }
        Value::String(text) => {
            flattened.insert(path, Value::from(format!("str:{text}")));
        }
        Value::Number(number) => {
            let bits = (number.as_f64().expect("JSON number converts to f64") as f32).to_bits();
            flattened.insert(path, Value::from(format!("f32bits:{bits:#010x}")));
        }
        _ => {
            flattened.insert(path, value.clone());
        }
    }
}

fn flattened_json(value: &Value) -> BTreeMap<String, Value> {
    let mut flattened = BTreeMap::new();
    flatten_json(value, "$".to_string(), &mut flattened);
    flattened
}

fn first_difference(expected: &Value, actual: &Value) -> Option<String> {
    let expected = flattened_json(expected);
    let actual = flattened_json(actual);
    if expected == actual {
        return None;
    }

    let keys: BTreeSet<&String> = expected.keys().chain(actual.keys()).collect();
    for key in keys {
        let expected_value = expected.get(key);
        let actual_value = actual.get(key);
        if expected_value != actual_value {
            return Some(format!(
                "{key}: expected {}, actual {}",
                optional_value(expected_value),
                optional_value(actual_value)
            ));
        }
    }

    None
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
    if let Some(diff) = first_difference(&oracle, &first) {
        panic!("first 0.7.0-to-0.8.0 replay divergence at {diff}");
    }
}

#[test]
fn oracle_comparison_detects_container_shape_and_numeric_type_mismatches() {
    let oracle = json!({"bank": [{"weight": 0.5}]});
    let extra_empty_neuron = json!({"bank": [{"weight": 0.5}, {}]});
    let integer_weight = json!({"bank": [{"weight": 1056964608}]});
    let string_step = json!({"bank": [{"weight": 0.5}], "step": "int:6"});

    assert_eq!(
        first_difference(&oracle, &extra_empty_neuron).as_deref(),
        Some("$.bank: expected \"array:1\", actual \"array:2\"")
    );
    assert_eq!(
        first_difference(&oracle, &integer_weight).as_deref(),
        Some("$.bank[0].weight: expected \"f32bits:0x3f000000\", actual \"int:1056964608\"")
    );

    let mut stepped_oracle = oracle.clone();
    stepped_oracle["step"] = json!(6);
    assert_eq!(
        first_difference(&stepped_oracle, &string_step).as_deref(),
        Some("$.step: expected \"int:6\", actual \"str:int:6\"")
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
