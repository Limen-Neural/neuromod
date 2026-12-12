use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value};

#[test]
fn raw_value_from_map_rejects_invalid_json_payload() {
    let input = r#"{"$serde_json::private::RawValue":"1,\"role\":\"admin\""}"#;
    let map: Map<String, Value> = serde_json::from_str(input).expect("test input is valid JSON");

    let result = <&RawValue>::deserialize(&map);

    assert!(
        result.is_err(),
        "patched serde_json must validate RawValue payloads deserialized from a map"
    );
}
