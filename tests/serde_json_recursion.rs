use serde_json::Value;

fn raw_value_nesting_payload(layers: usize) -> String {
    let mut nested = "1".to_string();
    for _ in 0..layers {
        let text = format!("{}{nested}{}", "[".repeat(120), "]".repeat(120))
            .replace('\\', "\\u005c")
            .replace('"', "\\u0022");
        nested = format!(r#"{{"$serde_json::private::RawValue":"{text}"}}"#);
    }
    nested
}

#[test]
fn nested_raw_value_payload_is_rejected_before_stack_overflow() {
    let result = serde_json::from_str::<Value>(&raw_value_nesting_payload(400));

    assert!(
        result.is_err(),
        "patched serde_json must enforce its recursion limit for nested RawValue payloads"
    );
}
