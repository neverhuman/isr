//! Exact generated-contract check without linking the speech runtime.
#[test]
fn generated_contracts_match_core() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for (name, value) in isr_core::canonical_json_schemas() {
        let actual = std::fs::read_to_string(root.join("contracts/schemas").join(name))
            .expect("generated schema");
        assert_eq!(
            actual,
            format!(
                "{}\n",
                serde_json::to_string_pretty(&value).expect("schema")
            ),
            "{name}"
        );
    }
    let ts = std::fs::read_to_string(root.join("packages/isr-contracts/src/generated/index.ts"))
        .expect("generated TS");
    assert_eq!(ts, isr_core::canonical_typescript_contracts());
}
