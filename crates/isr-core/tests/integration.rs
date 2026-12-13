//! Integration and invariant tests for pure `isr-core` contracts and diagnostics.

use isr_core::{
    canonical_json_schemas, canonical_typescript_contracts, sha256_hex, validate_tts_speed,
    IsrDiagnosticError, PersonaConfig, MAX_TTS_SPEED, MIN_TTS_SPEED,
};

#[test]
fn sha256_hex_is_deterministic_and_64_hex_chars() {
    for i in 0..200 {
        let input = format!("turn-event-{i:04}");
        let h1 = sha256_hex(input.as_bytes());
        let h2 = sha256_hex(input.as_bytes());
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);
        assert!(h1.chars().all(|c| c.is_ascii_hexdigit()));
    }
}

#[test]
fn tts_speed_validation_enforces_bounds_across_grid() {
    assert!(validate_tts_speed(MIN_TTS_SPEED).is_ok());
    assert!(validate_tts_speed(MAX_TTS_SPEED).is_ok());
    assert!(validate_tts_speed(MIN_TTS_SPEED - 0.01).is_err());
    assert!(validate_tts_speed(MAX_TTS_SPEED + 0.01).is_err());
    assert!(validate_tts_speed(f32::NAN).is_err());
    assert!(validate_tts_speed(f32::INFINITY).is_err());
}

#[test]
fn generated_schemas_and_ts_contracts_are_deterministic() {
    let s1 = canonical_json_schemas();
    let s2 = canonical_json_schemas();
    assert_eq!(s1, s2);
    assert_eq!(s1.len(), 14);
    assert_eq!(
        canonical_typescript_contracts(),
        canonical_typescript_contracts()
    );
}

#[test]
fn diagnostic_error_formats_actionable_repair_hint() {
    let err = IsrDiagnosticError::new(
        "ISR-E001",
        "Verify generated contract drift",
        "Generated TypeScript contracts are out of date",
        vec!["Run cargo run -p isr-cli -- schema-export".into()],
        "docs/testing.md",
        "bash ops/ci/schema-drift.sh",
    );
    let msg = err.to_string();
    assert!(msg.contains("ISR-E001"));
    assert!(msg.contains("bash ops/ci/schema-drift.sh"));
    assert!(msg.contains("docs/testing.md"));
    assert_eq!(PersonaConfig::default().name, "Jarvis");
}
