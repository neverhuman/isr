use isr_tools::{
    cards::{Catalog, Decision},
    match_reflex,
};
use proptest::prelude::*;
use serde_json::json;

proptest! {
    #![proptest_config(ProptestConfig {failure_persistence:Some(Box::new(proptest::test_runner::FileFailurePersistence::WithSource("regressions"))),..ProptestConfig::default()})]
    #[test]
    fn stale_samples_cannot_answer_or_enter_the_command_plane(age in 300_001u64.., watts in 1u32..35) {
        let mut catalog = Catalog::default();
        let result=catalog.route("power draw", |_|None, |path|Some((if path.ends_with("provenance"){json!("measured")}else{json!(watts)},age)));
        let hit=matches!(result,Decision::Hit{..});
        prop_assert!(!hit);
        prop_assert!(catalog.command("power draw").is_none());
    }

    #[test]
    fn reserved_floor_commands_cannot_be_remapped(phrase in "(stop|quiet|cancel|pause|mute|undo|abort)") {
        let mut catalog=Catalog::empty();
        let text=format!(r#"schema="isr.instant/v1"
[[command]]
id="time.now"
phrases=["clock reading","{phrase}"]
scope=["global"]
fire="endpoint"
action={{tool="time.now"}}
origin="user"
state="active""#);
        prop_assert!(catalog.add_toml(&text).is_err());
        prop_assert!(catalog.command("clock reading").is_none());
        prop_assert!(catalog.command(&phrase).is_none());
    }
}

#[test]
fn measure_command_matching() {
    let mut samples = Vec::with_capacity(10000);
    for i in 0..10000 {
        let phrase = [
            "stop",
            "hub health",
            "what time is it",
            "switch to light mode",
        ][i % 4];
        let start = std::time::Instant::now();
        let action = match_reflex(std::hint::black_box(phrase));
        samples.push(start.elapsed().as_nanos());
        assert!(action.is_some(), "{phrase}");
    }
    samples.sort_unstable();
    eprintln!(
        "ISR_COMMAND_10000_NS p50={} p95={} p99={} max={}",
        samples[4999], samples[9499], samples[9899], samples[9999]
    );
}
