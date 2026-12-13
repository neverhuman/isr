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

#[test]
fn instant_slot_grammar_scope_arbitration_partial_and_phonetic_rescue() {
    let mut catalog = Catalog::empty();
    let table = r#"
schema = "isr.instant/v1"

[[command]]
id = "timer.quick"
phrases = ["[set] [a] countdown [for] {duration} [called {name:tail}]"]
scope = ["global"]
fire = "early"
prefix_safe = true
action = { tool = "timer.set", args = { seconds = "{duration.s}", label = "{name}" } }
reply = { say = "Countdown set for {duration.spoken}." }
origin = "user"
state = "active"

[[command]]
id = "brief.global"
phrases = ["(show|read) summary"]
scope = ["global"]
fire = "early"
prefix_safe = true
action = { tool = "brief.status" }
origin = "builtin"
state = "active"

[[command]]
id = "brief.focus"
phrases = ["show summary"]
scope = ["focus:project"]
fire = "endpoint"
prefix_safe = true
action = { tool = "hub.recall" }
origin = "user"
state = "active"
"#;
    catalog.add_toml(table).expect("load full instant table");

    // 1. Slot extraction on grammar phrase
    let m = catalog
        .match_command_scoped(
            "set a countdown for 5 minutes called kettle",
            &isr_tools::cards::MatchContext::default(),
            &|_, _| None,
        )
        .expect("slot grammar match");
    assert_eq!(m.matched_by, "grammar");
    assert_eq!(m.action.args["seconds"], json!(300));
    assert_eq!(m.action.args["label"], json!("kettle"));
    assert_eq!(
        m.reply,
        isr_tools::cards::ReplySpec::Say("Countdown set for 5 minutes.".into())
    );

    // 2. Scope specificity: focus:project beats global
    let scoped_ctx = isr_tools::cards::MatchContext {
        active_scopes: &["global", "focus:project"],
        ..Default::default()
    };
    let scoped = catalog
        .match_command_scoped("show summary", &scoped_ctx, &|_, _| None)
        .expect("scoped match");
    assert_eq!(scoped.command_id, "brief.focus");
    assert_eq!(scoped.scope, "focus:project");

    // 3. Partial firing: read fires after >= 60 ms stability; write_reversible stays shadow_only
    let partial_fast = isr_tools::cards::MatchContext {
        is_partial: true,
        stable_ms: 30,
        ..Default::default()
    };
    assert!(catalog
        .match_command_scoped("read summary", &partial_fast, &|_, _| None)
        .is_none());

    let partial_stable = isr_tools::cards::MatchContext {
        is_partial: true,
        stable_ms: 70,
        ..Default::default()
    };
    let partial_read = catalog
        .match_command_scoped("read summary", &partial_stable, &|_, _| None)
        .expect("prefix-safe read fires on stable partial");
    assert!(!partial_read.shadow_only);
    assert_eq!(partial_read.phase, "partial");

    let partial_write = catalog
        .match_command_scoped("countdown 5m", &partial_stable, &|_, _| None)
        .expect("write partial stays shadow");
    assert!(partial_write.shadow_only);

    // 4. S2 phonetic rescue for low-confidence read-only command
    let low_conf_ctx = isr_tools::cards::MatchContext {
        has_low_conf_word: true,
        asr_conf: Some(0.55),
        ..Default::default()
    };
    let rescued = catalog
        .match_command_scoped("show zummary", &low_conf_ctx, &|_, _| None)
        .expect("phonetic rescue matches show summary");
    assert_eq!(rescued.matched_by, "phonetic");
    assert_eq!(rescued.command_id, "brief.global");
}

#[test]
fn five_thousand_row_instant_trie_stays_under_budget() {
    use isr_tools::cards::grammar::{parse_phrase_patterns, GrammarTrie};

    let mut trie = GrammarTrie::default();
    for i in 0..5_000usize {
        let pat = parse_phrase_patterns(&format!("alpha{i} beta {{number}}")).unwrap();
        trie.insert(&pat[0].tokens, i);
    }
    let words = ["alpha4999", "beta", "12"];
    let mut samples = Vec::with_capacity(500);
    for _ in 0..500 {
        let t0 = std::time::Instant::now();
        let hits = trie.lookup(std::hint::black_box(&words), &|_, _| None);
        samples.push(t0.elapsed().as_nanos());
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].row_index, 4999);
    }
    samples.sort_unstable();
    let p99_ns = samples[(samples.len() * 99) / 100];
    eprintln!(
        "ISR_INSTANT_5000_TRIE_NS p50={} p95={} p99={}",
        samples[250], samples[475], p99_ns
    );
    assert!(p99_ns <= 50_000, "5k trie p99 {p99_ns} ns exceeded 50 us");
}
