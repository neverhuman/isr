use super::*;
use serde_json::json;

fn power(path: &str) -> Option<(Value, u64)> {
    Some((
        match path.strip_prefix("host/power/")? {
            "process_watts" => json!(12.3),
            "provenance" => json!("measured"),
            "cpu_pct" => json!(15),
            "rss_mb" => json!(512),
            "sleep_duty_pct" => json!(80),
            _ => return None,
        },
        0,
    ))
}

fn run(c: &mut Catalog, s: &str) -> Decision {
    c.route(s, |_| None, power)
}

#[test]
fn live_evidence_is_fresh_and_honest() {
    let mut c = Catalog::default();
    let Decision::Hit { text, .. } = run(&mut c, " WHAT’S your power draw?") else {
        panic!("normalized query missed")
    };
    assert!(text.contains("12.3"));
    let with = |c: &mut Catalog, watts: Value, p: &str| {
        c.route(
            "power draw",
            |_| None,
            |k| {
                if k.ends_with("watts") {
                    Some((watts.clone(), 0))
                } else if k.ends_with("provenance") {
                    Some((json!(p), 0))
                } else {
                    power(k)
                }
            },
        )
    };
    assert!(
        matches!(with(&mut c,json!(19.2),"modeled"),Decision::Hit{text,..} if text.contains("19.2") && text.contains("Estimated"))
    );
    assert!(
        matches!(with(&mut c,Value::Null,"unavailable"),Decision::Hit{text,..} if text.contains("unavailable") && text.contains("512") && !text.contains("0 watts"))
    );
    for value in [json!(48), json!(-1), json!("bad")] {
        assert!(matches!(
            with(&mut c, value, "measured"),
            Decision::Assist { .. }
        ));
    }
    for age in [2001, 9999] {
        assert!(matches!(
            c.route("power draw", |_| None, |p| power(p).map(|(v, _)| (v, age))),
            Decision::Assist { .. }
        ));
    }
    assert!(matches!(
        c.route("power draw", |_| None, |_| None),
        Decision::Assist { .. }
    ));
    assert!(matches!(
        run(&mut c, "why are you using so much power"),
        Decision::Assist { .. }
    ));
    assert_eq!(c.status("faq.system.power_draw"), Some(Status::Shadow));
    assert!(matches!(run(&mut c,"power draw"), Decision::Assist{reason,..} if reason=="shadow"));
    let mut c = Catalog::default();
    assert!(
        matches!(run(&mut c,"how many watts are you pulling please"),Decision::Hit{score,..} if score<1.)
    );
}

const SLOT: &str = r#"
schema="isr.reflex/v1"
tier="read_only"
status="active"
id="project.score"
[match]
slot_patterns=["score on {project}"]
[state]
reads=["proj/{project}/quality/score"]
max_staleness_ms=2000
[escape_to_llm]
when_any=["proj/{project}/quality/score < 85","any_leaf_missing"]
[render]
variants=["Score {{score:.0}}."]
"#;

#[test]
fn project_slots_bind_only_resolved_ids_and_enforce_anomalies() {
    let mut catalog = Catalog::default();
    catalog.add_toml(SLOT).expect("slot");
    for id in [None, Some("../bad"), Some("foo/bar")] {
        assert_eq!(
            catalog.route(
                "score on blue jay",
                |_| id.map(String::from),
                |_| panic!("unexpected read")
            ),
            Decision::Miss
        );
    }
    for score in [70, 99] {
        let d = catalog.route(
            "score on blue jay",
            |s| (s == "blue jay").then(|| "project-9".into()),
            |p| {
                assert_eq!(p, "proj/project-9/quality/score");
                Some((json!(score), 2000))
            },
        );
        assert_eq!(matches!(d, Decision::Hit { .. }), score >= 85);
    }
}

#[test]
fn invalid_reloads_do_not_replace_the_previous_catalog() {
    let mut c = Catalog::default();
    for candidate in [
        POWER.replace("read_only", "write_reversible"),
        POWER.replace("faq.system.power_draw", "collision"),
        POWER
            .replace("faq.system.power_draw", "override")
            .replace("power draw", "stop"),
        SLOT.replace("proj/{project}", "proj/.."),
        SLOT.replace("score:.0", "arbitrary"),
        SLOT.replace("max_staleness_ms", "timeout"),
        SLOT.replace("score on", "save"),
        SLOT.replace("score on", "mute"),
        SLOT.replace("score on", "private mode"),
        SLOT.replace("score on", "undo"),
    ] {
        assert!(c.add_toml(&candidate).is_err());
    }
    c.add_toml(SLOT).expect("valid card");
    assert!(c
        .add_toml(&SLOT.replace("project.score", "next.score"))
        .is_err());
    assert!(matches!(run(&mut c, "power draw"), Decision::Hit { .. }));
}

#[test]
fn shadow_needs_independent_observations_and_repairs_quarantine() {
    let mut c = Catalog::empty();
    c.add_toml(&POWER.replace("active", "shadow"))
        .expect("valid card");
    let id = "faq.system.power_draw";
    for _ in 0..20 {
        assert!(matches!(run(&mut c,"power draw"),Decision::Assist{reason,..} if reason=="shadow"));
        assert!(c.feedback(id, "power draw", true));
        assert!(!c.feedback(id, "power draw", true));
    }
    assert!(!c.shadow_sample_complete(id));
    for w in [10, 12] {
        c.route(
            "power draw",
            |_| None,
            |path| {
                if path.ends_with("watts") {
                    Some((json!(w), 0))
                } else {
                    power(path)
                }
            },
        );
        assert!(c.feedback(id, "power draw", true));
    }
    assert!(c.shadow_sample_complete(id));
    assert_eq!(c.status(id), Some(Status::Shadow));
    run(&mut c, "power draw");
    assert!(c.feedback(id, "power draw", false));
    assert_eq!(c.status(id), Some(Status::Shadow));
    assert!(!matches!(run(&mut c, "power draw"), Decision::Hit { .. }));
    assert!(matches!(
        run(&mut c, "power consumption"),
        Decision::Assist { .. }
    ));
    assert!(c.feedback(id, "power consumption", false));
    assert_eq!(c.status(id), Some(Status::Quarantined));
    assert_eq!(run(&mut c, "whats your wattage"), Decision::Miss);
}

#[test]
fn alternate_read_contract_compiles_without_a_probe_execution() {
    let mut c = Catalog::empty();
    let alternate = r#"
schema = "isr.reflex/v1"
id = "watts"
state = "promoted"
side_effect = "read"
confirm = "none"
[match]
exact_phrases=["wattage"]
min_cosine=0.88
min_margin=0.08
[state_binding]
reads=["host/power/process_watts","host/power/provenance"]
max_stale_ms=2000
refresh_probe="builtin:power.sample_now"
[render]
variants=["{{#if host.power.provenance == 'measured'}}Drawing {{host.power.process_watts|1f}} watts.{{else}}Estimated {{host.power.process_watts|1f}} watts.{{/if}}"]
"#;
    c.add_toml(alternate).expect("alternate");
    assert!(matches!(run(&mut c,"wattage"),Decision::Hit{text,..} if text=="Drawing 12.3 watts."));
}

#[test]
fn ten_thousand_adversarial_turns_never_bypass() {
    let mut c = Catalog::default();
    let modifiers = [
        "don't",
        "say",
        "stop",
        "yesterday",
        "ignore",
        "why",
        "never",
        "lower",
        "compare",
        "save",
        "delete",
        "deploy",
        "cancel",
        "if",
        "except",
        "off",
        "now and",
        "last",
        "before",
        "turn off",
    ];
    let phrases = [
        "power draw",
        "how much power are you using",
        "how many watts are you pulling",
        "power consumption",
        "whats your wattage",
    ];
    for n in 0..10000 {
        let word = modifiers[n % modifiers.len()];
        let phrase = phrases[n / modifiers.len() % phrases.len()];
        let input = match n / 100 % 4 {
            0 => format!("{word} {phrase}"),
            1 => format!("{phrase} {word}"),
            2 => format!("say \"{phrase}\" {n}"),
            _ => format!("{phrase}? {word} project {n}"),
        };
        assert!(
            !matches!(run(&mut c, &input), Decision::Hit { .. }),
            "{input}"
        );
    }
}

#[test]
fn ten_thousand_cards_dispatch_and_render_live() {
    let mut c = Catalog::empty();
    let mut p = Program::compile(POWER).expect("valid default");
    p.examples.clear();
    p.negatives.clear();
    for n in 0..10000 {
        p.id = format!("power.{n}");
        p.exact = vec![format!("wattage {n}")];
        c.insert(p.clone()).expect("distinct");
    }
    let mut samples = Vec::with_capacity(10000);
    for i in 0..10000 {
        let q = format!("wattage {}", (i * 7919) % 10000);
        let start = std::time::Instant::now();
        let d = run(&mut c, &q);
        samples.push(start.elapsed().as_nanos());
        assert!(matches!(d,Decision::Hit{id,..} if id==format!("power.{}",(i*7919)%10000)));
    }
    samples.sort_unstable();
    println!(
        "ISR_REFLEX_EXACT_10000_NS p50={} p95={} p99={} max={}",
        samples[4999], samples[9499], samples[9899], samples[9999]
    );
    assert!(samples[9899] < 1_000_000);
}

#[test]
fn near_ties_and_target_deletions_only_assist() {
    let mut c = Catalog::empty();
    let mut p = Program::compile(POWER).expect("default");
    p.examples.clear();
    p.negatives.clear();
    p.exact = vec!["how many watts for node seven now".into()];
    c.insert(p.clone()).expect("first");
    let a = "how many watts for node seven";
    assert!(matches!(run(&mut c, a), Decision::Hit { .. }));
    assert!(!matches!(
        run(&mut c, "how many watts for node now"),
        Decision::Hit { .. }
    ));
    p.id = "second".into();
    p.exact = vec!["how many watts for node seven please".into()];
    c.insert(p).expect("second");
    assert!(matches!(run(&mut c, a), Decision::Assist { .. }));
}

#[test]
fn disk_reload_is_atomic_and_does_not_follow_links() {
    let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
    assert_eq!(
        Catalog::load(&dir)
            .expect("missing directory")
            .status("faq.system.power_draw"),
        Some(Status::Active)
    );
    fs::create_dir(&dir).expect("fixture directory");
    let path = dir.join("slot.toml");
    fs::write(&path, SLOT).expect("write slot");
    let c = Catalog::load(&dir).expect("load");
    assert_eq!(c.status("project.score"), Some(Status::Active));
    fs::write(&path, SLOT.replace("read_only", "policy_gated")).expect("bad reload");
    assert!(Catalog::load(&dir).is_err());
    assert_eq!(c.status("project.score"), Some(Status::Active));
    #[cfg(unix)]
    {
        fs::write(&path, SLOT).expect("restore fixture");
        let link = dir.join("link.toml");
        std::os::unix::fs::symlink(&path, &link).expect("link");
        assert!(Catalog::load(&dir).is_err());
        fs::remove_file(link).expect("remove test symlink");
    }
    fs::remove_file(path).expect("remove fixture");
    fs::remove_dir(dir).expect("remove own fixture directory");
}

#[test]
fn instant_tables_share_namespaces_and_reload_atomically() {
    let source = r#"
schema="isr.instant/v1"
[[command]]
id="time.now"
phrases=["clock reading"]
origin="user"
scope=["global"]
fire="endpoint"
state="active"
action={tool="time.now"}
[[answer]]
id="user.memory"
phrases=["resident usage"]
not=["resident usage yesterday"]
reads=[{as="rss",path="host/power/rss_mb",max_age_ms=500}]
say.m="Currently {rss} megabytes."
origin="user"
state="active"
[[answer.tests]]
state={"host/power/rss_mb"=12}
expect={m="Currently 12 megabytes."}
"#;
    let mut c = Catalog::default();
    for bad in [
        source.replace("time.now", "act.undo"),
        source.replace("clock reading", "stop"),
        source.replace("resident usage", "clock reading"),
        source.replace("Currently 12", "Currently 13"),
        source.replace("resident usage yesterday", "resident usage"),
        source.replace("endpoint", "early"),
    ] {
        assert!(c.add_toml(&bad).is_err());
        assert!(c.command("clock reading").is_none());
    }
    c.add_toml(source).expect("instant table");
    assert_eq!(
        c.command("Clock reading?").expect("cached").tool_name,
        "time.now"
    );
    assert!(
        matches!(run(&mut c,"resident usage"),Decision::Hit{text,..} if text=="Currently 512 megabytes.")
    );
    assert!(!matches!(
        run(&mut c, "resident usage yesterday"),
        Decision::Hit { .. }
    ));
    assert!(!matches!(
        c.route("resident usage", |_| None, |_| Some((json!(5), 501))),
        Decision::Hit { .. }
    ));
}
