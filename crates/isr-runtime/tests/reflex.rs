use isr_config::LayeredConfig;
use isr_core::PersonaConfig;
use isr_runtime::{Finality, RuntimeHandle};
use isr_tools::cards::Decision;

fn start(dir: &tempfile::TempDir) -> RuntimeHandle {
    let mut cfg = LayeredConfig::default();
    cfg.paths.data_dir = dir.path().display().to_string();
    RuntimeHandle::start(cfg, PersonaConfig::default()).expect("runtime")
}
#[test]
fn r02_final_input_is_bounded_and_consumed_once() {
    let mut gate = Finality::default();
    gate.stage("s", "turn", 3, "save");
    assert_eq!(gate.resolve("s", "turn", 3, "save nothing"), Some(false));
    assert_eq!(gate.resolve("s", "turn", 3, "save"), None);
    gate.stage("s", "turn", 4, "save");
    assert_eq!(gate.resolve("s", "turn", 5, "save"), Some(false));
    gate.stage("s", "new", 5, "save");
    assert_eq!(gate.resolve("s", "turn", 5, "save"), None);
    assert_eq!(gate.resolve("s", "new", 5, "save"), Some(true));
    assert_eq!(gate.resolve("s", "new", 5, "save"), None);
}
#[test]
fn profile_pair_survives_restart_and_rejects_external_drift() {
    let dir = tempfile::tempdir().expect("dir");
    let rt = start(&dir);
    let before = rt.profile_revision().expect("hash");
    let edit = |text| rt.owner_edit(text, true).expect("edit").expect("handled");
    edit("edit personality");
    edit("blocker first");
    assert!(edit("differences").contains("blocker"));
    rt.owner_edit("save", false).expect("voice");
    assert_eq!(before, rt.profile_revision().expect("hash"));
    assert!(edit("try it").starts_with("Preview. Review"));
    edit("save");
    let after = rt.profile_revision().expect("after");
    assert_ne!(before, after);
    drop(rt);
    let rt = start(&dir);
    assert_eq!(after, rt.profile_revision().expect("restored"));
    for q in [
        "edit mission",
        "Prioritize verified delivery",
        "review changes",
        "save",
        "undo profile",
    ] {
        rt.owner_edit(q, true).expect("handled");
    }
    let root = dir.path().join("profiles/owner");
    assert_eq!(
        std::fs::read_to_string(root.join("personality.md")).expect("profile"),
        "blocker first\n"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("mission.md")).expect("mission"),
        ""
    );
    for q in ["edit mission", "note", "review changes"] {
        rt.owner_edit(q, true).expect("edit");
    }
    std::fs::write(root.join("mission.md"), "external").expect("write");
    assert!(rt.owner_edit("save", true).is_err());
    assert_eq!(
        std::fs::read_to_string(root.join("mission.md")).expect("mission"),
        "external"
    );
}
#[test]
fn fresh_telemetry_bypasses_without_inventing_watts() {
    let dir = tempfile::tempdir().expect("dir");
    let rt = start(&dir);
    rt.publish_power(5., 512., 80., 1).expect("sample");
    let reply = rt
        .try_reflex("power draw", "user", None, None)
        .expect("lookup")
        .expect("local");
    assert!(reply.spoken_summary.contains("512") && reply.spoken_summary.contains("unavailable"));
    rt.publish_power(4., 768., 80., 1).expect("sample");
    assert!(matches!(rt.shortcut("power draw"),Ok(Decision::Hit{text,..}) if text.contains("768")));
    rt.publish_power(90., 768., 80., 1).expect("sample");
    assert!(matches!(
        rt.shortcut("power draw"),
        Ok(Decision::Assist { .. })
    ));
    let cards = dir.path().join("reflexes.d");
    std::fs::create_dir_all(&cards).expect("mkdir");
    std::fs::write(cards.join("conflict.toml"), "id='bad'").expect("write");
    assert!(rt.reload_shortcuts().is_err());
    rt.publish_power(5., 512., 80., 1).expect("sample");
    assert!(matches!(
        rt.shortcut("power draw"),
        Ok(Decision::Hit { .. })
    ));
}

#[test]
fn two_owner_clients_cannot_overwrite_the_same_revision() {
    let dir = tempfile::tempdir().expect("dir");
    let rt = start(&dir);
    let v = rt.editor_request(None, None).expect("read");
    let next = rt
        .editor_request(v["revision"].as_str(), Some("edit mission"))
        .expect("edit");
    assert!(rt
        .editor_request(v["revision"].as_str(), Some("other"))
        .is_err());
    rt.owner_edit("test", true).expect("local");
    assert!(rt
        .editor_request(next["revision"].as_str(), Some("save"))
        .is_err());
    assert_eq!(
        rt.editor_request(None, None).expect("refresh")["additions"],
        "test\n"
    );
}
