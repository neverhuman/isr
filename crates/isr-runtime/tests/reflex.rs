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

#[test]
fn attention_ordinals_pin_only_spoken_projects_and_history_keeps_knowledge_time() {
    use serde_json::json;
    let dir = tempfile::tempdir().expect("dir");
    let rt = start(&dir);
    let then = (chrono::Utc::now() - chrono::Duration::days(2)).to_rfc3339();
    let feed = json!({
        "schema":"isr.feed/v1","source":"admiralty","seq":"0","generation":"g","observed_at":then,
        "entities":[{"type":"project","id":"alpha","name":"Alpha"},{"type":"project","id":"beta","name":"Beta"}],
        "leaves":[{"entity":"project:beta","path":"work/orders/2","kind":"state","value":{"state":"blocked"},"unknown":false,"level":"warn","observed_at":then,"summary":"Blocked on CI"}]
    });
    rt.apply_feed("admiralty", "g", feed.to_string().as_bytes(), true)
        .expect("snapshot");
    let ask = |s| rt.recall(s).expect("reply");
    assert!(ask("what needs me").starts_with("Beta"));
    assert!(ask("first").starts_with("Beta"));
    assert!(ask("next").contains("No such"));
    assert!(ask("yesterday").contains("Blocked on CI"));
    assert!(ask("as known yesterday").contains("don't have"));
    assert!(ask("list projects").starts_with("Alpha"));
    assert!(ask("second").starts_with("Beta"));
    assert!(ask("previous").starts_with("Alpha"));
}

#[test]
fn import_once_in_shadow_and_trace_only_retrieved_entries() {
    let dir = tempfile::tempdir().expect("dir");
    let path = dir.path().join("memory.json");
    std::fs::write(
        &path,
        r#"{"schema":"isr.memory/v1","facts":[{"fact":"Prefer metric units"}]}"#,
    )
    .expect("legacy");
    let rt = start(&dir);
    let rows = rt.tape().list_memory_transitions().expect("transitions");
    let [row] = rows.as_slice() else {
        panic!("expected one import")
    };
    let isr_core::TapePayload::MemoryTransition {
        item_id,
        state: isr_core::MemoryPromotionState::Shadow,
        proposer,
        ..
    } = &row.payload
    else {
        panic!("import activated")
    };
    assert_eq!(proposer, "legacy");
    let prompt = rt
        .served_prompt("units", &[], isr_mind::CodecKind::RouteJson)
        .expect("prompt");
    assert!(prompt.facts.is_empty());
    drop(rt);
    std::fs::write(path, "unreadable after migration").expect("legacy changed");
    let rt = start(&dir);
    assert_eq!(
        rt.tape()
            .list_memory_transitions()
            .expect("transitions")
            .len(),
        1
    );
    rt.promote_memory(item_id, "owner")
        .expect("explicit promotion");
    let served = rt
        .served_prompt("units", &[], isr_mind::CodecKind::RouteJson)
        .expect("prompt");
    assert_eq!(served.facts, ["Prefer metric units"]);
    assert!(
        matches!(served.context,isr_core::TapePayload::MemoryContext{fact_ids,..} if fact_ids==[item_id.clone()])
    );
}

#[test]
fn toggling_private_mode_revokes_review_and_untrusted_unlock_is_refused() {
    let dir = tempfile::tempdir().expect("dir");
    let rt = start(&dir);
    for input in ["edit mission", "prioritize delivery", "review changes"] {
        rt.owner_edit(input, true).expect("edit");
    }
    let old = rt.editor_view().expect("reviewed");
    assert!(old.review);
    rt.set_private_mode(true, "tui_key").expect("enter");
    assert!(rt.editor_request(None, None).is_err());
    assert!(rt
        .execute_action(
            "privacy.private_mode",
            serde_json::json!({"enabled":false}),
            "isr-mind",
            Some(1),
            false,
            None
        )
        .is_err());
    assert!(rt.is_private_mode().expect("private"));
    rt.set_private_mode(false, "tui_key").expect("exit");
    assert!(rt.editor_request(Some(&old.nonce), Some("save")).is_err());
    assert!(!rt.editor_view().expect("paused").review);
}
