use super::*;
use serde_json::json;

fn snapshot() -> Snapshot {
    serde_json::from_value(json!({
        "observed":100,
        "projects":4,
        "work":{"reports":2,"sum":3,"oldest":99},
        "blocked":{"reports":1,"sum":0,"oldest":98},
        "done":{"reports":0,"sum":0,"oldest":null},
        "backlog":{"reports":3,"sum":13,"oldest":97},
        "fleet":{"observed":100,"hosts":4,"reachable":3,"inventories":2,"screens":11,"warnings":5}
    }))
    .unwrap()
}

#[test]
fn all_commands_report_coverage_or_abstain() {
    let s = snapshot();
    for spec in SPECS {
        let answer = s.report(spec.id, 110);
        if spec.id == "admiralty.done" {
            assert!(answer.unwrap_err().contains("No fresh"));
        } else {
            assert!(answer.unwrap().len() < 150);
        }
    }
    assert_eq!(
        s.report("admiralty.work", 110).unwrap(),
        "3 tasks in progress, reported by 2 of 4 projects."
    );
    assert_eq!(
        s.report("admiralty.screens", 110).unwrap(),
        "11 live screen sessions. 2 of 4 hosts reported inventories."
    );
    assert!(s
        .report("admiralty.blocked", 110)
        .unwrap()
        .starts_with("0 tasks"));
    assert!(super::answer("rm anything").is_err());
}

#[test]
fn reject_stale_future_inconsistent_and_missing_counts() {
    let mut s = snapshot();
    assert!(s.report("admiralty.work", 281).is_err());
    assert!(s.report("admiralty.work", 280).is_err());
    assert!(s.report("admiralty.status", 99).is_err());
    s.fleet.as_mut().unwrap().observed = Some(1);
    assert!(s.report("admiralty.screens", 182).is_err());
    s.fleet.as_mut().unwrap().inventories = 5;
    assert!(s.report("admiralty.screens", 105).is_err());
    s.fleet.as_mut().unwrap().inventories = 0;
    s.fleet.as_mut().unwrap().screens = 0;
    assert!(s.report("admiralty.screens", 105).is_err());
    s.work.reports = 5;
    assert!(s.report("admiralty.work", 105).is_err());
    s.fleet = None;
    assert!(s.report("admiralty.status", 105).is_err());
    assert!(s.report("admiralty.projects", 105).is_ok());
}

#[test]
fn projection_excludes_text_stale_counts_dead_screens_and_overlapping_inventories() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let stamp = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let old = (Utc::now() - chrono::Duration::minutes(5))
        .to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let data = json!({
        "generated_utc":stamp,
        "projects":{
            "a":{"observed_utc":stamp,"counts":{"in_progress":2,"blocked":0}},
            "b":{"observed_utc":old,"counts":{"in_progress":100}},
            "c":{"observed_utc":stamp,"counts":{"open":-1}},
            "d":{"observed_utc":stamp,"counts":{}}
        },
        "remote_screens":[{"id":"internal-screen","alive":true,"tail":"hidden"}],
        "global_resources":{"generated_utc":stamp,"warnings":["hidden"],"hosts":[
            {"local":true,"reachable":true,"screen_inventory_available":true,"screen_observations":[
                {"id":"internal-screen","alive":true},{"id":"internal-screen","alive":true},{"id":"dead","alive":false}
            ]},
            {"reachable":false,"screen_inventory_available":true,"screen_observations":[{"id":"gone","alive":true}]},
            {"reachable":true,"screen_inventory_available":false,"screen_observations":[]}
        ]}
    });
    let mut child = match Command::new("jq")
        .args(["-ces", transport::FILTER])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return, // Optional observer-side dependency.
        Err(e) => panic!("Start jq for the projection check: {e}"),
    };
    child
        .stdin
        .take()
        .unwrap()
        .write_all(data.to_string().as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(!text.contains("hidden") && !text.contains("internal-screen"));
    let s: Snapshot = serde_json::from_str(&text).unwrap();
    assert_eq!(
        (
            s.work.sum,
            s.work.reports,
            s.blocked.reports,
            s.backlog.reports
        ),
        (2, 1, 1, 0)
    );
    let f = s.fleet.unwrap();
    assert_eq!(f.local_screens, Some(1));
    assert_eq!((f.inventories, f.reachable, f.screens), (1, 2, 1));
}
