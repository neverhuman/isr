//! Only the keyboard confirmation path may start this fixed repository audit.
use std::{
    process::{Command, Stdio},
    time::{Duration, Instant},
};

pub fn execute() -> Result<String, String> {
    let root = std::env::current_dir().map_err(|e| e.to_string())?;
    if !root.join("crates/isr-cli/Cargo.toml").is_file()
        || !root.join("agent/ownership.json").is_file()
    {
        return Err("Start ISR in its own checkout to audit it.".into());
    }
    let bin = [
        isr_core::config::home_dir().join(".local/share/isr/tools/jankurai"),
        "/opt/homebrew/bin/jankurai".into(),
        "/usr/local/bin/jankurai".into(),
        "/usr/bin/jankurai".into(),
    ]
    .into_iter()
    .find(|p| p.is_absolute() && p.is_file())
    .ok_or("Jankurai is not installed in a supported location.")?;
    let out = root.join("target/audit");
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let guard = std::fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(out.join(".isr-audit.lock"))
        .map_err(|e| e.to_string())?;
    guard
        .try_lock()
        .map_err(|_| "An ISR audit is already in progress.")?;
    // Require fresh evidence. An older report can survive a broken install.
    let reports = tempfile::tempdir_in(&out).map_err(|e| e.to_string())?;
    let json = reports.path().join("repo-score.json");
    let md = reports.path().join("repo-score.md");
    let mut child = Command::new(bin)
        .current_dir(&root)
        .args([
            "audit",
            ".",
            "--full",
            "--mode",
            "standard",
            "--fail-under",
            "85",
            "--no-score-history",
            "--json",
        ])
        .arg(&json)
        .arg("--md")
        .arg(&md)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Audit could not start. {e}"))?;
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            let report = std::fs::read(&json)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .filter(|_| md.is_file())
                .ok_or("Jankurai did not produce fresh reports. Check the installation.")?;
            let score = report["score"]
                .as_u64()
                .filter(|s| *s <= 100)
                .ok_or("Invalid Jankurai score.")?;
            std::fs::rename(md, out.join("repo-score.md")).map_err(|e| e.to_string())?;
            std::fs::rename(json, out.join("repo-score.json")).map_err(|e| e.to_string())?;
            let verdict = if status.success() && score >= 85 {
                "passed"
            } else {
                "did not pass"
            };
            return Ok(format!(
                "Jankurai {verdict}. Score {score} out of 100. See target/audit for the reports."
            ));
        }
        if start.elapsed() > Duration::from_secs(300) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Audit exceeded five minutes and was stopped.".into());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}
