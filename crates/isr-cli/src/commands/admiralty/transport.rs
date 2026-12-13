use super::{Snapshot, INVALID};
use serde::Deserialize;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const DISABLED: &str = "Configure the Admiralty connection in the ISR settings first.";
const OFFLINE: &str = "The Admiralty observer is unavailable.";
const MAX_BYTES: u64 = 4096;

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Config {
    host: String,
    port: u16,
}

impl Config {
    pub(super) fn read() -> Result<Self, String> {
        let home = std::env::var_os("HOME").ok_or(DISABLED)?;
        let path = PathBuf::from(home).join(".config/isr/admiralty.toml");
        let metadata = path.symlink_metadata().map_err(|_| DISABLED)?;
        if !metadata.is_file() || metadata.len() > MAX_BYTES {
            return Err(DISABLED.into());
        }
        let file = std::fs::read_to_string(path).map_err(|_| DISABLED)?;
        Self::parse(&file)
    }

    fn parse(file: &str) -> Result<Self, String> {
        let cfg: Self = toml::from_str(file).map_err(|_| DISABLED)?;
        if cfg.port == 0
            || cfg.host.len() > 128
            || !cfg
                .host
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphanumeric)
            || !cfg
                .host
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(DISABLED.into());
        }
        Ok(cfg)
    }

    pub(super) fn fetch(&self) -> Result<Snapshot, String> {
        // Restrict transport to an owner-configured, pre-trusted OpenSSH alias.
        // Only the validated numeric port can vary in the remote command.
        // Never fetch screen tails, project identities or task text into ISR.
        let mut ssh = Command::new("/usr/bin/ssh");
        let read = format!(
            "set -o pipefail; /usr/bin/curl -q -fsS --noproxy '*' --max-time 2 \
             --max-filesize 33554432 http://127.0.0.1:{}/legacy/status.json \
             | /usr/bin/jq -ces '{FILTER}'",
            self.port
        );
        ssh.args(["-T", "-n", "-x", "-a"])
            .args([
                "-oBatchMode=yes",
                "-oStrictHostKeyChecking=yes",
                "-oUpdateHostKeys=no",
                "-oControlPath=none",
                "-oConnectTimeout=2",
                "-oConnectionAttempts=1",
                "-oClearAllForwardings=yes",
                "-oPermitLocalCommand=no",
                "-oLogLevel=ERROR",
            ])
            .arg(&self.host)
            .arg(read);
        read_bounded(&mut ssh, Duration::from_secs(5))
    }
}

fn read_bounded(cmd: &mut Command, timeout: Duration) -> Result<Snapshot, String> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|_| OFFLINE)?;
    // Expected response is under 500 bytes. A peer filling the pipe blocks
    // until the deadline rather than allocating unbounded memory.
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            Ok(Some(_)) => return Err(OFFLINE.into()),
            Ok(None) if start.elapsed() < timeout => std::thread::sleep(Duration::from_millis(5)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("The Admiralty check timed out.".into());
            }
        }
    }
    let mut buf = Vec::new();
    child
        .stdout
        .take()
        .ok_or(OFFLINE)?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|_| OFFLINE)?;
    if buf.len() as u64 > MAX_BYTES {
        return Err(INVALID.into());
    }
    serde_json::from_slice(&buf).map_err(|_| INVALID.into())
}

// The whole-fleet observer exports a large JSON document with private text.
// Reduce it on the server. Count alive sessions once per reporting host, never
// add agents or remote_screens (overlapping views), and preserve missing data.
// Keep this literal free of shell single quotes.
pub(super) const FILTER: &str = r#"
def epoch: try fromdateiso8601 catch null;
def quantity: type == "number" and . >= 0 and . <= 1000000000 and . == floor;
def counter($key):
  [ .[] | (.observed_utc | epoch) as $t
        | select($t != null and $t <= now and $t >= (now - 180))
        | .counts[$key] | select(quantity) | {t:$t, n:.} ] as $v
  | {reports:($v|length),sum:([$v[].n]|add // 0),oldest:([$v[].t]|min)};
def inventory:
  .reachable == true and .screen_inventory_available == true
  and (.screen_observations|type) == "array"
  and all(.screen_observations[]; (.alive|type)=="boolean" and (.id|type)=="string" and (.id|length)>0);
def screens: [.screen_observations[]|select(.alive)|.id]|unique|length;
def resources:
  if (.hosts|type)!="array" or any(.hosts[];(.reachable|type)!="boolean") then null
  else [.hosts[]|select(inventory)] as $inv
  | {observed:(.generated_utc|epoch),hosts:(.hosts|length),
     reachable:([.hosts[]|select(.reachable)]|length),
     inventories:($inv|length),
     screens:([$inv[]|screens]|add // 0),
     local_screens:([$inv[]|select(.local==true)|screens]|if length == 1 then first else null end),
     warnings:(if (.warnings|type)=="array" then (.warnings|length) else null end)}
  end;
select(length == 1) | first | select((.projects|type)=="object") |
{observed:(.generated_utc|epoch),projects:(.projects|length),
 work:(.projects|counter("in_progress")), blocked:(.projects|counter("blocked")),
 backlog:(.projects|counter("open")), done:(.projects|counter("done")),
 fleet:(.global_resources|resources)}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn config_allows_alias_and_port_only() {
        assert!(Config::parse("host='fleet-node'\nport=18891").is_ok());
        for host in [
            "",
            "-oProxyCommand=x",
            "bad name",
            "x;id",
            "ssh://foo",
            "user@host",
            "$(id)",
            "../server",
        ] {
            assert!(Config::parse(&format!("host='{host}'\nport=1234")).is_err());
        }
        for suffix in ["0", "65536", "42\ncommand='anything'"] {
            assert!(Config::parse(&format!("host='fleet-node'\nport={suffix}")).is_err());
        }
        assert!(!FILTER.contains('\''));
    }
    #[cfg(unix)]
    #[test]
    fn reject_timeouts_and_excessive_or_invalid_output() {
        let mut cmd = Command::new("/bin/sleep");
        cmd.arg("2");
        assert!(
            matches!(read_bounded(&mut cmd, Duration::from_millis(10)), Err(e) if e.contains("timed out"))
        );
        for arg in ["not json".to_owned(), "X".repeat(MAX_BYTES as usize + 1)] {
            let mut cmd = Command::new("/bin/echo");
            cmd.arg(arg);
            assert!(read_bounded(&mut cmd, Duration::from_millis(250)).is_err());
        }
    }
}
