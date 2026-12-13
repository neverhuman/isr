//! One supervisor per writer lease. No network access on the recall path.
use super::*;
use isr_config::{resolve_secret_ref, FeedEntry};
use isr_core::feed::MAX_FRAME;
use std::{collections::BTreeSet, net::IpAddr, process::Stdio, time::Duration as Wait};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, BufReader},
    sync::watch,
};

/// Literal addresses avoid DNS rebinding. Redirects and environment proxies are disabled.
pub fn local_endpoint(raw: &str) -> Result<reqwest::Url, String> {
    let u = reqwest::Url::parse(raw).map_err(|_| "invalid URL")?;
    let local = match u
        .host_str()
        .unwrap_or("")
        .trim_matches(['[', ']'])
        .parse::<IpAddr>()
    {
        Ok(IpAddr::V4(a)) => a.is_loopback() || a.is_private(),
        Ok(IpAddr::V6(a)) => a.is_loopback() || a.is_unique_local(),
        Err(_) => false,
    };
    if !local
        || !matches!(u.scheme(), "http" | "https")
        || u.query().is_some()
        || u.fragment().is_some()
        || !u.username().is_empty()
        || u.password().is_some()
    {
        return Err("expected loopback or LAN URL without credentials".into());
    }
    Ok(u)
}
pub(super) fn start(
    rt: RuntimeHandle,
    entries: Vec<FeedEntry>,
) -> Result<Option<watch::Sender<()>>, String> {
    if entries.is_empty() {
        return Ok(None);
    }
    let mut names = BTreeSet::new();
    for e in &entries {
        if !names.insert(e.name.clone()) {
            return Err("duplicate feed".into());
        }
        match (e.name.as_str(), &e.url, &e.token, e.command.is_empty()) {
            ("admiralty" | "jeryu", Some(url), Some(token), true) => {
                local_endpoint(url)?;
                if resolve_secret_ref(token)?.trim().is_empty() {
                    return Err("empty feed token".into());
                }
            }
            ("jankurai", None, None, false) => {}
            _ => return Err("invalid feed transport or source".into()),
        }
    }
    let (tx, mut rx) = watch::channel(());
    let executor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    std::thread::Builder::new()
        .name("isr-link".into())
        .spawn(move || {
            executor.block_on(async move {
                for entry in entries {
                    tokio::spawn(supervise(rt.clone(), entry));
                }
                drop(rt);
                let _ = rx.changed().await;
            })
        })
        .map_err(|e| e.to_string())?;
    Ok(Some(tx))
}
async fn supervise(rt: RuntimeHandle, e: FeedEntry) {
    let mut cursor = None;
    let mut delay = 100;
    loop {
        let began = std::time::Instant::now();
        let _ = if let Some(base) = &e.url {
            http(&rt, &e, base, &mut cursor).await
        } else {
            child(&rt, &e).await
        };
        // An interrupted transport cannot leave an actionable offer behind.
        if let Ok(mut g) = rt.state.lock() {
            g.hub.disconnect(&e.name);
        }
        if began.elapsed().as_secs() >= 5 {
            delay = 100;
        }
        tokio::time::sleep(Wait::from_millis(
            delay + u64::from(Uuid::new_v4().as_bytes()[0]) % 50,
        ))
        .await;
        delay = (delay * 2).min(4950);
    }
}
fn frame(
    rt: &RuntimeHandle,
    name: &str,
    data: &[u8],
    snapshot: bool,
    id: Option<&str>,
) -> Result<String, String> {
    if data.len() > MAX_FRAME {
        return Err("oversized feed frame".into());
    }
    let v: Value = serde_json::from_slice(data).map_err(|e| e.to_string())?;
    let seq = v["seq"].as_str().ok_or("missing sequence")?;
    let generation = v["generation"]
        .as_str()
        .or_else(|| id.and_then(|s| s.split_once(':').map(|p| p.0)))
        .ok_or("missing generation")?;
    let cursor = format!("{generation}:{seq}");
    if id.is_some_and(|s| s != cursor) {
        return Err("event id mismatch".into());
    }
    rt.apply_feed(name, generation, data, snapshot)?;
    Ok(cursor)
}
async fn child(rt: &RuntimeHandle, e: &FeedEntry) -> Result<(), String> {
    let mut process = tokio::process::Command::new(&e.command[0])
        .args(&e.command[1..])
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(process.stdout.take().ok_or("feed pipe")?);
    let mut cursor: Option<String> = None;
    loop {
        let mut line = Vec::new();
        let n = (&mut reader)
            .take(MAX_FRAME as u64 + 2)
            .read_until(b'\n', &mut line)
            .await
            .map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("feed ended".into());
        }
        if line.last() == Some(&b'\n') {
            line.pop();
        }
        let msg: Value = serde_json::from_slice(&line).map_err(|e| e.to_string())?;
        let snapshot = match msg["type"].as_str() {
            Some("snapshot") => true,
            Some("delta") if cursor.is_some() => false,
            Some("beat") if cursor.is_some() => {
                let gen = msg["generation"].as_str().ok_or("beat generation")?;
                let seq = msg["seq"].as_str().ok_or("beat seq")?;
                if cursor.as_deref() != Some(format!("{gen}:{seq}").as_str()) {
                    return Err("beat gap".into());
                }
                rt.heartbeat(&e.name)?;
                continue;
            }
            _ => return Err("invalid stream order".into()),
        };
        cursor = Some(frame(rt, &e.name, &line, snapshot, None)?);
    }
}
async fn http(
    rt: &RuntimeHandle,
    e: &FeedEntry,
    base: &str,
    cursor: &mut Option<String>,
) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(Wait::from_secs(5))
        .read_timeout(Wait::from_secs(15))
        .build()
        .map_err(|e| e.to_string())?;
    let token = resolve_secret_ref(e.token.as_deref().ok_or("missing token")?)?;
    if token.trim().is_empty() {
        return Err("empty feed token".into());
    }
    let base = base.trim_end_matches('/');
    if cursor.is_none() {
        let mut r = client
            .get(format!("{base}/hub/v1/snapshot"))
            .bearer_auth(&token)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if r.status() != 200 {
            return Err("snapshot unavailable".into());
        }
        let mut data = Vec::new();
        while let Some(chunk) = r.chunk().await.map_err(|e| e.to_string())? {
            if data.len() + chunk.len() > MAX_FRAME {
                return Err("oversized snapshot".into());
            }
            data.extend_from_slice(&chunk);
        }
        *cursor = Some(frame(rt, &e.name, &data, true, None)?);
    }
    let after = cursor.as_deref().ok_or("snapshot returned no cursor")?;
    let mut r = client
        .get(format!("{base}/hub/v1/events"))
        .query(&[("after", after)])
        .bearer_auth(token)
        .header("Accept", "text/event-stream")
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if r.status() != 200 {
        *cursor = None;
        return Err("events unavailable".into());
    }
    let mut buf = Vec::new();
    let mut line = Vec::new();
    while let Some(chunk) = r.chunk().await.map_err(|e| e.to_string())? {
        for byte in chunk {
            if buf.len() + line.len() > MAX_FRAME + 1024 {
                *cursor = None;
                return Err("oversized event".into());
            }
            if byte != b'\n' {
                line.push(byte);
                continue;
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            if !line.is_empty() {
                buf.append(&mut line);
                buf.push(b'\n');
                continue;
            }
            if buf.is_empty() {
                continue;
            }
            if let Err(err) = event(rt, &e.name, &buf, cursor) {
                *cursor = None;
                return Err(err);
            }
            buf.clear();
        }
    }
    Ok(())
}
fn event(
    rt: &RuntimeHandle,
    name: &str,
    buf: &[u8],
    cursor: &mut Option<String>,
) -> Result<(), String> {
    let s = std::str::from_utf8(buf).map_err(|e| e.to_string())?;
    let field = |k: &str| {
        s.lines()
            .find_map(|l| l.strip_prefix(k).map(str::trim_start))
    };
    let Some(kind) = field("event:") else {
        return Ok(());
    };
    let id = field("id:").ok_or("missing SSE id")?;
    match kind {
        "beat" if cursor.as_deref() == Some(id) => rt.heartbeat(name),
        "delta" => {
            let data = s
                .lines()
                .filter_map(|l| l.strip_prefix("data:"))
                .collect::<Vec<_>>()
                .join("\n");
            *cursor = Some(frame(rt, name, data.as_bytes(), false, Some(id))?);
            Ok(())
        }
        _ => Err("resnapshot required".into()),
    }
}
