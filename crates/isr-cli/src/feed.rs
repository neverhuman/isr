use isr_config::LayeredConfig;
use isr_core::{feed::Snapshot, PersonaConfig, TapePayload};
use isr_runtime::RuntimeHandle;
use std::{io::Read, path::Path, time::Duration};

pub async fn run(args: &[String]) -> Result<(), String> {
    let opt = |key: &str| args.windows(2).find(|p| p[0] == key).map(|p| p[1].as_str());
    match args.first().map(String::as_str) {
        Some("check") => {
            let root = tempfile::tempdir().map_err(|e| e.to_string())?;
            let mut cfg = LayeredConfig::default();
            cfg.paths.data_dir = root.path().display().to_string();
            let rt = RuntimeHandle::start(cfg, PersonaConfig::default())?;
            opt("--snapshot").ok_or("provide at least one --snapshot FILE")?;
            for file in args
                .windows(2)
                .filter(|p| p[0] == "--snapshot")
                .map(|p| &p[1])
            {
                let mut bytes = Vec::new();
                std::fs::File::open(file)
                    .map_err(|e| e.to_string())?
                    .take(isr_core::feed::MAX_FRAME as u64 + 1)
                    .read_to_end(&mut bytes)
                    .map_err(|e| e.to_string())?;
                let s: Snapshot = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
                rt.apply_feed(&s.source, &s.generation, &bytes, true)?;
            }
            println!("{}", rt.feed_status()?);
            for query in args.windows(2).filter(|p| p[0] == "--ask").map(|p| &p[1]) {
                println!("{}", rt.recall(query).ok_or("unsupported recall query")?);
            }
            Ok(())
        }
        Some(cmd @ ("status" | "tail")) => {
            let cfg = LayeredConfig::load_file(Path::new(opt("--config").unwrap_or("isr.toml")))?;
            let names: Vec<_> = cfg.feed.iter().map(|f| f.name.clone()).collect();
            let rt = RuntimeHandle::start(cfg, PersonaConfig::default())?;
            let mut events = rt.subscribe_tape();
            for _ in 0..50 {
                let state = rt.feed_status()?;
                if names.iter().all(|s| state[s]["status"] == "live") {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            let mut status = rt.feed_status()?;
            for s in names {
                if status.get(&s).is_none() {
                    status[s] = serde_json::json!({"status":"down"});
                }
            }
            println!("{status}");
            if cmd == "status" {
                return Ok(());
            }
            loop {
                let e = events.recv().await.map_err(|e| e.to_string())?;
                if let TapePayload::StateBatch {
                    source,
                    cursor,
                    put_count,
                    del_count,
                    ..
                } = e.payload
                {
                    if opt("--source").is_none_or(|name| name == source) {
                        println!("{source} {cursor} +{put_count} -{del_count}");
                    }
                }
            }
        }
        _ => Err("usage: isr feed status|tail|check".into()),
    }
}
