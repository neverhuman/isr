//! Offline route imitation baseline. Hold out the entire session, score only
//! matched examples and print aggregates. No model registry or network access.
use isr_asr::stream::verified_clip_start;
use isr_core::{sha256_hex, TapePayload};
use isr_tape::{TapeQuery, TapeStore};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Default)]
struct Example {
    session: String,
    route: String,
    text: String,
    endpoint: Option<(u64, u64)>,
    phones: Option<(u64, u64, String)>,
    clip: Option<(u64, u64, String)>,
}

fn histogram(s: &str) -> [f64; 32] {
    let mut h = [0.; 32];
    let n = s.len().max(1) as f64;
    for b in s.bytes() {
        h[(b.to_ascii_lowercase() % 32) as usize] += 1. / n;
    }
    h
}

fn envelope(pcm: &[u8]) -> [f64; 32] {
    let mut h = [0.; 32];
    for (i, pair) in pcm.as_chunks::<2>().0.iter().enumerate() {
        h[i * 32 / (pcm.len() / 2)] += f64::from(i16::from_le_bytes([pair[0], pair[1]])).abs();
    }
    let sum = h.iter().sum::<f64>().max(1.);
    h.map(|x| x / sum)
}

pub fn evaluate(store: &TapeStore) -> Result<Value, String> {
    let head = store.verify_chain()?.head_seq;
    let mut turns = BTreeMap::new();
    let mut after = 0;
    while after < head {
        let events = store.query_events(&TapeQuery {
            after_seq: Some(after),
            limit: 500,
            ..Default::default()
        })?;
        if events.is_empty() {
            return Err("incomplete Tape index".into());
        }
        for ev in events {
            if ev.seq > head {
                return Err("Tape changed during study".into());
            }
            after = ev.seq;
            let Some(id) = ev.turn_id else { continue };
            let t = turns.entry(id).or_insert_with(Example::default);
            match ev.payload {
                TapePayload::AsrEndpoint {
                    raw_live_text,
                    mic_sample_start,
                    mic_sample_end,
                    ..
                } => {
                    t.endpoint = Some((mic_sample_start, mic_sample_end));
                    t.text = raw_live_text;
                    t.session = ev.session_id;
                }
                TapePayload::AsrPhones {
                    phones,
                    sample_start,
                    sample_end,
                } => t.phones = Some((sample_start, sample_end, phones)),
                TapePayload::AudioClipRef {
                    sha256,
                    sample_start,
                    sample_end,
                    channel,
                    ..
                } if channel == "mic-pcm16le-16000" => {
                    t.clip = Some((sample_start, sample_end, sha256))
                }
                TapePayload::RouteDecision {
                    target_role,
                    speculative: false,
                    ..
                } => t.route = target_role,
                _ => {}
            }
        }
    }
    let mut matched = Vec::new();
    let mut retained = 0;
    for (id, t) in &turns {
        if store.is_tombstoned(id)? {
            continue;
        }
        let Some((start, end, sha)) = &t.clip else {
            continue;
        };
        retained += 1;
        let Some((a, b, phones)) = &t.phones else {
            continue;
        };
        if (a, b) != (start, end)
            || t.endpoint != Some((*start, *end))
            || start >= end
            || phones.is_empty()
            || t.text.is_empty()
            || t.route.is_empty()
            || t.session.is_empty()
        {
            continue;
        }
        let bytes = store.get_blob(sha)?.ok_or("missing audio blob")?;
        if sha256_hex(&bytes) != *sha
            || !bytes.len().is_multiple_of(2)
            || verified_clip_start(*start, *end, (bytes.len() / 2) as u64).is_none()
        {
            return Err("audio integrity or sample extent mismatch".into());
        }
        if matched.len() >= 2048 {
            return Err("study limited to 2048 matched turns".into());
        }
        matched.push((t, [histogram(&t.text), histogram(phones), envelope(&bytes)]));
    }
    let mut scored = 0;
    let mut correct = [0usize; 3];
    for (t, features) in &matched {
        for (i, query) in features.iter().enumerate() {
            let nearest = matched
                .iter()
                .filter(|(candidate, _)| candidate.session != t.session)
                .map(|(candidate, other)| {
                    (
                        candidate,
                        query
                            .iter()
                            .zip(other[i])
                            .map(|(x, y)| (x - y).abs())
                            .sum::<f64>(),
                    )
                })
                .min_by(|(_, x), (_, y)| x.total_cmp(y));
            if let Some((candidate, _)) = nearest {
                scored += usize::from(i == 0);
                correct[i] += usize::from(candidate.route == t.route);
            }
        }
    }
    Ok(
        json!({"method":"leave-session-out nearest neighbor","retained":retained,"matched":matched.len(),"scored":scored,
        "route_matches":{"text":correct[0],"phones":correct[1],"pcm_envelope":correct[2]}}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn isolated_sessions_and_redaction() {
        let root = tempfile::tempdir().expect("root");
        let store = TapeStore::open(root.path()).expect("store");
        for i in 0..2 {
            // One exact clip and one old JSR clip with a known idle prefix removed.
            let end = if i == 0 { 16_000 } else { 16_000 + 5_440 };
            let sha = store.put_blob(&vec![i; 32_000]).expect("pcm");
            for payload in [
                TapePayload::AsrEndpoint {
                    raw_live_text: "sensitive example".into(),
                    mic_sample_start: 0,
                    mic_sample_end: end,
                    live_ms: 1.,
                    hangover_ms: 0,
                },
                TapePayload::AudioClipRef {
                    channel: "mic-pcm16le-16000".into(),
                    relpath: String::new(),
                    sha256: sha,
                    sample_start: 0,
                    sample_end: end,
                },
                TapePayload::AsrPhones {
                    phones: "s e".into(),
                    sample_start: 0,
                    sample_end: end,
                },
                TapePayload::RouteDecision {
                    reason: "test".into(),
                    target_role: "recall".into(),
                    speculative: false,
                },
            ] {
                store
                    .append(
                        i.to_string(),
                        "c",
                        Some(i.to_string()),
                        1,
                        "t",
                        "test",
                        payload,
                    )
                    .expect("append");
            }
        }
        let report = evaluate(&store).expect("report");
        assert_eq!(report["route_matches"]["pcm_envelope"], 2);
        assert!(!report.to_string().contains("sensitive"));
        store.redact_turn("1", "test").expect("redact");
        let report = evaluate(&store).expect("report");
        assert_eq!(report["matched"], 1);
        assert_eq!(report["scored"], 0);
    }
}
