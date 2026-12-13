//! Dry-run the same 20 ms frontend, hangover, and command arbitration as the local console.
use super::{acoustic, Classifier, Library};
use crate::commands::{
    control, normalize,
    stream::{resolve_audio, Tracker},
    AUDIT,
};
use isr_asr::{AsrEvent, AsrStreamer};
use serde::Serialize;
#[derive(Serialize)]
pub(super) struct Replay {
    pub(super) native_ms: usize,
    pub(super) route_ms: usize,
    pub(super) early: bool,
    pub(super) exact: Option<String>,
    pub(super) route: Option<String>,
    pub(super) confirm: bool,
}
fn run_asr(
    asr: &mut AsrStreamer,
    pcm: &[i16],
    model: &Classifier,
    lib: &Library,
    early: bool,
) -> Result<(usize, String, bool, Option<acoustic::Prediction>), String> {
    let mut tracker = Tracker::default();
    let mut partial = String::new();
    asr.reset_active();
    asr.set_hangover_ms(480);
    for (i, packet) in pcm.chunks(320).enumerate() {
        tracker.push(packet, model);
        let mut endpoint = None;
        for ev in asr.push_pcm(packet, || "evaluation".into())? {
            match ev {
                AsrEvent::Partial { text, .. } => {
                    asr.set_hangover_ms(isr_floor::score_end_of_turn(&text, 160, 900).hangover_ms);
                    partial = text;
                }
                AsrEvent::FastEndpoint { live_text, .. } => endpoint = Some(live_text),
            }
        }
        while asr.poll_commit_refinement().is_some() {}
        let fast = early
            && endpoint.is_none()
            && tracker.fast_endpoint(&partial, &lib.index, &lib.manifest.entries);
        if fast {
            if let Some(AsrEvent::FastEndpoint { live_text, .. }) =
                asr.flush(|| "evaluation".into())?
            {
                endpoint = Some(live_text);
            }
        }
        if let Some(text) = endpoint {
            let audio = tracker.finish(model).filter(|p| p.accepted);
            return Ok(((i + 1) * 20, text, fast, audio));
        }
    }
    Ok((pcm.len() / 16, String::new(), false, None))
}

pub(super) fn replay(
    asr: &mut AsrStreamer,
    mut pcm: Vec<i16>,
    model: &Classifier,
    lib: &Library,
) -> Result<Replay, String> {
    pcm.resize(pcm.len() + 32000, 0);
    let (route_ms, text, early, audio) = run_asr(asr, &pcm, model, lib, true)?;
    let (native_ms, native) = if early {
        let (ms, native, ..) = run_asr(asr, &pcm, model, lib, false)?;
        (ms, native)
    } else {
        (route_ms, text.clone())
    };
    let exact_id = |s: &str| {
        lib.index
            .find(&normalize(s))
            .filter(|_| isr_tools::match_reflex(s).is_none())
            .map(|i| lib.manifest.entries[i].id.clone())
    };
    let exact = exact_id(&native);
    let mut route = exact_id(&text);
    let mut confirm = route.as_ref().is_some_and(|id| {
        lib.manifest
            .entries
            .iter()
            .any(|e| &e.id == id && e.action == AUDIT)
    });
    let key = normalize(&text);
    if route.is_none() && isr_tools::match_reflex(&text).is_none() && control(&key).is_none() {
        if let Some((i, automatic)) =
            audio.and_then(|p| resolve_audio(&key, &p, &lib.index, &lib.manifest.entries))
        {
            route = Some(lib.manifest.entries[i].id.clone());
            confirm = !automatic;
        }
    }
    Ok(Replay {
        native_ms,
        route_ms,
        early,
        exact,
        route,
        confirm,
    })
}
