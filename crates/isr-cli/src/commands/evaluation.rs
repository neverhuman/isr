//! Read-only evaluation by take or by session. No command is executed.
use super::{
    acoustic::{self, Classifier, Features},
    store::{Library, Manifest, Store, Update, WINDOW},
};
use isr_asr::{AsrModelDir, AsrStreamer};
use serde::Serialize;
mod replay;
mod session;
use replay::{replay, Replay};
use std::{path::Path, time::Instant};

#[derive(Serialize, Default)]
struct Stats {
    trials: usize,
    correct: usize,
    wrong: usize,
    abstained: usize,
}
impl Stats {
    fn add(&mut self, expected: &str, found: Option<&str>) {
        self.trials += 1;
        match found {
            None => self.abstained += 1,
            Some(id) if id == expected => self.correct += 1,
            Some(_) => self.wrong += 1,
        }
    }
    fn show(&self, title: &str) {
        if self.trials != 0 {
            println!(
                "{title:26} {:>4}/{} ({:5.1}%)   {} wrong   {} abstain",
                self.correct,
                self.trials,
                100. * self.correct as f64 / self.trials as f64,
                self.wrong,
                self.abstained
            );
        }
    }
}

#[derive(Default, Serialize)]
struct Report {
    #[serde(skip_serializing_if = "Option::is_none")]
    split: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session: Option<session::Summary>,
    revision: u64,
    labels: usize,
    single_session_labels: usize,
    train_only_labels: usize,
    euclidean_centroid: Stats,
    euclidean_take: Stats,
    dtw_top: Stats,
    acoustic: Stats,
    withheld_label_accepts: usize,
    negative_count: usize,
    negative_accepts: usize,
    negative_automatic: usize,
    negative_prompts: usize,
    negative_early: usize,
    skipped_wavs: usize,
    jsr_exact: Stats,
    routed: Stats,
    automatic: usize,
    confirmation: usize,
    saved_ms: Vec<i64>,
    early_before_audio_end: usize,
    lookup_p50_ns: [u128; 3],
    lookup_p95_ns: [u128; 3],
    trials: Vec<Trial>,
}
#[derive(Serialize)]
struct Trial {
    id: String,
    take: usize,
    centroid: Option<String>,
    nearest_take: Option<String>,
    top: Option<String>,
    accepted: bool,
    score: Option<f32>,
    margin: Option<f32>,
    withheld_accept: Option<String>,
    replay: Option<Replay>,
}
struct Case<'a> {
    id: &'a str,
    take: usize,
    n: usize,
    f: &'a Features,
    clip: &'a super::store::Clip,
}

fn folds<'a>(m: &'a Manifest, samples: &'a [(String, Features)]) -> Vec<Case<'a>> {
    m.entries
        .iter()
        .flat_map(|e| {
            let n = e.clips.len().min(WINDOW);
            e.clips
                .iter()
                .enumerate()
                .rev()
                .take(n)
                .map(move |(take, clip)| (e.id.as_str(), take, n, clip))
        })
        .zip(samples)
        .map(|((id, take, n, clip), (key, f))| {
            debug_assert_eq!(id, key);
            Case {
                id,
                take,
                n,
                f,
                clip,
            }
        })
        .collect()
}
fn training(cases: &[Case<'_>], fold: usize) -> Vec<(String, Features)> {
    cases
        .iter()
        .filter(|c| c.n < 6 || c.take % c.n != fold)
        .map(|c| (c.id.to_owned(), c.f.clone()))
        .collect()
}

fn score(
    report: &mut Report,
    times: &mut [Vec<u128>; 3],
    c: &Case<'_>,
    model: &Classifier,
    store: &Store,
    lib: &Library,
    asr: Option<&mut AsrStreamer>,
) -> Result<(), String> {
    let start = Instant::now();
    let mean = model.nearest(c.f, false).map(|x| x.0);
    times[0].push(start.elapsed().as_nanos());
    let start = Instant::now();
    let nn = model.nearest(c.f, true).map(|x| x.0);
    times[1].push(start.elapsed().as_nanos());
    let start = Instant::now();
    let p = model.predict(c.f);
    times[2].push(start.elapsed().as_nanos());
    let top = p.as_ref().map(|p| p.label.as_str());
    let accepted = p.as_ref().is_some_and(|p| p.accepted);
    report.euclidean_centroid.add(c.id, mean);
    report.euclidean_take.add(c.id, nn);
    report.dtw_top.add(c.id, top);
    report.acoustic.add(c.id, top.filter(|_| accepted));
    let withheld = lib
        .classifier
        .predict_excluding(c.f, Some(c.id))
        .filter(|p| p.accepted)
        .map(|p| p.label);
    report.withheld_label_accepts += usize::from(withheld.is_some());
    let replay = if let Some(a) = asr {
        let pcm = store.recording(c.clip)?;
        let end_ms = pcm
            .iter()
            .rposition(|x| x.unsigned_abs() > 512)
            .unwrap_or_default()
            / 16;
        let r = replay(a, pcm, model, lib)?;
        report.jsr_exact.add(c.id, r.exact.as_deref());
        report.routed.add(c.id, r.route.as_deref());
        if r.early {
            report.saved_ms.push(r.native_ms as i64 - r.route_ms as i64);
            report.early_before_audio_end += usize::from(r.route_ms < end_ms);
        }
        report.automatic += usize::from(r.route.is_some() && !r.confirm);
        report.confirmation += usize::from(r.confirm);
        Some(r)
    } else {
        None
    };
    report.trials.push(Trial {
        id: c.id.into(),
        take: c.take,
        centroid: mean.map(str::to_owned),
        nearest_take: nn.map(str::to_owned),
        top: top.map(str::to_owned),
        accepted,
        score: p.as_ref().map(|v| v.score),
        margin: p.map(|v| v.margin),
        withheld_accept: withheld,
        replay,
    });

    Ok(())
}

fn evaluate(
    store: &Store,
    lib: &Library,
    mut asr: Option<&mut AsrStreamer>,
    split: Option<session::Split>,
) -> Result<Report, String> {
    let m = &lib.manifest;
    let mut report = Report {
        revision: m.revision,
        ..Default::default()
    };
    let mut times: [Vec<u128>; 3] = Default::default();
    if let Some(split) = split {
        report.split = Some("latest_session");
        report.labels = split.summary.tested_labels;
        report.train_only_labels = split.summary.train_only_ids.len();
        report.session = Some(split.summary);
        for (index, take) in split.probes {
            let entry = &m.entries[index];
            let clip = &entry.clips[take];
            let f = acoustic::features(&store.recording(clip)?);
            let case = Case {
                id: &entry.id,
                take,
                n: 1,
                clip,
                f: &f,
            };
            score(
                &mut report,
                &mut times,
                &case,
                &lib.classifier,
                store,
                lib,
                asr.as_deref_mut(),
            )?;
        }
    } else {
        let samples = store.samples(m)?;
        let cases = folds(m, &samples);
        let count = m.entries.iter().filter(|e| e.clips.len() >= 6).count();
        if count == 0 {
            return Err(
                "Record at least six takes of one phrase to hold one out and train on five.".into(),
            );
        }
        report.labels = count;
        report.train_only_labels = m.entries.iter().filter(|e| e.clips.len() == 5).count();
        report.single_session_labels = m
            .entries
            .iter()
            .filter(|e| {
                e.clips.len() >= 6
                    && e.clips[e.clips.len().saturating_sub(WINDOW)..]
                        .windows(2)
                        .all(|pair| pair[0].session == pair[1].session)
            })
            .count();
        for fold in 0..cases.iter().map(|c| c.n).max().unwrap_or(0) {
            let model = Classifier::train(training(&cases, fold));
            for c in cases.iter().filter(|c| c.n >= 6 && c.take % c.n == fold) {
                score(
                    &mut report,
                    &mut times,
                    c,
                    &model,
                    store,
                    lib,
                    asr.as_deref_mut(),
                )?;
            }
        }
    }
    for (i, t) in times.iter_mut().enumerate() {
        t.sort_unstable();
        report.lookup_p50_ns[i] = t[t.len() / 2];
        report.lookup_p95_ns[i] = t[t.len() * 95 / 100];
    }
    Ok(report)
}

fn negatives(
    dir: &Path,
    lib: &Library,
    r: &mut Report,
    mut asr: Option<&mut AsrStreamer>,
) -> Result<(), String> {
    let model = &lib.classifier;
    for f in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let f = f.map_err(|e| e.to_string())?;
        if f.file_name().to_string_lossy().starts_with('.')
            || !f.file_type().map_err(|e| e.to_string())?.is_file()
            || !f
                .path()
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        {
            continue;
        }
        if f.metadata().map_err(|e| e.to_string())?.len() > 4 * 1024 * 1024 {
            return Err("Use short, single-utterance negative WAVs.".into());
        }
        let pcm = ultra_frontend::read_audio_16k_mono(&f.path()).map_err(|e| e.to_string())?;
        if pcm.is_empty() || pcm.len() > 8 * 16000 {
            r.skipped_wavs += 1;
            continue;
        }
        r.negative_count += 1;
        r.negative_accepts += usize::from(
            model
                .predict(&acoustic::features(&pcm))
                .is_some_and(|p| p.accepted),
        );
        if let Some(a) = &mut asr {
            let outcome = replay(a, pcm, model, lib)?;
            r.negative_automatic += usize::from(outcome.route.is_some() && !outcome.confirm);
            r.negative_prompts += usize::from(outcome.confirm);
            r.negative_early += usize::from(outcome.early);
        }
    }
    if r.negative_count == 0 {
        return Err("No usable negative WAVs up to eight seconds found.".into());
    }
    Ok(())
}

pub(super) fn run(store: &Store, args: &[String]) -> Result<(), String> {
    let mut latest_session = false;
    let (mut json, mut jsr, mut negative_dir) = (false, false, None);
    let mut args = args.iter();
    while let Some(option) = args.next() {
        match option.as_str() {
            "--json" => json = true,
            "--jsr" => jsr = true,
            "--latest-session" => latest_session = true,
            "--negatives" => {
                negative_dir = Some(args.next().ok_or("Supply a directory of unrelated WAVs.")?)
            }
            _ => return Err(
                "Use isr commands evaluate [--latest-session] [--jsr] [--negatives DIR] [--json]"
                    .into(),
            ),
        }
    }
    let mut lib = store.apply(&Manifest::default(), Update::Load)?;
    let split = if latest_session {
        let mut split = session::Split::new(&lib.manifest)?;
        // Keep the catalog for ASR replay, but replace the classifier for
        // every probe including withheld labels and unrelated recordings.
        let samples = store.samples(&split.training)?;
        lib.sample_count = samples.len();
        lib.classifier = Classifier::train(samples);
        for e in &split.training.entries {
            if !e.clips.is_empty() && !lib.classifier.contains(&e.id) {
                split.summary.inconsistent_ids.push(e.id.clone());
            }
        }
        Some(split)
    } else {
        None
    };
    let mut asr = if jsr {
        let cfg = isr_core::IsrConfig::default();
        let bundle = AsrModelDir::resolve(
            cfg.jsr_model_dir
                .as_deref()
                .ok_or("Install the local JSR bundle first.")?,
        )?;
        Some(AsrStreamer::load(&bundle, cfg.asr_threads, 480)?)
    } else {
        None
    };
    let mut r = evaluate(store, &lib, asr.as_mut(), split)?;
    if let Some(dir) = negative_dir {
        negatives(Path::new(dir), &lib, &mut r, asr.as_mut())?;
    }
    if json {
        println!("{}", serde_json::to_string(&r).map_err(|e| e.to_string())?);
        return Ok(());
    }
    if let Some(s) = &r.session {
        println!(
            "r{} · Latest session held out · {} labels tested on {} takes · {} training takes",
            r.revision, r.labels, s.held_out_takes, s.training_takes
        );
        println!("{} labels train only · {} with fewer than five takes omitted · {} old takes outside training window · {} inconsistent labels rejected by training",
            r.train_only_labels, s.insufficient_ids.len(), s.history_omitted, s.inconsistent_ids.len());
    } else {
        println!(
            "r{} · {} tested labels ({} single session), {} with five takes train only",
            r.revision, r.labels, r.single_session_labels, r.train_only_labels
        );
    }
    r.euclidean_centroid.show("Centroid top 1");
    r.euclidean_take.show("Nearest take top 1");
    r.dtw_top.show("Time alignment top 1");
    r.acoustic.show("Audio with rejection");
    r.jsr_exact.show("JSR exact text");
    r.routed.show("Routed incl. suggestions");
    if jsr {
        r.saved_ms.sort_unstable();
        println!(
            "{} automatic, {} need confirmation, {} early endpoints (median {} ms saved)",
            r.automatic,
            r.confirmation,
            r.saved_ms.len(),
            r.saved_ms.get(r.saved_ms.len() / 2).unwrap_or(&0)
        );
    }
    println!(
        "Withheld-label audio accepts {}/{}",
        r.withheld_label_accepts, r.acoustic.trials
    );
    if r.negative_count > 0 {
        println!(
            "Unrelated WAV audio accepts {}/{} ({} skipped)",
            r.negative_accepts, r.negative_count, r.skipped_wavs
        );
        if jsr {
            println!(
                "Unrelated WAV routes: {} automatic, {} prompts, {} early",
                r.negative_automatic, r.negative_prompts, r.negative_early
            );
        }
    }
    println!(
        "Lookup ns (centroid / nearest take / aligned)  p50 {:?}   p95 {:?}",
        r.lookup_p50_ns, r.lookup_p95_ns
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::store::Clip;

    #[test]
    fn each_active_take_is_tested_once_and_never_trains_its_own_fold() {
        let mut m = Manifest::default();
        let mut samples = Vec::new();
        for (e, count) in m.entries.iter_mut().zip([5, 6, 8, 14]) {
            for i in 0..count {
                e.clips.push(Clip {
                    session: i.to_string(),
                    sha256: String::new(),
                    recorded_utc: String::new(),
                });
            }
            for i in (0..count).rev().take(WINDOW) {
                let pcm: Vec<_> = (0..8000)
                    .map(|s| {
                        let t = s as f32 / 16000.;
                        (12000.
                            * (std::f32::consts::TAU * t * (300. + i as f32 * 30. + 1250. * t))
                                .sin()) as i16
                    })
                    .collect();
                samples.push((e.id.clone(), acoustic::features(&pcm)));
            }
        }
        let all = folds(&m, &samples);
        let mut tested = 0;
        for fold in 0..WINDOW {
            let train = training(&all, fold);
            for c in all.iter().filter(|c| c.n >= 6 && c.take % c.n == fold) {
                assert!(!train.iter().any(|(id, f)| id == c.id && f == c.f));
                assert_eq!(train.iter().filter(|(id, _)| id == c.id).count(), c.n - 1);
                assert_eq!(c.clip.session, c.take.to_string());
                tested += 1;
            }
        }
        assert_eq!(tested, 6 + 8 + 10);
    }
}
