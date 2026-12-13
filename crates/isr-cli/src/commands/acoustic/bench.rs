//! Optional, offline performance and rejection checks. Never opens the microphone.
use super::*;
use std::collections::HashSet;
use std::hint::black_box;
use std::time::Instant;

fn read(voice: &str, rate: u32, label: &str) -> Vec<i16> {
    let dir = std::path::PathBuf::from(std::env::var_os("ISR_COMMAND_BENCH").unwrap());
    let file = dir.join(format!("{voice}-{rate}-{label}.wav"));
    ultra_frontend::read_audio_16k_mono(&file).unwrap()
}

#[test]
#[ignore = "optional synthetic voice corpus, see docs/acoustic-commands.md"]
fn command_corpus() {
    let mut samples = Vec::new();
    let mut noisy_takes = Vec::new();
    let mut unique = HashSet::new();
    for i in 0..10 {
        for rate in [125, 140, 170, 185, 200, 215] {
            let label = i.to_string();
            let pcm = read("Samantha", rate, &label);
            samples.push((label.clone(), features(&pcm)));
            noisy_takes.push((label.clone(), features(&distort(&pcm, 30.))));
            assert!(
                unique.insert(pcm),
                "Duplicate enrollment audio in {rate} {label}"
            );
        }
    }
    let noisy_model = Classifier::train(noisy_takes);
    let now = Instant::now();
    let model = Classifier::train(samples.clone());
    println!("train {:?} classes {}", now.elapsed(), model.classes.len());
    assert_eq!(model.classes.len(), 10);
    assert_eq!(noisy_model.classes.len(), 10);
    leave_one_out(&samples);
    streaming_prefixes(&model);
    corpus_scores(&model, &noisy_model, &mut unique);
    noise_scores(&model, &noisy_model);
    reader_scores(&model);
    timings(&model);
}

fn leave_one_out(samples: &[(String, Features)]) {
    let mut hits = 0;
    let mut errors = 0;
    for (index, (label, query)) in samples.iter().enumerate() {
        let mut fold = samples.to_vec();
        fold.remove(index);
        let trained = Classifier::train(fold);
        assert!(trained.contains(label));
        let Some(p) = trained.predict(query) else {
            continue;
        };
        if p.accepted {
            if p.label == *label {
                hits += 1;
            } else {
                errors += 1;
            }
        }
    }
    println!(
        "Leave one out {hits}/{} accepted correctly, {errors} wrong",
        samples.len()
    );
}

fn streaming_prefixes(model: &Classifier) {
    for percent in [50, 75, 90] {
        let mut nearest = 0;
        let mut accepted = 0;
        let mut errors = 0;
        for rate in [180, 190, 195, 205] {
            for i in 0..10 {
                let label = i.to_string();
                let pcm = read("Samantha", rate, &label);
                if let Some(p) = model.predict(&features(&pcm[..pcm.len() * percent / 100])) {
                    nearest += usize::from(p.label == label);
                    accepted += usize::from(p.label == label && p.accepted);
                    errors += usize::from(p.label != label && p.accepted);
                }
            }
        }
        println!("Prefix {percent}%: nearest {nearest}/40 accepted {accepted} wrong {errors}");
    }
}

fn corpus_scores(model: &Classifier, noisy_model: &Classifier, unique: &mut HashSet<Vec<i16>>) {
    for (voice, rate, negative) in [
        ("Samantha", 180, false),
        ("Samantha", 190, false),
        ("Samantha", 195, false),
        ("Samantha", 205, false),
        ("Daniel", 180, false),
        ("Karen", 180, false),
        ("Samantha", 148, true),
        ("Samantha", 203, true),
        ("Samantha", 180, true),
        ("Daniel", 180, true),
        ("Karen", 180, true),
    ] {
        let mut hits = 0;
        let mut false_accepts = 0;
        let mut best = 0;
        let mut noisy_fa = 0;
        for i in 0..if negative { 20 } else { 10 } {
            let key = if negative && rate != 180 {
                format!("other{i}")
            } else if negative {
                format!("neg{i}")
            } else {
                i.to_string()
            };
            let pcm = read(voice, rate, &key);
            let f = features(&pcm);
            if negative
                && noisy_model
                    .predict(&features(&distort(&pcm, 30.)))
                    .is_some_and(|p| p.accepted)
            {
                noisy_fa += 1;
            }
            assert!(
                unique.insert(pcm),
                "Duplicate evaluation audio {voice} {rate} {key}"
            );
            let Some(p) = model.predict(&f) else { continue };
            if p.label == key {
                best += 1;
            }
            if p.accepted {
                if p.label == key {
                    hits += 1;
                } else {
                    println!(
                        "False acceptance {voice} {rate} {key} as {} score {:.3} margin {:.3}",
                        p.label, p.score, p.margin
                    );
                    false_accepts += 1;
                }
            }
        }
        println!("Result {voice} {rate} negative={negative}: hits {hits} false {false_accepts} nearest {best} matched-noise false {noisy_fa}");
    }
}

fn noise_scores(model: &Classifier, noisy_model: &Classifier) {
    for db in [45., 30., 20.] {
        let mut hits = 0;
        let mut errors = 0;
        let mut matched = 0;
        let mut wrong = 0;
        for rate in [180, 195] {
            for i in 0..10 {
                let key = i.to_string();
                let pcm = read("Samantha", rate, &key);
                let noisy = distort(&pcm, db);
                let f = features(&noisy);
                if let Some(p) = noisy_model.predict(&f).filter(|p| p.accepted) {
                    if p.label == key {
                        matched += 1;
                    } else {
                        wrong += 1;
                    }
                }
                let Some(p) = model.predict(&f) else { continue };
                if p.accepted {
                    if p.label == key {
                        hits += 1;
                    } else {
                        errors += 1;
                    }
                }
            }
        }
        println!(
            "Result {db}dB: hits {hits} errors {errors} matched-noise hits {matched} wrong {wrong}"
        );
    }
}

fn reader_scores(model: &Classifier) {
    let mut human = 0;
    let mut errors = 0;
    if let Some(corpus) = std::env::var_os("ISR_READERS") {
        for file in std::fs::read_dir(corpus).unwrap() {
            let path = file.unwrap().path();
            if path.extension().is_some_and(|e| e == "wav")
                && path.file_stem().unwrap().to_str().unwrap().contains('_')
            {
                let pcm = ultra_frontend::read_audio_16k_mono(&path).unwrap();
                human += 1;
                if model.predict(&features(&pcm)).is_some_and(|p| p.accepted) {
                    errors += 1;
                }
            }
        }
        println!(
            "Result human read speech rejected {}/{}",
            human - errors,
            human
        );
    }
}

fn timings(model: &Classifier) {
    let pcm = read("Samantha", 180, "0");
    let mut enc = Encoder::default();
    let mut packets = Vec::new();
    let mut finishes = Vec::new();
    let mut times = Vec::new();
    let mut large_times = Vec::new();
    let mut total = Vec::new();
    let large_model = Classifier {
        classes: model.classes.iter().cycle().take(100).cloned().collect(),
    };
    for _ in 0..1000 {
        let full = Instant::now();
        enc.reset();
        for packet in pcm.chunks(320) {
            let now = Instant::now();
            enc.push(black_box(packet));
            packets.push(now.elapsed().as_nanos());
        }
        let now = Instant::now();
        let f = enc.finish();
        finishes.push(now.elapsed().as_nanos());
        let now = Instant::now();
        black_box(model.predict(black_box(&f)));
        times.push(now.elapsed().as_nanos());
        total.push(full.elapsed().as_nanos());
        let now = Instant::now();
        black_box(large_model.predict(black_box(&f)));
        large_times.push(now.elapsed().as_nanos());
    }
    let pct = |mut t: Vec<u128>| {
        t.sort_unstable();
        (t[t.len() / 2], t[t.len() * 95 / 100], t[t.len() * 99 / 100])
    };
    println!("10-label total {:?} ns", pct(total));
    println!("100-label timing workload {:?} ns", pct(large_times));
    println!(
        "sample {} packets {:?} finish {:?} predict {:?} ns",
        pcm.len(),
        pct(packets),
        pct(finishes),
        pct(times)
    );
}

fn distort(pcm: &[i16], db: f32) -> Vec<i16> {
    let rms = (pcm.iter().map(|x| f32::from(*x).powi(2)).sum::<f32>() / pcm.len() as f32).sqrt();
    let noise = rms * 3f32.sqrt() / 10f32.powf(db / 20.);
    let mut seed = 7947u32 ^ (pcm.len() as u32);
    let mut out = Vec::new();
    for i in 0..pcm.len() + 11_200 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let rand = seed as f32 / u32::MAX as f32 * 2. - 1.;
        let sample = |lag: usize| {
            pcm.get(i.wrapping_sub(3800 + lag))
                .copied()
                .map(f32::from)
                .unwrap_or(0.)
        };
        let signal = sample(0) + 0.22 * sample(256) - 0.12 * sample(522) + 0.09 * sample(864);
        out.push(((signal + noise * rand) * 0.55) as i16);
    }
    out
}
