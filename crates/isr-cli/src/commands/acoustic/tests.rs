use super::*;

fn chirp(offset: f32) -> Vec<i16> {
    (0..8000)
        .map(|i| {
            let t = i as f32 / 16000.;
            let phase = std::f32::consts::TAU * t * (200. + offset + 2400. * t);
            (12000. * phase.sin() + 3000. * (2. * phase).sin()) as i16
        })
        .collect()
}

#[test]
fn packet_boundaries_and_silent_padding_do_not_change_the_command() {
    let pcm = chirp(0.);
    let f = features(&pcm);
    assert!(usable(&f));
    let mut stream = Encoder::default();
    for chunk in pcm.chunks(197) {
        stream.push(chunk);
        let _partial = stream.finish();
    }
    assert_eq!(stream.finish(), f);
    stream.reset();
    assert!(!usable(&stream.finish()));
    stream.push(&[0; 3200]);
    stream.push(&pcm);
    stream.push(&[0; 1600]);
    assert!(similarity(&stream.finish(), &f) > 0.90);
}

#[test]
fn silence_click_static_tone_and_excess_length_do_not_enroll() {
    let mut silence = vec![0; 8000];
    assert!(!usable(&features(&silence)));
    silence[4500] = i16::MIN;
    assert!(!usable(&features(&silence)));
    let tone = (0..8000)
        .map(|i| (12000. * (i as f32 * std::f32::consts::TAU / 16.).sin()) as i16)
        .collect::<Vec<_>>();
    assert!(!usable(&features(&tone)));
    assert!(!usable(&features(&chirp(0.)[..1200])));
    assert!(!usable(&features(&vec![1; WINDOW * 160 + 1])));
    assert!(Classifier::default().predict(&features(&tone)).is_none());
}

#[test]
fn classifier_requires_repeats_and_margin_even_when_score_is_high() {
    let sample = features(&chirp(0.));
    let duplicate = ("same".into(), sample.clone());
    assert!(!Classifier::train(vec![duplicate; 8]).contains("same"));
    let mut group = (1..=5)
        .map(|i| ("first".into(), features(&chirp(i as f32))))
        .collect::<Vec<_>>();
    assert!(!Classifier::train(group[..4].to_vec()).contains("first"));
    let trained = Classifier::train(group.clone());
    let top = trained.predict(&sample).unwrap();
    assert!(top.accepted && top.label == "first" && top.score > 0.9);
    let mut backwards = chirp(0.);
    backwards.reverse();
    assert!(!trained
        .predict(&features(&backwards))
        .is_some_and(|p| p.accepted));
    let clone = group
        .iter()
        .map(|(_, f)| ("second".into(), f.clone()))
        .collect::<Vec<_>>();
    group.extend(clone);
    let tie = Classifier::train(group).predict(&sample).unwrap();
    assert!(!tie.accepted && tie.margin == 0.);
}

#[test]
fn one_outlier_cannot_enroll_its_own_phrase() {
    let mut groups = (0..4)
        .map(|i| ("name".to_owned(), features(&chirp(i as f32))))
        .collect::<Vec<_>>();
    let mut outlier = chirp(0.);
    outlier.reverse();
    let unexpected = features(&outlier);
    assert!(usable(&unexpected));
    groups.push(("name".to_owned(), unexpected.clone()));
    let trained = Classifier::train(groups);
    assert!(trained.contains("name"));
    assert!(trained.predict(&features(&chirp(6.))).unwrap().accepted);
    assert!(!trained.predict(&unexpected).unwrap().accepted);
}

#[test]
fn inconsistent_repetitions_do_not_create_a_command() {
    let mut samples = Vec::new();
    for band in 0..5 {
        // Orthogonal spectral patterns with the same nominal duration.
        let mut row = [0.; BANDS * 2];
        row[band] = 1.;
        let sample = Features {
            rows: vec![row; STEPS],
            duration: 100,
        };
        samples.push(("unreliable".to_owned(), sample));
    }
    assert!(!Classifier::train(samples).contains("unreliable"));
}
