use super::*;

#[test]
fn silence_produces_five_fresh_scores_per_eight_packets() {
    let mut scorer = SecondSpeaker::default();
    let mut fresh = Vec::new();
    for packet in 1..=8 {
        if let Some(score) = scorer.observe(&[0; PACKET_SAMPLES], Some(1)) {
            fresh.push(packet);
            assert!(!score.reference() && !score.learned());
        }
    }
    assert_eq!(fresh, [2, 4, 5, 7, 8]);
}

#[test]
fn gap_or_new_generation_discards_partial_audio_and_history() {
    let mut scorer = SecondSpeaker::default();
    let quiet = [0; PACKET_SAMPLES];
    for change in [None, Some(2), Some(0)] {
        for _ in 0..4 {
            scorer.observe(&[1300; PACKET_SAMPLES], Some(1));
        }
        assert!(scorer.observe(&quiet, change).is_none());
        assert!(scorer.observe(&quiet, Some(3)).is_none());
        let first = scorer.observe(&quiet, Some(3)).expect("fresh 32 ms");
        assert!((first.posterior - 0.001669824).abs() < 0.0001);
        assert_eq!(first.db50, -120.0);
    }
}

#[test]
fn policy_boundaries_and_manual_modes() {
    let mut score = SpeechScore {
        posterior: MIN_POSTERIOR,
        db50: MIN_DBFS,
        logit: MIN_LOGIT,
        consecutive_votes: 2,
    };
    assert!(score.confirms(BargeInMode::Auto) && score.confirms(BargeInMode::Strict));
    assert!(!score.confirms(BargeInMode::Headphones) && !score.confirms(BargeInMode::PushToTalk));
    score.logit -= 0.001;
    assert!(score.reference() && !score.confirms(BargeInMode::Strict));
    score.db50 -= 0.001;
    assert!(!score.reference());
    score.db50 = -20.0;
    score.consecutive_votes = 1;
    assert!(!score.reference());
}

// A synthetic modulated sawtooth crosses both thresholds in the research
// runtime. This checks alignment and decisions, not real-world specificity.
#[test]
fn reference_and_learned_cross_on_different_packets() {
    let wave: Vec<i16> = (0..8192)
        .map(|i| {
            if (512..7168).contains(&i) {
                ((i % 38) as i16 - 19) * if (i / 820) % 2 == 1 { 45 } else { 202 }
            } else {
                0
            }
        })
        .collect();
    let mut scorer = SecondSpeaker::default();
    let mut learned = None;
    let mut reference = None;
    for (i, packet) in wave.as_chunks::<PACKET_SAMPLES>().0.iter().enumerate() {
        if let Some(score) = scorer.observe(packet, Some(1)) {
            if score.reference() {
                reference.get_or_insert(i + 1);
            }
            if score.learned() {
                learned.get_or_insert(i + 1);
            }
        }
    }
    assert_eq!(learned, Some(8)); // sample 2560
    assert_eq!(reference, Some(10)); // sample 3072 inside the packet
}
