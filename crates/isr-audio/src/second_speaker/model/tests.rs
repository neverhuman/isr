use super::*;

// Cross-implementation fixture from wave_7/native/banks.c + model.py.
// Pin the posterior trace separately to exercise both streak thresholds.
const POSTERIORS: [f32; 12] = [
    0., 0.49, 0.50, 0.85, 0.95, 0.95, 0., 0.92, 0.999, 0.98, 0.35, 0.70,
];

#[test]
fn matches_native_features_after_history_fills() {
    let expected = [
        0.95,
        -25.54681,
        0.85,
        0.5,
        0.49,
        0.09999996,
        3.,
        2.,
        -28.25133,
        -5.460073,
        14.3551,
        0.0922451,
        6.174728,
        0.9165326,
        0.006907344,
        0.1056751,
        2.870171,
        6.311716,
        -3.340797,
        -19.10188,
        -22.80347,
        -2.80505,
        -8.455294,
        -8.8016,
        -11.9489,
        -15.20996,
        -14.19211,
        -16.17011,
        -0.9598885,
        -5.992239,
        -6.2216,
        -5.072886,
        -3.583241,
        -6.768333,
        -5.758831,
        -6.891911,
        20.35571,
        14.43454,
        14.03947,
        14.1749,
        14.31637,
        13.24279,
        14.37687,
        12.94375,
    ];
    let mut history = History::default();
    let mut spectrum = Spectrum::new();
    let mut features = [0.0; INPUTS];
    for (frame, p) in synthetic_frames().zip(POSTERIORS).take(5) {
        features = history.push(&frame, p, spectrum.bands(&frame));
    }
    for i in 0..INPUTS {
        assert!(
            (features[i] - expected[i]).abs() < 1e-4,
            "feature {i}: {}",
            features[i]
        );
    }
}

#[test]
fn matches_native_logits_before_and_after_reset() {
    let expected = [
        -49.766415, -6.067091, -0.693617, 5.102428, 4.710091, 3.573905, -4.199186, -2.228402,
        3.82601, 3.138391, 0.705603, 4.949352,
    ];
    let mut model = Model::new();
    for _ in 0..2 {
        assert_eq!(model.db50(), -120.0);
        for (i, (frame, p)) in synthetic_frames().zip(POSTERIORS).enumerate() {
            let actual = model.score(&frame, p);
            assert!((actual - expected[i]).abs() < 1e-4, "logit {i}: {actual}");
        }
        model.reset();
    }
}

#[test]
fn level_uses_exactly_the_last_800_samples() {
    let mut model = Model::new();
    let mut x = [0.0; FRAME];
    x[223] = 0.9;
    x[224] = 0.2;
    model.score(&x, 0.0);
    assert!((model.db50() - db(0.85 / 800.0)).abs() < 1e-5);
    model.score(&[0.; FRAME], 0.0);
    assert!((model.db50() - db(0.04 / 800.0)).abs() < 1e-5);
    model.score(&[0.; FRAME], 0.0);
    assert_eq!(model.db50(), -120.0);
}
