# Jenny interruption classifier

`model.json` is the frozen Wave 7 export
`21_weak_votes/results/j7/21_22_x10/model.json` (SHA-256
`93787da759dc2a7efe1eb1f72117a0a4c91703270b2a5eeba0745bd3e762deaa`).
The seed-206 run used 20,000 simulated scenes with matched XSR Jenny echo,
echo plus noise, echo plus speech, and echo plus both. It retained 1,618,465
frames for training, including 594,040 speech frames.

## Scoring

For each fresh 512-sample frame at 16 kHz, combine the [Silero](../silero/README.md)
speech probability with statistics of the same echo-processed microphone
signal. The model sees the 12 vote and level features and 32 acoustic
features listed in `columns`. The `cols` indices refer to the original
180-column research matrix. Only the 44 selected features run in ISR.

Standardize each value with `mu` and `scale`, clip to ±8, apply the
44 × 32 affine transform and ReLU, then the 32 × 1 affine transform.
The result is a logit. The frozen Mac comparison used a single fresh
score of at least 3.3804683685302734. This threshold belongs to this
export and processing chain. Recalibrate when changing either.

Training used simulated rooms with DTLN echo cancellation. On a separate
12-voice Mac replay through VoiceProcessingIO, the classifier caught
9 voices by 300 ms and strict Silero caught 10. Both had one false stop
in 12 echo trials and two in 12 noise trials. This small transfer test
does not establish a gain for live conversations.

## Checking an export

Run `cargo test -p isr-audio second_speaker::model`. The deterministic
fixture uses synthetic audio and controlled posteriors at both streak
thresholds. Expected values come from Wave 7 `native/banks.c` and
`model.py`. Tests compare all 44 inputs on the fifth frame and the logit
on every frame, including a replay after resetting history.
