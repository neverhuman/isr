//! Packetize on the audio thread, infer on the consumer. Reject packets
//! spanning a mute, capture gap or render transition.
use super::*;
use crate::voice_processing::{self, VoiceProcessing};

struct Packet {
    samples: [i16; PACKET_SAMPLES],
    generation: u64,
    epoch: u64,
    drops: u64,
}

struct Queue {
    reader: rtrb::Consumer<Packet>,
    epoch: Arc<AtomicU64>,
    drops: Arc<AtomicU64>,
}

impl Queue {
    fn new(speech: impl Fn() -> u64 + Send + 'static) -> (Self, impl FnMut(&[f32]) + Send) {
        let (mut writer, reader) = rtrb::RingBuffer::new(8);
        let epoch = Arc::new(AtomicU64::new(0));
        let drops = Arc::new(AtomicU64::new(0));
        let queue = Self {
            reader,
            epoch: epoch.clone(),
            drops: drops.clone(),
        };
        let mut samples = [0; PACKET_SAMPLES];
        let mut filled = 0;
        let mut generation = 0;
        let mut last = (0, 0);
        let capture = move |input: &[f32]| {
            let stamp = (epoch.load(Ordering::Acquire), drops.load(Ordering::Acquire));
            if stamp != last {
                filled = 0;
                last = stamp;
            }
            // Keep the capture clock moving on mute so the render tap is
            // drained. No microphone samples cross the queue while muted.
            let muted = !stamp.0.is_multiple_of(2);
            let tag = if muted { 0 } else { speech() };
            for &v in input {
                if filled == 0 {
                    generation = tag;
                } else if generation != tag {
                    generation = 0;
                }
                samples[filled] = if muted {
                    0
                } else {
                    (v * 32768.0).round() as i16
                };
                filled += 1;
                if filled == PACKET_SAMPLES {
                    filled = 0;
                    let packet = Packet {
                        samples,
                        generation,
                        epoch: stamp.0,
                        drops: stamp.1,
                    };
                    if writer.push(packet).is_err() {
                        drops.fetch_add(1, Ordering::Release);
                    }
                }
            }
        };
        (queue, capture)
    }

    fn poll(&mut self, cursor: &mut u64) -> CapturePoll {
        while let Ok(packet) = self.reader.pop() {
            if packet.epoch != self.epoch.load(Ordering::Acquire) {
                continue;
            }
            let sample_offset = *cursor;
            *cursor += PACKET_SAMPLES as u64;
            if packet.drops != self.drops.load(Ordering::Acquire) {
                continue;
            }
            let pcm = packet.samples.to_vec();
            let (rms, peak) = measure_pcm_levels(&pcm);
            return CapturePoll::Packet(AudioPacket {
                pcm,
                rms,
                peak,
                sample_offset,
                voice_render: (packet.generation != 0).then_some(packet.generation),
            });
        }
        CapturePoll::Wait(Duration::from_millis(5))
    }
}

pub(super) struct Input {
    _unit: VoiceProcessing,
    queue: Queue,
}

impl Input {
    pub(super) fn toggle_mute(&self) {
        self.queue.epoch.fetch_add(1, Ordering::Release);
    }

    pub(super) fn dropped(&self) -> u64 {
        self.queue.drops.load(Ordering::Acquire)
    }

    pub(super) fn poll(&mut self, cursor: &mut u64) -> CapturePoll {
        self.queue.poll(cursor)
    }
}

impl AudioCapture {
    pub(crate) fn voice_processed(
        render: impl FnMut(&mut [f32]) + Send + 'static,
        speech: impl Fn() -> u64 + Send + 'static,
    ) -> Result<Self, String> {
        let (queue, capture) = Queue::new(speech);
        let unit = voice_processing::start(render, capture, queue.drops.clone())?;
        Ok(Self {
            backend: SourceBackend::Voice(Box::new(Input { _unit: unit, queue })),
            format: CaptureFormat {
                label: "Apple VoiceProcessingIO (AEC + AGC, 16 kHz)".into(),
                sample_rate: SAMPLE_RATE,
                channels: 1,
                is_microphone: true,
            },
            pending: VecDeque::new(),
            muted: false,
            sample_cursor: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_only_uninterrupted_speech_and_saturate_pcm() {
        let tag = Arc::new(AtomicU64::new(2));
        let clock = tag.clone();
        let (mut queue, mut callback) = Queue::new(move || clock.load(Ordering::Relaxed));
        callback(&[-1.1; 160]);
        tag.store(3, Ordering::Relaxed);
        callback(&[1.1; 480]);
        let mut cursor = 0;
        let CapturePoll::Packet(mixed) = queue.poll(&mut cursor) else {
            panic!()
        };
        assert_eq!(mixed.voice_render, None);
        assert_eq!((mixed.pcm[0], mixed.pcm[319]), (i16::MIN, i16::MAX));
        let CapturePoll::Packet(active) = queue.poll(&mut cursor) else {
            panic!()
        };
        assert_eq!(active.voice_render, Some(3));
        assert_eq!(cursor, 640);
    }

    #[test]
    fn muted_input_only_advances_clock() {
        let (mut queue, mut callback) = Queue::new(|| 5);
        let mut cursor = 0;
        queue.epoch.fetch_add(1, Ordering::Release);
        for _ in 0..120 {
            callback(&[0.5; 320]);
            let CapturePoll::Packet(pkt) = queue.poll(&mut cursor) else {
                panic!()
            };
            assert_eq!(pkt.voice_render, None);
            assert_eq!(pkt.peak, 0.0);
        }
        assert_eq!(cursor, 120 * 320);
        assert_eq!(queue.drops.load(Ordering::Acquire), 0);
    }

    #[test]
    fn mute_and_overflow_invalidate_queued_and_partial_audio() {
        let (mut queue, mut callback) = Queue::new(|| 7);
        let mut cursor = 0;
        callback(&[1.0; 480]);
        queue.epoch.fetch_add(1, Ordering::Release);
        callback(&[1.0; 320]);
        queue.epoch.fetch_add(1, Ordering::Release);
        callback(&[0.0; 160]);
        assert!(matches!(queue.poll(&mut cursor), CapturePoll::Wait(_)));
        callback(&[1.0; 3200]);
        assert!(queue.drops.load(Ordering::Acquire) > 0);
        assert!(matches!(queue.poll(&mut cursor), CapturePoll::Wait(_)));
        callback(&[0.0; 320]);
        let CapturePoll::Packet(pkt) = queue.poll(&mut cursor) else {
            panic!()
        };
        assert_eq!(pkt.peak, 0.0);
    }
}
