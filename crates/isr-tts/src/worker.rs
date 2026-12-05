//! Dedicated XSR dual-streaming synthesis worker consuming LLM token deltas and pushing
//! 16 kHz PCM16 chunks into [`isr_audio::AudioSink`] with atomic cancellation checks.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crossbeam_channel::{bounded, Receiver, Sender};
use isr_audio::AudioSink;
use xsr_audio::HOP_SAMPLES;
use xsr_engine::{ChunkSchedule, Isa, Precision, XsrEngine, XsrStream};

use crate::alignment::AlignmentTracker;
use crate::trimmer::LeadingSilenceTrimmer;

enum TtsCmd {
    StartTurn {
        turn_id: String,
        gen: u64,
        speaker: usize,
        speed: f32,
        schedule: ChunkSchedule,
        trim_leading_silence: bool,
    },
    PushText {
        gen: u64,
        delta: String,
    },
    FinishText {
        gen: u64,
    },
    Cancel {
        new_gen: u64,
    },
    Shutdown,
}

#[derive(Debug, Clone)]
pub enum TtsEvent {
    FirstAudio {
        turn_id: String,
        gen: u64,
        ttfa_ms: f64,
    },
    ChunkProduced {
        turn_id: String,
        gen: u64,
        samples: usize,
    },
    SynthesisFinished {
        turn_id: String,
        gen: u64,
        total_samples: u64,
        alignment: AlignmentTracker,
    },
    Error(String),
}

pub struct TtsWorker {
    engine: Arc<XsrEngine>,
    active_gen: Arc<AtomicU64>,
    cmd_tx: Sender<TtsCmd>,
    ev_rx: Receiver<TtsEvent>,
    handle: Option<JoinHandle<()>>,
}

impl TtsWorker {
    pub fn load_and_spawn(model_dir: &Path, sink: Arc<AudioSink>) -> Result<Self, String> {
        let engine = Arc::new(
            XsrEngine::load(model_dir, Isa::detect(), Precision::Int8, true).map_err(|e| {
                format!(
                    "failed to load XSR INT8 bundle at {}: {e} (run `./ops/install-models.sh`)",
                    model_dir.display()
                )
            })?,
        );
        Ok(Self::spawn_with_engine(engine, sink))
    }

    pub fn spawn_with_engine(engine: Arc<XsrEngine>, sink: Arc<AudioSink>) -> Self {
        let active_gen = Arc::new(AtomicU64::new(sink.current_gen()));
        let (cmd_tx, cmd_rx) = bounded::<TtsCmd>(256);
        let (ev_tx, ev_rx) = bounded::<TtsEvent>(256);

        let eng_bg = Arc::clone(&engine);
        let gen_bg = Arc::clone(&active_gen);
        let sink_bg = Arc::clone(&sink);

        let handle = thread::spawn(move || {
            worker_loop(eng_bg, gen_bg, sink_bg, cmd_rx, ev_tx);
        });

        Self {
            engine,
            active_gen,
            cmd_tx,
            ev_rx,
            handle: Some(handle),
        }
    }

    pub fn engine(&self) -> &Arc<XsrEngine> {
        &self.engine
    }

    pub fn num_speakers(&self) -> usize {
        self.engine.model.arch.acoustic.num_speakers
    }

    pub fn start_turn(
        &self,
        turn_id: String,
        gen: u64,
        speaker: usize,
        speed: f32,
        schedule: ChunkSchedule,
        trim_leading_silence: bool,
    ) {
        self.active_gen.store(gen, Ordering::Release);
        let _ = self.cmd_tx.send(TtsCmd::StartTurn {
            turn_id,
            gen,
            speaker,
            speed,
            schedule,
            trim_leading_silence,
        });
    }

    pub fn push_text(&self, gen: u64, delta: String) {
        if delta.is_empty() || self.active_gen.load(Ordering::Acquire) != gen {
            return;
        }
        let _ = self.cmd_tx.send(TtsCmd::PushText { gen, delta });
    }

    pub fn finish_text(&self, gen: u64) {
        if self.active_gen.load(Ordering::Acquire) != gen {
            return;
        }
        let _ = self.cmd_tx.send(TtsCmd::FinishText { gen });
    }

    pub fn cancel(&self, new_gen: u64) {
        self.active_gen.store(new_gen, Ordering::Release);
        let _ = self.cmd_tx.try_send(TtsCmd::Cancel { new_gen });
    }

    pub fn poll_event(&self) -> Option<TtsEvent> {
        self.ev_rx.try_recv().ok()
    }

    /// Synchronous helper for `isr bench` / offline verification.
    pub fn synthesize_offline(
        &self,
        text: &str,
        speaker: usize,
        schedule: ChunkSchedule,
        speed: f32,
    ) -> Result<xsr_engine::SynthOutput, String> {
        self.engine
            .synthesize_with_speed(text, speaker, schedule, speed)
            .map_err(|e| e.to_string())
    }
}

impl Drop for TtsWorker {
    fn drop(&mut self) {
        self.active_gen.fetch_add(1, Ordering::AcqRel);
        let _ = self.cmd_tx.send(TtsCmd::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct ActiveSynth {
    turn_id: String,
    gen: u64,
    stream: XsrStream,
    trimmer: LeadingSilenceTrimmer,
    started_at: Instant,
    text_received: bool,
    emitted_first: bool,
    alignment: AlignmentTracker,
}

fn worker_loop(
    engine: Arc<XsrEngine>,
    active_gen: Arc<AtomicU64>,
    sink: Arc<AudioSink>,
    cmd_rx: Receiver<TtsCmd>,
    ev_tx: Sender<TtsEvent>,
) {
    let mut active: Option<ActiveSynth> = None;
    let mut pcm_tmp = Vec::with_capacity(16 * 4 * HOP_SAMPLES + 256);
    let mut trimmed_tmp = Vec::with_capacity(16 * 4 * HOP_SAMPLES + 512);
    let mut mel_tmp = Vec::with_capacity(16 * 4 * engine.model.arch.acoustic.n_mels);

    let emit_pcm =
        |st: &mut ActiveSynth, sink: &AudioSink, ev_tx: &Sender<TtsEvent>, pcm: &[i16]| {
            if pcm.is_empty() {
                return;
            }
            if !st.emitted_first {
                st.emitted_first = true;
                let ttfa_ms = st.started_at.elapsed().as_secs_f64() * 1000.0;
                let _ = ev_tx.try_send(TtsEvent::FirstAudio {
                    turn_id: st.turn_id.clone(),
                    gen: st.gen,
                    ttfa_ms,
                });
            }
            st.alignment.record_audio_chunk(pcm.len() as u64);
            sink.push_pcm(st.gen, pcm.to_vec());
            let _ = ev_tx.try_send(TtsEvent::ChunkProduced {
                turn_id: st.turn_id.clone(),
                gen: st.gen,
                samples: pcm.len(),
            });
        };

    let drain_ready = |st: &mut ActiveSynth,
                       active_gen: &AtomicU64,
                       sink: &AudioSink,
                       ev_tx: &Sender<TtsEvent>,
                       pcm_tmp: &mut Vec<i16>,
                       trimmed_tmp: &mut Vec<i16>,
                       mel_tmp: &mut Vec<f32>|
     -> bool {
        while let Some((_ci, _n25, _ac, _voc, _is)) = st.stream.poll_chunk_into(pcm_tmp, mel_tmp) {
            if active_gen.load(Ordering::Acquire) != st.gen {
                return false; // Cancelled mid-synthesis!
            }
            st.trimmer.process(pcm_tmp, trimmed_tmp);
            emit_pcm(st, sink, ev_tx, trimmed_tmp);
        }
        true
    };

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            TtsCmd::Shutdown => break,
            TtsCmd::Cancel { new_gen } => {
                if let Some(cur) = active.as_ref() {
                    if cur.gen != new_gen {
                        active = None;
                    }
                }
            }
            TtsCmd::StartTurn {
                turn_id,
                gen,
                speaker,
                speed,
                schedule,
                trim_leading_silence,
            } => {
                if active_gen.load(Ordering::Acquire) != gen {
                    continue;
                }
                let spk = speaker % engine.model.arch.acoustic.num_speakers.max(1);
                match engine.create_stream_with_speed(spk, schedule, speed) {
                    Ok(mut stream) => {
                        if trim_leading_silence {
                            // XSR v1.1.0 native 30 ms lead-silence clamp before Vocos synthesis.
                            stream.set_max_lead_sil_ms(30);
                        }
                        active = Some(ActiveSynth {
                            turn_id,
                            gen,
                            stream,
                            trimmer: LeadingSilenceTrimmer::new(trim_leading_silence),
                            started_at: Instant::now(),
                            text_received: false,
                            emitted_first: false,
                            alignment: AlignmentTracker::new(),
                        });
                    }
                    Err(e) => {
                        let _ = ev_tx.try_send(TtsEvent::Error(format!("XSR stream error: {e}")));
                    }
                }
            }
            TtsCmd::PushText { gen, delta } => {
                let Some(st) = active.as_mut() else {
                    continue;
                };
                if st.gen != gen || active_gen.load(Ordering::Acquire) != gen {
                    active = None;
                    continue;
                }
                if !st.text_received {
                    // Reset TTFA clock to first text arrival so TTFA reflects pure TTS latency.
                    st.text_received = true;
                    st.started_at = Instant::now();
                }
                st.alignment.record_text_push(delta.len());
                if let Err(e) = st.stream.push_text(&delta) {
                    let _ = ev_tx.try_send(TtsEvent::Error(format!("XSR push_text: {e}")));
                    active = None;
                    continue;
                }
                if !drain_ready(
                    st,
                    &active_gen,
                    &sink,
                    &ev_tx,
                    &mut pcm_tmp,
                    &mut trimmed_tmp,
                    &mut mel_tmp,
                ) {
                    active = None;
                }
            }
            TtsCmd::FinishText { gen } => {
                let Some(mut st) = active.take() else {
                    continue;
                };
                if st.gen != gen || active_gen.load(Ordering::Acquire) != gen {
                    continue;
                }
                if let Err(e) = st.stream.finish_text() {
                    let _ = ev_tx.try_send(TtsEvent::Error(format!("XSR finish_text: {e}")));
                    continue;
                }
                if drain_ready(
                    &mut st,
                    &active_gen,
                    &sink,
                    &ev_tx,
                    &mut pcm_tmp,
                    &mut trimmed_tmp,
                    &mut mel_tmp,
                ) {
                    st.trimmer.flush(&mut trimmed_tmp);
                    emit_pcm(&mut st, &sink, &ev_tx, &trimmed_tmp);
                    let _ = ev_tx.try_send(TtsEvent::SynthesisFinished {
                        turn_id: st.turn_id,
                        gen: st.gen,
                        total_samples: st.alignment.total_samples(),
                        alignment: st.alignment,
                    });
                }
            }
        }
    }
}
