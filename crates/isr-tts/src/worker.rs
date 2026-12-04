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

enum TtsCmd {
    StartTurn {
        turn_id: String,
        gen: u64,
        speaker: usize,
        dur_scale: f32,
        schedule: ChunkSchedule,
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
        dur_scale: f32,
        schedule: ChunkSchedule,
    ) {
        self.active_gen.store(gen, Ordering::Release);
        let _ = self.cmd_tx.send(TtsCmd::StartTurn {
            turn_id,
            gen,
            speaker,
            dur_scale,
            schedule,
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
        dur_scale: f32,
    ) -> Result<xsr_engine::SynthOutput, String> {
        self.engine
            .synthesize_scheduled(text, speaker, schedule, dur_scale)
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
    started_at: Instant,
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
    let mut mel_tmp = Vec::with_capacity(16 * 4 * engine.model.arch.acoustic.n_mels);

    let drain_ready = |st: &mut ActiveSynth,
                       active_gen: &AtomicU64,
                       sink: &AudioSink,
                       ev_tx: &Sender<TtsEvent>,
                       pcm_tmp: &mut Vec<i16>,
                       mel_tmp: &mut Vec<f32>|
     -> bool {
        while let Some((_ci, _n25, _ac, _voc, _is)) = st.stream.poll_chunk_into(pcm_tmp, mel_tmp) {
            if active_gen.load(Ordering::Acquire) != st.gen {
                return false; // Cancelled mid-synthesis!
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
            if !pcm_tmp.is_empty() {
                st.alignment.record_audio_chunk(pcm_tmp.len() as u64);
                sink.push_pcm(st.gen, pcm_tmp.clone());
                let _ = ev_tx.try_send(TtsEvent::ChunkProduced {
                    turn_id: st.turn_id.clone(),
                    gen: st.gen,
                    samples: pcm_tmp.len(),
                });
            }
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
                dur_scale,
                schedule,
            } => {
                if active_gen.load(Ordering::Acquire) != gen {
                    continue;
                }
                let spk = speaker % engine.model.arch.acoustic.num_speakers.max(1);
                match engine.create_stream(spk, schedule, dur_scale) {
                    Ok(stream) => {
                        active = Some(ActiveSynth {
                            turn_id,
                            gen,
                            stream,
                            started_at: Instant::now(),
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
                if !st.emitted_first && st.alignment.total_samples() == 0 {
                    // Reset TTFA clock to first text arrival so TTFA reflects pure TTS latency.
                    st.started_at = Instant::now();
                }
                st.alignment.record_text_push(delta.len());
                if let Err(e) = st.stream.push_text(&delta) {
                    let _ = ev_tx.try_send(TtsEvent::Error(format!("XSR push_text: {e}")));
                    active = None;
                    continue;
                }
                if !drain_ready(st, &active_gen, &sink, &ev_tx, &mut pcm_tmp, &mut mel_tmp) {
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
                    &mut mel_tmp,
                ) {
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
