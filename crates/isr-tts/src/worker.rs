//! Dedicated XSR dual-streaming synthesis worker consuming LLM token deltas and pushing
//! mono PCM16 chunks (16 kHz v1 / 24 kHz v2) into [`isr_audio::AudioSink`] with atomic cancellation checks.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crossbeam_channel::{bounded, Receiver, Sender};
use isr_audio::AudioSink;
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
    FinishSegment {
        gen: u64,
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
    pub fn load_engine(model_dir: &Path) -> Result<Arc<XsrEngine>, String> {
        XsrEngine::load(model_dir, Isa::detect(), Precision::Int8, true)
            .map(Arc::new)
            .map_err(|e| {
                format!(
                    "failed to load XSR INT8 bundle at {}: {e} (run `./ops/install-models.sh`)",
                    model_dir.display()
                )
            })
    }

    pub fn load_and_spawn(model_dir: &Path, sink: Arc<AudioSink>) -> Result<Self, String> {
        let engine = Self::load_engine(model_dir)?;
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

    pub fn sample_rate(&self) -> u32 {
        self.engine.sample_rate()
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

    /// Flush the current spoken segment (e.g. tool preamble) while keeping the turn generation
    /// open for subsequent Hop-2 or `think` segments (fixes D1 structurally).
    pub fn finish_segment(&self, gen: u64) {
        if self.active_gen.load(Ordering::Acquire) != gen {
            return;
        }
        let _ = self.cmd_tx.send(TtsCmd::FinishSegment { gen });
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
    speaker: usize,
    speed: f32,
    schedule: ChunkSchedule,
    trim_leading_silence: bool,
    stream: Option<XsrStream>,
    trimmer: LeadingSilenceTrimmer,
    started_at: Instant,
    text_received: bool,
    emitted_first: bool,
    alignment: AlignmentTracker,
}

impl ActiveSynth {
    fn ensure_stream(&mut self, engine: &XsrEngine) -> Result<&mut XsrStream, String> {
        if self.stream.is_none() {
            let spk = self.speaker % engine.model.arch.acoustic.num_speakers.max(1);
            let mut stream = engine
                .create_stream_with_speed(spk, self.schedule.clone(), self.speed)
                .map_err(|e| format!("XSR stream error: {e}"))?;
            if self.trim_leading_silence {
                stream.set_max_lead_sil_ms(30);
            }
            self.stream = Some(stream);
        }
        self.stream
            .as_mut()
            .ok_or_else(|| "XSR stream unavailable".to_owned())
    }
}

fn worker_loop(
    engine: Arc<XsrEngine>,
    active_gen: Arc<AtomicU64>,
    sink: Arc<AudioSink>,
    cmd_rx: Receiver<TtsCmd>,
    ev_tx: Sender<TtsEvent>,
) {
    let mut active: Option<ActiveSynth> = None;
    let sr = engine.sample_rate();
    let hop = engine.model.arch.vocos.effective_hop_samples();
    let mut pcm_tmp = Vec::with_capacity(16 * 4 * hop + 256);
    let mut trimmed_tmp = Vec::with_capacity(16 * 4 * hop + 512);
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
        loop {
            let has_chunk = st
                .stream
                .as_mut()
                .and_then(|s| s.poll_chunk_into(pcm_tmp, mel_tmp))
                .is_some();
            if !has_chunk {
                break;
            }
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
                let mut synth = ActiveSynth {
                    turn_id,
                    gen,
                    speaker,
                    speed,
                    schedule,
                    trim_leading_silence,
                    stream: None,
                    trimmer: LeadingSilenceTrimmer::new_with_rate(trim_leading_silence, sr),
                    started_at: Instant::now(),
                    text_received: false,
                    emitted_first: false,
                    alignment: AlignmentTracker::new(),
                };
                match synth.ensure_stream(&engine) {
                    Ok(_) => active = Some(synth),
                    Err(e) => {
                        let _ = ev_tx.try_send(TtsEvent::Error(e));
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
                let push_res = match st.ensure_stream(&engine) {
                    Ok(s) => s
                        .push_text(&delta)
                        .map_err(|e| format!("XSR push_text: {e}")),
                    Err(e) => Err(e),
                };
                if let Err(e) = push_res {
                    let _ = ev_tx.try_send(TtsEvent::Error(e));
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
            TtsCmd::FinishSegment { gen } => {
                let Some(st) = active.as_mut() else {
                    continue;
                };
                if st.gen != gen || active_gen.load(Ordering::Acquire) != gen {
                    active = None;
                    continue;
                }
                if let Some(s) = st.stream.as_mut() {
                    if let Err(e) = s.finish_text() {
                        let _ = ev_tx.try_send(TtsEvent::Error(format!("XSR finish_segment: {e}")));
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
                        continue;
                    }
                    st.trimmer.flush(&mut trimmed_tmp);
                    emit_pcm(st, &sink, &ev_tx, &trimmed_tmp);
                    st.stream = None;
                    st.trimmer = LeadingSilenceTrimmer::new_with_rate(st.trim_leading_silence, sr);
                }
            }
            TtsCmd::FinishText { gen } => {
                let Some(mut st) = active.take() else {
                    continue;
                };
                if st.gen != gen || active_gen.load(Ordering::Acquire) != gen {
                    continue;
                }
                if let Some(s) = st.stream.as_mut() {
                    if let Err(e) = s.finish_text() {
                        let _ = ev_tx.try_send(TtsEvent::Error(format!("XSR finish_text: {e}")));
                        continue;
                    }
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
                    // F11: Reliable blocking send for terminal SynthesisFinished event.
                    let _ = ev_tx.send(TtsEvent::SynthesisFinished {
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
