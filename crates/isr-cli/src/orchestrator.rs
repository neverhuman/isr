//! Full-duplex voice conversation orchestrator coordinating JSR ASR, 2-stage Barge-In,
//! Fast LLM streaming, XSR dual-streaming TTS, Local Memory, and Async Teacher QA.

use std::sync::Arc;
use std::time::{Duration, Instant};

use isr_asr::{is_echo_overlap, AsrEvent, AsrModelDir, AsrStreamer};
use isr_audio::{
    synthesize_chime, AecStats, AudioCapture, AudioSink, BargeInDetector, BargeInSignal, ChimeKind,
    NlmsAec, RefEnergyRing, RefPcmRing, SleepEvent, SleepGate, SleepState, SAMPLE_RATE,
};
use isr_core::{
    step_tts_speed, BargeInMode, ChatMessage, ChatRole, IsrConfig, LatencyStats, RoutedTool,
    TurnRecord, TurnState, DEFAULT_TTS_SPEED, MAX_TTS_SPEED, MIN_TTS_SPEED,
};
use isr_llm::{
    build_fast_messages, format_interrupted_assistant, FastLlmClient, MemoryStore, StreamDelta,
};
use isr_teacher::{
    export_mlx_datasets, DatasetStore, TeacherClient, TeacherWorker, TeacherWorkerEvent,
};
use isr_tts::{AlignmentTracker, TtsEvent, TtsWorker};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use xsr_engine::ChunkSchedule;

use crate::power::PowerMonitor;
use crate::tui::app::{AppState, DisplayTurn};

type EscalationSlot = (String, u64, mpsc::Receiver<Result<String, String>>);

struct ActiveTurn {
    turn_id: String,
    gen: u64,
    asr_live: String,
    prompt_messages: Vec<ChatMessage>,
    memory_context: Vec<String>,
    endpoint_at: Instant,
    speaking_started_at: Option<Instant>,
    llm_done: bool,
    tts_synth_done: bool,
    full_response: String,
    routed_tool: Option<RoutedTool>,
    latencies: LatencyStats,
    alignment: AlignmentTracker,
    cancel: CancellationToken,
    llm_rx: mpsc::Receiver<StreamDelta>,
}

pub struct VoiceOrchestrator {
    cfg: IsrConfig,
    session_id: String,
    capture: AudioCapture,
    ref_ring: Arc<RefEnergyRing>,
    ref_pcm: Arc<RefPcmRing>,
    aec: NlmsAec,
    sleep_gate: SleepGate,
    power: PowerMonitor,
    wake_window_until: Option<Instant>,
    far_end_buf: Vec<i16>,
    sink: Arc<AudioSink>,
    barge_in: BargeInDetector,
    asr: Option<AsrStreamer>,
    tts: Option<TtsWorker>,
    schedule: ChunkSchedule,
    fast_llm: FastLlmClient,
    teacher_client: TeacherClient,
    ds_store: DatasetStore,
    teacher_worker: TeacherWorker,
    memory: MemoryStore,
    history: Vec<ChatMessage>,
    active: Option<ActiveTurn>,
    escalation_rx: Option<EscalationSlot>,
    eof_flushed: bool,
}

impl VoiceOrchestrator {
    pub fn build(cfg: IsrConfig) -> Result<(Self, AppState), String> {
        let ref_ring = Arc::new(RefEnergyRing::new());
        let ref_pcm = Arc::new(RefPcmRing::new());
        let sink = Arc::new(AudioSink::open(
            cfg.no_audio,
            Arc::clone(&ref_ring),
            Arc::clone(&ref_pcm),
        ));
        let capture = AudioCapture::open(
            cfg.wav_input.as_deref(),
            cfg.mic_device.as_deref(),
            cfg.no_audio,
            true,
        )?;
        let barge_in =
            BargeInDetector::new(cfg.barge_in_mode, cfg.soft_duck_ms, cfg.hard_interrupt_ms);

        let asr = match &cfg.jsr_model_dir {
            Some(dir) => match AsrModelDir::resolve(dir)
                .and_then(|md| AsrStreamer::load(&md, cfg.asr_threads, cfg.hangover_ms))
            {
                Ok(s) => Some(s),
                Err(e) if cfg.no_audio && cfg.wav_input.is_none() => {
                    eprintln!("[isr] JSR ASR unavailable in headless mode: {e}");
                    None
                }
                Err(e) => return Err(e),
            },
            None if cfg.no_audio && cfg.wav_input.is_none() => None,
            None => {
                return Err(
                    "JSR model bundle not found (run `./ops/install-models.sh` or pass --jsr-model DIR)"
                        .to_owned(),
                );
            }
        };

        let tts = match &cfg.xsr_model_dir {
            Some(dir) => match TtsWorker::load_and_spawn(dir, Arc::clone(&sink)) {
                Ok(w) => Some(w),
                Err(e) if cfg.no_audio => {
                    eprintln!("[isr] XSR TTS unavailable in headless mode: {e}");
                    None
                }
                Err(e) => return Err(e),
            },
            None if cfg.no_audio => None,
            None => {
                return Err(
                    "XSR model bundle not found (run `./ops/install-models.sh` or pass --xsr-model DIR)"
                        .to_owned(),
                );
            }
        };

        let schedule = ChunkSchedule::parse(&cfg.chunk_schedule)
            .unwrap_or_else(|_| ChunkSchedule::adaptive_default());
        let fast_llm = FastLlmClient::from_config(&cfg);
        let teacher_client = TeacherClient::from_config(&cfg);
        let ds_store = DatasetStore::open(&cfg.data_dir)?;
        let teacher_worker = TeacherWorker::spawn(ds_store.clone(), teacher_client.clone());
        let memory = MemoryStore::load_or_create(cfg.data_dir.join("memory.json"));

        let num_speakers = tts.as_ref().map(|t| t.num_speakers()).unwrap_or(1);
        let sink_label = sink.telemetry().backend;
        let mic_label = capture.format.label.clone();
        let mut app = AppState::new(
            crate::tui::theme::ThemeKind::Obsidian,
            cfg.barge_in_mode,
            cfg.speaker_id,
            num_speakers,
            fast_llm.model_name().to_owned(),
            format!(
                "{}:{}",
                teacher_client.provider().label(),
                teacher_client.model()
            ),
            mic_label,
            sink_label,
            asr.is_some(),
            tts.is_some(),
        );
        let sleep_gate = SleepGate::new(
            cfg.sleep_gate_enabled && cfg.wav_input.is_none(),
            cfg.sleep_after_ms,
        );
        let power = PowerMonitor::new();
        app.memory_facts = memory.all_facts().iter().map(|f| f.fact.clone()).collect();
        app.zen_mode = cfg.zen_mode;
        app.sleep_gate_enabled = sleep_gate.is_enabled();
        app.wake_word = cfg.wake_word.clone();
        app.chimes_enabled = cfg.chimes_enabled;
        app.tts_speed = cfg.tts_speed;
        if sleep_gate.state() == SleepState::Dormant {
            app.state = TurnState::Dormant;
        }

        let orch = Self {
            cfg,
            session_id: Uuid::new_v4().to_string(),
            capture,
            ref_ring,
            ref_pcm,
            aec: NlmsAec::new(),
            sleep_gate,
            power,
            wake_window_until: None,
            far_end_buf: Vec::with_capacity(isr_audio::PACKET_SAMPLES),
            sink,
            barge_in,
            asr,
            tts,
            schedule,
            fast_llm,
            teacher_client,
            ds_store,
            teacher_worker,
            memory,
            history: Vec::new(),
            active: None,
            escalation_rx: None,
            eof_flushed: false,
        };
        Ok((orch, app))
    }

    pub fn toggle_mute(&mut self, app: &mut AppState) {
        let next = !self.capture.is_muted();
        self.capture.set_muted(next);
        app.muted = next;
        app.state = if next {
            TurnState::Muted
        } else if self.active.is_some() {
            TurnState::Speaking
        } else {
            TurnState::Listening
        };
        app.status_toast = Some(if next { "Mic muted" } else { "Mic live" }.into());
    }

    pub fn cycle_barge_in(&mut self, app: &mut AppState) {
        let next: BargeInMode = self.barge_in.mode().cycle();
        self.barge_in.set_mode(next);
        self.aec.reset();
        app.barge_in_mode = next;
        app.status_toast = Some(format!("Barge-in: {}", next.label()));
    }

    pub fn set_selected_turn_override(&mut self, train_worthy: bool, app: &mut AppState) {
        if let Some(turn_id) = app.apply_human_override(train_worthy) {
            self.teacher_worker
                .submit_human_override(turn_id, train_worthy, None);
            app.status_toast = Some(
                if train_worthy {
                    "Marked turn TRAIN-WORTHY (saved to turns.jsonl)"
                } else {
                    "Marked turn SKIP for training (saved to turns.jsonl)"
                }
                .into(),
            );
        }
    }

    pub fn export_dataset_now(&self, app: &mut AppState) {
        let out_dir = self.cfg.data_dir.join("exports");
        match export_mlx_datasets(&self.ds_store, &out_dir) {
            Ok(sum) => {
                app.status_toast = Some(format!(
                    "Exported SFT {}/{} + DPO {} -> {}",
                    sum.sft_train_rows,
                    sum.sft_valid_rows,
                    sum.dpo_preference_rows,
                    out_dir.display()
                ));
            }
            Err(e) => {
                app.last_error = Some(format!("Export failed: {e}"));
            }
        }
    }

    pub fn cycle_speaker(&mut self, app: &mut AppState, delta: isize) {
        let n = app.num_speakers.max(1) as isize;
        let next = (self.cfg.speaker_id as isize + delta).rem_euclid(n) as usize;
        self.cfg.speaker_id = next;
        app.speaker_id = next;
        app.status_toast = Some(format!("Voice speaker #{next}"));
    }

    pub fn toggle_sleep_gate(&mut self, app: &mut AppState) {
        let next = !self.sleep_gate.is_enabled();
        self.sleep_gate.set_enabled(next);
        app.sleep_gate_enabled = next;
        if !next && app.state == TurnState::Dormant {
            app.state = TurnState::Listening;
        }
        app.status_toast = Some(
            if next {
                "Low-Power Sleep Gate: AUTO (Sentinel-0)"
            } else {
                "Low-Power Sleep Gate: ALWAYS-HOT"
            }
            .into(),
        );
    }

    pub fn toggle_wake_word(&mut self, app: &mut AppState) {
        if self.cfg.wake_word.is_some() {
            self.cfg.wake_word = None;
            self.wake_window_until = None;
            app.wake_word = None;
            app.wake_window_remaining_s = None;
            app.status_toast = Some("Wake-word guard OFF (direct mode)".into());
        } else {
            self.cfg.wake_word = Some("jarvis".to_owned());
            app.wake_word = Some("jarvis".to_owned());
            app.status_toast = Some("Wake-word guard ON: say 'Jarvis'".into());
        }
    }

    pub fn toggle_chimes(&mut self, app: &mut AppState) {
        self.cfg.chimes_enabled = !self.cfg.chimes_enabled;
        app.chimes_enabled = self.cfg.chimes_enabled;
        if self.cfg.chimes_enabled {
            self.play_chime(ChimeKind::Wake);
        }
        app.status_toast = Some(
            if self.cfg.chimes_enabled {
                "JARVIS tactile chimes ON"
            } else {
                "JARVIS tactile chimes OFF"
            }
            .into(),
        );
    }

    pub fn adjust_speed(&mut self, delta: f32, app: &mut AppState) {
        let new_speed = step_tts_speed(self.cfg.tts_speed, delta);
        self.cfg.tts_speed = new_speed;
        app.tts_speed = new_speed;
        let dir = if delta > 0.0 { "faster" } else { "slower" };
        app.status_toast = Some(format!("TTS speed -> {:.2}× ({dir})", new_speed));
    }

    pub fn reset_speed(&mut self, app: &mut AppState) {
        self.cfg.tts_speed = DEFAULT_TTS_SPEED;
        app.tts_speed = DEFAULT_TTS_SPEED;
        app.status_toast = Some(format!("TTS speed -> {:.2}× (reset)", DEFAULT_TTS_SPEED));
    }

    pub fn new_session(&mut self, app: &mut AppState) {
        self.trigger_manual_interrupt(app);
        self.history.clear();
        self.session_id = Uuid::new_v4().to_string();
        app.turns.clear();
        app.selected_turn = None;
        app.live_partial.clear();
        app.status_toast = Some("Started fresh session (memory & dataset preserved)".into());
    }

    fn play_chime(&self, kind: ChimeKind) {
        if self.cfg.chimes_enabled && !self.cfg.no_audio && !self.sink.is_playing() {
            let gen = self.sink.current_gen();
            self.sink.push_pcm(gen, synthesize_chime(kind));
        }
    }

    pub fn trigger_manual_interrupt(&mut self, app: &mut AppState) {
        if self.active.is_some() || self.sink.is_playing() {
            let preroll = self.barge_in.trigger_hard_interrupt();
            self.execute_hard_interrupt(preroll, app);
            app.status_toast = Some("Interrupted".into());
        }
    }

    pub fn submit_typed_text(&mut self, text: String, app: &mut AppState) {
        let clean = text.trim().to_owned();
        if clean.is_empty() {
            return;
        }
        if self.active.is_some() || self.sink.is_playing() {
            let _ = self.barge_in.trigger_hard_interrupt();
            self.execute_hard_interrupt(Vec::new(), app);
        }
        let turn_id = Uuid::new_v4().to_string();
        self.start_fast_turn(turn_id, clean, 0.0, app);
    }

    /// Non-blocking single tick called at ~50–60 Hz from the TUI event loop.
    pub fn tick(&mut self, app: &mut AppState) {
        // 1. Poll audio capture + barge-in + JSR streaming ASR
        self.poll_audio_and_asr(app);

        // 2. Poll Fast LLM streaming token deltas -> push directly to XSR
        self.poll_fast_llm(app);

        // 3. Poll escalated deep-model answers if any
        self.poll_escalation(app);

        // 4. Poll XSR TTS events & check natural end-of-playback completion
        self.poll_tts_and_completion(app);

        // 5. Poll async JSR commit refinements
        if let Some(asr) = &self.asr {
            while let Some(refinement) = asr.poll_commit_refinement() {
                app.attach_commit_refinement(&refinement.turn_id, refinement.commit_text.clone());
                self.teacher_worker.submit_commit_update(
                    refinement.turn_id,
                    refinement.commit_text,
                    refinement.words,
                    refinement.latency_ms,
                );
            }
        }

        // 6. Poll async Teacher QA reviews -> update TUI + local memory store
        while let Some(ev) = self.teacher_worker.poll_event() {
            match ev {
                TeacherWorkerEvent::Reviewed(rev) => {
                    if self.cfg.auto_memory_update {
                        let mut changed = false;
                        for fact in &rev.memory_updates {
                            if self.memory.add_fact(fact, "teacher") {
                                changed = true;
                            }
                        }
                        if changed {
                            app.memory_facts = self
                                .memory
                                .all_facts()
                                .iter()
                                .map(|f| f.fact.clone())
                                .collect();
                        }
                    }
                    app.attach_teacher_review(*rev);
                }
                TeacherWorkerEvent::Error { message, .. } => {
                    app.last_error = Some(format!("Teacher: {message}"));
                }
            }
        }

        // 7. Refresh audio playback telemetry & OS PowerMonitor snapshot
        let sink_tel = self.sink.telemetry();
        app.tts_waveform = sink_tel.waveform;
        app.tts_gain = sink_tel.gain;
        app.wake_window_remaining_s = self.wake_window_until.and_then(|until| {
            let now = Instant::now();
            (until > now).then(|| (until - now).as_secs().max(1) as u32)
        });
        let (_dur, fps) = crate::tui::fx::AdaptiveCadence::poll_interval(app.state, app.input_mode);
        app.power = self.power.maybe_sample(
            self.sleep_gate.sleep_duty_pct(),
            fps,
            self.sleep_gate.wake_count(),
        );
    }

    fn poll_audio_and_asr(&mut self, app: &mut AppState) {
        let mut packets_processed = 0usize;
        while packets_processed < 6 {
            match self.capture.poll() {
                Ok(isr_audio::capture::CapturePoll::Packet(pkt)) => {
                    packets_processed += 1;
                    app.push_mic_level(pkt.peak);

                    let assistant_speaking = self.active.is_some()
                        && (self.sink.is_playing()
                            || self.active.as_ref().is_some_and(|a| !a.tts_synth_done));

                    // Run pure-Rust NLMS AEC against aligned far-end playback PCM when on speakers.
                    let aec_enabled = matches!(
                        self.barge_in.mode(),
                        BargeInMode::Auto | BargeInMode::Strict
                    );
                    self.ref_pcm
                        .pop_aligned(pkt.pcm.len(), &mut self.far_end_buf);
                    let (clean_pcm, aec_stats): (Vec<i16>, AecStats) =
                        self.aec
                            .process_block(&pkt.pcm, &self.far_end_buf, aec_enabled);
                    app.aec_stats = aec_stats;

                    let raw_ref_rms = self.ref_ring.recent_echo_rms();
                    let eff_ref_rms = if aec_stats.active && aec_stats.erle_db > 0.0 {
                        raw_ref_rms * 10.0f32.powf(-aec_stats.erle_db.min(24.0) / 20.0)
                    } else {
                        raw_ref_rms
                    };
                    let (sig, btel) =
                        self.barge_in
                            .process_packet(&clean_pcm, eff_ref_rms, assistant_speaking);
                    app.barge_telemetry = btel;

                    match sig {
                        BargeInSignal::SoftDuck => {
                            self.sink.set_gain(0.15);
                            app.state = TurnState::SoftDucking;
                        }
                        BargeInSignal::FalseAlarmResume => {
                            self.sink.set_gain(1.0);
                            if self.active.is_some() {
                                app.state = TurnState::Speaking;
                            }
                        }
                        BargeInSignal::HardInterrupt { preroll_pcm } => {
                            self.execute_hard_interrupt(preroll_pcm, app);
                            continue;
                        }
                        BargeInSignal::None => {}
                    }

                    // Only feed JSR live ASR when listening (and awake via low-power Sentinel-0 SleepGate!).
                    if !assistant_speaking && !self.capture.is_muted() {
                        let hold_awake = self.active.is_some()
                            || !app.live_partial.is_empty()
                            || self.wake_window_until.is_some_and(|u| u > Instant::now());
                        match self.sleep_gate.process_packet(&clean_pcm, hold_awake) {
                            SleepEvent::StayDormant => {
                                if !app.muted && self.active.is_none() {
                                    app.state = TurnState::Dormant;
                                }
                            }
                            SleepEvent::Wake { preroll_pcm } => {
                                self.play_chime(ChimeKind::Wake);
                                app.state = TurnState::Listening;
                                for chunk in preroll_pcm.chunks(isr_audio::PACKET_SAMPLES) {
                                    self.feed_asr_pcm(chunk, app);
                                }
                            }
                            SleepEvent::StayActive => {
                                if app.state == TurnState::Dormant {
                                    app.state = TurnState::Listening;
                                }
                                self.feed_asr_pcm(&clean_pcm, app);
                            }
                            SleepEvent::EnterSleep => {
                                if let Some(asr) = self.asr.as_mut() {
                                    asr.reset_active();
                                }
                                app.live_partial.clear();
                                if !app.muted && self.active.is_none() {
                                    app.state = TurnState::Dormant;
                                }
                            }
                        }
                    } else if app.state == TurnState::SoftDucking {
                        // Optional echo-filtered confirmation during SoftDuck:
                        if let Some(asr) = self.asr.as_mut() {
                            if let Ok(evs) = asr.push_pcm(&clean_pcm, || Uuid::new_v4().to_string())
                            {
                                let spoken_win = self
                                    .active
                                    .as_ref()
                                    .map(|a| a.full_response.as_str())
                                    .unwrap_or("");
                                for ev in evs {
                                    if let AsrEvent::Partial { text, .. } = ev {
                                        if text.split_whitespace().count() >= 2
                                            && !is_echo_overlap(&text, spoken_win)
                                        {
                                            let preroll = self.barge_in.trigger_hard_interrupt();
                                            self.execute_hard_interrupt(preroll, app);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(isr_audio::capture::CapturePoll::Wait(_)) => break,
                Ok(isr_audio::capture::CapturePoll::Eof) => {
                    if !self.eof_flushed {
                        self.eof_flushed = true;
                        let flushed = self
                            .asr
                            .as_mut()
                            .and_then(|a| a.flush(|| Uuid::new_v4().to_string()).ok().flatten());
                        if let Some(AsrEvent::FastEndpoint {
                            turn_id,
                            live_text,
                            live_ms,
                        }) = flushed
                        {
                            app.live_partial.clear();
                            self.start_fast_turn(turn_id, live_text, live_ms, app);
                        }
                    }
                    break;
                }
                Err(e) => {
                    app.last_error = Some(format!("Audio capture: {e}"));
                    break;
                }
            }
        }
    }

    fn feed_asr_pcm(&mut self, pcm: &[i16], app: &mut AppState) {
        let Some(asr) = self.asr.as_mut() else {
            return;
        };
        let events = match asr.push_pcm(pcm, || Uuid::new_v4().to_string()) {
            Ok(e) => e,
            Err(e) => {
                app.last_error = Some(format!("JSR ASR: {e}"));
                return;
            }
        };
        for ev in events {
            match ev {
                AsrEvent::Partial { text, live_ms } => {
                    app.live_partial = text;
                    app.last_latencies.asr_live_ms = live_ms;
                    if !app.muted {
                        app.state = TurnState::Listening;
                    }
                }
                AsrEvent::FastEndpoint {
                    turn_id,
                    live_text,
                    live_ms,
                } => {
                    app.live_partial.clear();
                    // Apply optional Wake-Word Guard when outside the active conversation window.
                    let query = if let Some(ww) = &self.cfg.wake_word {
                        let window_open =
                            self.wake_window_until.is_some_and(|u| u > Instant::now());
                        if let Some(stripped) = match_wake_word(&live_text, ww) {
                            self.wake_window_until = Some(
                                Instant::now()
                                    + Duration::from_secs(u64::from(self.cfg.wake_window_s)),
                            );
                            if stripped.is_empty() {
                                "Yes, I am here.".to_owned()
                            } else {
                                stripped
                            }
                        } else if window_open {
                            self.wake_window_until = Some(
                                Instant::now()
                                    + Duration::from_secs(u64::from(self.cfg.wake_window_s)),
                            );
                            live_text
                        } else {
                            app.status_toast = Some(format!("Ignored room speech (say '{ww}')"));
                            continue;
                        }
                    } else {
                        live_text
                    };
                    self.start_fast_turn(turn_id, query, live_ms, app);
                }
            }
        }
    }

    fn start_fast_turn(
        &mut self,
        turn_id: String,
        user_text: String,
        asr_live_ms: f64,
        app: &mut AppState,
    ) {
        app.last_error = None;
        app.state = TurnState::Thinking;

        let mem_facts = self.memory.retrieve(&user_text, 6);
        self.history
            .push(ChatMessage::new(ChatRole::User, user_text.clone()));
        let prompt_messages = build_fast_messages(&self.history, &mem_facts, 12);

        let gen = self.sink.begin_turn();
        if let Some(tts) = &self.tts {
            tts.start_turn(
                turn_id.clone(),
                gen,
                self.cfg.speaker_id,
                self.cfg.tts_speed,
                self.schedule.clone(),
                self.cfg.trim_leading_silence,
            );
        }

        let cancel = CancellationToken::new();
        let (tx, rx) = mpsc::channel::<StreamDelta>(64);
        let client = self.fast_llm.clone();
        let msgs_bg = prompt_messages.clone();
        let cancel_bg = cancel.clone();
        tokio::spawn(async move {
            client.stream_chat(&msgs_bg, false, cancel_bg, tx).await;
        });

        app.turns.push(DisplayTurn {
            turn_id: turn_id.clone(),
            user_live: user_text.clone(),
            user_text: user_text.clone(),
            user_refined: false,
            assistant_spoken: String::new(),
            assistant_unspoken: String::new(),
            was_interrupted: false,
            interrupted_at_ms: None,
            latencies: LatencyStats {
                asr_live_ms,
                ..Default::default()
            },
            teacher_review: None,
            human_override: None,
            tool_badge: None,
        });

        self.active = Some(ActiveTurn {
            turn_id,
            gen,
            asr_live: user_text,
            prompt_messages,
            memory_context: mem_facts,
            endpoint_at: Instant::now(),
            speaking_started_at: None,
            llm_done: false,
            tts_synth_done: self.tts.is_none(),
            full_response: String::new(),
            routed_tool: None,
            latencies: LatencyStats {
                asr_live_ms,
                ..Default::default()
            },
            alignment: AlignmentTracker::new(),
            cancel,
            llm_rx: rx,
        });
    }

    fn poll_fast_llm(&mut self, app: &mut AppState) {
        let mut route_to_escalate: Option<(String, u64, String)> = None;
        let Some(act) = self.active.as_mut() else {
            return;
        };

        while let Ok(delta) = act.llm_rx.try_recv() {
            match delta {
                StreamDelta::Text(txt) => {
                    act.full_response.push_str(&txt);
                    act.alignment.record_text_push(txt.len());
                    if let Some(tts) = &self.tts {
                        tts.push_text(act.gen, txt.clone());
                    }
                    if let Some(dt) = app.turns.last_mut() {
                        if dt.turn_id == act.turn_id {
                            dt.assistant_spoken.push_str(&txt);
                        }
                    }
                }
                StreamDelta::Route(tool) => {
                    let arg = tool
                        .arguments
                        .get("query")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    let badge = match tool.name.as_str() {
                        "get_time" => {
                            let now_str = chrono::Local::now()
                                .format("It is %I:%M %p on %A, %B %-d.")
                                .to_string();
                            let sep = if act.full_response.is_empty() {
                                ""
                            } else {
                                " "
                            };
                            let addition = format!("{sep}{now_str}");
                            act.full_response.push_str(&addition);
                            act.alignment.record_text_push(addition.len());
                            if let Some(tts) = &self.tts {
                                tts.push_text(act.gen, addition.clone());
                            }
                            if let Some(dt) = app.turns.last_mut() {
                                if dt.turn_id == act.turn_id {
                                    dt.assistant_spoken.push_str(&addition);
                                }
                            }
                            "get_time".to_owned()
                        }
                        "set_speed" => {
                            let clean = arg.trim().trim_end_matches(['x', 'X', '×']);
                            let next = if arg.eq_ignore_ascii_case("faster") {
                                Some(step_tts_speed(self.cfg.tts_speed, 0.15))
                            } else if arg.eq_ignore_ascii_case("slower") {
                                Some(step_tts_speed(self.cfg.tts_speed, -0.15))
                            } else if arg.eq_ignore_ascii_case("reset")
                                || arg.eq_ignore_ascii_case("default")
                            {
                                Some(DEFAULT_TTS_SPEED)
                            } else if let Ok(v) = clean.parse::<f32>() {
                                if v.is_finite() {
                                    Some(step_tts_speed(v.clamp(MIN_TTS_SPEED, MAX_TTS_SPEED), 0.0))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some(speed) = next {
                                self.cfg.tts_speed = speed;
                                app.tts_speed = speed;
                                app.status_toast = Some(format!("TTS speed -> {:.2}×", speed));
                            }
                            format!("speed:{:.2}×", self.cfg.tts_speed)
                        }
                        "set_voice" => {
                            let n = app.num_speakers.max(1);
                            self.cfg.speaker_id = (self.cfg.speaker_id + 1) % n;
                            app.speaker_id = self.cfg.speaker_id;
                            format!("voice:#{}", self.cfg.speaker_id)
                        }
                        "memory_save" => {
                            if !arg.is_empty() && self.memory.add_fact(arg, "fast_router") {
                                app.memory_facts = self
                                    .memory
                                    .all_facts()
                                    .iter()
                                    .map(|f| f.fact.clone())
                                    .collect();
                            }
                            "memory saved".to_owned()
                        }
                        "escalate_deep" if self.teacher_client.is_enabled() => {
                            let q = if arg.is_empty() {
                                act.asr_live.clone()
                            } else {
                                arg.to_owned()
                            };
                            route_to_escalate = Some((act.turn_id.clone(), act.gen, q));
                            "deep think".to_owned()
                        }
                        other => other.to_owned(),
                    };
                    if let Some(dt) = app.turns.last_mut() {
                        if dt.turn_id == act.turn_id {
                            dt.tool_badge = Some(badge);
                        }
                    }
                    act.routed_tool = Some(tool);
                }
                StreamDelta::Done { metrics, .. } => {
                    act.llm_done = true;
                    act.latencies.llm_ttft_ms = metrics.ttft_ms;
                    act.latencies.llm_total_ms = metrics.total_ms;
                    act.latencies.llm_tokens = metrics.tokens;
                    app.last_latencies.llm_ttft_ms = metrics.ttft_ms;
                    if route_to_escalate.is_none() {
                        if let Some(tts) = &self.tts {
                            tts.finish_text(act.gen);
                        }
                    }
                    if let Some(dt) = app.turns.last_mut() {
                        if dt.turn_id == act.turn_id {
                            dt.latencies = act.latencies.clone();
                        }
                    }
                }
                StreamDelta::Error(e) => {
                    act.llm_done = true;
                    act.tts_synth_done = true;
                    app.last_error = Some(e);
                }
            }
        }

        if let Some((turn_id, gen, query)) = route_to_escalate {
            self.play_chime(ChimeKind::Escalate);
            let (tx, rx) = mpsc::channel(1);
            let tc = self.teacher_client.clone();
            let ctx = self
                .active
                .as_ref()
                .map(|a| a.asr_live.clone())
                .unwrap_or_default();
            tokio::spawn(async move {
                let res = tc.answer_escalated(&query, &ctx).await;
                let _ = tx.send(res).await;
            });
            self.escalation_rx = Some((turn_id, gen, rx));
        }
    }

    fn poll_escalation(&mut self, app: &mut AppState) {
        let Some((turn_id, gen, mut rx)) = self.escalation_rx.take() else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(answer)) => {
                if let Some(act) = self.active.as_mut() {
                    if act.turn_id == turn_id && act.gen == gen {
                        let sep = if act.full_response.is_empty() {
                            ""
                        } else {
                            " "
                        };
                        let addition = format!("{sep}{}", answer.trim());
                        act.full_response.push_str(&addition);
                        act.alignment.record_text_push(addition.len());
                        if let Some(tts) = &self.tts {
                            tts.push_text(gen, addition.clone());
                            tts.finish_text(gen);
                        }
                        if let Some(dt) = app.turns.last_mut() {
                            if dt.turn_id == turn_id {
                                dt.assistant_spoken.push_str(&addition);
                            }
                        }
                    }
                }
            }
            Ok(Err(e)) => {
                app.last_error = Some(format!("Escalation failed: {e}"));
                if let Some(tts) = &self.tts {
                    tts.finish_text(gen);
                }
            }
            Err(mpsc::error::TryRecvError::Empty) => {
                self.escalation_rx = Some((turn_id, gen, rx));
            }
            Err(mpsc::error::TryRecvError::Disconnected) => {
                if let Some(tts) = &self.tts {
                    tts.finish_text(gen);
                }
            }
        }
    }

    fn poll_tts_and_completion(&mut self, app: &mut AppState) {
        if let Some(tts) = &self.tts {
            while let Some(ev) = tts.poll_event() {
                match ev {
                    TtsEvent::FirstAudio {
                        turn_id,
                        gen,
                        ttfa_ms,
                    } => {
                        if let Some(act) = self.active.as_mut() {
                            if act.turn_id == turn_id && act.gen == gen {
                                act.speaking_started_at = Some(Instant::now());
                                act.latencies.tts_ttfa_ms = ttfa_ms;
                                act.latencies.e2e_speech_to_audio_ms =
                                    act.endpoint_at.elapsed().as_secs_f64() * 1000.0;
                                app.last_latencies = act.latencies.clone();
                                app.state = TurnState::Speaking;
                                if let Some(dt) = app.turns.last_mut() {
                                    if dt.turn_id == turn_id {
                                        dt.latencies = act.latencies.clone();
                                    }
                                }
                            }
                        }
                    }
                    TtsEvent::ChunkProduced {
                        turn_id,
                        gen,
                        samples,
                    } => {
                        if let Some(act) = self.active.as_mut() {
                            if act.turn_id == turn_id && act.gen == gen {
                                act.alignment.record_audio_chunk(samples as u64);
                            }
                        }
                    }
                    TtsEvent::SynthesisFinished {
                        turn_id,
                        gen,
                        alignment,
                        ..
                    } => {
                        if let Some(act) = self.active.as_mut() {
                            if act.turn_id == turn_id && act.gen == gen {
                                act.alignment = alignment;
                                act.tts_synth_done = true;
                            }
                        }
                    }
                    TtsEvent::Error(e) => {
                        app.last_error = Some(e);
                    }
                }
            }
        }

        // Complete turn naturally once LLM + TTS synthesis + audio playback are all done.
        let ready_to_finish = self.active.as_ref().is_some_and(|act| {
            act.llm_done
                && act.tts_synth_done
                && self.escalation_rx.is_none()
                && !self.sink.is_playing()
        });
        if ready_to_finish {
            if let Some(act) = self.active.take() {
                let spoken = act.full_response.trim().to_owned();
                if !spoken.is_empty() {
                    self.history
                        .push(ChatMessage::new(ChatRole::Assistant, spoken.clone()));
                }
                let record = TurnRecord::new(
                    act.turn_id,
                    self.session_id.clone(),
                    act.asr_live,
                    act.prompt_messages,
                    act.memory_context,
                    self.fast_llm.model_name().to_owned(),
                    act.full_response,
                    spoken,
                    false,
                    None,
                    act.routed_tool,
                    act.latencies,
                );
                app.dataset_turns += 1;
                self.teacher_worker.submit_turn(record);
                self.barge_in.reset_turn();
                if !app.muted {
                    app.state = TurnState::Listening;
                }
            }
        }
    }

    fn execute_hard_interrupt(&mut self, preroll_pcm: Vec<i16>, app: &mut AppState) {
        let played_samples = self.sink.turn_samples_played();
        let new_gen = self.sink.stop();
        if let Some(tts) = &self.tts {
            tts.cancel(new_gen);
        }
        self.escalation_rx = None;

        if let Some(act) = self.active.take() {
            act.cancel.cancel();
            let interrupted_ms = (played_samples * 1000) / u64::from(SAMPLE_RATE);
            let spoken_prefix = act
                .alignment
                .spoken_prefix(&act.full_response, played_samples);
            let unspoken = act
                .full_response
                .strip_prefix(&spoken_prefix)
                .unwrap_or("")
                .trim()
                .to_owned();

            // Record exact heard prefix into conversation history so the next turn recovers naturally!
            self.history.push(ChatMessage::new(
                ChatRole::Assistant,
                format_interrupted_assistant(&spoken_prefix),
            ));

            if let Some(dt) = app.turns.last_mut() {
                if dt.turn_id == act.turn_id {
                    dt.assistant_spoken = spoken_prefix.clone();
                    dt.assistant_unspoken = unspoken;
                    dt.was_interrupted = true;
                    dt.interrupted_at_ms = Some(interrupted_ms);
                }
            }

            let record = TurnRecord::new(
                act.turn_id,
                self.session_id.clone(),
                act.asr_live,
                act.prompt_messages,
                act.memory_context,
                self.fast_llm.model_name().to_owned(),
                act.full_response,
                spoken_prefix,
                true,
                Some(interrupted_ms),
                act.routed_tool,
                act.latencies,
            );
            app.dataset_turns += 1;
            app.dataset_interrupted += 1;
            self.teacher_worker.submit_turn(record);
        }

        // Reset ASR and immediately replay preserved pre-roll PCM so zero interrupting words are lost!
        self.sleep_gate.force_wake();
        self.play_chime(ChimeKind::Interrupt);
        app.state = TurnState::Interrupted;
        if let Some(asr) = self.asr.as_mut() {
            asr.reset_active();
        }
        if !preroll_pcm.is_empty() {
            for chunk in preroll_pcm.chunks(isr_audio::PACKET_SAMPLES) {
                self.feed_asr_pcm(chunk, app);
            }
        }
        if !app.muted {
            app.state = TurnState::Listening;
        }
    }
}

/// Match a wake word (case-insensitive word boundary, e.g. "Hey Jarvis, what time is it?")
/// and return the stripped command tail if addressed.
pub fn match_wake_word(utterance: &str, wake_word: &str) -> Option<String> {
    let ww = wake_word.trim().to_ascii_lowercase();
    if ww.is_empty() {
        return Some(utterance.trim().to_owned());
    }
    let words: Vec<&str> = utterance.split_whitespace().collect();
    for (idx, w) in words.iter().enumerate() {
        let clean = w
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        if clean == ww {
            let tail = words[idx + 1..].join(" ");
            return Some(tail.trim().to_owned());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wake_word_matches_and_strips_prefix() {
        assert_eq!(
            match_wake_word("Hey Jarvis, what time is it?", "jarvis"),
            Some("what time is it?".to_owned())
        );
        assert_eq!(match_wake_word("JARVIS", "jarvis"), Some(String::new()));
        assert_eq!(match_wake_word("talking to someone else", "jarvis"), None);
        assert_eq!(match_wake_word("jarvisian philosophy", "jarvis"), None);
    }
}
