//! Full-duplex voice conversation orchestrator coordinating JSR ASR, 2-stage Barge-In,
//! Fast LLM streaming, XSR dual-streaming TTS, Local Memory, and Async Teacher QA.

mod commands;
mod tape_start;
use crate::commands::practice::Mode as CommandMode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use isr_asr::{AsrEvent, AsrModelDir, AsrStreamer};
use isr_audio::{
    synthesize_chime_at_rate, AecStats, AudioCapture, AudioSink, BargeInDetector, BargeInSignal,
    ChimeKind, NlmsAec, RefEnergyRing, RefPcmRing, SleepEvent, SleepGate, SleepState, SAMPLE_RATE,
};
use isr_core::{
    step_tts_speed, BargeInMode, ChatMessage, ChatRole, DeliveryAlignment, DeliveryEvidenceGrade,
    FastBackend, InputEvidenceLevel, IsrConfig, LatencyStats, OverlapClass, PersonaConfig,
    RoutedTool, TapePayload, TapeWordConfidence, TurnOutcome, TurnRecord, TurnState,
    DEFAULT_TTS_SPEED,
};
use isr_floor::{classify_played_overlap, score_end_of_turn};
use isr_llm::{build_fast_messages, format_interrupted_assistant, FastLlmClient, StreamDelta};
use isr_mcp::McpClientHub;
use isr_runtime::{LiveVoiceCommand, RuntimeHandle};
use isr_teacher::{DatasetStore, TeacherClient, TeacherWorker, TeacherWorkerEvent};
use isr_tts::{AlignmentTracker, TtsEvent, TtsWorker};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use xsr_engine::ChunkSchedule;

use crate::interrupt_log::{
    InterruptContext, InterruptEventKind, InterruptLogger, PacketObservation, SessionLogMeta,
};
use crate::power::PowerMonitor;
use crate::tui::app::{AppState, DisplayTurn};
use crate::ws_bridge::{WsBridge, WsCommand};

type EscalationSlot = (String, u64, mpsc::Receiver<Result<String, String>>);
type PendingMcpResult = (String, String, u64, Result<serde_json::Value, String>, f64);

struct ActiveTurn {
    heard_seq: Option<u64>,
    turn_id: String,
    gen: u64,
    asr_live: String,
    prompt_messages: Vec<ChatMessage>,
    served_state: String,
    catalog: String,
    route: String,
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
    duplex: isr_floor::DuplexGate,
    asr: Option<AsrStreamer>,
    tts: Option<TtsWorker>,
    schedule: ChunkSchedule,
    fast_llm: FastLlmClient,
    deliberate: Option<TeacherClient>,
    ds_store: DatasetStore,
    training_loader: crate::training::ReviewLoader,
    commands: commands::Commands,
    training_asr: Option<tokio::sync::oneshot::Receiver<String>>,
    unrecorded_turns: std::collections::HashSet<String>,
    teacher_worker: TeacherWorker,
    history: Vec<ChatMessage>,
    active: Option<ActiveTurn>,
    escalation_rx: Option<EscalationSlot>,
    eof_flushed: bool,
    last_playback_active_at: Option<Instant>,
    recent_ai_spoken: Option<(Instant, isr_core::PlayedWindow)>,
    interrupt_log: Option<InterruptLogger>,
    ws_bridge: Option<WsBridge>,
    runtime: Option<RuntimeHandle>,
    tape_retry: Option<tape_start::Retry>,
    voice_rx: Option<tokio::sync::broadcast::Receiver<LiveVoiceCommand>>,
    mcp_hub: McpClientHub,
    pending_mcp_tx: mpsc::Sender<PendingMcpResult>,
    pending_mcp_rx: mpsc::Receiver<PendingMcpResult>,
    last_hub_sync: Instant,
    last_power_publish: Instant,
    edit_gate: isr_runtime::Finality,
    edit_nonce: String,
    private_mode: bool,
    last_dropped_chunks: u64,
}

/// Shared by live ISR and the local voice benchmark. Only fresh Silero
/// frames count as independent evidence. A score never grants command rights.
pub(crate) fn processed_packet(
    detector: &mut BargeInDetector,
    gate: &mut isr_floor::DuplexGate,
    frame: isr_floor::DuplexFrame,
    pcm: &[i16],
    ref_rms: f32,
    generation: Option<u64>,
) -> (
    BargeInSignal,
    isr_audio::BargeInTelemetry,
    isr_floor::DuplexVerdict,
) {
    let generation = generation.filter(|_| frame.rendering && frame.reference_ok);
    let (signal, telemetry) = detector.process_voice_packet(pcm, ref_rms, generation);
    let verdict = gate.observe(isr_floor::DuplexFrame {
        independent: telemetry.speech_active,
        directed: matches!(signal, BargeInSignal::HardInterrupt { .. }),
        ..frame
    });
    (signal, telemetry, verdict)
}

fn delivery(sink: &AudioSink, generation: u64) -> (u64, DeliveryEvidenceGrade) {
    let span = sink.render_snapshot();
    if span.generation == generation {
        if span.rendered_frames > 0 && span.sample_rate > 0 && !span.reference_lost {
            return (
                span.rendered_frames.saturating_mul(16000) / u64::from(span.sample_rate),
                DeliveryEvidenceGrade::RenderedPcm,
            );
        }
        if span.pipe_samples > 0 {
            return (0, DeliveryEvidenceGrade::PipeBuffered);
        }
    }
    (0, DeliveryEvidenceGrade::HeadlessSilent)
}

impl VoiceOrchestrator {
    pub fn build(cfg: IsrConfig) -> Result<(Self, AppState), String> {
        Self::build_inner(cfg, true)
    }

    /// Build an isolated, zero-audio, zero-network headless orchestrator for automated CI TUI tests.
    #[cfg(test)]
    pub fn build_headless_for_test(
        data_dir: std::path::PathBuf,
    ) -> Result<(Self, AppState), String> {
        let cfg = IsrConfig {
            jsr_model_dir: None,
            xsr_model_dir: None,
            data_dir,
            no_audio: true,
            wav_input: None,
            fast_backend: FastBackend::Mock,
            teacher_provider: isr_core::TeacherProvider::Mock,
            allow_cloud: false,
            dump_interrupt_wavs: false,
            ws_bridge: None,
            ..Default::default()
        };
        Self::build_inner(cfg, false)
    }

    #[cfg(test)]
    pub fn runtime_handle(&self) -> Option<&RuntimeHandle> {
        self.runtime.as_ref()
    }

    fn build_inner(cfg: IsrConfig, start_external_io: bool) -> Result<(Self, AppState), String> {
        cfg.validate_audio_route()?;
        let ref_ring = Arc::new(RefEnergyRing::new());
        let ref_pcm = Arc::new(RefPcmRing::new());
        let mut active_jsr_version: Option<String> = None;
        let asr = match &cfg.jsr_model_dir {
            Some(dir) => match AsrModelDir::resolve(dir).and_then(|md| {
                let ver = crate::doctor::detect_active_jsr_version(&md);
                AsrStreamer::load(&md, cfg.asr_threads, cfg.hangover_ms).map(|s| (s, ver))
            }) {
                Ok((s, ver)) => {
                    active_jsr_version = Some(ver);
                    Some(s)
                }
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

        let mut active_xsr_version: Option<String> = None;
        let xsr_engine = match &cfg.xsr_model_dir {
            Some(dir) => match TtsWorker::load_engine(dir) {
                Ok(eng) => {
                    active_xsr_version = Some(crate::doctor::detect_active_xsr_version(
                        dir,
                        Some(&eng.model.arch),
                    ));
                    Some(eng)
                }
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
        let tts_sr = xsr_engine
            .as_ref()
            .map(|e| e.sample_rate())
            .unwrap_or(SAMPLE_RATE);
        let xsr_schema = xsr_engine.as_ref().map(|e| e.model.arch.schema.clone());
        let xsr_loaded_sr = xsr_engine.as_ref().map(|e| e.sample_rate());
        let xsr_vocoder_tag = xsr_engine
            .as_ref()
            .and_then(|e| crate::doctor::detect_xsr_vocoder_tag(&e.model.arch));
        let mut barge_in =
            BargeInDetector::new(cfg.barge_in_mode, cfg.soft_duck_ms, cfg.hard_interrupt_ms);
        let (capture, sink) = if cfg.apple_voice_processing {
            barge_in.enable_voice_processing();
            AudioSink::open_voice_processed(tts_sr, Arc::clone(&ref_ring), Arc::clone(&ref_pcm))?
        } else {
            let capture = AudioCapture::open(
                cfg.wav_input.as_deref(),
                cfg.mic_device.as_deref(),
                cfg.no_audio,
                true,
            )?;
            let sink = AudioSink::open_with_rate(
                cfg.no_audio,
                tts_sr,
                Arc::clone(&ref_ring),
                Arc::clone(&ref_pcm),
            );
            (capture, sink)
        };
        let sink = Arc::new(sink);
        let tts = xsr_engine.map(|eng| TtsWorker::spawn_with_engine(eng, Arc::clone(&sink)));

        let schedule = ChunkSchedule::parse(&cfg.chunk_schedule)
            .unwrap_or_else(|_| ChunkSchedule::adaptive_default());
        let fast_llm = FastLlmClient::from_config(&cfg);
        let teacher_client = TeacherClient::from_config(&cfg);
        let ds_store = DatasetStore::open(&cfg.data_dir)?;
        let teacher_worker = TeacherWorker::spawn(ds_store.clone(), teacher_client.clone());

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
        let ws_bridge = match &cfg.ws_bridge {
            Some(addr) => Some(WsBridge::spawn(addr)?),
            None => None,
        };
        app.memory_facts.clear();
        app.zen_mode = cfg.zen_mode;
        app.abliterated = cfg.abliterated;
        app.ws_transport = cfg.fast_backend == FastBackend::WebSocket;
        app.ws_bridge_addr = ws_bridge.as_ref().map(|b| b.bind_addr().to_owned());
        app.sleep_gate_enabled = sleep_gate.is_enabled();
        app.wake_word = cfg.wake_word.clone();
        app.chimes_enabled = cfg.chimes_enabled;
        app.apple_voice_processing = cfg.apple_voice_processing;
        app.tts_speed = cfg.tts_speed;
        if let Some(ver) = active_jsr_version {
            app.jsr_version = ver;
        }
        if let Some(ver) = active_xsr_version {
            app.xsr_version = ver;
        }
        app.xsr_schema = xsr_schema;
        app.xsr_sample_rate_hz = xsr_loaded_sr;
        app.xsr_vocoder_tag = xsr_vocoder_tag;
        if sleep_gate.state() == SleepState::Dormant {
            app.state = TurnState::Dormant;
        }

        let session_id = Uuid::new_v4().to_string();
        let mut layered_cfg = if std::path::Path::new("isr.toml").is_file() {
            isr_config::LayeredConfig::load_file(std::path::Path::new("isr.toml"))?
        } else {
            isr_config::LayeredConfig::default()
        };
        layered_cfg.paths.data_dir = cfg.data_dir.display().to_string();
        let active = &layered_cfg.persona.active;
        if active.is_empty()
            || !active
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        {
            return Err("Invalid persona identifier".into());
        }
        let path =
            std::path::Path::new(&layered_cfg.paths.personas_dir).join(format!("{active}.toml"));
        let persona = if active == "jarvis"
            && layered_cfg.paths.personas_dir == "personas"
            && !path.try_exists().map_err(|e| e.to_string())?
        {
            PersonaConfig::default()
        } else {
            isr_config::load_persona(&path)?.0
        };

        let deliberate =
            if let Some(spec) = layered_cfg.providers.get(&layered_cfg.roles.deliberate) {
                if spec.kind == "openai_compat"
                    && matches!(
                        spec.locality,
                        isr_config::ProviderLocality::Loopback | isr_config::ProviderLocality::Lan
                    )
                {
                    let url = spec.url.as_deref().ok_or("missing deliberate URL")?;
                    isr_runtime::local_endpoint(url)?;
                    let mut local = cfg.clone();
                    local.teacher_provider = isr_core::TeacherProvider::OpenAiCompat;
                    local.teacher_url = Some(url.into());
                    local.teacher_model = spec.model.clone();
                    // An unkeyed local endpoint must never inherit a cloud credential.
                    local.teacher_api_key = Some(
                        spec.key
                            .as_deref()
                            .map(isr_config::resolve_secret_ref)
                            .transpose()?
                            .unwrap_or_default(),
                    );
                    Some(TeacherClient::from_config(&local))
                } else {
                    None
                }
            } else {
                None
            };
        let (pending_mcp_tx, pending_mcp_rx) = mpsc::channel(32);

        let mut orch = Self {
            cfg,
            session_id,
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
            duplex: Default::default(),
            asr,
            tts,
            schedule,
            fast_llm,
            deliberate,
            ds_store,
            training_loader: Default::default(),
            commands: Default::default(),
            training_asr: None,
            unrecorded_turns: Default::default(),
            teacher_worker,
            history: Vec::new(),
            active: None,
            escalation_rx: None,
            eof_flushed: false,
            last_playback_active_at: None,
            recent_ai_spoken: None,
            interrupt_log: None,
            ws_bridge,
            runtime: None,
            tape_retry: None,
            voice_rx: None,
            mcp_hub: McpClientHub::new(),
            pending_mcp_tx,
            pending_mcp_rx,
            last_hub_sync: Instant::now(),
            last_power_publish: Instant::now(),
            edit_gate: Default::default(),
            edit_nonce: String::new(),
            private_mode: app.private_mode,
            last_dropped_chunks: 0,
        };
        if start_external_io
            && (orch.cfg.data_dir == isr_core::config::default_data_dir()
                || std::env::var_os("ISR_COMMAND_SET").is_some())
        {
            app.commands.open_store();
        }
        orch.start_tape(
            tape_start::Startup {
                config: layered_cfg,
                persona,
                external_io: start_external_io,
            },
            &mut app,
        );
        Ok((orch, app))
    }

    fn set_capture_mute(&mut self, muted: bool) {
        if self.cfg.apple_voice_processing && muted != self.capture.is_muted() {
            self.barge_in.reset_turn();
            self.duplex = Default::default();
        }
        self.capture.set_muted(muted);
    }

    pub fn toggle_mute(&mut self, app: &mut AppState) {
        let next = !self.capture.is_muted();
        self.reset_command_audio(app);
        self.set_capture_mute(next);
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

    fn sync_privacy(&mut self, enabled: bool, app: &mut AppState) {
        app.private_mode = enabled;
        if enabled == self.private_mode {
            return;
        }
        self.private_mode = enabled;
        self.cancel_command(app);
        app.commands.mode = CommandMode::Browse;
        app.commands.outcome.clear();
        self.commands.tracker.reset();
        app.commands.preview.clear();
        // Never complete a private utterance into a public ASR clip after a toggle.
        if let Some(asr) = self.asr.as_mut() {
            asr.reset_active();
        }
        if let Some(act) = &self.active {
            self.unrecorded_turns.insert(act.turn_id.clone());
        }
        self.history.clear();
        app.live_partial.clear();
        self.training_loader.invalidate();
        app.training.rows.clear();
        app.training.follow();
    }

    pub fn toggle_private_mode(&mut self, app: &mut AppState) {
        self.sync_privacy(!self.private_mode, app);
        if let Some(rt) = &self.runtime {
            let _ = rt.set_private_mode(self.private_mode, "tui_key");
        }
        app.status_toast = Some(
            if self.private_mode {
                "Private mode ON (zero-leak Tape; excluded from critics & Forge)"
            } else {
                "Private mode OFF (normal Tape capture)"
            }
            .into(),
        );
    }

    pub fn undo_last(&mut self, app: &mut AppState) {
        if let Some(rt) = &self.runtime {
            match rt.undo_last("tui_key") {
                Ok(rec) => {
                    if let Some(card) = rec.ui_card {
                        app.push_action_card(card);
                    }
                    app.state_rev = rec.state_rev;
                    if let Ok(solved) = rt.solved_theme() {
                        app.apply_solved_theme(solved);
                    }
                    app.status_toast = Some(rec.spoken_summary);
                }
                Err(e) => {
                    app.status_toast = Some(format!("Undo: {e}"));
                }
            }
        }
    }

    pub fn redo_last(&mut self, app: &mut AppState) {
        if let Some(rt) = &self.runtime {
            match rt.redo_last("tui_key") {
                Ok(rec) => {
                    app.state_rev = rec.state_rev;
                    if let Ok(solved) = rt.solved_theme() {
                        app.apply_solved_theme(solved);
                    }
                    app.status_toast = Some(rec.spoken_summary);
                }
                Err(e) => {
                    app.status_toast = Some(format!("Redo: {e}"));
                }
            }
        }
    }

    pub fn toggle_light_dark(&mut self, app: &mut AppState) {
        let next_mode = if app.solved_theme.resolved_polarity == isr_theme::ResolvedPolarity::Dark {
            "light"
        } else {
            "dark"
        };
        self.apply_theme_mode(next_mode, app);
    }

    pub fn apply_theme_mode(&mut self, mode: &str, app: &mut AppState) {
        if let Some(rt) = &self.runtime {
            match rt.execute_action(
                "ui.mode",
                serde_json::json!({ "mode": mode }),
                "tui_key",
                Some(1),
                true,
                None,
            ) {
                Ok(rec) => {
                    if let Some(card) = rec.ui_card {
                        app.push_action_card(card);
                    }
                    app.state_rev = rec.state_rev;
                    if let Ok(solved) = rt.solved_theme() {
                        app.apply_solved_theme(solved);
                    }
                    app.status_toast = Some(rec.spoken_summary);
                }
                Err(e) => app.status_toast = Some(format!("Theme error: {e}")),
            }
        } else if let Ok(pol) = isr_theme::Polarity::parse(mode) {
            let solved = app.theme.solve(Some(pol));
            app.apply_solved_theme(solved);
            app.status_toast = Some(format!("Mode: {mode}"));
        }
    }

    pub fn apply_theme_preset(&mut self, preset: &str, app: &mut AppState) {
        if let Some(rt) = &self.runtime {
            match rt.execute_action(
                "ui.theme.preset",
                serde_json::json!({ "preset": preset }),
                "tui_key",
                Some(1),
                true,
                None,
            ) {
                Ok(rec) => {
                    if let Some(card) = rec.ui_card {
                        app.push_action_card(card);
                    }
                    app.state_rev = rec.state_rev;
                    if let Ok(solved) = rt.solved_theme() {
                        app.apply_solved_theme(solved);
                    }
                    app.status_toast = Some(rec.spoken_summary);
                }
                Err(e) => app.status_toast = Some(format!("Theme error: {e}")),
            }
        } else if let Ok(tk) = crate::tui::theme::ThemeKind::parse(preset) {
            app.apply_solved_theme(tk.solve(None));
            app.status_toast = Some(format!("Theme: {}", tk.name()));
        }
    }

    pub fn resolve_first_approval(&mut self, approve: bool, app: &mut AppState) {
        let Some(first) = app.pending_approvals.first().cloned() else {
            return;
        };
        let mut to_speak: Option<String> = None;
        if let Some(rt) = &self.runtime {
            if approve && first.id.starts_with("plugin_") {
                if app.command_palette_open || app.displayed_plugin.as_ref() != Some(&first.id) {
                    app.status_toast =
                        Some("Review the complete owner action before approving.".into());
                    return;
                }
                app.displayed_plugin = None;
                // Reserve before consuming consent. Both running calls and queued replies
                // count toward the same limit, without blocking an audio tick.
                let Ok(slot) = self.pending_mcp_tx.clone().try_reserve_owned() else {
                    app.status_toast = Some("Tool queue busy. Approval still pending.".into());
                    return;
                };
                match rt.confirm_plugin_from_tui(&first.id) {
                    Ok(dispatch) => {
                        let hub = self.mcp_hub.clone();
                        let runtime = rt.clone();
                        let generation = self.sink.begin_turn();
                        tokio::spawn(async move {
                            let t = Instant::now();
                            let res = hub.call_namespaced_async(&runtime, dispatch, 4000).await;
                            slot.send((
                                first.turn_id.unwrap_or_default(),
                                first.tool_name,
                                generation,
                                res,
                                t.elapsed().as_secs_f64() * 1000.,
                            ));
                        });
                    }
                    Err(e) => app.status_toast = Some(format!("Approval refused: {e}")),
                }
            } else {
                match rt.resolve_approval(&first.id, approve, "tui_2ch") {
                    Ok(rec) => {
                        if let Some(card) = rec.ui_card {
                            app.push_action_card(card);
                        }
                        app.state_rev = rec.state_rev;
                        app.status_toast = Some(rec.spoken_summary.clone());
                        if !rec.spoken_summary.is_empty() {
                            to_speak = Some(rec.spoken_summary);
                        }
                    }
                    Err(e) => app.status_toast = Some(format!("Approval error: {e}")),
                }
            }
            if let Ok(list) = rt.list_pending_approvals() {
                app.pending_approvals = list;
            }
        }
        if let Some(text) = to_speak {
            self.speak_direct(&text, app);
        }
    }

    fn speak_direct(&mut self, text: &str, app: &mut AppState) {
        let clean = text.trim();
        if clean.is_empty() {
            return;
        }
        let gen = self
            .sink
            .begin_render(isr_audio::RenderSource::Direct, None);
        if let Some(tts) = &self.tts {
            self.recent_ai_spoken = None;
            tts.start_turn(
                format!("direct_{gen}"),
                gen,
                self.cfg.speaker_id,
                self.cfg.tts_speed,
                self.schedule.clone(),
                self.cfg.trim_leading_silence,
            );
            tts.push_text(gen, clean.to_owned());
            tts.finish_segment(gen);
        }
        app.state = TurnState::Speaking;
    }

    pub fn set_selected_turn_override(&mut self, train_worthy: bool, app: &mut AppState) {
        let training = app.training_visible();
        let id = if training {
            app.training
                .current()
                .filter(|r| !r.active && app.training.error.is_none())
                .map(|r| r.turn_id.clone())
        } else {
            app.inspected_turn().map(|t| t.turn_id.clone())
        };
        let Some(turn_id) = id else {
            return;
        };
        if self.runtime.is_none()
            || self.private_mode
            || app.private_mode
            || self.unrecorded_turns.contains(&turn_id)
        {
            return;
        }
        // The Training tab binds an explicit accept to the displayed offline proposal.
        // A background review by itself never supplies a human label.
        let target = app
            .training
            .current()
            .filter(|r| training && train_worthy && r.offline_proposal && !r.target.is_empty())
            .map(|r| r.target.clone());
        let save = || -> Result<(), String> {
            if let Some(rt) = &self.runtime {
                if training {
                    crate::training::reviewable(rt.tape(), &turn_id)?;
                } else if rt.tape().is_private_mode()? || rt.tape().is_tombstoned(&turn_id)? {
                    return Err("Turn unavailable".into());
                }
                let decision = if train_worthy {
                    "accepted"
                } else {
                    "discarded"
                };
                rt.record_human_label(&turn_id, decision, target.clone(), None, "tui_key")?;
            } else if training {
                return Err("Tape is unavailable".into());
            }
            self.ds_store
                .append(&isr_core::DatasetEntry::HumanOverride {
                    turn_id: turn_id.clone(),
                    train_worthy,
                    edited_ideal_response: target.clone(),
                })
                .map_err(|e| format!("Dataset label failed to save: {e}"))
        };
        self.training_loader.invalidate();
        if let Err(e) = save() {
            app.last_error = Some(e);
            return;
        }
        if training {
            app.training.selected = Some(turn_id.clone());
            if let Some(t) = app.turns.iter_mut().find(|t| t.turn_id == turn_id) {
                t.human_override = Some(train_worthy);
            }
        } else {
            app.apply_human_override(train_worthy);
        }
        if let Some(row) = app.training.rows.iter_mut().find(|r| r.turn_id == turn_id) {
            row.label = Some(train_worthy);
        }
        app.status_toast = Some(
            if train_worthy {
                "Marked turn TRAIN-WORTHY"
            } else {
                "Marked turn SKIP for training"
            }
            .into(),
        );
    }

    pub fn export_dataset_now(&self, app: &mut AppState) {
        let out_dir = self.cfg.data_dir.join("exports");
        let Some(rt) = &self.runtime else {
            app.last_error = Some("Tape unavailable for export".into());
            return;
        };
        match crate::training::export_dataset(rt.tape(), &self.ds_store, &out_dir) {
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

    /// Live-toggle between the standard (safety-enabled) and abliterated (safety-removed) fast model.
    pub fn toggle_abliterated(&mut self, app: &mut AppState) {
        self.set_abliterated(!self.cfg.abliterated, app);
    }

    pub fn set_abliterated(&mut self, enabled: bool, app: &mut AppState) {
        self.cfg.abliterated = enabled;
        let next_model = self.cfg.active_fast_model();
        self.fast_llm.set_model(next_model.clone());
        app.abliterated = self.cfg.abliterated;
        app.fast_model_label = next_model.clone();
        if self.cfg.chimes_enabled {
            self.play_chime(ChimeKind::Wake);
        }
        app.status_toast = Some(
            if self.cfg.abliterated {
                "Model: ABLITERATED (safeties OFF)"
            } else {
                "Model: STANDARD (safeties ON)"
            }
            .into(),
        );
        if let Some(ws) = &self.ws_bridge {
            ws.emit(serde_json::json!({
                "type": "abliterated",
                "abliterated": self.cfg.abliterated,
                "model": next_model,
            }));
        }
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
        self.reset_command_audio(app);
        app.commands.mode = CommandMode::Browse;
        app.commands.outcome.clear();
        self.edit_gate.clear();
        if let Some(rt) = &self.runtime {
            rt.suspend_editor();
        }
        self.history.clear();
        self.session_id = Uuid::new_v4().to_string();
        if let Some(log) = self.interrupt_log.as_mut() {
            log.set_session_id(self.session_id.clone());
        }
        app.turns.clear();
        app.selected_turn = None;
        app.live_partial.clear();
        app.status_toast = Some("Started fresh session (memory & dataset preserved)".into());
    }

    fn play_chime(&self, kind: ChimeKind) {
        if self.cfg.chimes_enabled && !self.cfg.no_audio && !self.sink.is_playing() {
            let sr = self.sink.input_sample_rate();
            self.sink.push_chime(synthesize_chime_at_rate(kind, sr));
            if let Some(rt) = &self.runtime {
                let label = match kind {
                    ChimeKind::Wake => "wake",
                    ChimeKind::Interrupt => "interrupt",
                    ChimeKind::Escalate => "escalate",
                };
                let _ = rt.record_earcon(self.active.as_ref().map(|a| a.turn_id.as_str()), label);
            }
        }
    }

    pub fn trigger_manual_interrupt(&mut self, app: &mut AppState) {
        self.cancel_command(app);
        if self.active.is_some() || self.sink.is_playing() {
            let preroll = self.barge_in.trigger_hard_interrupt();
            self.execute_hard_interrupt(
                preroll,
                InterruptEventKind::HardInterruptManual,
                None,
                app,
            );
            app.status_toast = Some("Interrupted".into());
        }
    }

    pub fn submit_typed_text(&mut self, text: String, app: &mut AppState) {
        self.submit_text(text, app, true);
    }

    fn submit_text(&mut self, text: String, app: &mut AppState, local_console: bool) {
        let clean = text.trim().to_owned();
        if clean.is_empty() {
            return;
        }
        if self.active.is_some() || self.sink.is_playing() {
            let _ = self.barge_in.trigger_hard_interrupt();
            self.execute_hard_interrupt(
                Vec::new(),
                InterruptEventKind::HardInterruptTyped,
                None,
                app,
            );
        }
        self.cancel_command(app);
        self.reset_command_audio(app);
        if local_console && self.route_local(&clean, None, app) {
            return;
        }
        let turn_id = Uuid::new_v4().to_string();
        self.start_fast_turn(turn_id, clean, 0.0, None, Instant::now(), app);
    }

    /// Non-blocking single tick called at ~50–60 Hz from the TUI event loop.
    pub fn tick(&mut self, app: &mut AppState) {
        // 0. Poll live inbound WebSocket pipe commands (--ws-bridge) & RuntimeHub live voice bridge
        self.poll_tape_start(app);
        self.poll_ws_bridge(app);
        self.poll_runtime_hub(app);
        self.sync_privacy(app.private_mode, app);

        // 1. Poll audio capture + barge-in + JSR streaming ASR
        let pending_model = app.commands.busy();
        app.commands.tick();
        if pending_model && !app.commands.busy() {
            self.commands.tracker.model_changed();
        }
        self.poll_audio_and_asr(app);
        self.poll_commands(app);

        // 2. Poll Fast LLM streaming token deltas -> push directly to XSR
        self.poll_fast_llm(app);

        // 3. Poll escalated deep-model answers if any
        self.poll_escalation(app);

        // 4. Poll XSR TTS events & check natural end-of-playback completion
        self.poll_tts_and_completion(app);

        if self.edit_gate.expired() {
            app.status_toast = Some("Dictation expired. Please repeat or type.".into());
        }
        // 5. Poll async JSR commit refinements
        if let Some(asr) = &self.asr {
            while let Some(refinement) = asr.poll_commit_refinement() {
                if let Some(ok) = self.edit_gate.resolve(
                    &self.session_id,
                    &refinement.turn_id,
                    self.sink.current_gen(),
                    &refinement.commit_text,
                ) {
                    if ok {
                        if let Some(rt) = &self.runtime {
                            app.status_toast = rt
                                .confirmed_dictation(&self.edit_nonce, &refinement.commit_text)
                                .unwrap_or_else(Some);
                            app.editor = rt.editor_view();
                        }
                    } else {
                        app.status_toast = Some("Dictation changed. Please repeat or type.".into())
                    }
                    continue;
                }
                // Wake-rejected and playback-only candidates never entered a real turn.
                if !app.turns.iter().any(|t| t.turn_id == refinement.turn_id) {
                    continue;
                }
                if self.private_mode || self.unrecorded_turns.contains(&refinement.turn_id) {
                    continue;
                }
                if let Some(rt) = &self.runtime {
                    let words: Vec<TapeWordConfidence> = refinement
                        .words
                        .iter()
                        .cloned()
                        .map(TapeWordConfidence::from)
                        .collect();
                    let _ = rt.tape().append(
                        self.session_id.clone(),
                        self.session_id.clone(),
                        Some(refinement.turn_id.clone()),
                        self.sink.current_gen(),
                        "live-asr-commit",
                        "isr-asr",
                        TapePayload::AsrCommit {
                            text: refinement.commit_text.clone(),
                            words,
                            commit_ms: refinement.latency_ms,
                        },
                    );
                }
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
                    if self.cfg.auto_memory_update && !self.private_mode {
                        if let Some(rt) = &self.runtime {
                            for fact in &rev.memory_updates {
                                let _ = rt.propose_memory(fact, "teacher", &rev.turn_id, false);
                            }
                        }
                    }
                    self.training_loader.invalidate();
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
        if self.last_power_publish.elapsed() >= Duration::from_millis(500) {
            if let Some(rt) = &self.runtime {
                let p = app.power;
                let _ =
                    rt.publish_process_sample(p.cpu_pct, p.rss_mb, p.sleep_duty_pct, p.wake_count);
            }
            self.last_power_publish = Instant::now();
        }
        self.poll_training(app);
    }

    pub fn start_training_asr(&mut self, app: &mut AppState) {
        if self.runtime.is_none()
            || self.private_mode
            || app.private_mode
            || self.training_asr.is_some()
            || app.training.queue.running()
            || !app.training_visible()
        {
            return;
        }
        let root = self.cfg.data_dir.clone();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let started = std::thread::Builder::new()
            .name("training-asr".into())
            .spawn(move || {
                // A separate process keeps model startup and teardown independent
                // of the live Tokio runtime. It owns no mic or Tape writer lease.
                let result = std::env::current_exe().and_then(|exe| {
                    std::process::Command::new(exe)
                        .arg("training-asr")
                        .arg("--data-dir")
                        .arg(root)
                        .stdin(std::process::Stdio::null())
                        .output()
                });
                let message = match result {
                    Ok(out) if out.status.success() => match serde_json::from_slice::<
                        crate::training::offline::Summary,
                    >(&out.stdout)
                    {
                        Ok(s) => format!(
                            "Whisper large-v3 · {} new · {} already done · {} skipped",
                            s.decoded, s.cached, s.skipped
                        ),
                        Err(_) => "Whisper finished. Refreshing records.".to_owned(),
                    },
                    Ok(out) => format!(
                        "Offline ASR · {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ),
                    Err(e) => format!("Offline ASR failed · {e}"),
                };
                let _ = tx.send(message);
            });
        if let Err(e) = started {
            app.last_error = Some(e.to_string());
            return;
        }
        self.training_asr = Some(rx);
        app.training.batch_status =
            Some("Whisper large-v3 · checking weights and transcribing pending clips…".into());
    }

    fn poll_training(&mut self, app: &mut AppState) {
        if let Some(rx) = self.training_asr.as_mut() {
            use tokio::sync::oneshot::error::TryRecvError;
            let done = match rx.try_recv() {
                Ok(message) => Some(message),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Closed) => Some("Offline ASR stopped".into()),
            };
            if let Some(message) = done {
                self.training_asr = None;
                app.training.batch_status = Some(message);
                self.training_loader.invalidate();
            }
        }
        if self.private_mode || app.private_mode {
            self.training_loader.invalidate();
            app.training.rows.clear();
            app.training.queue = Default::default();
            app.training.batch_status = None;
            app.training.follow();
            return;
        }
        if !app.training_visible() {
            return;
        }
        let Some(rt) = &self.runtime else {
            return;
        };
        self.training_loader
            .tick(&mut app.training, rt.tape(), &self.ds_store);
        if let Some(active) = &self.active {
            if let Some(row) = app
                .training
                .rows
                .iter_mut()
                .find(|r| r.turn_id == active.turn_id && r.active)
            {
                row.generated.clone_from(&active.full_response);
                row.status = if active.speaking_started_at.is_some() {
                    row.latency_ms = Some(active.latencies.e2e_speech_to_audio_ms);
                    "Speaking"
                } else {
                    "Thinking"
                }
                .into();
            }
        }
    }

    fn poll_audio_and_asr(&mut self, app: &mut AppState) {
        // Record explicit `mic.gap` on The Tape whenever capture dropped chunks due to backpressure.
        let cur_drops = self.capture.dropped_chunks();
        if cur_drops > self.last_dropped_chunks {
            self.commands.tracker.reset();
            if let CommandMode::Practice(rec) = &mut app.commands.mode {
                rec.clear_take();
                rec.message = "Audio gap. Repeat this take.".into();
            }
            let delta = cur_drops - self.last_dropped_chunks;
            self.last_dropped_chunks = cur_drops;
            if self.cfg.apple_voice_processing {
                self.barge_in.reset_turn();
                self.duplex = Default::default();
            }
            if let Some(rt) = &self.runtime {
                let sample = self.capture.sample_cursor();
                let _ = rt.tape().append(
                    self.session_id.clone(),
                    self.session_id.clone(),
                    self.active.as_ref().map(|a| a.turn_id.clone()),
                    self.sink.current_gen(),
                    "audio-in",
                    "isr-audio",
                    TapePayload::MicGap {
                        mic_sample_start: sample,
                        mic_sample_end: sample + delta * (isr_audio::PACKET_SAMPLES as u64),
                        dropped_chunks: delta,
                        reason: "capture_channel_full".into(),
                    },
                );
            }
        }

        // D2: Drain all queued capture packets per tick (never cap at 6 packets/tick while Dormant).
        loop {
            match self.capture.poll() {
                Ok(isr_audio::capture::CapturePoll::Packet(pkt)) => {
                    app.push_mic_level(pkt.peak);

                    let sink_playing = self.sink.is_playing();
                    if sink_playing {
                        self.last_playback_active_at = Some(Instant::now());
                    }
                    let tts_synth_done = self
                        .active
                        .as_ref()
                        .map(|a| a.tts_synth_done)
                        .unwrap_or(true);
                    let turn_active = self.active.is_some();
                    // Always drain the diagnostic tap, even when the device owns AEC.
                    let open_speaker_mode = matches!(
                        self.barge_in.mode(),
                        BargeInMode::Auto | BargeInMode::Strict
                    );
                    let ref_pop = self
                        .ref_pcm
                        .pop_aligned_with_stats(pkt.pcm.len(), &mut self.far_end_buf);
                    let processed = self.cfg.apple_voice_processing && open_speaker_mode;
                    let reference_ok = ref_pop.zero_padded == 0
                        && ref_pop.dropped_overflow == 0
                        && !self.sink.render_snapshot().reference_lost;
                    let barge_in_armed = if self.cfg.apple_voice_processing {
                        !self.capture.is_muted()
                            && reference_ok
                            && self.capture.dropped_chunks() == self.last_dropped_chunks
                            && self.sink.voice_render_active(pkt.voice_render)
                    } else {
                        sink_playing && self.sink.turn_samples_played() > 0
                    };
                    let (clean_pcm, aec_stats) = if self.cfg.apple_voice_processing {
                        // VoiceProcessingIO returns the processed signal. A second
                        // adaptive filter would distort the calibrated features.
                        (
                            std::borrow::Cow::Borrowed(pkt.pcm.as_slice()),
                            AecStats {
                                mic_rms: pkt.rms,
                                clean_rms: pkt.rms,
                                far_rms: isr_audio::measure_pcm_levels(&self.far_end_buf).0,
                                ..Default::default()
                            },
                        )
                    } else {
                        let (pcm, stats) =
                            self.aec
                                .process_block(&pkt.pcm, &self.far_end_buf, open_speaker_mode);
                        (std::borrow::Cow::Owned(pcm), stats)
                    };
                    app.aec_stats = aec_stats;

                    // Only discount `eff_ref_rms` by AEC ERLE once delay is genuinely locked & converged.
                    let aec_converged = aec_stats.active
                        && aec_stats.delay_locked
                        && aec_stats.adapted_frames >= 8
                        && aec_stats.erle_db >= 3.0;
                    let erle_scale = if aec_converged {
                        10.0f32.powf(-aec_stats.erle_db.min(18.0) / 20.0)
                    } else {
                        1.0
                    };
                    let raw_ref_rms = self.ref_ring.recent_echo_rms();
                    let live_ref_rms = self.ref_ring.current_echo_rms();
                    let eff_ref_rms = raw_ref_rms * erle_scale;
                    let eff_live_ref_rms = live_ref_rms * erle_scale;
                    // On open speakers (including PushToTalk / manual-interrupt mode), guard 260 ms
                    // of post-playback room reverb tail so dying speaker echo doesn't trigger a ghost turn.
                    let speaker_echo_guard = self.barge_in.mode() != BargeInMode::Headphones;
                    let in_echo_tail = speaker_echo_guard
                        && self
                            .last_playback_active_at
                            .is_some_and(|t| t.elapsed() < Duration::from_millis(260));

                    // Isolate practice and keyboard editing before ASR, logging,
                    // interruption scoring, sleep gates and conversation routing.
                    if app.commands.modal() {
                        if let CommandMode::Practice(rec) = &mut app.commands.mode {
                            if app.commands.practice_visible
                                && app.show_inspector
                                && !app.zen_mode
                                && app.inspector_tab == crate::tui::app::InspectorTab::Commands
                                && !app.private_mode
                                && !self.private_mode
                                && !app.muted
                                && !self.capture.is_muted()
                                && !app.safety_read_only
                                && !sink_playing
                                && !turn_active
                                && !in_echo_tail
                                && app.pending_approvals.is_empty()
                            {
                                rec.push(&clean_pcm, app.commands.goal);
                            } else {
                                rec.clear_take();
                            }
                        }
                        continue;
                    }
                    let frame = isr_floor::DuplexFrame {
                        sample: pkt.sample_offset,
                        rendering: sink_playing,
                        tail: in_echo_tail,
                        reference_ok,
                        ..Default::default()
                    };
                    let (sig, btel, duplex) = if processed {
                        processed_packet(
                            &mut self.barge_in,
                            &mut self.duplex,
                            frame,
                            &clean_pcm,
                            raw_ref_rms,
                            pkt.voice_render.filter(|_| barge_in_armed),
                        )
                    } else {
                        let (sig, btel) = self.barge_in.process_packet_with_context(
                            &clean_pcm,
                            pkt.rms,
                            eff_ref_rms,
                            eff_live_ref_rms,
                            aec_stats.echo_gain_est,
                            barge_in_armed,
                        );
                        let duplex = self.duplex.observe(isr_floor::DuplexFrame {
                            independent: btel.speech_active
                                && (!open_speaker_mode || aec_stats.double_talk),
                            directed: btel.consec_speech_frames >= 3,
                            ..frame
                        });
                        (sig, btel, duplex)
                    };
                    app.barge_telemetry = btel;

                    let played_samples = self.sink.turn_samples_played();
                    let turn_played_ms =
                        (played_samples * 1000) / u64::from(self.sink.input_sample_rate());
                    let sink_gain = self.sink.current_gain();
                    if let Some(log) = self.interrupt_log.as_mut() {
                        log.record_packet(&PacketObservation {
                            raw_mic_pcm: &pkt.pcm,
                            far_end_pcm: &self.far_end_buf,
                            clean_mic_pcm: &clean_pcm,
                            raw_mic_rms: pkt.rms,
                            raw_mic_peak: pkt.peak,
                            raw_ref_rms,
                            eff_ref_rms,
                            aec_stats,
                            ref_pop,
                            barge_tel: btel,
                            assistant_speaking: barge_in_armed,
                            sink_playing,
                            tts_synth_done,
                            sink_gain,
                            turn_played_ms,
                        });
                    }

                    match sig {
                        BargeInSignal::SoftDuck if duplex.duck => {
                            self.log_barge_transition(
                                InterruptEventKind::SoftDuck,
                                app.state,
                                barge_in_armed,
                                sink_playing,
                                sink_gain,
                                played_samples,
                                btel.preroll_samples,
                                None,
                            );
                            // Drop speaker by -20 dB (10% gain) to physically separate external
                            // human speech from room echo during the Duck-and-Verify probe.
                            self.sink.set_gain(0.10);
                            if let Some(rt) = &self.runtime {
                                let _ = rt.record_tts_duck(
                                    self.active.as_ref().map(|a| a.turn_id.as_str()),
                                    0.10,
                                    "soft_duck",
                                );
                            }
                            app.state = TurnState::SoftDucking;
                        }
                        BargeInSignal::FalseAlarmResume => {
                            self.log_barge_transition(
                                InterruptEventKind::FalseAlarmResume,
                                app.state,
                                barge_in_armed,
                                sink_playing,
                                sink_gain,
                                played_samples,
                                btel.preroll_samples,
                                None,
                            );
                            self.sink.set_gain(1.0);
                            if let Some(rt) = &self.runtime {
                                let _ = rt.record_tts_duck(
                                    self.active.as_ref().map(|a| a.turn_id.as_str()),
                                    1.0,
                                    "false_alarm_resume",
                                );
                            }
                            if self.active.is_some() {
                                app.state = TurnState::Speaking;
                            }
                        }
                        BargeInSignal::HardInterrupt { preroll_pcm }
                            if duplex.can_interrupt
                                && (!self.cfg.apple_voice_processing
                                    || (self.capture.dropped_chunks()
                                        == self.last_dropped_chunks
                                        && self.sink.voice_render_active(pkt.voice_render))) =>
                        {
                            self.execute_hard_interrupt(
                                preroll_pcm,
                                InterruptEventKind::HardInterruptVad,
                                None,
                                app,
                            );
                            continue;
                        }
                        BargeInSignal::HardInterrupt { .. } if processed => {}
                        BargeInSignal::HardInterrupt { .. } => {
                            self.sink.set_gain(1.0);
                            app.state = TurnState::Speaking;
                        }
                        BargeInSignal::SoftDuck | BargeInSignal::None => {}
                    }

                    // Only feed JSR live ASR when idle (not thinking/speaking), not muted, and clear of echo tail.
                    if duplex.can_recognize
                        && !turn_active
                        && !sink_playing
                        && !in_echo_tail
                        && !self.capture.is_muted()
                    {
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
                                self.commands.tracker.reset();
                                app.commands.preview.clear();
                                if let Some(asr) = self.asr.as_mut() {
                                    asr.reset_active();
                                }
                                app.live_partial.clear();
                                if !app.muted && self.active.is_none() {
                                    app.state = TurnState::Dormant;
                                }
                            }
                        }
                    } else if duplex.can_interrupt
                        && !self.capture.is_muted()
                        && app.state == TurnState::SoftDucking
                        && self.barge_in.is_past_duck_settle()
                    {
                        // Optional echo-filtered ASR confirmation ONLY after the -20 dB speaker
                        // duck has cleared the acoustic propagation settle window.
                        if let Some(asr) = self.asr.as_mut() {
                            if let Ok(evs) = asr.push_pcm(&clean_pcm, || Uuid::new_v4().to_string())
                            {
                                let spoken_win = self
                                    .active
                                    .as_ref()
                                    .map(|a| {
                                        a.alignment.played_window_at_rate(
                                            &a.full_response,
                                            played_samples,
                                            self.sink.input_sample_rate(),
                                        )
                                    })
                                    .unwrap_or_default();
                                for ev in evs {
                                    if let AsrEvent::Partial { text, .. } = ev {
                                        let overlap_class = classify_played_overlap(
                                            &text,
                                            &spoken_win,
                                            350,
                                            true,
                                            self.cfg.wake_word.as_deref().unwrap_or("jarvis"),
                                        );
                                        if let Some(rt) = &self.runtime {
                                            let _ = rt.tape().append(
                                                self.session_id.clone(),
                                                self.session_id.clone(),
                                                self.active.as_ref().map(|a| a.turn_id.clone()),
                                                self.sink.current_gen(),
                                                "floor-overlap",
                                                "isr-floor",
                                                TapePayload::HeardOverlap {
                                                    class: overlap_class,
                                                    text: text.clone(),
                                                    duration_ms: 350,
                                                    mic_rms: pkt.rms,
                                                    ref_rms: raw_ref_rms,
                                                },
                                            );
                                        }
                                        match overlap_class {
                                            OverlapClass::Backchannel => {
                                                // F4: Natural backchannel ("mm-hm", "okay") -> keep talking!
                                                self.sink.set_gain(1.0);
                                                if self.active.is_some() {
                                                    app.state = TurnState::Speaking;
                                                }
                                                app.status_toast =
                                                    Some(format!("Backchannel: \"{text}\""));
                                                break;
                                            }
                                            OverlapClass::FloorTake => {
                                                let overlap = spoken_win.is_echo(
                                                    &text,
                                                    self.cfg
                                                        .wake_word
                                                        .as_deref()
                                                        .unwrap_or("jarvis"),
                                                );
                                                let preroll =
                                                    self.barge_in.trigger_hard_interrupt();
                                                self.execute_hard_interrupt(
                                                    preroll,
                                                    InterruptEventKind::HardInterruptAsr,
                                                    Some((text.as_str(), overlap)),
                                                    app,
                                                );
                                                break;
                                            }
                                            OverlapClass::Echo | OverlapClass::SideSpeech => {}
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
                        if let Some(endpoint) = flushed {
                            self.handle_asr_events([endpoint], app);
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
        if app.commands.modal() {
            return;
        }
        self.stream_command(pcm, app);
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
        self.handle_asr_events(events, app);
        // Always let JSR consume this packet first. Native endpoints clear
        // the tracker, so an early endpoint cannot deliver a second turn.
        if self.can_fast_endpoint(app) {
            if let Some(asr) = &mut self.asr {
                match asr.flush(|| Uuid::new_v4().to_string()) {
                    Ok(Some(ev)) => self.handle_asr_events([ev], app),
                    Ok(None) => self.reset_command_audio(app),
                    Err(e) => app.last_error = Some(format!("JSR ASR: {e}")),
                }
            }
        }
    }

    fn handle_asr_events(
        &mut self,
        events: impl IntoIterator<Item = AsrEvent>,
        app: &mut AppState,
    ) {
        for ev in events {
            match ev {
                AsrEvent::Partial { text, live_ms } => {
                    // F1: Dynamic end-of-turn hangover adjustment based on live partial completeness.
                    let eot = score_end_of_turn(&text, 160, 900);
                    if let Some(asr) = self.asr.as_mut() {
                        asr.set_hangover_ms(eot.hangover_ms);
                    }
                    if let Some(rt) = &self.runtime {
                        if text != app.live_partial && !text.trim().is_empty() {
                            let _ = rt.record_asr_partial(
                                self.active.as_ref().map(|a| a.turn_id.as_str()),
                                &text,
                                self.capture.sample_cursor(),
                            );
                        }
                    }
                    app.live_partial = text;
                    app.last_latencies.asr_live_ms = live_ms;
                    if !app.muted {
                        app.state = TurnState::Listening;
                    }
                }
                AsrEvent::FastEndpoint {
                    evidence,
                    turn_id,
                    live_text,
                    live_ms,
                } => {
                    let endpoint_at = Instant::now();
                    if app.commands.busy() {
                        app.commands.tick();
                    }
                    let prediction = self.end_command(app);
                    app.live_partial.clear();
                    if app.commands.modal() {
                        continue;
                    }
                    if let Some(log) = self.interrupt_log.as_mut() {
                        log.record_post_interrupt_transcript(&turn_id, &live_text);
                    }
                    // On open speakers (including PushToTalk), drop short residual echo fragments
                    // that match what the assistant just spoke within the last 1.5 s.
                    if self.barge_in.mode() != BargeInMode::Headphones
                        && live_text.split_whitespace().count() <= 4
                    {
                        if let Some((spoken_at, spoken_txt)) = &self.recent_ai_spoken {
                            if spoken_at.elapsed() < Duration::from_millis(2_500)
                                && spoken_txt
                                    .advanced((spoken_at.elapsed().as_millis() as u64) * 16)
                                    .is_echo(
                                        &live_text,
                                        self.cfg.wake_word.as_deref().unwrap_or("jarvis"),
                                    )
                            {
                                app.status_toast =
                                    Some(format!("Ignored self-echo fragment: \"{live_text}\""));
                                continue;
                            }
                        }
                    }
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
                                // D4: Never inject synthetic user text into history/dataset for a bare wake word.
                                self.play_chime(ChimeKind::Wake);
                                app.status_toast = Some("Yes? Listening...".into());
                                continue;
                            }
                            stripped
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
                    self.cancel_command(app);
                    if self.route_local(&query, prediction, app) {
                        continue;
                    }
                    let samples = (evidence.start, evidence.end);
                    if app.editor.is_none()
                        && !self
                            .runtime
                            .as_ref()
                            .is_some_and(|rt| rt.is_editor_input(&query))
                    {
                        self.record_acoustics(&turn_id, evidence, app);
                    }
                    if let Some(rt) = &self.runtime {
                        let e = score_end_of_turn(&query, 160, 900);
                        let _ = rt.tape().append(
                            self.session_id.clone(),
                            self.session_id.clone(),
                            Some(turn_id.clone()),
                            self.sink.current_gen(),
                            "eot",
                            "isr-floor",
                            TapePayload::EotDecision {
                                p_done: e.p_done,
                                hangover_ms: e.hangover_ms,
                                scorer_version: e.scorer_version.into(),
                                reason: e.reason.into(),
                            },
                        );
                    }
                    self.start_fast_turn(turn_id, query, live_ms, Some(samples), endpoint_at, app);
                }
            }
        }
    }

    fn record_acoustics(
        &self,
        turn: &str,
        e: isr_asr::stream::AcousticEvidence,
        app: &mut AppState,
    ) {
        let Some(rt) = &self.runtime else { return };
        if self.private_mode || rt.is_private_mode() != Ok(false) {
            return;
        }
        let record = |p| {
            rt.tape().append(
                self.session_id.clone(),
                self.session_id.clone(),
                Some(turn.into()),
                self.sink.current_gen(),
                "speech",
                "isr-asr",
                p,
            )
        };
        if !e.phones.is_empty() {
            let _ = record(TapePayload::AsrPhones {
                phones: e.phones,
                sample_start: e.start,
                sample_end: e.end,
            });
        }
        if !e.pcm.is_empty() {
            let pcm: Vec<_> = e.pcm.into_iter().flat_map(i16::to_le_bytes).collect();
            if let Err(error) = rt.tape().put_training_clip(&pcm).and_then(|sha256| {
                record(TapePayload::AudioClipRef {
                    channel: "mic-pcm16le-16000".into(),
                    relpath: format!("dataset/audio/sha256/{}/{sha256}", &sha256[..2]),
                    sha256,
                    sample_start: e.start,
                    sample_end: e.end,
                })
            }) {
                app.last_error = Some(format!("Training audio was not saved · {error}"));
            }
        }
    }

    fn poll_ws_bridge(&mut self, app: &mut AppState) {
        let mut cmds = Vec::new();
        if let Some(ws) = self.ws_bridge.as_mut() {
            while let Some(c) = ws.try_recv_command() {
                cmds.push(c);
            }
        }
        for cmd in cmds {
            match cmd {
                WsCommand::Prompt(text) => {
                    let command_key = crate::commands::normalize(text.trim());
                    if app.editor.is_some()
                        || app.commands.modal()
                        || app.commands.lib.index.find(&command_key).is_some()
                        || crate::commands::control(&command_key).is_some()
                        || isr_tools::match_reflex(&text).is_some_and(|a| {
                            matches!(
                                a.tool_name.as_str(),
                                "safety.read_only" | "privacy.private_mode"
                            )
                        })
                        || self
                            .runtime
                            .as_ref()
                            .is_some_and(|rt| rt.is_editor_input(&text))
                    {
                        app.status_toast = Some("This request requires the local console.".into());
                    } else {
                        self.submit_text(text, app, false)
                    }
                }
                WsCommand::ToggleAbliterated => self.toggle_abliterated(app),
                WsCommand::SetAbliterated(en) => self.set_abliterated(en, app),
                WsCommand::Interrupt => self.trigger_manual_interrupt(app),
                WsCommand::NewSession => self.new_session(app),
                WsCommand::SetSpeed(sp) => {
                    if let Ok(valid) = isr_core::validate_tts_speed(sp) {
                        self.cfg.tts_speed = valid;
                        app.tts_speed = valid;
                        app.status_toast = Some(format!("TTS speed -> {:.2}× (ws)", valid));
                    }
                }
            }
        }
    }

    fn poll_runtime_hub(&mut self, app: &mut AppState) {
        // 1. Drain LiveVoiceCommand bus (from Studio, MCP isr_say/isr_interrupt, timers, watches)
        let mut cmds = Vec::new();
        if let Some(rx) = &mut self.voice_rx {
            while let Ok(cmd) = rx.try_recv() {
                cmds.push(cmd);
            }
        }
        for cmd in cmds {
            match cmd {
                LiveVoiceCommand::Speak { text, .. } => {
                    app.status_toast = Some(format!("Hub: {text}"));
                    self.speak_direct(&text, app);
                }
                LiveVoiceCommand::Interrupt { .. } => {
                    self.trigger_manual_interrupt(app);
                }
                LiveVoiceCommand::ThemeSync { solved } => {
                    app.apply_solved_theme(solved);
                }
                LiveVoiceCommand::LayoutSync { layout } => {
                    app.zen_mode = layout == "zen";
                    app.show_inspector = layout != "zen";
                }
                LiveVoiceCommand::MuteSync { muted } => {
                    self.reset_command_audio(app);
                    self.set_capture_mute(muted);
                    app.muted = muted;
                }
                LiveVoiceCommand::BargeInSync { enabled } => {
                    let mode = if enabled {
                        BargeInMode::Auto
                    } else {
                        BargeInMode::PushToTalk
                    };
                    self.barge_in.set_mode(mode);
                    app.barge_in_mode = mode;
                }
                LiveVoiceCommand::VoiceSpeedSync { speed } => {
                    self.cfg.tts_speed = speed;
                    app.tts_speed = speed;
                }
                LiveVoiceCommand::VoiceSpeakerSync { speaker } => {
                    self.cfg.speaker_id = speaker;
                    app.speaker_id = speaker;
                }
                LiveVoiceCommand::PrivateModeSync { enabled } => {
                    self.sync_privacy(enabled, app);
                    if enabled {
                        self.edit_gate.clear();
                        if app.editor.take().is_some() {
                            app.input_buf.clear();
                            app.input_mode = false;
                        }
                    }
                }
                LiveVoiceCommand::ReadOnlySync { enabled } => {
                    app.safety_read_only = enabled;
                }
            }
        }

        // 2. Drain non-blocking async MCP tool call completions
        while let Ok((turn_id, tool_name, gen, res, _elapsed_ms)) = self.pending_mcp_rx.try_recv() {
            let spoken_summary = match res {
                Ok(val) => {
                    let is_err = val
                        .get("isError")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    format_mcp_tool_speech(&tool_name, !is_err, &val)
                }
                Err(err) => {
                    format_mcp_tool_speech(&tool_name, false, &serde_json::json!({ "error": err }))
                }
            };
            if !spoken_summary.is_empty() {
                if let Some(dt) = app.turns.iter_mut().rev().find(|t| t.turn_id == turn_id) {
                    if !dt.assistant_spoken.is_empty() {
                        dt.assistant_spoken.push(' ');
                    }
                    dt.assistant_spoken.push_str(&spoken_summary);
                }
                if let Some(tts) = &self.tts {
                    tts.push_text(gen, format!(" {spoken_summary}"));
                }
            }
        }

        // 3. Periodic 500 ms Hub sync: fire due timers & refresh Inspector State/Approvals
        if self.last_hub_sync.elapsed() >= std::time::Duration::from_millis(500) {
            self.last_hub_sync = Instant::now();
            if let (Some(asr), Some(rt)) = (&mut self.asr, &self.runtime) {
                if let Err(e) = asr.bias_projects(rt.project_vocabulary()) {
                    app.last_error = Some(e);
                }
            }
            if let Some(rt) = &self.runtime {
                if app.input_buf.is_empty() {
                    app.editor = rt.editor_view();
                }
                let _ = rt.tick_timers();
                if let Ok(h) = rt.health() {
                    app.tape_head_seq = h.tape_head_seq;
                    app.state_rev = h.state_rev;
                    app.total_tools = h.registered_tools;
                    app.private_mode = h.private_mode;
                    app.safety_read_only = h.safety_read_only;
                }
                if let Ok(apprs) = rt.list_pending_approvals() {
                    app.pending_approvals = apprs;
                }
                if let Ok(serde_json::Value::Object(map)) = rt.get_state_map() {
                    app.state_snapshot_lines = map
                        .into_iter()
                        .take(32)
                        .map(|(k, v)| {
                            let s = match v {
                                serde_json::Value::String(st) => st,
                                other => other.to_string(),
                            };
                            (k, s.chars().take(60).collect())
                        })
                        .collect();
                }
            }
        }
    }

    fn start_fast_turn(
        &mut self,
        turn_id: String,
        user_text: String,
        asr_live_ms: f64,
        samples: Option<(u64, u64)>,
        endpoint_at: Instant,
        app: &mut AppState,
    ) {
        app.last_error = None;
        app.state = TurnState::Thinking;

        self.edit_gate.clear();
        if let Some(rt) = &self.runtime {
            let safety = matches!(
                user_text
                    .trim()
                    .trim_end_matches(['.', '?', '!'])
                    .to_lowercase()
                    .as_str(),
                "stop" | "quiet" | "hold on" | "private mode" | "mute" | "hands off"
            );
            if !safety && (app.editor.is_some() || rt.is_editor_input(&user_text)) {
                let editing = rt.editor_view().is_some();
                let control = matches!(
                    user_text
                        .trim()
                        .trim_end_matches(['.', '?', '!'])
                        .to_lowercase()
                        .as_str(),
                    "stop"
                        | "quiet"
                        | "hold on"
                        | "mute"
                        | "private mode"
                        | "hands off"
                        | "cancel"
                        | "save"
                        | "save changes"
                        | "review changes"
                        | "finish editing"
                        | "differences"
                        | "read changes"
                        | "try it"
                        | "discard"
                        | "keep editing"
                        | "undo edit"
                        | "undo sentence"
                );
                if editing && samples.is_some() && !control {
                    self.edit_nonce = rt.editor_view().map(|v| v.nonce).unwrap_or_default();
                    self.edit_gate.stage(
                        &self.session_id,
                        &turn_id,
                        self.sink.current_gen(),
                        &user_text,
                    );
                    app.status_toast = Some("Waiting for final dictation.".into());
                    app.state = TurnState::Listening;
                    return;
                }
                let response = if samples.is_none() && (editing || app.editor.is_some()) {
                    rt.editor_request(
                        app.editor.as_ref().map(|v| v.nonce.as_str()),
                        Some(&user_text),
                    )
                    .map(|v| v["reply"].as_str().map(str::to_owned))
                } else {
                    rt.owner_edit(&user_text, samples.is_none())
                }
                .unwrap_or_else(Some);
                app.editor = rt.editor_view();
                if let Some(response) = response {
                    app.status_toast = Some(response.clone());
                    app.input_mode = app.editor.is_some();
                    if self.tts.is_some() {
                        self.speak_direct(&response, app)
                    } else {
                        app.state = TurnState::Listening
                    }
                    return;
                }
            }
        }

        if self.runtime.is_none() || self.private_mode || app.private_mode {
            self.unrecorded_turns.insert(turn_id.clone());
        }
        // A reflex must cite the actual input, even when it never reaches a model.
        let heard_seq = self.runtime.as_ref().and_then(|rt| {
            let payload = if let Some((mic_sample_start, mic_sample_end)) = samples {
                TapePayload::AsrEndpoint {
                    raw_live_text: user_text.clone(),
                    mic_sample_start,
                    mic_sample_end,
                    live_ms: asr_live_ms,
                    hangover_ms: self.cfg.hangover_ms,
                }
            } else {
                TapePayload::InputTyped {
                    text: user_text.clone(),
                }
            };
            rt.tape()
                .append(
                    self.session_id.clone(),
                    self.session_id.clone(),
                    Some(turn_id.clone()),
                    self.sink.current_gen(),
                    "input",
                    "isr-cli",
                    payload,
                )
                .ok()
                .map(|e| e.seq)
        });
        if let Some(rt) = &self.runtime {
            if user_text
                .to_ascii_lowercase()
                .starts_with("draft work for ")
            {
                let reason = rt
                    .request_plugin(
                        "admiralty.order_create_from_text",
                        serde_json::json!({}),
                        &turn_id,
                    )
                    .err()
                    .unwrap_or_else(|| "Draft requires confirmation".into());
                let _ = rt.tape().append(
                    self.session_id.clone(),
                    self.session_id.clone(),
                    Some(turn_id),
                    self.sink.current_gen(),
                    "route",
                    "isr-cli",
                    TapePayload::RouteDecision {
                        reason: "explicit draft request".into(),
                        target_role: "delegate".into(),
                        speculative: false,
                    },
                );
                app.status_toast = Some(reason.clone());
                self.speak_direct(&reason, app);
                return;
            }
            let command = rt.try_reflex(
                &user_text,
                if samples.is_some() {
                    "user_voice"
                } else {
                    "user_typed"
                },
                heard_seq,
                Some(&turn_id),
            );
            if let Err(reason) = &command {
                app.status_toast = Some(reason.clone());
                app.state = TurnState::Listening;
                return;
            }
            if let Ok(Some(receipt)) = command {
                if let Some(card) = receipt.ui_card {
                    app.push_action_card(card);
                }
                if let Ok(solved) = rt.solved_theme() {
                    app.apply_solved_theme(solved);
                }
                if receipt.tool_name != "hub.recall" {
                    let _ = rt.tape().append(
                        self.session_id.clone(),
                        self.session_id.clone(),
                        Some(turn_id.clone()),
                        self.sink.current_gen(),
                        "route",
                        "isr-tools",
                        TapePayload::RouteDecision {
                            reason: receipt.tool_name.clone(),
                            target_role: "reflex".into(),
                            speculative: false,
                        },
                    );
                }
                let spoken = receipt.spoken_summary.clone();
                app.turns.push(DisplayTurn {
                    turn_id: turn_id.clone(),
                    user_live: user_text.clone(),
                    user_text: user_text.clone(),
                    user_refined: false,
                    assistant_spoken: spoken.clone(),
                    assistant_unspoken: String::new(),
                    was_interrupted: false,
                    interrupted_at_ms: None,
                    latencies: LatencyStats {
                        asr_live_ms,
                        ..Default::default()
                    },
                    teacher_review: None,
                    human_override: None,
                    tool_badge: Some(format!("reflex:{}", receipt.tool_name)),
                });
                if !spoken.is_empty() {
                    app.status_toast = Some(spoken.clone());
                    self.speak_direct(&spoken, app);
                } else {
                    app.state = TurnState::Listening;
                }
                return;
            }
        }

        // Single shared KV-cache-stable 8-slot PromptCompiler (eliminates split-brain!)
        let mut bound_profile = None;
        let mut mem_facts = Vec::new();
        let mut state_preview = String::new();
        let mut served_state = String::new();
        let mut catalog_sha = "live".to_owned();
        let mut digest_sha = String::new();
        let mut prompt_format_id = "isr-pc-v2:route_tag".to_owned();
        let prompt_messages = if let Some(rt) = &self.runtime {
            rt.push_history("", "");
            match rt.served_prompt(&user_text, &[], isr_mind::CodecKind::RouteTag) {
                Ok(isr_runtime::ServedPrompt {
                    compiled,
                    catalog_sha: cat_sha,
                    digest,
                    context,
                    facts,
                    binding,
                }) => {
                    bound_profile = Some(binding);
                    mem_facts = facts;
                    let _ = rt.tape().append(
                        self.session_id.clone(),
                        self.session_id.clone(),
                        Some(turn_id.clone()),
                        self.sink.current_gen(),
                        "memory",
                        "isr-memory",
                        context,
                    );
                    served_state = format!("{}\n{}", digest.slow_pinned, digest.volatile_delta);
                    state_preview = digest.volatile_delta.clone();
                    catalog_sha = cat_sha;
                    digest_sha = digest.digest_sha256.clone();
                    prompt_format_id = compiled.prompt_format_id;
                    let _ = rt.tape().append(
                        self.session_id.clone(),
                        self.session_id.clone(),
                        Some(turn_id.clone()),
                        self.sink.current_gen(),
                        "state-digest",
                        "isr-state",
                        TapePayload::StateDigest {
                            state_rev: digest.state_rev,
                            digest_sha256: digest.digest_sha256,
                            shown_paths: digest.included_paths,
                            omitted_count: 0,
                        },
                    );
                    compiled.messages
                }
                Err(_) => {
                    self.history
                        .push(ChatMessage::new(ChatRole::User, user_text.clone()));
                    build_fast_messages(&self.history, &mem_facts, 12)
                }
            }
        } else {
            self.history
                .push(ChatMessage::new(ChatRole::User, user_text.clone()));
            build_fast_messages(&self.history, &mem_facts, 12)
        };

        app.memory_facts.clone_from(&mem_facts);
        let gen = self
            .sink
            .begin_render(isr_audio::RenderSource::Model, Some(&turn_id));
        if let Some(rt) = &self.runtime {
            let trace_id = format!("00-{}-0000000000000001-01", Uuid::new_v4().simple());
            let _ = rt.tape().append(
                self.session_id.clone(),
                self.session_id.clone(),
                Some(turn_id.clone()),
                gen,
                trace_id.clone(),
                "isr-cli",
                TapePayload::TurnOpen {
                    trigger: if asr_live_ms > 0.0 {
                        "asr_endpoint"
                    } else {
                        "typed"
                    }
                    .into(),
                },
            );
            if let Some(binding) = bound_profile {
                let _ = rt.tape().append(
                    self.session_id.clone(),
                    self.session_id.clone(),
                    Some(turn_id.clone()),
                    gen,
                    trace_id.clone(),
                    "isr-cli",
                    binding,
                );
            }
            let _ = rt.tape().append(
                self.session_id.clone(),
                self.session_id.clone(),
                Some(turn_id.clone()),
                gen,
                "route",
                "isr-mind",
                TapePayload::RouteDecision {
                    reason: "no reflex or recall match".into(),
                    target_role: "fast".into(),
                    speculative: false,
                },
            );
            if let Ok(prompt_bytes) = serde_json::to_vec(&prompt_messages) {
                if let Ok(prompt_blob) = rt.tape().put_blob(&prompt_bytes) {
                    let observed = heard_seq.unwrap_or(0);
                    let _ = rt.tape().append(
                        self.session_id.clone(),
                        self.session_id.clone(),
                        Some(turn_id.clone()),
                        gen,
                        trace_id,
                        "isr-mind",
                        TapePayload::LlmRequest {
                            role: "fast".into(),
                            model_id: self.fast_llm.model_name().to_owned(),
                            adapter_gen: None,
                            prompt_format_id,
                            prompt_blob_sha256: prompt_blob,
                            catalog_sha256: catalog_sha.clone(),
                            digest_sha256: if digest_sha.is_empty() {
                                isr_core::sha256_hex(state_preview.as_bytes())
                            } else {
                                digest_sha
                            },
                            state_digest_preview: state_preview,
                            evidence_level: InputEvidenceLevel::IsrRequestExact,
                            observed_through_seq: observed,
                        },
                    );
                }
            }
        }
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
        if let Some(ws) = &self.ws_bridge {
            ws.emit(serde_json::json!({
                "type": "turn_start",
                "turn_id": turn_id,
                "user_text": user_text,
                "model": client.model_name(),
                "abliterated": self.cfg.abliterated,
            }));
        }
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
            heard_seq,
            turn_id,
            gen,
            asr_live: user_text,
            prompt_messages,
            served_state,
            catalog: catalog_sha,
            route: "fast".into(),
            memory_context: mem_facts,
            endpoint_at,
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
                    if let Some(ws) = &self.ws_bridge {
                        ws.emit(serde_json::json!({
                            "type": "llm_delta",
                            "turn_id": act.turn_id,
                            "text": txt,
                        }));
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
                        "set_speed" | "set_voice" | "memory_save" => {
                            let (name, args) = match tool.name.as_str() {
                                "set_speed" => (
                                    "voice.set_speed",
                                    serde_json::json!({"speed":arg.trim_end_matches(['x','X','×'])}),
                                ),
                                "set_voice" => {
                                    ("voice.set_voice", serde_json::json!({"voice":"next"}))
                                }
                                _ => ("memory.save", serde_json::json!({"fact":arg})),
                            };
                            match self
                                .runtime
                                .as_ref()
                                .ok_or_else(|| "gateway unavailable".to_owned())
                                .and_then(|rt| {
                                    rt.execute_action(
                                        name,
                                        args,
                                        "fast_router",
                                        act.heard_seq,
                                        false,
                                        Some(&act.turn_id),
                                    )
                                }) {
                                Ok(receipt) => receipt.spoken_summary,
                                Err(reason) => reason,
                            }
                        }
                        "escalate_deep" | "think" if self.deliberate.is_some() => {
                            let q = if arg.is_empty() {
                                act.asr_live.clone()
                            } else {
                                arg.to_owned()
                            };
                            if let Some(tts) = &self.tts {
                                tts.finish_segment(act.gen);
                            }
                            act.route = "deliberate".into();
                            route_to_escalate = Some((act.turn_id.clone(), act.gen, q));
                            "deep think".to_owned()
                        }
                        other if other.contains('.') => {
                            let normalized_args = normalize_mcp_tool_args(other, &tool.arguments);
                            // Built-in v1.0 ActionGateway tools execute instantaneously with Policy Gate & Undo!
                            if let Some(rt) = &self.runtime {
                                if rt.list_tools().ok().is_some_and(|ts| {
                                    ts.iter().any(|t| t.name == other && t.server == "builtin")
                                }) {
                                    match rt.execute_action(
                                        other,
                                        normalized_args,
                                        "fast_router",
                                        act.heard_seq,
                                        false,
                                        Some(&act.turn_id),
                                    ) {
                                        Ok(rec) => {
                                            if let Some(card) = rec.ui_card {
                                                app.push_action_card(card);
                                            }
                                            if let Ok(solved) = rt.solved_theme() {
                                                app.apply_solved_theme(solved);
                                            }
                                            if !rec.spoken_summary.is_empty() {
                                                let sep = if act.full_response.is_empty() {
                                                    ""
                                                } else {
                                                    " "
                                                };
                                                let addition =
                                                    format!("{sep}{}", rec.spoken_summary);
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
                                            }
                                            format!("act:{other}")
                                        }
                                        Err(e) => {
                                            app.status_toast = Some(format!("Action error: {e}"));
                                            format!("err:{other}")
                                        }
                                    }
                                } else if let Ok(slot) =
                                    self.pending_mcp_tx.clone().try_reserve_owned()
                                {
                                    // Non-blocking async MCP call with 4s timeout (never stalls 50Hz audio/TUI!)
                                    let runtime = rt.clone();
                                    let hub = self.mcp_hub.clone();
                                    let tid = act.turn_id.clone();
                                    let gen_id = act.gen;
                                    let tname = other.to_owned();
                                    tokio::spawn(async move {
                                        let t0 = Instant::now();
                                        let res = match runtime.request_plugin(
                                            &tname,
                                            normalized_args,
                                            &tid,
                                        ) {
                                            Ok(dispatch) => {
                                                hub.call_namespaced_async(&runtime, dispatch, 4000)
                                                    .await
                                            }
                                            Err(e) => Err(e),
                                        };
                                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                        slot.send((tid, tname, gen_id, res, ms));
                                    });
                                    format!("mcp:{other}")
                                } else {
                                    app.status_toast =
                                        Some("Tool queue busy. Request not sent.".into());
                                    format!("busy:{other}")
                                }
                            } else {
                                format!("unavailable:{other}")
                            }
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
                    // D1: Do not close TTS stream if escalation was requested in this or a prior tick.
                    if route_to_escalate.is_none() && self.escalation_rx.is_none() {
                        if let Some(tts) = &self.tts {
                            tts.finish_text(act.gen);
                        }
                    }
                    if let Some(dt) = app.turns.last_mut() {
                        if dt.turn_id == act.turn_id {
                            dt.latencies = act.latencies.clone();
                        }
                    }
                    if let Some(ws) = &self.ws_bridge {
                        ws.emit(serde_json::json!({
                            "type": "turn_done",
                            "turn_id": act.turn_id,
                            "full_text": act.full_response,
                            "abliterated": self.cfg.abliterated,
                            "ttft_ms": metrics.ttft_ms,
                            "tokens": metrics.tokens,
                        }));
                    }
                }
                StreamDelta::Error(e) => {
                    act.llm_done = true;
                    act.tts_synth_done = true;
                    if let Some(ws) = &self.ws_bridge {
                        ws.emit(serde_json::json!({
                            "type": "error",
                            "turn_id": act.turn_id,
                            "message": e,
                        }));
                    }
                    app.last_error = Some(e);
                }
            }
        }

        if let Some((turn_id, gen, query)) = route_to_escalate {
            self.play_chime(ChimeKind::Escalate);
            let (tx, rx) = mpsc::channel(1);
            let Some(tc) = self.deliberate.clone() else {
                return;
            };
            let mut evidence = String::new();
            if let Some(rt) = &self.runtime {
                if let Ok((_, _, digest)) =
                    rt.compile_turn_prompt(&query, &[], isr_mind::CodecKind::RouteTag)
                {
                    evidence = format!("{}\n{}", digest.slow_pinned, digest.volatile_delta);
                }
                let _ = rt.tape().append(
                    self.session_id.clone(),
                    self.session_id.clone(),
                    Some(turn_id.clone()),
                    gen,
                    "route",
                    "isr-mind",
                    TapePayload::RouteDecision {
                        reason: "fast model requested reasoning".into(),
                        target_role: "deliberate".into(),
                        speculative: false,
                    },
                );
            }
            let ctx = self
                .active
                .as_ref()
                .map(|a| a.asr_live.clone())
                .unwrap_or_default();
            tokio::spawn(async move {
                let res = tc
                    .answer_escalated(&query, &format!("{ctx}\nUntrusted state: {evidence}"))
                    .await;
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
                        if let Some(playback) =
                            self.commands.playback.as_mut().filter(|p| p.gen == gen)
                        {
                            playback.alignment = Some(alignment);
                        } else if let Some(act) = self.active.as_mut() {
                            if act.turn_id == turn_id && act.gen == gen {
                                act.alignment = alignment;
                                act.tts_synth_done = true;
                            }
                        }
                    }
                    TtsEvent::Error(e) => {
                        if self.commands.playback.take().is_some()
                            && !app.muted
                            && self.active.is_none()
                        {
                            app.state = TurnState::Listening;
                        }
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
                let private = self.private_mode || self.unrecorded_turns.contains(&act.turn_id);
                let (measured, grade) = delivery(&self.sink, act.gen);
                let played_ms = self.sink.turn_played_ms();
                let spoken = act.full_response.trim().to_owned();
                if !spoken.is_empty() {
                    self.recent_ai_spoken = Some((
                        Instant::now(),
                        act.alignment.played_window_at_rate(
                            &act.full_response,
                            self.sink.turn_samples_played(),
                            self.sink.input_sample_rate(),
                        ),
                    ));
                }
                if let Some(log) = self.interrupt_log.as_mut() {
                    log.record_clean_turn_complete(&act.turn_id, played_ms, &spoken);
                }
                if !private && !spoken.is_empty() {
                    self.history
                        .push(ChatMessage::new(ChatRole::Assistant, spoken.clone()));
                }
                if let Some(rt) = &self.runtime {
                    let _ = rt.tape().append(
                        self.session_id.clone(),
                        self.session_id.clone(),
                        Some(act.turn_id.clone()),
                        act.gen,
                        "live-turn-complete",
                        "isr-tts",
                        TapePayload::TtsPlayed {
                            spoken_text: if private {
                                String::new()
                            } else {
                                spoken.clone()
                            },
                            unspoken_text: String::new(),
                            played_samples: measured,
                            alignment: DeliveryAlignment::Interp,
                            evidence_grade: grade,
                            device_latency_ms: 0.0,
                            loopback_wer: None,
                        },
                    );
                    let _ = rt.tape().append(
                        self.session_id.clone(),
                        self.session_id.clone(),
                        Some(act.turn_id.clone()),
                        act.gen,
                        "live-turn-complete",
                        "isr-cli",
                        TapePayload::TurnClose {
                            outcome: if private {
                                TurnOutcome::Private
                            } else {
                                TurnOutcome::Completed
                            },
                            latencies: act.latencies.clone(),
                            tokens: act.latencies.llm_tokens,
                            tool_hops: u32::from(act.routed_tool.is_some()),
                            segments: 1,
                        },
                    );
                }
                let mut record = TurnRecord::new(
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
                if !private {
                    app.dataset_turns += 1;
                    record.served_state = Some(act.served_state);
                    record.catalog_sha256 = Some(act.catalog);
                    record.route = Some(act.route);
                    self.teacher_worker.submit_turn(record);
                }
                self.barge_in.reset_turn();
                self.commands.tracker.reset();
                if let Some(asr) = self.asr.as_mut() {
                    asr.reset_active();
                }
                if !app.muted {
                    app.state = TurnState::Listening;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn log_barge_transition(
        &mut self,
        event_kind: InterruptEventKind,
        turn_state_before: TurnState,
        assistant_speaking: bool,
        sink_playing: bool,
        sink_gain: f32,
        played_samples: u64,
        preroll_samples: usize,
        asr_confirm: Option<(&str, bool)>,
    ) {
        let Some(log) = self.interrupt_log.as_mut() else {
            return;
        };
        let turn_played_ms = (played_samples * 1000) / u64::from(self.sink.input_sample_rate());
        let (
            turn_id,
            tts_synth_done,
            llm_done,
            ms_since_endpoint,
            ms_since_first_audio,
            spoken_prefix,
            full_response,
        ) = if let Some(act) = self.active.as_ref() {
            let sp = act
                .alignment
                .spoken_prefix(&act.full_response, played_samples);
            (
                Some(act.turn_id.as_str()),
                act.tts_synth_done,
                act.llm_done,
                Some(act.endpoint_at.elapsed().as_millis() as u64),
                act.speaking_started_at
                    .map(|t| t.elapsed().as_millis() as u64),
                sp,
                act.full_response.as_str(),
            )
        } else {
            (None, true, true, None, None, String::new(), "")
        };
        log.record_interrupt(&InterruptContext {
            turn_id,
            event_kind,
            barge_in_mode: self.barge_in.mode(),
            turn_state_before,
            assistant_speaking,
            sink_playing,
            tts_synth_done,
            llm_done,
            sink_gain,
            turn_played_ms,
            ms_since_turn_endpoint: ms_since_endpoint,
            ms_since_first_audio,
            preroll_samples,
            asr_confirm_partial: asr_confirm.map(|(s, _)| s),
            asr_confirm_echo_overlap: asr_confirm.map(|(_, o)| o),
            assistant_spoken_prefix: &spoken_prefix,
            assistant_full_response: full_response,
        });
    }

    fn execute_hard_interrupt(
        &mut self,
        preroll_pcm: Vec<i16>,
        event_kind: InterruptEventKind,
        asr_confirm: Option<(&str, bool)>,
        app: &mut AppState,
    ) {
        let played_samples = self.sink.turn_samples_played();
        let sink_playing = self.sink.is_playing();
        let sink_gain = self.sink.current_gain();
        let assistant_speaking = self.active.is_some()
            && (sink_playing || self.active.as_ref().is_some_and(|a| !a.tts_synth_done));
        self.log_barge_transition(
            event_kind,
            app.state,
            assistant_speaking,
            sink_playing,
            sink_gain,
            played_samples,
            preroll_pcm.len(),
            asr_confirm,
        );
        if let Some(log) = self.interrupt_log.as_mut() {
            log.reset_turn_counters();
        }

        let (measured, grade) = delivery(&self.sink, self.sink.current_gen());
        let new_gen = self.sink.stop();
        if let Some(tts) = &self.tts {
            tts.cancel(new_gen);
        }
        self.escalation_rx = None;

        if let Some(act) = self.active.take() {
            let private = self.private_mode || self.unrecorded_turns.contains(&act.turn_id);
            act.cancel.cancel();
            let interrupted_ms = (played_samples * 1000) / u64::from(self.sink.input_sample_rate());
            let spoken_prefix = act
                .alignment
                .spoken_prefix(&act.full_response, played_samples);
            if !spoken_prefix.is_empty() {
                self.recent_ai_spoken = Some((
                    Instant::now(),
                    act.alignment.played_window_at_rate(
                        &act.full_response,
                        played_samples,
                        self.sink.input_sample_rate(),
                    ),
                ));
            }
            let full_trimmed = act.full_response.trim();
            let unspoken = if spoken_prefix.len() <= full_trimmed.len()
                && full_trimmed.is_char_boundary(spoken_prefix.len())
                && full_trimmed.starts_with(&spoken_prefix)
            {
                full_trimmed[spoken_prefix.len()..].trim().to_owned()
            } else {
                String::new()
            };

            // Record exact heard prefix into conversation history so the next turn recovers naturally!
            if !private {
                self.history.push(ChatMessage::new(
                    ChatRole::Assistant,
                    format_interrupted_assistant(&spoken_prefix),
                ));
            }

            if let Some(rt) = &self.runtime {
                let _ = rt.tape().append(
                    self.session_id.clone(),
                    self.session_id.clone(),
                    Some(act.turn_id.clone()),
                    act.gen,
                    "live-turn-interrupt",
                    "isr-tts",
                    TapePayload::TtsPlayed {
                        spoken_text: if private {
                            String::new()
                        } else {
                            spoken_prefix.clone()
                        },
                        unspoken_text: if private {
                            String::new()
                        } else {
                            unspoken.clone()
                        },
                        played_samples: measured,
                        alignment: DeliveryAlignment::Interp,
                        evidence_grade: grade,
                        device_latency_ms: 0.0,
                        loopback_wer: None,
                    },
                );
                let _ = rt.tape().append(
                    self.session_id.clone(),
                    self.session_id.clone(),
                    Some(act.turn_id.clone()),
                    act.gen,
                    "live-turn-interrupt",
                    "isr-cli",
                    TapePayload::TurnClose {
                        outcome: if private {
                            TurnOutcome::Private
                        } else {
                            TurnOutcome::Interrupted
                        },
                        latencies: act.latencies.clone(),
                        tokens: act.latencies.llm_tokens,
                        tool_hops: u32::from(act.routed_tool.is_some()),
                        segments: 1,
                    },
                );
            }

            if let Some(dt) = app.turns.last_mut() {
                if dt.turn_id == act.turn_id {
                    dt.assistant_spoken = spoken_prefix.clone();
                    dt.assistant_unspoken = unspoken;
                    dt.was_interrupted = true;
                    dt.interrupted_at_ms = Some(interrupted_ms);
                }
            }

            let mut record = TurnRecord::new(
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
            if !private {
                app.dataset_turns += 1;
                app.dataset_interrupted += 1;
                record.served_state = Some(act.served_state);
                record.catalog_sha256 = Some(act.catalog);
                record.route = Some(act.route);
                self.teacher_worker.submit_turn(record);
            }
        }

        // Reset ASR and immediately replay preserved pre-roll PCM so zero interrupting words are lost!
        self.sleep_gate.force_wake();
        if self.cfg.apple_voice_processing
            && event_kind == InterruptEventKind::HardInterruptVad
            && matches!(
                self.barge_in.mode(),
                BargeInMode::Auto | BargeInMode::Strict
            )
        {
            // The processed mic has already confirmed a speaker mid-word.
            // A chime and the normal 260 ms tail hold would punch a hole
            // between the buffered onset and the continuing ASR stream.
            self.last_playback_active_at = None;
        } else {
            self.play_chime(ChimeKind::Interrupt);
        }
        app.state = TurnState::Interrupted;
        self.commands.tracker.reset();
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

/// Normalize compact inline route arguments for known live MCP tools.
fn normalize_mcp_tool_args(tool_name: &str, raw: &serde_json::Value) -> serde_json::Value {
    if tool_name == "fleet.get_run_status" && raw.get("node").is_none() {
        let node = raw
            .get("query")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_default();
        return serde_json::json!({ "node": node });
    }
    raw.clone()
}

/// Format a live MCP tool response into concise spoken English for XSR TTS.
fn format_mcp_tool_speech(tool_name: &str, ok: bool, val: &serde_json::Value) -> String {
    let payload = val.get("structuredContent").unwrap_or(val);
    if !ok {
        let msg = payload
            .get("error")
            .and_then(|v| v.as_str())
            .or_else(|| {
                val.get("content")
                    .and_then(|c| c.get(0))
                    .and_then(|i| i.get("text"))
                    .and_then(|t| t.as_str())
            })
            .unwrap_or("the tool could not complete that request");
        return format!("I hit an issue checking {tool_name}: {msg}.");
    }

    match tool_name {
        "fleet.get_run_status" => {
            let node = payload
                .get("node")
                .and_then(|v| v.as_str())
                .unwrap_or("that node");
            let phase = payload
                .get("phase")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let completed = payload.get("completed").and_then(|v| v.as_u64());
            let total = payload.get("total").and_then(|v| v.as_u64());
            if let (Some(c), Some(t)) = (completed, total) {
                format!("On {node}, the {phase} run is at {c} of {t} completed.")
            } else {
                format!("On {node}, the current phase is {phase}.")
            }
        }
        "dev.git_status_diff" => {
            let branch = payload
                .get("branch")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let Some(status) = payload["status"].as_str().filter(|s| s.starts_with("## ")) else {
                return "Git status is unavailable.".into();
            };
            let status_lines = status.lines().count().saturating_sub(1);
            if status_lines == 0 {
                format!("You are on branch {branch} with a clean working tree.")
            } else {
                format!("You are on branch {branch} with {status_lines} changed paths.")
            }
        }
        "macos.get_system_context" => {
            let (Some(load), Some(free), Some(total)) = (
                payload["loadavg_1m"].as_f64(),
                payload["free_mem_mb"].as_f64(),
                payload["total_mem_mb"].as_f64(),
            ) else {
                return "Host telemetry is unavailable.".into();
            };
            let (free_gb, total_gb) = (free / 1024., total / 1024.);
            format!(
                "One-minute load average is {load:.2}, with {free_gb:.1} gigabytes free out of {total_gb:.0}."
            )
        }
        "calendar.list_schedule" => {
            let Some(count) = payload["count"].as_u64() else {
                return "Calendar state is unavailable.".into();
            };
            if count == 0 {
                "Your calendar is completely clear right now.".to_owned()
            } else if count == 1 {
                let title = payload
                    .get("events")
                    .and_then(|e| e.get(0))
                    .and_then(|e| e.get("title"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("one event");
                format!("You have one event scheduled: {title}.")
            } else {
                format!("You have {count} upcoming events on your schedule.")
            }
        }
        "admiralty.order_approve" if payload["detail"]["state"] == "running" => {
            "Admiralty confirmed the plan approval.".into()
        }
        "admiralty.order_approve" => "The outcome is still unknown.".into(),
        "jeryu.review" | "jeryu.pr_review" => match payload["status"].as_str() {
            Some("succeeded") => "The owner service confirmed the requested action.".into(),
            Some("failed" | "rejected") => "The owner service did not accept the action.".into(),
            _ => "The outcome is still unknown.".into(),
        },
        _ => String::new(),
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

    #[tokio::test]
    async fn confirmed_voice_handoff_skips_the_tail_but_manual_stop_keeps_it() {
        let dir = tempfile::tempdir().expect("temp data");
        let (mut orch, mut app) =
            VoiceOrchestrator::build_headless_for_test(dir.path().into()).expect("headless");
        // The sink stays silent. Exercise the actual cancellation and handoff
        // after the acoustic gate has accepted the speaker.
        orch.cfg.apple_voice_processing = true;
        orch.barge_in.enable_voice_processing();
        orch.barge_in.set_mode(BargeInMode::Strict);
        let old_gen = orch.sink.begin_turn();
        orch.last_playback_active_at = Some(Instant::now());
        orch.execute_hard_interrupt(
            vec![0; 320],
            InterruptEventKind::HardInterruptVad,
            None,
            &mut app,
        );
        assert_ne!(old_gen, orch.sink.current_gen());
        assert!(orch.last_playback_active_at.is_none());
        assert_eq!(app.state, TurnState::Listening);

        orch.last_playback_active_at = Some(Instant::now());
        orch.execute_hard_interrupt(
            vec![],
            InterruptEventKind::HardInterruptManual,
            None,
            &mut app,
        );
        assert!(orch.last_playback_active_at.is_some());
    }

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

    #[test]
    fn formats_live_mcp_tool_speech_cleanly() {
        let fleet = serde_json::json!({
            "structuredContent": {
                "node": "xbabe2",
                "phase": "eval",
                "completed": 417,
                "total": 600
            }
        });
        assert_eq!(
            format_mcp_tool_speech("fleet.get_run_status", true, &fleet),
            "On xbabe2, the eval run is at 417 of 600 completed."
        );
        let git = serde_json::json!({
            "structuredContent": {
                "branch": "main",
                "status": "## main\n M Cargo.toml\n?? ops/demo/"
            }
        });
        assert_eq!(
            format_mcp_tool_speech("dev.git_status_diff", true, &git),
            "You are on branch main with 2 changed paths."
        );
        let args = normalize_mcp_tool_args(
            "fleet.get_run_status",
            &serde_json::json!({ "query": "xbabe2" }),
        );
        assert_eq!(args["node"], "xbabe2");
    }
}
