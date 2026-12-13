//! Only a busy Tape writer is retryable. Do not run lease acquisition, replay
//! or MCP discovery on the audio tick, or write half a turn on reconnection.
use super::{
    AppState, InterruptLogger, IsrConfig, McpClientHub, PersonaConfig, RuntimeHandle,
    SessionLogMeta, VoiceOrchestrator,
};
use isr_config::LayeredConfig;
use isr_tape::TapeOpenError;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

pub(super) struct Startup {
    pub config: LayeredConfig,
    pub persona: PersonaConfig,
    pub external_io: bool,
}

struct Connection {
    runtime: RuntimeHandle,
    hub: McpClientHub,
    servers: Vec<String>,
}

type Attempt = Result<Connection, TapeOpenError>;

impl Startup {
    fn connect(&self) -> Attempt {
        let runtime = RuntimeHandle::try_start(self.config.clone(), self.persona.clone())?;
        let hub = McpClientHub::new();
        let mut servers = vec![];
        if self.external_io {
            if let Ok(cwd) = std::env::current_dir() {
                servers = hub.attach_builtin_ts_servers(&cwd, &runtime);
                servers.extend(hub.attach_configured_servers(&self.config.mcp.server, &runtime));
                if !servers.is_empty() {
                    let _ = hub.refresh_world_state(&runtime);
                }
            }
        }
        Ok(Connection {
            runtime,
            hub,
            servers,
        })
    }
}

pub(super) struct Retry {
    startup: Arc<Startup>,
    next: Instant,
    pending: Option<oneshot::Receiver<Attempt>>,
}

impl VoiceOrchestrator {
    pub(super) fn start_tape(&mut self, startup: Startup, app: &mut AppState) {
        let attempt = startup.connect();
        self.finish_start(Arc::new(startup), attempt, app, false);
    }

    pub(super) fn poll_tape_start(&mut self, app: &mut AppState) {
        let Some(retry) = self.tape_retry.as_mut() else {
            return;
        };
        if self.active.is_some()
            || self.private_mode
            || app.private_mode
            || !app.live_partial.is_empty()
            || Instant::now() < retry.next
        {
            return;
        }
        let startup = Arc::clone(&retry.startup);
        if let Some(rx) = &mut retry.pending {
            let result = match rx.try_recv() {
                Ok(result) => result,
                Err(oneshot::error::TryRecvError::Empty) => return,
                Err(oneshot::error::TryRecvError::Closed) => {
                    Err(TapeOpenError::Failed("Tape startup task stopped".into()))
                }
            };
            self.tape_retry = None;
            self.finish_start(startup, result, app, true);
        } else {
            let (tx, rx) = oneshot::channel();
            retry.pending = Some(rx);
            tokio::task::spawn_blocking(move || {
                let _ = tx.send(startup.connect());
            });
        }
    }

    fn finish_start(
        &mut self,
        startup: Arc<Startup>,
        result: Attempt,
        app: &mut AppState,
        reconnecting: bool,
    ) {
        let Connection {
            runtime: rt,
            hub,
            servers,
        } = match result {
            Ok(c) => c,
            Err(e @ TapeOpenError::Busy { .. }) => {
                app.training.error=Some(format!("{e}. Training is paused. Close the other writer when ready. ISR will retry automatically."));
                self.tape_retry = Some(Retry {
                    startup,
                    next: Instant::now() + Duration::from_secs(1),
                    pending: None,
                });
                return;
            }
            Err(TapeOpenError::Failed(e)) => {
                eprintln!("[isr] Tape startup failed: {e}");
                app.training.error = Some(format!("Tape startup failed: {e}"));
                return;
            }
        };
        // Turns created without ownership are transient. Do not carry their
        // text or any in-progress audio into the first recorded prompt.
        if reconnecting {
            self.training_loader.invalidate();
            self.edit_gate.clear();
        }
        if let Some(asr) = self.asr.as_mut() {
            if reconnecting {
                asr.reset_active();
            }
            let phones = startup.config.audio.retain_phones
                && self
                    .cfg
                    .jsr_model_dir
                    .as_ref()
                    .is_some_and(|d| d.join("phone_head.safetensors").is_file());
            app.training.retain_audio =
                self.cfg.retain_training_audio || startup.config.audio.retain_audio == "keep";
            asr.capture_evidence(app.training.retain_audio, phones);
        }
        let Ok((session, conversation, _)) = rt.current_ids() else {
            app.training.error = Some("Cannot read session identity".into());
            return;
        };
        self.session_id = session;
        self.conversation_id = conversation;
        self.voice_rx = Some(rt.subscribe_voice());
        if !servers.is_empty() {
            let recovery = hub.clone();
            let runtime = rt.clone();
            tokio::spawn(async move {
                if recovery.reconcile_pending(&runtime).await.is_err() {
                    eprintln!("Unable to read pending tool receipts");
                }
            });
        }
        self.mcp_hub = hub;
        app.connected_mcp_servers = servers;
        if let Ok(solved) = rt.solved_theme() {
            app.apply_solved_theme(solved);
        }
        if let Ok(h) = rt.health() {
            app.total_tools = h.registered_tools;
            app.tape_head_seq = h.tape_head_seq;
            app.state_rev = h.state_rev;
            self.sync_privacy(h.private_mode, app);
            app.safety_read_only = h.safety_read_only;
        }
        if startup.external_io {
            let rt_http = rt.clone();
            tokio::spawn(async move {
                let _ = isr_mcp::serve_http(rt_http, isr_config::DEFAULT_HTTP_ADDR).await;
            });
        }
        self.runtime = Some(rt);
        self.interrupt_log = open_interrupt_log(&self.cfg, &self.session_id, app);
        app.training.error = None;
        if reconnecting {
            app.status_toast = Some("Tape connected. Recording new turns.".into());
        }
    }
}

fn open_interrupt_log(
    cfg: &IsrConfig,
    session_id: &str,
    app: &mut AppState,
) -> Option<InterruptLogger> {
    let log_path = cfg
        .interrupt_log_path
        .clone()
        .unwrap_or_else(|| cfg.data_dir.join("logs/interrupts.jsonl"));
    let wav_dir = if cfg.dump_interrupt_wavs && !cfg.no_audio && !cfg.apple_voice_processing {
        Some(cfg.data_dir.join("logs/wavs"))
    } else {
        None
    };
    match InterruptLogger::open(
        log_path,
        wav_dir,
        SessionLogMeta {
            session_id: session_id.to_owned(),
            barge_in_mode: cfg.barge_in_mode,
            soft_duck_ms: cfg.soft_duck_ms,
            hard_interrupt_ms: cfg.hard_interrupt_ms,
            hangover_ms: cfg.hangover_ms,
            tts_speed: cfg.tts_speed,
            speaker_id: cfg.speaker_id,
            trim_leading_silence: cfg.trim_leading_silence,
            mic_label: app.mic_label.clone(),
            sink_label: app.sink_label.clone(),
            fast_model: app.fast_model_label.clone(),
        },
    ) {
        Ok(logger) => {
            app.status_toast = Some(format!("Interrupt log: {}", logger.log_path().display()));
            Some(logger)
        }
        Err(e) => {
            eprintln!("[isr] Interrupt logger disabled: {e}");
            None
        }
    }
}
