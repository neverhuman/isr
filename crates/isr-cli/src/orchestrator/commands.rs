//! Command execution is independent of the prompt compiler and model stream.
use super::{
    AppState, DisplayTurn, Instant, LatencyStats, TapePayload, TurnState, Uuid, VoiceOrchestrator,
};
use crate::commands::{
    self,
    acoustic::Prediction,
    practice::Mode,
    stream::{resolve_audio, Tracker},
    Entry, AUDIT,
};
use tokio::sync::oneshot;

#[derive(Default)]
pub(super) struct Commands {
    pub(super) tracker: Tracker,
    job: Option<Job>,
    pub(super) playback: Option<Playback>,
}
pub(super) struct Playback {
    pub(super) gen: u64,
    pub(super) alignment: Option<super::AlignmentTracker>,
    pub(super) text: String,
    turn: String,
}
#[derive(Clone, Copy)]
enum MatchSource {
    Exact,
    Agreement,
    Confirmed,
}

struct Job {
    turn: String,
    input: String,
    id: String,
    start: Instant,
    result: oneshot::Receiver<Result<String, String>>,
}

impl VoiceOrchestrator {
    pub(crate) fn reset_command_audio(&mut self, app: &mut AppState) {
        self.commands.tracker.reset();
        app.live_partial.clear();
        app.commands.preview.clear();
        if let Some(asr) = &mut self.asr {
            asr.reset_active();
        }
    }
    pub(crate) fn begin_command_practice(&mut self, app: &mut AppState) {
        if self.runtime.is_none()
            || self.private_mode
            || app.private_mode
            || app.safety_read_only
            || app.muted
            || self.active.is_some()
            || self.sink.is_playing()
            || self.commands.job.is_some()
            || self.commands.playback.is_some()
            || app.editor.is_some()
            || !app.pending_approvals.is_empty()
            || !app.commands.ready
            || app.commands.busy()
        {
            app.commands.note =
                "Practice needs an idle session with the mic on and writable command storage."
                    .into();
            return;
        }
        self.reset_command_audio(app);
        app.commands.practice_visible = false;
        app.commands.mode = Mode::Practice(Default::default());
        app.state = TurnState::Listening;
    }

    pub(super) fn stream_command(&mut self, pcm: &[i16], app: &mut AppState) {
        // Capture can begin while the library is loading. Keep features
        // from the first packets until the worker publishes the classifier.
        if self.private_mode
            || app.private_mode
            || !app.commands.needs_audio()
            || app.editor.is_some()
        {
            return;
        }
        if self
            .commands
            .tracker
            .push(pcm, &app.commands.lib.classifier)
            && app.commands_visible()
        {
            app.commands.preview = self.commands.tracker.preview(app.commands.entries());
        }
    }

    pub(super) fn can_fast_endpoint(&self, app: &AppState) -> bool {
        !self.private_mode
            && !app.private_mode
            && !app.muted
            && !app.commands.busy()
            && !app.commands.modal()
            && !app.input_mode
            && !app.command_palette_open
            && app.pending_approvals.is_empty()
            && app.editor.is_none()
            && self.active.is_none()
            && !self.sink.is_playing()
            && !app.live_partial.is_empty()
            && self.commands.tracker.fast_endpoint(
                &app.live_partial,
                &app.commands.lib.index,
                app.commands.entries(),
            )
            && !self
                .runtime
                .as_ref()
                .is_some_and(|rt| rt.is_editor_input(&app.live_partial))
            && self.cfg.wake_word.as_ref().is_none_or(|ww| {
                self.wake_window_until.is_some_and(|u| u > Instant::now())
                    || super::match_wake_word(&app.live_partial, ww).is_some()
            })
    }

    pub(super) fn end_command(&mut self, app: &mut AppState) -> Option<Prediction> {
        app.commands.preview.clear();
        self.commands.tracker.finish(&app.commands.lib.classifier)
    }

    pub(super) fn route_local(
        &mut self,
        input: &str,
        prediction: Option<Prediction>,
        app: &mut AppState,
    ) -> bool {
        if isr_runtime::is_session_query(input)
            || app.editor.is_some()
            || self
                .runtime
                .as_ref()
                .is_some_and(|r| r.is_editor_input(input))
            || isr_tools::match_reflex(input).is_some()
        {
            return false;
        }
        let key = commands::normalize(input);
        let control = commands::control(&key);
        let exact = app.commands.lib.index.find(&key);
        let candidate = prediction.and_then(|p| {
            resolve_audio(&key, &p, &app.commands.lib.index, app.commands.entries())
                .map(|(i, auto)| (i, auto, p))
        });
        if control.is_none() && exact.is_none() && candidate.is_none() {
            return false;
        }
        if self.private_mode
            || app.private_mode
            || !app.pending_approvals.is_empty()
            || app.commands.modal()
        {
            app.status_toast = Some("Command unavailable in this mode.".into());
            return true;
        }
        if let Some(add) = control {
            app.show_commands();
            if add && app.commands.ready && !app.commands.busy() && !app.safety_read_only {
                app.commands.edit(false);
            }
            return true;
        }
        if let Some(i) = exact {
            let entry = app.commands.entries()[i].clone();
            if entry.action == AUDIT {
                self.confirm_command(i, "Matched the complete phrase.".into(), app);
            } else {
                self.launch_command(entry, input.to_owned(), MatchSource::Exact, app);
            }
        } else if let Some((i, automatic, p)) = candidate {
            if automatic {
                self.launch_command(
                    app.commands.entries()[i].clone(),
                    input.to_owned(),
                    MatchSource::Agreement,
                    app,
                );
                return true;
            }
            self.confirm_command(
                i,
                format!(
                    "Audio similarity {:.2}   ·   margin {:.2}   ·   JSR heard “{}”",
                    p.score,
                    p.margin,
                    input
                        .chars()
                        .filter(|c| !c.is_control())
                        .take(100)
                        .collect::<String>()
                ),
                app,
            );
        }
        true
    }

    fn confirm_command(&mut self, index: usize, reason: String, app: &mut AppState) {
        if app.commands.busy()
            || app.input_mode
            || app.command_palette_open
            || app.safety_read_only && app.commands.entries()[index].action == AUDIT
        {
            app.status_toast = Some("Command confirmation unavailable right now.".into());
            return;
        }
        app.show_commands();
        app.commands.cursor = index;
        app.commands.confirmation_visible = false;
        app.commands.mode = Mode::Confirm {
            at: Instant::now(),
            reason,
        };
        self.reset_command_audio(app);
    }
    pub(crate) fn test_command(&mut self, app: &mut AppState, confirmed: bool) {
        if app.private_mode
            || self.private_mode
            || !app.pending_approvals.is_empty()
            || self.active.is_some()
            || app.editor.is_some()
        {
            return;
        }
        let e = app.commands.current().clone();
        if e.action == AUDIT && !confirmed {
            self.confirm_command(
                app.commands.cursor,
                "Selected from the local keyboard.".into(),
                app,
            );
            return;
        }
        self.launch_command(
            e.clone(),
            e.label,
            if confirmed {
                MatchSource::Confirmed
            } else {
                MatchSource::Exact
            },
            app,
        );
    }
    fn launch_command(&mut self, e: Entry, input: String, source: MatchSource, app: &mut AppState) {
        let confirmed = matches!(source, MatchSource::Confirmed);
        if e.action == AUDIT
            && (!confirmed
                || app.safety_read_only
                || !self.runtime.as_ref().is_some_and(|r| {
                    r.is_safety_read_only() == Ok(false) && r.is_private_mode() == Ok(false)
                }))
        {
            app.commands.note = "The audit needs a writable local session.".into();
            return;
        }
        let id = e.action.clone();
        let turn = Uuid::new_v4().to_string();
        let start = Instant::now();
        let (tx, result) = oneshot::channel();
        if let Some(rt) = &self.runtime {
            // Store only the allowlisted action identifier. User phrases and
            // practice audio belong to the independent playground manifest.
            let receipt = rt.tape().append(
                self.session_id.clone(),
                self.conversation_id.clone(),
                Some(turn.clone()),
                self.sink.current_gen(),
                "instant",
                "isr-commands",
                TapePayload::CommandFired {
                    command_id: id.clone(),
                    matched_by: match source {
                        MatchSource::Confirmed => "keyboard-confirmed",
                        MatchSource::Agreement => "audio-text-agreement",
                        MatchSource::Exact => "exact",
                    }
                    .into(),
                    phase: "endpoint".into(),
                    scope: "local".into(),
                    asr_conf: None,
                    owner_prob: None,
                    reverted: false,
                },
            );
            if receipt.is_err() && id == AUDIT {
                app.commands.note = "Unable to record the audit request.".into();
                return;
            }
        }
        app.commands.outcome = format!("Checking {}…", e.title());
        app.status_toast = Some(app.commands.outcome.clone());
        app.state = TurnState::Thinking;
        tokio::task::spawn_blocking(move || {
            let _ = tx.send(commands::answer(&e, confirmed));
        });
        self.commands.job = Some(Job {
            turn,
            input,
            id,
            start,
            result,
        });
    }
    pub(super) fn cancel_command(&mut self, app: &mut AppState) {
        // A late reply must not speak over the next user or a new session.
        if self.commands.job.take().is_some() {
            app.commands.outcome.clear();
            app.state = TurnState::Listening;
        }
    }
    pub(super) fn poll_commands(&mut self, app: &mut AppState) {
        if let Some(playback) = &self.commands.playback {
            if playback.gen != self.sink.current_gen() {
                self.commands.playback = None;
            } else if let Some(alignment) = playback
                .alignment
                .as_ref()
                .filter(|_| !self.sink.is_playing())
            {
                if let Some(turn) = app
                    .turns
                    .iter_mut()
                    .rev()
                    .find(|t| t.turn_id == playback.turn)
                {
                    turn.assistant_spoken =
                        alignment.spoken_prefix(&playback.text, self.sink.turn_samples_played());
                    turn.assistant_unspoken = playback
                        .text
                        .strip_prefix(&turn.assistant_spoken)
                        .unwrap_or(&playback.text)
                        .trim()
                        .into();
                }
                self.recent_ai_spoken = Some((
                    Instant::now(),
                    alignment.played_window_at_rate(
                        &playback.text,
                        self.sink.turn_samples_played(),
                        self.sink.input_sample_rate(),
                    ),
                ));
                self.commands.playback = None;
                if self.active.is_none() && !app.muted && app.state == TurnState::Speaking {
                    app.state = TurnState::Listening;
                }
            }
        }
        if app.commands.modal()
            && (!app.commands_visible()
                || self.private_mode
                || app.private_mode
                || !app.pending_approvals.is_empty()
                || app.editor.is_some()
                || matches!(app.commands.mode, Mode::Practice(_))
                    && (app.muted || app.safety_read_only))
        {
            app.commands.mode = Mode::Browse;
            self.reset_command_audio(app);
        }
        let Some(job) = self.commands.job.as_mut() else {
            return;
        };
        let reply = match job.result.try_recv() {
            Ok(r) => r.unwrap_or_else(|e| e),
            Err(oneshot::error::TryRecvError::Empty) => return,
            Err(_) => "Command worker stopped.".into(),
        };
        let Some(job) = self.commands.job.take() else {
            return;
        };
        if self.private_mode || app.private_mode {
            return;
        }
        let msg: String = reply
            .chars()
            .map(|c| if c.is_control() { ' ' } else { c })
            .take(512)
            .collect();
        let ms = job.start.elapsed().as_secs_f64() * 1000.;
        app.commands.outcome = format!("{}   ·   {:.1} ms   ·   {}", job.id, ms, msg);
        app.status_toast = Some(msg.clone());
        app.turns.push(DisplayTurn {
            turn_id: job.turn.clone(),
            user_live: job.input.clone(),
            user_text: job.input,
            user_refined: false,
            assistant_spoken: String::new(),
            assistant_unspoken: msg.clone(),
            was_interrupted: false,
            interrupted_at_ms: None,
            latencies: LatencyStats::default(),
            teacher_review: None,
            human_override: None,
            tool_badge: Some(format!("command:{}", job.id)),
        });
        if self.active.is_none()
            && !self.sink.is_playing()
            && !app.commands.modal()
            && app.live_partial.is_empty()
        {
            if self.tts.is_some() {
                self.speak_direct(&msg, app);
                self.commands.playback = Some(Playback {
                    gen: self.sink.current_gen(),
                    text: msg,
                    turn: job.turn,
                    alignment: None,
                });
            } else {
                app.state = TurnState::Listening;
            }
        } else if self.active.is_none() && app.state == TurnState::Thinking && !app.muted {
            app.state = TurnState::Listening;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn only_a_complete_local_request_can_propose_an_acoustic_action() {
        let dir = tempfile::tempdir().unwrap();
        let (mut orch, mut app) =
            VoiceOrchestrator::build_headless_for_test(dir.path().into()).unwrap();
        let prediction = Some(Prediction {
            label: AUDIT.into(),
            score: 0.93,
            margin: 0.25,
            accepted: true,
            centroid_agrees: true,
        });
        for input in [
            "",
            "Don't run January oddit",
            "explain how to run an audit",
            "audit then cancel",
            "stop",
        ] {
            assert!(!orch.route_local(input, prediction.clone(), &mut app));
        }
        assert!(orch.route_local("RUN JANUARY ODDIT", prediction, &mut app));
        assert!(matches!(app.commands.mode, Mode::Confirm { .. }));
        assert_eq!(app.commands.current().action, AUDIT);
        assert!(orch.commands.job.is_none() && orch.active.is_none());
        app.commands.mode = Mode::Browse;
        orch.submit_text("  how many screens\n".into(), &mut app, false);
        assert!(orch.commands.job.is_none() && !app.commands.modal());
    }
}
