//! Headless Conversation Runtime (`isr-runtime`): zero TUI/ratatui dependencies.
//! Wires together The Tape (`isr-tape`), World State (`isr-state`), Event-Sourced Memory &
//! Lessons (`isr-memory`), Unified Tool Plane (`isr-tools`), Floor Controller (`isr-floor`), and
//! PromptCompiler / ToolCallCodec (`isr-mind`).

use std::sync::{Arc, Mutex};

use chrono::Utc;
use isr_config::LayeredConfig;
use isr_core::{
    AttentionLevel, ChatMessage, ChatRole, ConsentScope, DeliveryAlignment, DeliveryEvidenceGrade,
    InitiativeDisposition, InputEvidenceLevel, LatencyStats, PersonaConfig, TapeEvent, TapePayload,
    TurnOutcome, TurnView, JSR_PIN_REV, XSR_PIN_REV,
};
use isr_floor::{evaluate_initiative, AgentTrack, FloorState, InitiativeInput, UserTrack};
use isr_memory::{MemoryKind, PromotionMemory};
use isr_mind::{compile_prompt, CodecKind, MindDelta, MindStreamFilter, PromptInput};
use isr_state::{StateLeaf, WorldStateTree};
use isr_tape::{TapeQuery, TapeStore};
use isr_tools::{
    evaluate_policy, OperationJournal, OperationState, PolicyDecision, PolicyInput, ToolRegistry,
};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeHealth {
    pub session_id: String,
    pub conversation_id: String,
    pub tape_head_seq: u64,
    pub generation_id: u64,
    pub decision_epoch: u64,
    pub lease_holder: Option<String>,
    pub private_mode: bool,
    pub state_leaves: usize,
    pub registered_tools: usize,
    pub memory_entries: usize,
    pub promoted_lessons: usize,
    pub floor_badge: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalSayReceipt {
    pub utterance_id: String,
    pub spoken_text: String,
    pub completed: bool,
    pub generation_id: u64,
    pub seq: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NotifyReceipt {
    pub disposition: InitiativeDisposition,
    pub reason: String,
    pub seq: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaseReceipt {
    pub holder: String,
    pub decision_epoch: u64,
}

struct RuntimeState {
    cfg: LayeredConfig,
    persona: PersonaConfig,
    session_id: String,
    conversation_id: String,
    generation_id: u64,
    decision_epoch: u64,
    lease_holder: Option<String>,
    private_mode: bool,
    hourly_initiatives: u32,
    floor: FloorState,
    world: WorldStateTree,
    memory: PromotionMemory,
    tools: ToolRegistry,
    operations: OperationJournal,
    history: Vec<ChatMessage>,
}

/// Shared handle to the headless ISR conversation runtime.
#[derive(Clone)]
pub struct RuntimeHandle {
    tape: TapeStore,
    state: Arc<Mutex<RuntimeState>>,
}

impl RuntimeHandle {
    pub fn start(cfg: LayeredConfig, persona: PersonaConfig) -> Result<Self, String> {
        let data_dir = cfg.expanded_data_dir();
        let tape = TapeStore::open(&data_dir)?;
        let session_id = format!("s_{}", Uuid::new_v4().simple());
        let conversation_id = format!("c_{}", Uuid::new_v4().simple());
        let config_sha = cfg.config_sha256()?;
        let tools = ToolRegistry::with_builtins();
        let catalog_sha = tools.catalog_sha256();
        let tool_count = tools.list().len();

        tape.append(
            session_id.clone(),
            conversation_id.clone(),
            None,
            0,
            new_trace_id(),
            "isr-runtime",
            TapePayload::SessionStart {
                isr_git_sha: env!("CARGO_PKG_VERSION").to_owned(),
                jsr_rev: JSR_PIN_REV.to_owned(),
                xsr_rev: XSR_PIN_REV.to_owned(),
                config_sha256: config_sha,
                persona_id: persona.name.clone(),
                mic_label: "headless-runtime".to_owned(),
                sink_label: "headless-runtime".to_owned(),
            },
        )?;

        tape.append(
            session_id.clone(),
            conversation_id.clone(),
            None,
            0,
            new_trace_id(),
            "isr-tools",
            TapePayload::ToolCatalog {
                catalog_sha256: catalog_sha,
                tool_count,
                added: tools.list().iter().map(|t| t.name.clone()).collect(),
                removed: vec![],
                changed: vec![],
            },
        )?;

        let mut world = WorldStateTree::new();
        world.put(StateLeaf {
            path: "isr/voice/speed".into(),
            value: serde_json::json!(persona.voice.speed),
            updated_at: Utc::now(),
            source: "isr-runtime".into(),
            ttl_ms: None,
            priority: AttentionLevel::Info,
            say_template: None,
        });
        world.put(StateLeaf {
            path: "isr/voice/speaker".into(),
            value: serde_json::json!(persona.voice.speaker),
            updated_at: Utc::now(),
            source: "isr-runtime".into(),
            ttl_ms: None,
            priority: AttentionLevel::Info,
            say_template: None,
        });

        let state = RuntimeState {
            cfg,
            persona,
            session_id,
            conversation_id,
            generation_id: 1,
            decision_epoch: 1,
            lease_holder: None,
            private_mode: false,
            hourly_initiatives: 0,
            floor: FloorState::default(),
            world,
            memory: PromotionMemory::new(),
            tools,
            operations: OperationJournal::default(),
            history: Vec::new(),
        };

        Ok(Self {
            tape,
            state: Arc::new(Mutex::new(state)),
        })
    }

    pub fn tape(&self) -> &TapeStore {
        &self.tape
    }

    pub fn subscribe_tape(&self) -> broadcast::Receiver<TapeEvent> {
        self.tape.subscribe()
    }

    pub fn health(&self) -> Result<RuntimeHealth, String> {
        let head_seq = self.tape.head_seq()?;
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok(RuntimeHealth {
            session_id: guard.session_id.clone(),
            conversation_id: guard.conversation_id.clone(),
            tape_head_seq: head_seq,
            generation_id: guard.generation_id,
            decision_epoch: guard.decision_epoch,
            lease_holder: guard.lease_holder.clone(),
            private_mode: guard.private_mode,
            state_leaves: guard.world.len(),
            registered_tools: guard.tools.list().len(),
            memory_entries: guard.memory.all().len(),
            promoted_lessons: guard.memory.promoted_lessons().len(),
            floor_badge: guard.floor.badge_state().badge().to_owned(),
        })
    }

    pub fn set_private_mode(&self, enabled: bool, actor: &str) -> Result<TapeEvent, String> {
        let (sid, cid, gen) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            guard.private_mode = enabled;
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
            )
        };
        let scope = if enabled {
            ConsentScope::Private
        } else {
            ConsentScope::Normal
        };
        self.tape.append(
            sid,
            cid,
            None,
            gen,
            new_trace_id(),
            actor,
            TapePayload::Consent {
                scope,
                actor: actor.to_owned(),
            },
        )
    }

    /// Put a live system-state value into World State and record `state.delta` onto the Tape.
    pub fn put_state(
        &self,
        path: String,
        value: serde_json::Value,
        source: String,
        priority: AttentionLevel,
        ttl_ms: Option<u64>,
    ) -> Result<TapeEvent, String> {
        let (sid, cid, gen) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            guard.world.put(StateLeaf {
                path: path.clone(),
                value: value.clone(),
                updated_at: Utc::now(),
                source: source.clone(),
                ttl_ms,
                priority,
                say_template: None,
            });
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
            )
        };
        self.tape.append(
            sid,
            cid,
            None,
            gen,
            new_trace_id(),
            source.clone(),
            TapePayload::StateDelta {
                path,
                value,
                source,
                priority,
                ttl_ms,
            },
        )
    }

    pub fn get_state_map(&self) -> Result<serde_json::Value, String> {
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        serde_json::to_value(guard.world.snapshot_map()).map_err(|e| e.to_string())
    }

    pub fn persona(&self) -> Result<PersonaConfig, String> {
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok(guard.persona.clone())
    }

    pub fn list_tools(&self) -> Result<Vec<isr_tools::ToolSpec>, String> {
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok(guard.tools.list().into_iter().cloned().collect())
    }

    pub fn register_tool(
        &self,
        spec: isr_tools::ToolSpec,
        auto_approve: bool,
    ) -> Result<String, String> {
        let (sid, cid, gen, cat_sha, count, added_name) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            let added_name = spec.name.clone();
            guard.tools.register(spec, auto_approve);
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
                guard.tools.catalog_sha256(),
                guard.tools.list().len(),
                added_name,
            )
        };
        self.tape.append(
            sid,
            cid,
            None,
            gen,
            new_trace_id(),
            "isr-tools",
            TapePayload::ToolCatalog {
                catalog_sha256: cat_sha.clone(),
                tool_count: count,
                added: vec![added_name],
                removed: vec![],
                changed: vec![],
            },
        )?;
        Ok(cat_sha)
    }

    /// Execute a full deterministic turn (Heard -> Known -> Thought -> Did -> Said -> TurnClose)
    /// using the shared `PromptCompiler`, `ToolRegistry` policy gate, and Tape recording.
    pub fn process_text_turn(
        &self,
        user_text: &str,
        raw_model_reply: &str,
        model_id: &str,
        src: &str,
    ) -> Result<TurnView, String> {
        let turn_id = format!("t_{}", Uuid::new_v4().simple());
        let trace_id = new_trace_id();
        let (sid, cid, gen, private_mode) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            guard.generation_id += 1;
            guard.floor.user = UserTrack::Silent;
            guard.floor.agent = AgentTrack::Planning;
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
                guard.private_mode,
            )
        };

        self.tape.append(
            sid.clone(),
            cid.clone(),
            Some(turn_id.clone()),
            gen,
            trace_id.clone(),
            src,
            TapePayload::TurnOpen {
                trigger: src.to_owned(),
            },
        )?;

        let heard_ev = self.tape.append(
            sid.clone(),
            cid.clone(),
            Some(turn_id.clone()),
            gen,
            trace_id.clone(),
            src,
            TapePayload::InputTyped {
                text: user_text.to_owned(),
            },
        )?;

        // Compile exact 8-slot prompt and freeze it in the content-addressed blob store.
        let (compiled, catalog_sha, digest) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            let digest = guard.world.compile_digest(
                user_text,
                Utc::now(),
                &guard.cfg.state.pins,
                guard.cfg.state.digest_tokens,
            );
            let facts: Vec<String> = guard
                .memory
                .retrieve_facts(user_text, 6)
                .into_iter()
                .map(|m| m.text)
                .collect();
            let lessons: Vec<String> = guard
                .memory
                .promoted_lessons()
                .into_iter()
                .map(|l| l.text.clone())
                .collect();
            let shortlist = guard
                .tools
                .shortlist_for_utterance(user_text, guard.cfg.tools.retrieved_slots);
            let catalog_sha = guard.tools.catalog_sha256();
            let compiled = compile_prompt(&PromptInput {
                persona: &guard.persona,
                tools: &shortlist,
                promoted_lessons: &lessons,
                slow_pinned_state: &digest.slow_pinned,
                history: &guard.history,
                volatile_state_delta: &digest.volatile_delta,
                retrieved_facts: &facts,
                user_utterance: user_text,
                low_conf_words: &[],
                codec: CodecKind::RouteJson,
                max_history_turns: 12,
            });
            (compiled, catalog_sha, digest)
        };

        let prompt_bytes = serde_json::to_vec(&compiled.messages).map_err(|e| e.to_string())?;
        let prompt_blob = self.tape.put_blob(&prompt_bytes)?;

        self.tape.append(
            sid.clone(),
            cid.clone(),
            Some(turn_id.clone()),
            gen,
            trace_id.clone(),
            "isr-mind",
            TapePayload::LlmRequest {
                role: "reflex".into(),
                model_id: model_id.to_owned(),
                adapter_gen: None,
                prompt_format_id: compiled.prompt_format_id,
                prompt_blob_sha256: prompt_blob,
                catalog_sha256: catalog_sha,
                digest_sha256: digest.digest_sha256,
                state_digest_preview: digest.volatile_delta,
                evidence_level: InputEvidenceLevel::IsrRequestExact,
                observed_through_seq: heard_ev.seq,
            },
        )?;

        // Parse stream through MindStreamFilter separating spoken text and tool calls.
        let mut filter = MindStreamFilter::new();
        let mut deltas = filter.push(raw_model_reply);
        deltas.extend(filter.finish());

        let mut spoken_parts = Vec::new();
        let mut tool_hops = 0u32;

        for delta in deltas {
            match delta {
                MindDelta::Speak(s) => spoken_parts.push(s),
                MindDelta::Call(call) => {
                    tool_hops += 1;
                    let call_id = format!("call_{}", Uuid::new_v4().simple());
                    let (op_id, card_sha, decision, tool_result_val) = {
                        let mut guard = self
                            .state
                            .lock()
                            .map_err(|_| "runtime mutex poisoned".to_owned())?;
                        let spec = guard.tools.get(&call.name).cloned();
                        match spec {
                            Some(spec) if guard.tools.is_pin_valid(&spec.name) => {
                                let dec = evaluate_policy(&PolicyInput {
                                    spec: &spec,
                                    args: &call.args,
                                    tainted: false,
                                    cited_utterance_seq: Some(heard_ev.seq),
                                    owner_channel_approved: false,
                                    asr_confidence: Some(1.0),
                                });
                                let op = guard.operations.request(
                                    &format!("{turn_id}:{call_id}"),
                                    &spec.name,
                                    &call.args,
                                )?;
                                let result = match dec {
                                    PolicyDecision::Allow | PolicyDecision::Announce => {
                                        guard.operations.transition(
                                            &op.operation_id,
                                            OperationState::Requested,
                                            OperationState::Dispatching,
                                            None,
                                        )?;
                                        let out = execute_builtin(
                                            &spec.name, &call.args, &mut guard, &turn_id,
                                        );
                                        guard.operations.transition(
                                            &op.operation_id,
                                            OperationState::Dispatching,
                                            OperationState::Succeeded,
                                            Some(out.clone()),
                                        )?;
                                        Ok(out)
                                    }
                                    PolicyDecision::ConfirmReadback { ref prompt }
                                    | PolicyDecision::RequireSecondChannel { ref prompt } => {
                                        Err(prompt.clone())
                                    }
                                    PolicyDecision::Deny { ref reason } => Err(reason.clone()),
                                };
                                (op.operation_id, spec.definition_sha256(), dec, result)
                            }
                            Some(_) => (
                                "unapproved_pin".to_owned(),
                                String::new(),
                                PolicyDecision::Deny {
                                    reason: "tool definition changed; approval required".into(),
                                },
                                Err("tool definition changed; run `isr tool approve`".into()),
                            ),
                            None => (
                                "unknown_tool".to_owned(),
                                String::new(),
                                PolicyDecision::Deny {
                                    reason: format!("unknown tool '{}'", call.name),
                                },
                                Err(format!("unknown tool '{}'", call.name)),
                            ),
                        }
                    };

                    self.tape.append(
                        sid.clone(),
                        cid.clone(),
                        Some(turn_id.clone()),
                        gen,
                        trace_id.clone(),
                        "isr-tools",
                        TapePayload::ToolCall {
                            call_id: call_id.clone(),
                            operation_id: op_id.clone(),
                            tool_name: call.name.clone(),
                            args: call.args.clone(),
                            codec: call.codec.as_str().to_owned(),
                            card_sha256: card_sha,
                            tainted: false,
                            cited_utterance_seq: Some(heard_ev.seq),
                        },
                    )?;

                    let (ok, preview) = match tool_result_val {
                        Ok(val) => {
                            let p = val.to_string();
                            if let Some(say) = val.get("spoken").and_then(|v| v.as_str()) {
                                spoken_parts.push(say.to_owned());
                            }
                            (true, p)
                        }
                        Err(msg) => {
                            if matches!(
                                decision,
                                PolicyDecision::ConfirmReadback { .. }
                                    | PolicyDecision::RequireSecondChannel { .. }
                            ) {
                                spoken_parts.push(msg.clone());
                            }
                            (false, msg)
                        }
                    };
                    let res_blob = self.tape.put_blob(preview.as_bytes())?;
                    self.tape.append(
                        sid.clone(),
                        cid.clone(),
                        Some(turn_id.clone()),
                        gen,
                        trace_id.clone(),
                        "isr-tools",
                        TapePayload::ToolResult {
                            call_id,
                            operation_id: op_id,
                            ok,
                            outcome_unknown: false,
                            result_blob_sha256: res_blob,
                            preview,
                            latency_ms: 0.4,
                            state_writes: vec![],
                        },
                    )?;
                }
            }
        }

        let spoken_text = spoken_parts.join(" ").trim().to_owned();
        let raw_blob = self.tape.put_blob(raw_model_reply.as_bytes())?;
        self.tape.append(
            sid.clone(),
            cid.clone(),
            Some(turn_id.clone()),
            gen,
            trace_id.clone(),
            "isr-mind",
            TapePayload::LlmResponse {
                raw_blob_sha256: raw_blob,
                preview: spoken_text.clone(),
                tokens: spoken_text.split_whitespace().count(),
                cancelled: false,
                shadow: false,
            },
        )?;

        self.tape.append(
            sid.clone(),
            cid.clone(),
            Some(turn_id.clone()),
            gen,
            trace_id.clone(),
            "isr-tts",
            TapePayload::TtsPlayed {
                spoken_text: spoken_text.clone(),
                unspoken_text: String::new(),
                played_samples: (spoken_text.len() as u64) * 600,
                alignment: DeliveryAlignment::AsrPrefix,
                evidence_grade: DeliveryEvidenceGrade::HeadlessSilent,
                device_latency_ms: 0.0,
                loopback_wer: Some(0.0),
            },
        )?;

        let outcome = if private_mode {
            TurnOutcome::Private
        } else {
            TurnOutcome::Completed
        };
        self.tape.append(
            sid,
            cid,
            Some(turn_id.clone()),
            gen,
            trace_id,
            "isr-runtime",
            TapePayload::TurnClose {
                outcome,
                latencies: LatencyStats::default(),
                tokens: spoken_text.split_whitespace().count(),
                tool_hops,
                segments: 1,
            },
        )?;

        {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            guard.floor.agent = AgentTrack::Idle;
            guard
                .history
                .push(ChatMessage::new(ChatRole::User, user_text));
            if !spoken_text.is_empty() {
                guard
                    .history
                    .push(ChatMessage::new(ChatRole::Assistant, spoken_text));
            }
        }

        self.tape
            .project_turn(&turn_id)?
            .ok_or_else(|| "failed to project completed turn".to_owned())
    }

    pub fn say_external(
        &self,
        caller: &str,
        text: &str,
        _priority: AttentionLevel,
    ) -> Result<ExternalSayReceipt, String> {
        let utt_id = format!("utt_{}", Uuid::new_v4().simple());
        let (sid, cid, gen, speaker, speed) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            guard.generation_id += 1;
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
                guard.persona.voice.speaker,
                guard.persona.voice.speed,
            )
        };
        let trace = new_trace_id();
        self.tape.append(
            sid.clone(),
            cid.clone(),
            Some(utt_id.clone()),
            gen,
            trace.clone(),
            caller,
            TapePayload::TtsSegmentStart {
                segment_index: 0,
                speaker_id: speaker,
                speed,
                source: format!("external:{caller}"),
            },
        )?;
        let played = self.tape.append(
            sid,
            cid,
            Some(utt_id.clone()),
            gen,
            trace,
            caller,
            TapePayload::TtsPlayed {
                spoken_text: text.trim().to_owned(),
                unspoken_text: String::new(),
                played_samples: (text.len() as u64) * 600,
                alignment: DeliveryAlignment::Interp,
                evidence_grade: DeliveryEvidenceGrade::HeadlessSilent,
                device_latency_ms: 0.0,
                loopback_wer: None,
            },
        )?;
        Ok(ExternalSayReceipt {
            utterance_id: utt_id,
            spoken_text: text.trim().to_owned(),
            completed: true,
            generation_id: gen,
            seq: played.seq,
        })
    }

    pub fn notify(
        &self,
        caller: &str,
        title: &str,
        level: AttentionLevel,
        allow_page: bool,
    ) -> Result<NotifyReceipt, String> {
        let (sid, cid, gen, disp, reason) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            let (disp, reason) = evaluate_initiative(InitiativeInput {
                level,
                floor: guard.floor,
                dnd: guard.cfg.initiative.dnd,
                hourly_used: guard.hourly_initiatives,
                hourly_budget: guard.cfg.initiative.budget_per_hour,
                allow_page,
                is_duplicate: false,
                is_stale: false,
            });
            if disp == InitiativeDisposition::SpeakNow {
                guard.hourly_initiatives += 1;
            }
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
                disp,
                reason,
            )
        };
        let ev = self.tape.append(
            sid,
            cid,
            None,
            gen,
            new_trace_id(),
            caller,
            TapePayload::InitiativeDecision {
                title: title.to_owned(),
                level,
                disposition: disp,
                reason: reason.to_owned(),
            },
        )?;
        Ok(NotifyReceipt {
            disposition: disp,
            reason: reason.to_owned(),
            seq: ev.seq,
        })
    }

    pub fn interrupt(&self, caller: &str, reason: &str) -> Result<u64, String> {
        let (sid, cid, new_gen) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            guard.generation_id += 1;
            guard.floor.agent = AgentTrack::Idle;
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
            )
        };
        self.tape.append(
            sid,
            cid,
            None,
            new_gen,
            new_trace_id(),
            caller,
            TapePayload::TtsCancel {
                reason: reason.to_owned(),
                spk_sample: 0,
            },
        )?;
        Ok(new_gen)
    }

    pub fn acquire_decision_lease(&self, holder: &str) -> Result<LeaseReceipt, String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        guard.decision_epoch += 1;
        guard.lease_holder = Some(holder.to_owned());
        Ok(LeaseReceipt {
            holder: holder.to_owned(),
            decision_epoch: guard.decision_epoch,
        })
    }

    pub fn validate_decision_lease(&self, holder: &str, expected_epoch: u64) -> Result<(), String> {
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        if guard.lease_holder.as_deref() != Some(holder) || guard.decision_epoch != expected_epoch {
            return Err(format!(
                "stale decision lease: holder={holder}, expected_epoch={expected_epoch}, active={:?}@{}",
                guard.lease_holder, guard.decision_epoch
            ));
        }
        Ok(())
    }

    pub fn propose_memory(
        &self,
        text: &str,
        proposer: &str,
        turn_id: &str,
        user_explicit: bool,
    ) -> Result<String, String> {
        let (id, state, sid, cid, gen) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            let id = guard
                .memory
                .propose(MemoryKind::Fact, text, proposer, turn_id, user_explicit);
            let st = guard
                .memory
                .all()
                .iter()
                .find(|m| m.id == id)
                .map(|m| m.state)
                .unwrap_or(isr_core::MemoryPromotionState::Shadow);
            (
                id,
                st,
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
            )
        };
        self.tape.append(
            sid,
            cid,
            Some(turn_id.to_owned()),
            gen,
            new_trace_id(),
            proposer,
            TapePayload::MemoryTransition {
                item_id: id.clone(),
                text: text.to_owned(),
                state,
                evidence_turn_ids: vec![turn_id.to_owned()],
                proposer: proposer.to_owned(),
            },
        )?;
        Ok(id)
    }

    pub fn search_memory(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<isr_memory::MemoryEntry>, String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok(guard.memory.retrieve_facts(query, limit))
    }

    pub fn record_human_label(
        &self,
        target_turn_id: &str,
        decision: &str,
        edited_text: Option<String>,
        blind_pair_choice: Option<String>,
        actor: &str,
    ) -> Result<TapeEvent, String> {
        let (sid, cid, gen) = {
            let guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
            )
        };
        self.tape.append(
            sid,
            cid,
            Some(target_turn_id.to_owned()),
            gen,
            new_trace_id(),
            actor,
            TapePayload::HumanLabel {
                target_turn_id: target_turn_id.to_owned(),
                decision: decision.to_owned(),
                edited_text,
                blind_pair_choice,
            },
        )
    }

    pub fn query_tape(&self, q: &TapeQuery) -> Result<Vec<TapeEvent>, String> {
        self.tape.query_events(q)
    }

    pub fn recent_turns(&self, limit: usize) -> Result<Vec<TurnView>, String> {
        self.tape.recent_turns(limit)
    }
}

fn execute_builtin(
    name: &str,
    args: &serde_json::Value,
    state: &mut RuntimeState,
    turn_id: &str,
) -> serde_json::Value {
    match name {
        "time.now" => {
            let spoken = chrono::Local::now()
                .format("It is %I:%M %p on %A, %B %-d.")
                .to_string();
            serde_json::json!({ "spoken": spoken })
        }
        "memory.save" => {
            let fact = args
                .get("fact")
                .or_else(|| args.get("query"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let id = state
                .memory
                .propose(MemoryKind::Fact, fact, "user_voice", turn_id, true);
            serde_json::json!({ "id": id, "state": "proposed" })
        }
        "state.query" => {
            let prefix = args.get("prefix").and_then(|v| v.as_str()).unwrap_or("");
            let matches: Vec<_> = state
                .world
                .query_prefix(prefix)
                .into_iter()
                .map(|l| serde_json::json!({"path": l.path, "value": l.value, "source": l.source}))
                .collect();
            serde_json::json!({ "leaves": matches })
        }
        "tools.search" => {
            let q = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let found: Vec<_> = state
                .tools
                .shortlist_for_utterance(q, 8)
                .into_iter()
                .map(|t| serde_json::json!({"name": t.name, "description": t.description}))
                .collect();
            serde_json::json!({ "tools": found })
        }
        "runtime.diagnostics" => serde_json::json!({
            "floor": state.floor.badge_state().badge(),
            "state_leaves": state.world.len(),
            "tools": state.tools.list().len(),
            "private_mode": state.private_mode
        }),
        _ => serde_json::json!({ "status": "ok" }),
    }
}

fn new_trace_id() -> String {
    format!("00-{}-0000000000000001-01", Uuid::new_v4().simple())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_runtime_records_full_six_lane_turn_and_tool_call() {
        let dir = std::env::temp_dir().join(format!("isr-rt-test-{}", Uuid::new_v4()));
        let mut cfg = LayeredConfig::default();
        cfg.paths.data_dir = dir.display().to_string();

        let rt = RuntimeHandle::start(cfg, PersonaConfig::default()).expect("start runtime");
        rt.put_state(
            "fleet/xbabe2/run".into(),
            serde_json::json!("417/600 running"),
            "mcp:fleet".into(),
            AttentionLevel::Info,
            Some(3000),
        )
        .expect("put state");

        let tv = rt
            .process_text_turn(
                "What time is it and check diagnostics?",
                "[[time.now {}]] [[runtime.diagnostics {}]] All systems green.",
                "Qwen3.5-4B-4bit",
                "test",
            )
            .expect("process turn");

        assert_eq!(tv.tool_calls.len(), 2);
        assert!(tv.tool_calls.iter().all(|t| t.ok == Some(true)));
        assert!(tv.spoken_text.contains("All systems green."));
        assert_eq!(tv.outcome, Some(TurnOutcome::Completed));
        assert!(rt.tape().verify_chain().expect("verify").valid);

        // Decision lease fencing
        let lease = rt.acquire_decision_lease("claude-code").expect("lease");
        assert!(rt
            .validate_decision_lease("claude-code", lease.decision_epoch)
            .is_ok());
        assert!(rt
            .validate_decision_lease("other-host", lease.decision_epoch)
            .is_err());

        drop(rt);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
