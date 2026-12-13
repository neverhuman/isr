//! Headless Conversation Runtime (`isr-runtime` v1.0.0 — J.A.R.V.I.S. Main Hub):
//! Zero TUI/ratatui dependencies.
//! Wires together The Tape (`isr-tape`), World State v2 + Undo Ring + WatchEngine (`isr-state`),
//! OKLCH Constraint-Solved Themes (`isr-theme`), Event-Sourced Memory & Lessons (`isr-memory`),
//! Unified Tool Plane + Tier-0 Reflex + Settings Registry (`isr-tools`), Floor Controller
//! (`isr-floor`), and KV-Stable PromptCompiler / ToolCallCodec (`isr-mind`).

pub mod actions;
mod editor;
pub use editor::EditorView;
mod finality;
pub use finality::Finality;
mod gateway;
mod hub;
mod memory;
mod selfstate;
mod session;
pub use session::{is_session_query, SessionAnswer};
mod shortcuts;
pub use gateway::{Dispatch, PendingReceipt};
mod link;
pub use link::local_endpoint;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use actions::{eval_arithmetic, format_duration_spoken, format_number_spoken, parse_watch_op};
use chrono::{DateTime, Duration, Utc};
use isr_config::LayeredConfig;
use isr_core::{
    AttentionLevel, ChatMessage, ChatRole, ConsentScope, DeliveryAlignment, DeliveryEvidenceGrade,
    InitiativeDisposition, InputEvidenceLevel, LatencyStats, MemoryPromotionState, PersonaConfig,
    TapeEvent, TapePayload, TapeWordConfidence, TurnOutcome, TurnView, JSR_PIN_REV, XSR_PIN_REV,
};
use isr_floor::{evaluate_initiative, AgentTrack, FloorState, InitiativeInput, UserTrack};
use isr_memory::{MemoryEntry, MemoryKind, PromotionMemory};
use isr_mind::{
    try_compile_prompt, CodecKind, CompiledPrompt, MindDelta, MindStreamFilter, PromptInput,
};
use isr_state::{CompiledStateDigest, StateLeaf, StateOp, WatchEngine, WatchSpec, WorldStateTree};
use isr_tape::{TapeQuery, TapeStore};
use isr_theme::{
    all_presets, preset_seed, solve_theme, Polarity, ResolvedPolarity, SolvedTheme, ThemePatch,
    ThemeSeed,
};
use isr_tools::{
    evaluate_policy, match_reflex, OperationJournal, OperationState, PolicyDecision, PolicyInput,
    SettingsRegistry, ToolRegistry, ToolSpec,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::broadcast;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeHealth {
    pub session_id: String,
    pub conversation_id: String,
    pub tape_head_seq: u64,
    pub state_rev: u64,
    pub generation_id: u64,
    pub decision_epoch: u64,
    pub lease_holder: Option<String>,
    pub private_mode: bool,
    pub safety_read_only: bool,
    pub state_leaves: usize,
    pub registered_tools: usize,
    pub memory_entries: usize,
    pub promoted_lessons: usize,
    pub pending_approvals: usize,
    pub active_timers: usize,
    pub active_watches: usize,
    pub active_theme: String,
    pub theme_mode: String,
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

/// Live voice/UI command pushed from `RuntimeHandle` to any attached live TUI / audio engine.
#[derive(Debug, Clone)]
pub enum LiveVoiceCommand {
    Speak {
        utterance_id: String,
        text: String,
        priority: AttentionLevel,
    },
    Interrupt {
        reason: String,
        generation_id: u64,
    },
    ThemeSync {
        solved: SolvedTheme,
    },
    LayoutSync {
        layout: String,
    },
    MuteSync {
        muted: bool,
    },
    BargeInSync {
        enabled: bool,
    },
    VoiceSpeedSync {
        speed: f32,
    },
    VoiceSpeakerSync {
        speaker: usize,
    },
    PrivateModeSync {
        enabled: bool,
    },
    ReadOnlySync {
        enabled: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionCard {
    pub title: String,
    pub summary: String,
    pub badge: String,
    pub undo_token: Option<String>,
    pub details: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionReceipt {
    pub ok: bool,
    pub tool_name: String,
    pub spoken_summary: String,
    pub undo_token: Option<String>,
    pub ui_card: Option<ActionCard>,
    pub state_rev: u64,
    pub pending_approval_id: Option<String>,
    pub data: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingApproval {
    pub id: String,
    pub tool_name: String,
    pub speakable: String,
    pub args: Value,
    pub reason: String,
    pub requires_second_channel: bool,
    pub created_at: DateTime<Utc>,
    pub turn_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveTimer {
    pub id: String,
    pub label: String,
    pub fires_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
    pub is_focus: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroStep {
    pub tool: String,
    pub args: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceMacro {
    pub name: String,
    pub steps: Vec<MacroStep>,
}

struct RuntimeState {
    cards: isr_tools::cards::Catalog,
    self_state: selfstate::SelfStateTracker,
    route_counts: BTreeMap<String, u64>,
    assist: Option<(String, Vec<String>)>,
    profile_rules: Vec<String>,
    hub: hub::Hub,
    dispatched: std::collections::BTreeSet<String>,
    cfg: LayeredConfig,
    persona: PersonaConfig,
    session_id: String,
    conversation_id: String,
    generation_id: u64,
    decision_epoch: u64,
    lease_holder: Option<String>,
    private_mode: bool,
    safety_read_only: bool,
    hourly_initiatives: u32,
    floor: FloorState,
    world: WorldStateTree,
    watches: WatchEngine,
    settings: SettingsRegistry,
    memory: PromotionMemory,
    tools: ToolRegistry,
    operations: OperationJournal,
    theme_seed: ThemeSeed,
    theme_preview_prev: Option<ThemeSeed>,
    solved_theme: SolvedTheme,
    timers: Vec<ActiveTimer>,
    macros: BTreeMap<String, VoiceMacro>,
    pending_approvals: BTreeMap<String, PendingApproval>,
    last_spoken_text: String,
    last_unspoken_text: String,
}

/// Shared handle to the headless ISR conversation runtime.
#[derive(Clone)]
pub struct RuntimeHandle {
    editor: Arc<Mutex<editor::Editor>>,
    feed_writer: Arc<Mutex<()>>,
    feeds: Option<tokio::sync::watch::Sender<()>>,
    tape: TapeStore,
    state: Arc<Mutex<RuntimeState>>,
    voice_tx: broadcast::Sender<LiveVoiceCommand>,
}

fn builtin_key(turn: &str, tool: &str, args: &Value) -> String {
    isr_core::sha256_hex(json!([turn, tool, args]).to_string().as_bytes())
}

pub struct ServedPrompt {
    pub compiled: CompiledPrompt,
    pub catalog_sha: String,
    pub digest: CompiledStateDigest,
    pub facts: Vec<String>,
    pub context: TapePayload,
    pub binding: TapePayload,
}

fn import_legacy_memory(
    dir: &Path,
    tape: &TapeStore,
    memory: &mut PromotionMemory,
    sid: &str,
    cid: &str,
) -> Result<(), String> {
    let marker = dir.join("memory-v1.imported");
    let path = dir.join("memory.json");
    if marker.try_exists().map_err(|e| e.to_string())?
        || !path.try_exists().map_err(|e| e.to_string())?
    {
        return Ok(());
    }
    let meta = path.symlink_metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > 1_048_576 {
        return Err("Invalid legacy memory file".into());
    }
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    let facts = v["facts"]
        .as_array()
        .filter(|f| f.len() <= 200 && v["schema"] == "isr.memory/v1")
        .ok_or("Invalid legacy memory format")?;
    let validated = facts
        .iter()
        .map(|item| {
            item["fact"]
                .as_str()
                .map(str::trim)
                .ok_or("Invalid legacy fact")
        })
        .collect::<Result<Vec<_>, _>>()?;
    for text in validated {
        if text.is_empty()
            || memory
                .all()
                .iter()
                .any(|m| m.text.eq_ignore_ascii_case(text))
        {
            continue;
        }
        let id = format!("mem_legacy_{}", isr_core::sha256_hex(text.as_bytes()));
        let state = MemoryPromotionState::Shadow;
        let ev = tape.append(
            sid,
            cid,
            None,
            0,
            new_trace_id(),
            "isr-memory",
            TapePayload::MemoryTransition {
                item_id: id.clone(),
                text: text.to_owned(),
                state,
                evidence_turn_ids: vec![],
                proposer: "legacy".into(),
            },
        )?;
        memory.replay_transition(&id, text, state, &[], "legacy", ev.t_wall);
    }
    std::fs::File::create_new(marker)
        .and_then(|file| file.sync_all())
        .map_err(|e| e.to_string())
}

impl RuntimeHandle {
    pub fn start(cfg: LayeredConfig, persona: PersonaConfig) -> Result<Self, String> {
        Self::try_start(cfg, persona).map_err(|e| e.to_string())
    }

    pub fn try_start(
        cfg: LayeredConfig,
        persona: PersonaConfig,
    ) -> Result<Self, isr_tape::TapeOpenError> {
        let tape = TapeStore::try_open(&cfg.expanded_data_dir())?;
        Self::start_on_tape(cfg, persona, tape).map_err(Into::into)
    }

    fn start_on_tape(
        cfg: LayeredConfig,
        persona: PersonaConfig,
        tape: TapeStore,
    ) -> Result<Self, String> {
        let data_dir = cfg.expanded_data_dir();
        let session_id = format!("s_{}", Uuid::new_v4().simple());
        let conversation_id = format!("c_{}", Uuid::new_v4().simple());
        let config_sha = cfg.config_sha256()?;
        let mut tools = ToolRegistry::with_builtins();
        tools.register(session::spec(), true);

        // Load VoiceCards from `./tools` if present.
        let tools_dir = Path::new("tools");
        if tools_dir.is_dir() {
            let _ = tools.load_voice_cards_dir(tools_dir);
        }

        let catalog_sha = tools.catalog_sha256();
        let tool_count = tools.list().len();

        // Hydrate WorldStateTree and PromotionMemory deterministically from durable Tape.
        let mut world = WorldStateTree::new();
        if let Ok((opt_snap, events)) = tape.hydrate_state_events() {
            if let Some(snap_map) = opt_snap {
                for (path, value) in snap_map {
                    world.put(StateLeaf::new(
                        path,
                        value,
                        "tape:hydrate",
                        AttentionLevel::Info,
                        None,
                    ));
                }
            }
            for ev in &events {
                world.apply_tape_event(ev, None);
            }
        }

        let mut memory = PromotionMemory::new();
        tape.replay_memory(|ev| {
            match ev.payload {
                TapePayload::MemoryTransition {
                    item_id,
                    text,
                    state,
                    evidence_turn_ids,
                    proposer,
                } => memory.replay_transition(
                    &item_id,
                    &text,
                    state,
                    &evidence_turn_ids,
                    &proposer,
                    ev.t_wall,
                ),
                TapePayload::MemoryPin { item_id, pinned } => {
                    memory.replay_pin(&item_id, pinned, ev.t_wall)?
                }
                _ => return Err("unexpected memory event".into()),
            }
            Ok(())
        })?;

        import_legacy_memory(&data_dir, &tape, &mut memory, &session_id, &conversation_id)?;

        // Hydrate persisted ThemeSeed if stored on Tape, else default Obsidian.
        let theme_seed = world
            .get("ui/theme/seed")
            .and_then(|l| serde_json::from_value::<ThemeSeed>(l.value.clone()).ok())
            .unwrap_or_default();
        let solved_theme = solve_theme(&theme_seed, ResolvedPolarity::Dark);

        // Hydrate settings overrides from `settings/*` leaves.
        let mut settings = SettingsRegistry::new();
        let _ = settings.set("voice.speed", json!(persona.voice.speed));
        let _ = settings.set("voice.speaker", json!(persona.voice.speaker));
        let _ = settings.set("initiative.dnd", json!(cfg.initiative.dnd));
        let _ = settings.set(
            "initiative.budget_per_hour",
            json!(cfg.initiative.budget_per_hour),
        );
        for leaf in world.query_prefix("settings/") {
            if let Some(k) = leaf.path.strip_prefix("settings/") {
                let _ = settings.set(k, leaf.value.clone());
            }
        }
        let safety_read_only = settings
            .get("safety.read_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        // Ensure baseline voice & theme leaves exist.
        world.put(StateLeaf::new(
            "isr/voice/speed",
            json!(persona.voice.speed),
            "isr-runtime",
            AttentionLevel::Info,
            None,
        ));
        world.put(StateLeaf::new(
            "isr/voice/speaker",
            json!(persona.voice.speaker),
            "isr-runtime",
            AttentionLevel::Info,
            None,
        ));
        world.put(StateLeaf::new(
            "ui/theme/preset",
            json!(solved_theme.seed.preset),
            "isr-runtime",
            AttentionLevel::Info,
            None,
        ));
        world.put(StateLeaf::new(
            "ui/theme/mode",
            json!(solved_theme.resolved_polarity.label()),
            "isr-runtime",
            AttentionLevel::Info,
            None,
        ));
        if let Ok(seed_val) = serde_json::to_value(&theme_seed) {
            world.put(StateLeaf::new(
                "ui/theme/seed",
                seed_val,
                "isr-runtime",
                AttentionLevel::Info,
                None,
            ));
        }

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
                mic_label: "runtime".to_owned(),
                sink_label: "runtime".to_owned(),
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

        let (voice_tx, _) = broadcast::channel(128);

        let entries = cfg.feed.clone();
        let hub = hub::Hub::hydrate(&tape, &mut world, &data_dir)?;
        let editor = editor::Editor::load(&data_dir)?;
        let cards = isr_tools::cards::Catalog::load(&data_dir.join("reflexes.d"))?;
        let cards_digest = cards.digest_sha256();
        tape.append(
            session_id.clone(),
            conversation_id.clone(),
            None,
            0,
            new_trace_id(),
            "isr-runtime",
            editor.binding(&persona, Some(cards_digest))?,
        )?;
        let state = RuntimeState {
            cards,
            self_state: selfstate::SelfStateTracker::default(),
            route_counts: BTreeMap::new(),
            assist: None,
            profile_rules: editor.rules(),
            hub,
            dispatched: tape.dispatched_plugins()?,
            cfg,
            persona,
            session_id,
            conversation_id,
            generation_id: 1,
            decision_epoch: 1,
            lease_holder: None,
            private_mode: false,
            safety_read_only,
            hourly_initiatives: 0,
            floor: FloorState::default(),
            world,
            watches: WatchEngine::new(),
            settings,
            memory,
            tools,
            operations: OperationJournal::default(),
            theme_seed,
            theme_preview_prev: None,
            solved_theme,
            timers: Vec::new(),
            macros: BTreeMap::new(),
            pending_approvals: BTreeMap::new(),
            last_spoken_text: String::new(),
            last_unspoken_text: String::new(),
        };

        let mut runtime = Self {
            editor: Arc::new(Mutex::new(editor)),
            feed_writer: Arc::default(),
            feeds: None,
            tape,
            state: Arc::new(Mutex::new(state)),
            voice_tx,
        };
        runtime.feeds = link::start(runtime.clone(), entries)?;
        Ok(runtime)
    }

    pub fn tape(&self) -> &TapeStore {
        &self.tape
    }

    pub fn subscribe_tape(&self) -> broadcast::Receiver<TapeEvent> {
        self.tape.subscribe()
    }

    pub fn subscribe_voice(&self) -> broadcast::Receiver<LiveVoiceCommand> {
        self.voice_tx.subscribe()
    }

    pub fn current_ids(&self) -> Result<(String, String, u64), String> {
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok((
            guard.session_id.clone(),
            guard.conversation_id.clone(),
            guard.generation_id,
        ))
    }

    pub fn bump_generation(&self) -> Result<u64, String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        guard.generation_id += 1;
        Ok(guard.generation_id)
    }

    pub fn set_last_spoken(&self, spoken: &str, unspoken: &str) {
        if let Ok(mut guard) = self.state.lock() {
            guard.last_spoken_text = spoken.to_owned();
            guard.last_unspoken_text = unspoken.to_owned();
        }
    }

    pub fn solved_theme(&self) -> Result<SolvedTheme, String> {
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok(guard.solved_theme.clone())
    }

    pub fn theme_seed(&self) -> Result<ThemeSeed, String> {
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok(guard.theme_seed.clone())
    }

    pub fn is_safety_read_only(&self) -> Result<bool, String> {
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok(guard.safety_read_only)
    }

    pub fn is_private_mode(&self) -> Result<bool, String> {
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok(guard.private_mode)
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
            state_rev: guard.world.state_rev(),
            generation_id: guard.generation_id,
            decision_epoch: guard.decision_epoch,
            lease_holder: guard.lease_holder.clone(),
            private_mode: guard.private_mode,
            safety_read_only: guard.safety_read_only,
            state_leaves: guard.world.len(),
            registered_tools: guard.tools.list().len(),
            memory_entries: guard.memory.all().len(),
            promoted_lessons: guard.memory.promoted_lessons().len(),
            pending_approvals: guard.pending_approvals.len(),
            active_timers: guard.timers.len(),
            active_watches: guard.watches.list().len(),
            active_theme: guard.solved_theme.seed.preset.clone(),
            theme_mode: guard.solved_theme.resolved_polarity.label().to_owned(),
            floor_badge: guard.floor.badge_state().badge().to_owned(),
        })
    }

    pub fn set_private_mode(&self, enabled: bool, actor: &str) -> Result<TapeEvent, String> {
        let mut editor = self.editor.lock().map_err(|_| "editor lock")?;
        editor.pause();
        let (sid, cid, gen) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            if guard.private_mode != enabled {
                guard.clear_dialogue();
            }
            guard.private_mode = enabled;
            let _ = guard.settings.set("privacy.private_mode", json!(enabled));
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
            )
        };
        self.tape.set_private_mode(enabled)?;
        let _ = self
            .voice_tx
            .send(LiveVoiceCommand::PrivateModeSync { enabled });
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

    /// Put a live system-state value into World State, evaluate zero-poll `WatchEngine` predicates,
    /// and record `state.delta` onto the Tape.
    pub fn put_state(
        &self,
        path: String,
        value: Value,
        source: String,
        priority: AttentionLevel,
        ttl_ms: Option<u64>,
    ) -> Result<TapeEvent, String> {
        if [
            "proj/",
            "forge/",
            "attn/",
            "link/",
            "universe/",
            "host/power/",
            "self/",
            "fleet/hosts/",
            "fleet/pools/",
            "fleet/harness/",
        ]
        .iter()
        .any(|prefix| path.starts_with(prefix))
            || source.starts_with("feed:")
        {
            return Err("reserved hub path or source".into());
        }
        let (sid, cid, gen, watch_hits) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            let old_val = guard.world.get(&path).map(|l| l.value.clone());
            guard.world.put(StateLeaf::new(
                path.clone(),
                value.clone(),
                source.clone(),
                priority,
                ttl_ms,
            ));
            let hits = guard
                .watches
                .evaluate(&path, old_val.as_ref(), &value, Utc::now());
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
                hits,
            )
        };
        let ev = self.tape.append(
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
        )?;

        // Route any triggered watches through Initiative Gate and live voice bus.
        for hit in watch_hits {
            if let Ok(rec) = self.notify(
                &format!("watch:{}", hit.watch_id),
                &hit.message,
                hit.priority,
                hit.priority == AttentionLevel::Page,
            ) {
                if rec.disposition == InitiativeDisposition::SpeakNow {
                    let _ = self.say_external("watch", &hit.message, hit.priority);
                }
            }
        }
        Ok(ev)
    }

    pub fn get_state_map(&self) -> Result<Value, String> {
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

    pub fn list_tools(&self) -> Result<Vec<ToolSpec>, String> {
        let guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        Ok(guard.tools.list().into_iter().cloned().collect())
    }

    pub fn approve_tool(&self, name: &str) -> Result<String, String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        guard.tools.approve_tool(name)
    }

    pub fn register_tool(&self, spec: ToolSpec, auto_approve: bool) -> Result<String, String> {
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

    /// Compile the single canonical KV-cache-stable 8-slot prompt for live LLM turns.
    pub fn compile_turn_prompt(
        &self,
        utterance: &str,
        low_conf_words: &[TapeWordConfidence],
        codec: CodecKind,
    ) -> Result<(CompiledPrompt, String, CompiledStateDigest), String> {
        let p = self.served_prompt(utterance, low_conf_words, codec)?;
        Ok((p.compiled, p.catalog_sha, p.digest))
    }

    pub fn served_prompt(
        &self,
        utterance: &str,
        low_conf_words: &[TapeWordConfidence],
        codec: CodecKind,
    ) -> Result<ServedPrompt, String> {
        self.scoped_prompt(utterance, low_conf_words, codec, true)
    }

    fn scoped_prompt(
        &self,
        utterance: &str,
        low_conf_words: &[TapeWordConfidence],
        codec: CodecKind,
        use_owner_memory: bool,
    ) -> Result<ServedPrompt, String> {
        let editor = self.editor.lock().map_err(|_| "editor lock")?;
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        let mut pins = guard.cfg.state.pins.clone();
        pins.extend(guard.hub.focus_paths());
        if let Some((q, paths)) = guard.assist.take() {
            if q == utterance {
                pins.extend(paths)
            }
        }
        let digest = guard.world.compile_filtered_digest(
            utterance,
            Utc::now(),
            &pins,
            guard.cfg.state.digest_tokens,
            false,
            |leaf| {
                leaf.source
                    .strip_prefix("feed:")
                    .is_none_or(|src| guard.hub.status(src) == "live")
            },
        );
        let privacy_revision = self.tape.turn_revisions().1;
        let (mut fact_ids, mut facts, mut lesson_ids, mut lessons) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let history = if guard.private_mode || !use_owner_memory {
            Vec::new()
        } else {
            for m in guard.memory.retrieve_facts(utterance, 6) {
                fact_ids.push(m.id);
                facts.push(m.text);
            }
            for l in guard.memory.promoted_lessons() {
                lesson_ids.push(l.id.clone());
                lessons.push(l.text.clone());
            }
            session::dialogue(
                self.tape.session_turns()?.as_ref(),
                &guard,
                utterance,
                &mut fact_ids,
                &mut facts,
            )
        };
        let context = TapePayload::MemoryContext {
            fact_ids,
            lesson_ids,
        };
        let always_on = guard.tools.always_on_specs();
        let retrieved = guard
            .tools
            .retrieve_for_utterance(utterance, guard.cfg.tools.retrieved_slots);
        let catalog_sha = guard.tools.catalog_sha256();
        let mut persona = guard.persona.clone();
        persona.rules.extend(guard.profile_rules.iter().cloned());
        let compiled = try_compile_prompt(&PromptInput {
            persona: &persona,
            tools: &always_on,
            retrieved_tools: &retrieved,
            promoted_lessons: &lessons,
            slow_pinned_state: &digest.slow_pinned,
            history: &history,
            volatile_state_delta: &digest.volatile_delta,
            retrieved_facts: &facts,
            user_utterance: utterance,
            low_conf_words,
            codec,
            max_history_turns: 12,
        })
        .map_err(|error| error.to_string())?;
        if self.tape.turn_revisions().1 != privacy_revision {
            return Err("Session changed during prompt compilation.".into());
        }
        // A prompt is not evidence of delivery.
        Ok(ServedPrompt {
            binding: editor.binding(&guard.persona, Some(guard.cards.digest_sha256()))?,
            compiled,
            catalog_sha,
            digest,
            facts,
            context,
        })
    }

    /// Run Tier-0 `< 100 us` Reflex Engine and execute immediately if matched.
    pub fn try_reflex(
        &self,
        utterance: &str,
        actor: &str,
        cited_seq: Option<u64>,
        turn_id: Option<&str>,
    ) -> Result<Option<ActionReceipt>, String> {
        if is_session_query(utterance) {
            return self
                .session_tool(&json!({"query":utterance}), actor, false)
                .map(Some);
        }
        let (action, fired_meta) = if let Some(kernel) = match_reflex(utterance) {
            (Some(kernel), None)
        } else {
            let scoped = self.state.lock().ok().and_then(|mut g| {
                let RuntimeState { hub, cards, .. } = &mut *g;
                cards.match_command_scoped(
                    utterance,
                    &isr_tools::cards::MatchContext::default(),
                    &|kind, text| {
                        if kind == "project" || kind == "repo" {
                            hub.exact_project(text)
                        } else {
                            None
                        }
                    },
                )
            });
            match scoped {
                Some(m) if !m.shadow_only => (
                    Some(m.action),
                    Some((m.command_id, m.matched_by, m.phase, m.scope)),
                ),
                _ => (None, None),
            }
        };
        let Some(action) = action else {
            let Some(answer) = self.local_answer(utterance, turn_id, cited_seq)? else {
                return Ok(None);
            };
            let (sid, cid, generation) = self.current_ids()?;
            self.tape.append(
                sid,
                cid,
                turn_id.map(str::to_owned),
                generation,
                new_trace_id(),
                "isr-recall",
                TapePayload::RouteDecision {
                    reason: "project or fleet query".into(),
                    target_role: "recall".into(),
                    speculative: false,
                },
            )?;
            return Ok(Some(ActionReceipt {
                ok: true,
                tool_name: "hub.recall".into(),
                spoken_summary: answer,
                undo_token: None,
                ui_card: None,
                state_rev: self.health()?.state_rev,
                pending_approval_id: None,
                data: Value::Null,
            }));
        };
        let receipt = self.execute_action(
            &action.tool_name,
            action.args,
            actor,
            cited_seq,
            false,
            turn_id,
        )?;
        if let Some((command_id, matched_by, phase, scope)) = fired_meta {
            let (sid, cid, gen) = self.current_ids()?;
            self.tape.append(
                sid,
                cid,
                turn_id.map(str::to_owned),
                gen,
                new_trace_id(),
                "isr-instant",
                TapePayload::CommandFired {
                    command_id,
                    matched_by: matched_by.into(),
                    phase: phase.into(),
                    scope,
                    asr_conf: Some(action.confidence),
                    owner_prob: None,
                    reverted: false,
                },
            )?;
        }
        Ok(Some(receipt))
    }

    /// Unified ActionGateway: enforces catalog pin, Policy Gate (`safety_read_only`, `cited_utterance`,
    /// taint, readback/second-channel), CAS OperationJournal, Undo Ring, and live voice/UI sync.
    pub fn execute_action(
        &self,
        tool_name: &str,
        args: Value,
        actor: &str,
        cited_utterance_seq: Option<u64>,
        owner_channel_approved: bool,
        turn_id: Option<&str>,
    ) -> Result<ActionReceipt, String> {
        self.execute_action_inner(
            tool_name,
            args,
            actor,
            cited_utterance_seq,
            owner_channel_approved,
            turn_id,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_action_inner(
        &self,
        tool_name: &str,
        args: Value,
        actor: &str,
        cited_utterance_seq: Option<u64>,
        owner_channel_approved: bool,
        turn_id: Option<&str>,
        macro_depth: u8,
    ) -> Result<ActionReceipt, String> {
        if macro_depth > 2 {
            return Err("macro nesting depth limit exceeded".to_owned());
        }

        if matches!(tool_name, "privacy.private_mode" | "safety.read_only")
            && args.get("enabled").and_then(Value::as_bool) == Some(false)
            && (macro_depth != 0
                || (!owner_channel_approved && !matches!(actor, "tui_key" | "user_typed")))
        {
            return Err("Use local owner controls to lift privacy or read-only mode.".into());
        }
        if tool_name == "session.recall" {
            if macro_depth != 0 {
                return Err("Invoke session recall directly.".into());
            }
            return self.session_tool(&args, actor, owner_channel_approved);
        }
        // Handle special tools that need TapeStore / RuntimeHandle directly outside the state mutex.
        if tool_name == "privacy.private_mode" {
            let enabled = args.get("enabled").and_then(Value::as_bool).unwrap_or(true);
            let _ = self.set_private_mode(enabled, actor)?;
            let spoken = if enabled {
                "Private mode on. Nothing is saved to the tape."
            } else {
                "Private mode off. Back on the record."
            };
            let rev = self.health()?.state_rev;
            return Ok(ActionReceipt {
                ok: true,
                tool_name: tool_name.to_owned(),
                spoken_summary: spoken.to_owned(),
                undo_token: None,
                ui_card: Some(ActionCard {
                    title: "Privacy".into(),
                    summary: spoken.into(),
                    badge: if enabled { "PRIVATE" } else { "NORMAL" }.into(),
                    undo_token: None,
                    details: json!({ "private_mode": enabled }),
                }),
                state_rev: rev,
                pending_approval_id: None,
                data: json!({ "private_mode": enabled }),
            });
        }

        if tool_name == "privacy.redact_last" {
            let recent = self.tape.recent_turns(2)?;
            let target = recent
                .into_iter()
                .find(|t| turn_id != Some(t.turn_id.as_str()));
            if let Some(t) = target {
                let removed = self.tape.redact_turn(&t.turn_id, actor)?;
                let spoken = format!(
                    "Scrubbed turn {} from the tape.",
                    &t.turn_id[..t.turn_id.len().min(10)]
                );
                let rev = self.health()?.state_rev;
                return Ok(ActionReceipt {
                    ok: true,
                    tool_name: tool_name.to_owned(),
                    spoken_summary: spoken.clone(),
                    undo_token: None,
                    ui_card: Some(ActionCard {
                        title: "Tape Redacted".into(),
                        summary: spoken,
                        badge: "SCRUBBED".into(),
                        undo_token: None,
                        details: json!({ "turn_id": t.turn_id, "blobs_deleted": removed }),
                    }),
                    state_rev: rev,
                    pending_approval_id: None,
                    data: json!({ "turn_id": t.turn_id, "blobs_deleted": removed }),
                });
            }
            let rev = self.health()?.state_rev;
            return Ok(ActionReceipt {
                ok: true,
                tool_name: tool_name.to_owned(),
                spoken_summary: "No previous turn to redact.".into(),
                undo_token: None,
                ui_card: None,
                state_rev: rev,
                pending_approval_id: None,
                data: json!({ "redacted": false }),
            });
        }

        if tool_name == "hub.explain_last" {
            let recent = self.tape.recent_turns(2)?;
            let target = recent
                .into_iter()
                .find(|t| turn_id != Some(t.turn_id.as_str()));
            let spoken = if let Some(t) = target {
                let tools_used: Vec<String> =
                    t.tool_calls.iter().map(|c| c.tool_name.clone()).collect();
                let tool_desc = if tools_used.is_empty() {
                    "no tools".to_owned()
                } else {
                    tools_used.join(", ")
                };
                format!(
                    "Last turn heard '{}', ran {}, and replied in {:.0} milliseconds.",
                    t.asr_live_raw, tool_desc, t.latencies.e2e_speech_to_audio_ms
                )
            } else {
                "No completed turns recorded yet.".to_owned()
            };
            let rev = self.health()?.state_rev;
            return Ok(ActionReceipt {
                ok: true,
                tool_name: tool_name.to_owned(),
                spoken_summary: spoken.clone(),
                undo_token: None,
                ui_card: Some(ActionCard {
                    title: "Causal Explanation".into(),
                    summary: spoken,
                    badge: "EXPLAIN".into(),
                    undo_token: None,
                    details: json!({}),
                }),
                state_rev: rev,
                pending_approval_id: None,
                data: json!({}),
            });
        }

        // Check Policy Gate + Catalog Pin + Operation Journal under lock.
        let (sid, cid, gen, tape_events_to_emit, voice_cmds_to_emit, receipt, macro_steps) = {
            // Serialize settings changes and undo with the same lock order as editor saves.
            let mut editor = if matches!(
                tool_name,
                "settings.set" | "settings.reset" | "safety.read_only" | "act.undo" | "act.redo"
            ) {
                Some(self.editor.lock().map_err(|_| "editor lock")?)
            } else {
                None
            };
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            let sid = guard.session_id.clone();
            let cid = guard.conversation_id.clone();
            let gen = guard.generation_id;

            let was_read_only = guard.safety_read_only;
            if matches!(tool_name, "settings.set" | "settings.reset") {
                let key = args.get("key").and_then(Value::as_str);
                let changes_safety = (key.is_none() && tool_name == "settings.reset")
                    || matches!(
                        key.and_then(|k| guard.settings.resolve_key(k)).as_deref(),
                        Some("safety.read_only" | "privacy.private_mode")
                    );
                if changes_safety
                    && (macro_depth != 0 || !matches!(actor, "tui_key" | "user_typed"))
                {
                    return Err("Safety settings require local owner controls.".into());
                }
            }
            let Some(spec) = guard.tools.get(tool_name).cloned() else {
                return Err(format!("unknown tool '{tool_name}'"));
            };
            if !guard.tools.is_pin_valid(tool_name) {
                return Err(format!(
                    "tool '{tool_name}' definition changed; run `isr tool approve {tool_name}`"
                ));
            }
            let decision = evaluate_policy(&PolicyInput {
                spec: &spec,
                args: &args,
                tainted: actor == "fast_router" || actor.starts_with("mcp:"),
                cited_utterance_seq,
                owner_channel_approved,
                asr_confidence: None,
                safety_read_only: guard.safety_read_only,
            });

            match decision {
                PolicyDecision::Deny { reason } => {
                    return Ok(ActionReceipt {
                        ok: false,
                        tool_name: tool_name.to_owned(),
                        spoken_summary: reason.clone(),
                        undo_token: None,
                        ui_card: Some(ActionCard {
                            title: "Blocked by Policy".into(),
                            summary: reason.clone(),
                            badge: "DENY".into(),
                            undo_token: None,
                            details: json!({ "tool": tool_name, "reason": reason }),
                        }),
                        state_rev: guard.world.state_rev(),
                        pending_approval_id: None,
                        data: json!({ "denied": true, "reason": reason }),
                    });
                }
                PolicyDecision::ConfirmReadback { ref prompt }
                | PolicyDecision::RequireSecondChannel { ref prompt } => {
                    let is_second = matches!(decision, PolicyDecision::RequireSecondChannel { .. });
                    let appr_id = format!("appr_{}", &Uuid::new_v4().simple().to_string()[..8]);
                    guard.reserve_approval()?;
                    guard.pending_approvals.insert(
                        appr_id.clone(),
                        PendingApproval {
                            id: appr_id.clone(),
                            tool_name: tool_name.to_owned(),
                            speakable: spec.card.speakable.clone(),
                            args: args.clone(),
                            reason: prompt.clone(),
                            requires_second_channel: is_second,
                            created_at: Utc::now(),
                            turn_id: turn_id.map(str::to_owned),
                        },
                    );
                    return Ok(ActionReceipt {
                        ok: false,
                        tool_name: tool_name.to_owned(),
                        spoken_summary: prompt.clone(),
                        undo_token: None,
                        ui_card: Some(ActionCard {
                            title: "Approval Required".into(),
                            summary: prompt.clone(),
                            badge: if is_second { "2CH" } else { "CONFIRM" }.into(),
                            undo_token: None,
                            details: json!({
                                "approval_id": appr_id,
                                "tool": tool_name,
                                "args": args
                            }),
                        }),
                        state_rev: guard.world.state_rev(),
                        pending_approval_id: Some(appr_id),
                        data: json!({ "requires_approval": true }),
                    });
                }
                PolicyDecision::Allow | PolicyDecision::Announce => {}
            }

            let request_id = turn_id
                .map(str::to_owned)
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            let key = builtin_key(&request_id, tool_name, &args);
            let op = guard.operations.request(&key, tool_name, &args)?;
            guard.operations.transition(
                &op.operation_id,
                OperationState::Requested,
                OperationState::Dispatching,
                None,
            )?;

            let mut tape_payloads: Vec<TapePayload> = Vec::new();
            let mut voice_cmds: Vec<LiveVoiceCommand> = Vec::new();
            let mut macro_steps_out: Option<Vec<MacroStep>> = None;

            // Memory writes must be durable in dispatch order before success
            // becomes observable. Never enqueue a second copy after unlocking.
            let prior_memory = matches!(
                tool_name,
                "memory.save"
                    | "memory.pin"
                    | "memory.forget"
                    | "lesson.promote"
                    | "lesson.quarantine"
            )
            .then(|| guard.memory.clone());
            let result = execute_builtin_v1(
                tool_name,
                &args,
                actor,
                turn_id.unwrap_or("direct"),
                &mut guard,
                &mut tape_payloads,
                &mut voice_cmds,
                &mut macro_steps_out,
            );
            let receipt = match result {
                Ok(value) => value,
                Err(error) => {
                    if let Some(previous) = prior_memory {
                        guard.memory = previous;
                    }
                    guard.operations.transition(
                        &op.operation_id,
                        OperationState::Dispatching,
                        OperationState::Failed,
                        None,
                    )?;
                    return Err(error);
                }
            };
            if let Some(previous) = prior_memory {
                for payload in tape_payloads.drain(..) {
                    if let Err(error) = self.tape.append(
                        sid.clone(),
                        cid.clone(),
                        turn_id.map(str::to_owned),
                        gen,
                        new_trace_id(),
                        actor,
                        payload,
                    ) {
                        guard.memory = previous;
                        guard.operations.transition(
                            &op.operation_id,
                            OperationState::Dispatching,
                            OperationState::OutcomeUnknown,
                            None,
                        )?;
                        return Err(error);
                    }
                }
            }

            if was_read_only != guard.safety_read_only {
                if let Some(e) = editor.as_mut() {
                    e.pause();
                }
            }
            guard.operations.transition(
                &op.operation_id,
                OperationState::Dispatching,
                if receipt.ok {
                    OperationState::Succeeded
                } else {
                    OperationState::Failed
                },
                Some(receipt.data.clone()),
            )?;

            (
                sid,
                cid,
                gen,
                tape_payloads,
                voice_cmds,
                receipt,
                macro_steps_out,
            )
        };

        for payload in tape_events_to_emit {
            let _ = self.tape.append(
                sid.clone(),
                cid.clone(),
                turn_id.map(str::to_owned),
                gen,
                new_trace_id(),
                actor,
                payload,
            );
        }
        for cmd in voice_cmds_to_emit {
            let _ = self.voice_tx.send(cmd);
        }

        // Execute macro steps sequentially through the same ActionGateway + Policy Gate.
        if let Some(steps) = macro_steps {
            let mut summaries = Vec::new();
            for step in steps {
                let r = self.execute_action_inner(
                    &step.tool,
                    step.args,
                    actor,
                    cited_utterance_seq,
                    owner_channel_approved,
                    turn_id,
                    macro_depth + 1,
                )?;
                summaries.push(r.spoken_summary);
            }
            let combined = summaries.join(" ");
            let rev = self.health()?.state_rev;
            return Ok(ActionReceipt {
                ok: true,
                tool_name: tool_name.to_owned(),
                spoken_summary: combined,
                undo_token: None,
                ui_card: receipt.ui_card,
                state_rev: rev,
                pending_approval_id: None,
                data: json!({ "steps_executed": summaries.len() }),
            });
        }

        Ok(receipt)
    }

    pub fn undo_last(&self, actor: &str) -> Result<ActionReceipt, String> {
        self.execute_action("act.undo", json!({}), actor, Some(1), true, None)
    }

    pub fn redo_last(&self, actor: &str) -> Result<ActionReceipt, String> {
        self.execute_action("act.redo", json!({}), actor, Some(1), true, None)
    }

    pub fn list_pending_approvals(&self) -> Result<Vec<PendingApproval>, String> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "runtime mutex poisoned".to_owned())?;
        guard.expire_plugin_approvals();
        let mut items: Vec<_> = guard.pending_approvals.values().cloned().collect();
        items.sort_by_key(|a| a.created_at);
        Ok(items)
    }

    pub fn resolve_approval(
        &self,
        id: &str,
        approve: bool,
        channel: &str,
    ) -> Result<ActionReceipt, String> {
        let appr = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            guard
                .pending_approvals
                .remove(id)
                .ok_or_else(|| format!("approval '{id}' not found"))?
        };
        if !approve {
            let rev = self.health()?.state_rev;
            return Ok(ActionReceipt {
                ok: true,
                tool_name: appr.tool_name,
                spoken_summary: format!("Cancelled {}.", appr.speakable),
                undo_token: None,
                ui_card: Some(ActionCard {
                    title: "Denied".into(),
                    summary: format!("Cancelled {}", appr.speakable),
                    badge: "DENIED".into(),
                    undo_token: None,
                    details: json!({ "approval_id": id }),
                }),
                state_rev: rev,
                pending_approval_id: None,
                data: json!({ "approved": false }),
            });
        }
        self.execute_action(
            &appr.tool_name,
            appr.args,
            channel,
            Some(self.tape.head_seq()?.max(1)),
            true,
            appr.turn_id.as_deref(),
        )
    }

    /// Check overdue countdown timers and emit spoken alerts via the live voice bus.
    pub fn tick_timers(&self) -> Result<Vec<String>, String> {
        let now = Utc::now();
        let fired: Vec<ActiveTimer> = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            let (due, remaining): (Vec<_>, Vec<_>) =
                guard.timers.drain(..).partition(|t| t.fires_at <= now);
            guard.timers = remaining;
            if due.iter().any(|t| t.is_focus) {
                guard.cfg.initiative.dnd = false;
                let _ = guard.settings.set("initiative.dnd", json!(false));
                guard.world.remove("focus/active");
            }
            for t in &due {
                guard.world.remove(&format!("timers/{}", t.id));
            }
            due
        };

        let mut messages = Vec::new();
        for t in fired {
            let msg = if t.is_focus {
                format!("Focus block '{}' complete. Do not disturb is off.", t.label)
            } else {
                format!("Timer '{}' is up.", t.label)
            };
            let _ = self.say_external("timer", &msg, AttentionLevel::Page);
            messages.push(msg);
        }
        Ok(messages)
    }

    /// Execute a full deterministic turn (Heard -> Known -> Thought -> Did -> Said -> TurnClose)
    /// using Tier-0 Reflex Engine, shared KV-stable `PromptCompiler`, `ActionGateway`, and Tape.
    pub fn process_text_turn(
        &self,
        user_text: &str,
        raw_model_reply: &str,
        model_id: &str,
        src: &str,
    ) -> Result<TurnView, String> {
        let turn_id = format!("t_{}", Uuid::new_v4().simple());
        let trace_id = new_trace_id();
        let (sid, cid, gen, private_mode, host_directed) = {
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
                guard.lease_holder.is_some()
                    || src.starts_with("mcp:")
                    || matches!(src, "isr-host" | "isr-ws"),
            )
        };

        // A leased writer supplies its own holder string. Never accept it
        // as local provenance or use its text to select owner memory.
        let src = if host_directed { "isr-host" } else { src };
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
        let ServedPrompt {
            compiled,
            catalog_sha,
            digest,
            context,
            binding,
            ..
        } = self.scoped_prompt(user_text, &[], CodecKind::RouteJson, !host_directed)?;
        self.tape.append(
            sid.clone(),
            cid.clone(),
            Some(turn_id.clone()),
            gen,
            trace_id.clone(),
            src,
            binding,
        )?;

        self.tape.append(
            sid.clone(),
            cid.clone(),
            Some(turn_id.clone()),
            gen,
            trace_id.clone(),
            "isr-memory",
            context,
        )?;

        let _ = self.tape.append(
            sid.clone(),
            cid.clone(),
            Some(turn_id.clone()),
            gen,
            trace_id.clone(),
            "isr-state",
            TapePayload::StateDigest {
                state_rev: digest.state_rev,
                digest_sha256: digest.digest_sha256.clone(),
                shown_paths: digest.included_paths.clone(),
                omitted_count: self
                    .health()
                    .map(|h| h.state_leaves.saturating_sub(digest.included_paths.len()))
                    .unwrap_or(0),
            },
        );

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
                    let operation_id =
                        format!("op_{}", builtin_key(&turn_id, &call.name, &call.args));
                    let card_sha = self
                        .list_tools()
                        .ok()
                        .and_then(|ts| {
                            ts.into_iter()
                                .find(|t| t.name == call.name)
                                .map(|t| t.definition_sha256())
                        })
                        .unwrap_or_default();

                    self.tape.append(
                        sid.clone(),
                        cid.clone(),
                        Some(turn_id.clone()),
                        gen,
                        trace_id.clone(),
                        "isr-tools",
                        TapePayload::ToolCall {
                            call_id: call_id.clone(),
                            operation_id: operation_id.clone(),
                            tool_name: call.name.clone(),
                            args: call.args.clone(),
                            codec: call.codec.as_str().to_owned(),
                            card_sha256: card_sha,
                            tainted: false,
                            cited_utterance_seq: Some(heard_ev.seq),
                        },
                    )?;

                    let started = std::time::Instant::now();
                    let (ok, preview) = match self.execute_action(
                        &call.name,
                        call.args,
                        "isr-mind",
                        Some(heard_ev.seq),
                        false,
                        Some(&turn_id),
                    ) {
                        Ok(rec) => {
                            if !rec.spoken_summary.is_empty() {
                                spoken_parts.push(rec.spoken_summary.clone());
                            }
                            (rec.ok, rec.data.to_string())
                        }
                        Err(e) => (false, e),
                    };

                    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
                    let res_blob = self.tape.put_blob(preview.as_bytes())?;
                    self.tape.append(
                        sid.clone(),
                        cid.clone(),
                        Some(turn_id.clone()),
                        gen,
                        trace_id.clone(),
                        "isr-tools",
                        TapePayload::ToolResult {
                            call_id: call_id.clone(),
                            operation_id,
                            ok,
                            outcome_unknown: false,
                            result_blob_sha256: res_blob,
                            preview,
                            latency_ms,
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
                played_samples: 0,
                alignment: DeliveryAlignment::AsrPrefix,
                evidence_grade: DeliveryEvidenceGrade::HeadlessSilent,
                device_latency_ms: 0.0,
                loopback_wer: None,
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
            if !private_mode && !guard.private_mode && !host_directed {
                guard.last_spoken_text = spoken_text.clone();
                guard.last_unspoken_text.clear();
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
        priority: AttentionLevel,
    ) -> Result<ExternalSayReceipt, String> {
        let clean = text.trim().to_owned();
        let utt_id = format!("utt_{}", Uuid::new_v4().simple());
        let (sid, cid, gen, speaker, speed) = {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "runtime mutex poisoned".to_owned())?;
            guard.generation_id += 1;
            guard.last_spoken_text = clean.clone();
            (
                guard.session_id.clone(),
                guard.conversation_id.clone(),
                guard.generation_id,
                guard.persona.voice.speaker,
                guard.persona.voice.speed,
            )
        };
        // Broadcast to live TUI / XSR playback bridge!
        let _ = self.voice_tx.send(LiveVoiceCommand::Speak {
            utterance_id: utt_id.clone(),
            text: clean.clone(),
            priority,
        });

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
                spoken_text: clean.clone(),
                unspoken_text: String::new(),
                played_samples: 0,
                alignment: DeliveryAlignment::Interp,
                evidence_grade: DeliveryEvidenceGrade::HeadlessSilent,
                device_latency_ms: 0.0,
                loopback_wer: None,
            },
        )?;
        Ok(ExternalSayReceipt {
            utterance_id: utt_id,
            spoken_text: clean,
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
        let _ = self.voice_tx.send(LiveVoiceCommand::Interrupt {
            reason: reason.to_owned(),
            generation_id: new_gen,
        });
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

    pub fn query_tape(&self, q: &TapeQuery) -> Result<Vec<TapeEvent>, String> {
        self.tape.query_events(q)
    }

    pub fn recent_turns(&self, limit: usize) -> Result<Vec<TurnView>, String> {
        self.tape.recent_turns(limit)
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn execute_builtin_v1(
    name: &str,
    args: &Value,
    actor: &str,
    turn_id: &str,
    state: &mut RuntimeState,
    tape_out: &mut Vec<TapePayload>,
    voice_out: &mut Vec<LiveVoiceCommand>,
    macro_steps_out: &mut Option<Vec<MacroStep>>,
) -> Result<ActionReceipt, String> {
    let apply_theme_commit = |state: &mut RuntimeState,
                              new_seed: ThemeSeed,
                              label: &str,
                              tape_out: &mut Vec<TapePayload>,
                              voice_out: &mut Vec<LiveVoiceCommand>|
     -> ActionReceipt {
        let solved = solve_theme(&new_seed, ResolvedPolarity::Dark);
        let seed_val = serde_json::to_value(&new_seed).unwrap_or(Value::Null);
        let undo = state.world.commit_tx(
            label,
            actor,
            vec![
                StateOp::Put(StateLeaf::new(
                    "ui/theme/seed",
                    seed_val.clone(),
                    actor,
                    AttentionLevel::Info,
                    None,
                )),
                StateOp::Put(StateLeaf::new(
                    "ui/theme/preset",
                    json!(solved.seed.preset),
                    actor,
                    AttentionLevel::Info,
                    None,
                )),
                StateOp::Put(StateLeaf::new(
                    "ui/theme/mode",
                    json!(solved.resolved_polarity.label()),
                    actor,
                    AttentionLevel::Info,
                    None,
                )),
            ],
        );
        let _ = state.settings.set("ui.preset", json!(solved.seed.preset));
        let _ = state
            .settings
            .set("ui.mode", json!(solved.resolved_polarity.label()));
        state.theme_seed = new_seed;
        state.solved_theme = solved.clone();
        let spoken = solved.spoken_explanation();
        tape_out.push(TapePayload::StateDelta {
            path: "ui/theme/seed".into(),
            value: seed_val.clone(),
            source: actor.to_owned(),
            priority: AttentionLevel::Info,
            ttl_ms: None,
        });
        tape_out.push(TapePayload::UiChange {
            surface: "theme".into(),
            summary: spoken.clone(),
            theme_digest: Some(solved.seed.preset.clone()),
            undo_token: Some(undo.token.clone()),
        });
        voice_out.push(LiveVoiceCommand::ThemeSync {
            solved: solved.clone(),
        });
        ActionReceipt {
            ok: true,
            tool_name: label.to_owned(),
            spoken_summary: spoken.clone(),
            undo_token: Some(undo.token.clone()),
            ui_card: Some(ActionCard {
                title: format!("Theme: {}", solved.seed.preset),
                summary: spoken,
                badge: solved.resolved_polarity.label().to_uppercase(),
                undo_token: Some(undo.token),
                details: json!({
                    "fg_contrast": solved.report.fg_on_panel_contrast,
                    "dim_contrast": solved.report.dim_on_panel_contrast,
                    "all_floors_passed": solved.report.all_floors_passed,
                }),
            }),
            state_rev: undo.state_rev,
            pending_approval_id: None,
            data: serde_json::to_value(&solved).unwrap_or(Value::Null),
        }
    };

    match name {
        // --- 1. Theme & UI ---
        "ui.mode" => {
            let mode_str = args.get("mode").and_then(Value::as_str).unwrap_or("dark");
            let mut seed = state.theme_seed.clone();
            match mode_str.to_ascii_lowercase().as_str() {
                "light" => {
                    if seed.polarity != Polarity::Light {
                        if seed.preset == "obsidian" || seed.preset == "oled" {
                            seed = preset_seed("paper").unwrap_or_default();
                        } else {
                            seed.polarity = Polarity::Light;
                            seed.oled_black = false;
                        }
                    }
                }
                "dark" => {
                    if seed.polarity != Polarity::Dark {
                        if seed.preset == "paper" || seed.preset == "slate-light" {
                            seed = preset_seed("obsidian").unwrap_or_default();
                        } else {
                            seed.polarity = Polarity::Dark;
                        }
                    }
                }
                "auto" => {
                    seed.polarity = Polarity::Auto;
                }
                other => return Err(format!("unknown theme mode '{other}'")),
            }
            Ok(apply_theme_commit(
                state, seed, "ui.mode", tape_out, voice_out,
            ))
        }
        "ui.theme.preset" => {
            let preset = args
                .get("preset")
                .and_then(Value::as_str)
                .unwrap_or("obsidian");
            let seed = preset_seed(preset).ok_or_else(|| {
                let names: Vec<&str> = all_presets().into_iter().map(|p| p.id).collect();
                format!(
                    "unknown theme preset '{preset}'; available: {}",
                    names.join(", ")
                )
            })?;
            Ok(apply_theme_commit(
                state,
                seed,
                "ui.theme.preset",
                tape_out,
                voice_out,
            ))
        }
        "ui.theme.adjust" => {
            let cvd_safe = args
                .get("cvd")
                .and_then(Value::as_str)
                .map(|s| !s.eq_ignore_ascii_case("none"));
            let patch = ThemePatch {
                preset: args
                    .get("preset")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                polarity: args
                    .get("mode")
                    .and_then(Value::as_str)
                    .and_then(|s| Polarity::parse(s).ok()),
                bg_lightness_delta: args
                    .get("bg_l_delta")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32,
                warmth_delta: args
                    .get("warmth_delta")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32,
                contrast_delta: args
                    .get("contrast_delta")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32,
                accent_hue: args
                    .get("accent_hue")
                    .and_then(Value::as_f64)
                    .map(|v| v as f32),
                boost_dim_readability: args
                    .get("dim_boost")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                colorblind_safe: cvd_safe,
                density: None,
                motion: None,
            };
            let mut new_seed = state.theme_seed.apply_patch(&patch);
            if let Some(cd) = args.get("chroma_delta").and_then(Value::as_f64) {
                new_seed.vividness = (new_seed.vividness + cd as f32).clamp(0.4, 1.4);
            }
            Ok(apply_theme_commit(
                state,
                new_seed,
                "ui.theme.adjust",
                tape_out,
                voice_out,
            ))
        }
        "ui.theme.preview" => {
            if state.theme_preview_prev.is_none() {
                state.theme_preview_prev = Some(state.theme_seed.clone());
            }
            let seed = if let Some(p) = args.get("preset").and_then(Value::as_str) {
                preset_seed(p).ok_or_else(|| format!("unknown preset '{p}'"))?
            } else if let Some(m) = args.get("mode").and_then(Value::as_str) {
                let mut s = state.theme_seed.clone();
                if let Ok(pol) = Polarity::parse(m) {
                    s.polarity = pol;
                }
                s
            } else {
                preset_seed("paper").unwrap_or_default()
            };
            let mut rec = apply_theme_commit(state, seed, "ui.theme.preview", tape_out, voice_out);
            rec.spoken_summary = format!(
                "Previewing {}. Say keep or revert.",
                state.solved_theme.seed.preset
            );
            Ok(rec)
        }
        "ui.theme.keep" => {
            state.theme_preview_prev = None;
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Kept {} theme.", state.solved_theme.seed.preset),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "kept": state.solved_theme.seed.preset }),
            })
        }
        "ui.theme.revert" => {
            if let Some(prev) = state.theme_preview_prev.take() {
                Ok(apply_theme_commit(
                    state,
                    prev,
                    "ui.theme.revert",
                    tape_out,
                    voice_out,
                ))
            } else {
                Ok(ActionReceipt {
                    ok: true,
                    tool_name: name.to_owned(),
                    spoken_summary: "No active theme preview to revert.".into(),
                    undo_token: None,
                    ui_card: None,
                    state_rev: state.world.state_rev(),
                    pending_approval_id: None,
                    data: json!({ "reverted": false }),
                })
            }
        }
        "ui.theme.reset" => {
            state.theme_preview_prev = None;
            Ok(apply_theme_commit(
                state,
                ThemeSeed::default(),
                "ui.theme.reset",
                tape_out,
                voice_out,
            ))
        }
        "ui.theme.explain" => {
            let spoken = state.solved_theme.spoken_explanation();
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken.clone(),
                undo_token: None,
                ui_card: Some(ActionCard {
                    title: format!("Theme Inspector: {}", state.solved_theme.seed.preset),
                    summary: spoken,
                    badge: state.solved_theme.resolved_polarity.label().to_uppercase(),
                    undo_token: None,
                    details: serde_json::to_value(&state.solved_theme).unwrap_or(Value::Null),
                }),
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: serde_json::to_value(&state.solved_theme).unwrap_or(Value::Null),
            })
        }
        "ui.layout" => {
            let layout = args
                .get("layout")
                .and_then(Value::as_str)
                .unwrap_or("normal")
                .to_ascii_lowercase();
            let (_, _, coerced) = state.settings.set("ui.layout", json!(layout))?;
            let layout_str = coerced.as_str().unwrap_or("normal").to_owned();
            let undo = state.world.commit_tx(
                format!("layout {layout_str}"),
                actor,
                vec![StateOp::Put(StateLeaf::new(
                    "ui/layout",
                    json!(layout_str),
                    actor,
                    AttentionLevel::Info,
                    None,
                ))],
            );
            voice_out.push(LiveVoiceCommand::LayoutSync {
                layout: layout_str.clone(),
            });
            tape_out.push(TapePayload::UiChange {
                surface: "layout".into(),
                summary: format!("Layout switched to {layout_str}."),
                theme_digest: None,
                undo_token: Some(undo.token.clone()),
            });
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Switched to {layout_str} layout."),
                undo_token: Some(undo.token),
                ui_card: None,
                state_rev: undo.state_rev,
                pending_approval_id: None,
                data: json!({ "layout": layout_str }),
            })
        }

        // --- 2. Settings Registry ---
        "settings.get" => {
            let key = args.get("key").and_then(Value::as_str).unwrap_or("");
            let val = state
                .settings
                .get(key)
                .cloned()
                .ok_or_else(|| format!("unknown setting '{key}'"))?;
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("{key} is {val}."),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "key": key, "value": val }),
            })
        }
        "settings.set" => {
            let key = args.get("key").and_then(Value::as_str).unwrap_or("");
            let raw_val = args.get("value").cloned().unwrap_or(Value::Null);
            let (canon, old, new_val) = state.settings.set(key, raw_val)?;
            let undo = state.world.commit_tx(
                format!("set {canon}"),
                actor,
                vec![StateOp::Put(StateLeaf::new(
                    format!("settings/{canon}"),
                    new_val.clone(),
                    actor,
                    AttentionLevel::Info,
                    None,
                ))],
            );
            sync_setting_side_effects(&canon, &new_val, state, voice_out);
            tape_out.push(TapePayload::SettingChange {
                key: canon.clone(),
                old_value: old.clone(),
                new_value: new_val.clone(),
                undo_token: undo.token.clone(),
            });
            let spoken = format!("Set {canon} to {new_val}.");
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken.clone(),
                undo_token: Some(undo.token.clone()),
                ui_card: Some(ActionCard {
                    title: format!("Setting: {canon}"),
                    summary: spoken,
                    badge: "SET".into(),
                    undo_token: Some(undo.token),
                    details: json!({ "key": canon, "old": old, "new": new_val }),
                }),
                state_rev: undo.state_rev,
                pending_approval_id: None,
                data: json!({ "key": canon, "old": old, "new": new_val }),
            })
        }
        "settings.reset" => {
            let key = args.get("key").and_then(Value::as_str);
            let changes = state.settings.reset(key)?;
            for (k, old, new_val) in &changes {
                sync_setting_side_effects(k, new_val, state, voice_out);
                tape_out.push(TapePayload::SettingChange {
                    key: k.clone(),
                    old_value: old.clone(),
                    new_value: new_val.clone(),
                    undo_token: "reset".into(),
                });
            }
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Reset {} setting(s) to default.", changes.len()),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "reset_count": changes.len() }),
            })
        }
        "settings.diff" => {
            let diffs = state.settings.diff_from_defaults();
            let spoken = if diffs.is_empty() {
                "All settings are at their defaults.".to_owned()
            } else {
                let list: Vec<String> = diffs
                    .iter()
                    .take(5)
                    .map(|d| format!("{} is {}", d.key, d.current))
                    .collect();
                format!("Modified settings: {}.", list.join(", "))
            };
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: serde_json::to_value(&diffs).unwrap_or(Value::Null),
            })
        }
        "settings.explain" => {
            let key = args.get("key").and_then(Value::as_str).unwrap_or("");
            let spoken = state.settings.explain(key)?;
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "key": key }),
            })
        }

        // --- 3. Universal Undo / Redo / History ---
        "act.undo" => {
            let rec = if let Some(tok) = args.get("token").and_then(Value::as_str) {
                state.world.undo_token(tok)?
            } else {
                state.world.undo_last()?
            };
            resync_after_undo_redo(state, &rec.affected_paths, voice_out);
            tape_out.push(TapePayload::UndoApply {
                target_undo_token: rec.token.clone(),
                summary: format!("undo {}", rec.label),
                restored_rev: rec.state_rev,
            });
            let spoken = format!("Undid {}.", rec.label);
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken.clone(),
                undo_token: Some(rec.token.clone()),
                ui_card: Some(ActionCard {
                    title: "Undo".into(),
                    summary: spoken,
                    badge: "UNDO".into(),
                    undo_token: Some(rec.token.clone()),
                    details: json!({ "affected_paths": rec.affected_paths }),
                }),
                state_rev: rec.state_rev,
                pending_approval_id: None,
                data: serde_json::to_value(&rec).unwrap_or(Value::Null),
            })
        }
        "act.redo" => {
            let rec = state.world.redo()?;
            resync_after_undo_redo(state, &rec.affected_paths, voice_out);
            tape_out.push(TapePayload::UndoApply {
                target_undo_token: rec.token.clone(),
                summary: format!("redo {}", rec.label),
                restored_rev: rec.state_rev,
            });
            let spoken = format!("Redid {}.", rec.label);
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: Some(rec.token.clone()),
                ui_card: None,
                state_rev: rec.state_rev,
                pending_approval_id: None,
                data: serde_json::to_value(&rec).unwrap_or(Value::Null),
            })
        }
        "act.history" => {
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
            let items = state.world.undo_history(limit);
            let spoken = if items.is_empty() {
                "No recent reversible actions.".to_owned()
            } else {
                let labels: Vec<String> = items.iter().take(4).map(|i| i.label.clone()).collect();
                format!("Recent actions: {}.", labels.join(", "))
            };
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: serde_json::to_value(&items).unwrap_or(Value::Null),
            })
        }

        // --- 4. State & Zero-Poll Watches ---
        "state.query" => {
            let prefix = args.get("prefix").and_then(Value::as_str).unwrap_or("");
            let matches: Vec<_> = state
                .world
                .query_prefix(prefix)
                .into_iter()
                .map(
                    |l| json!({"path": l.path, "value": l.value, "source": l.source, "ver": l.ver}),
                )
                .collect();
            let spoken = format!("Found {} state entries under '{}'.", matches.len(), prefix);
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "leaves": matches }),
            })
        }
        "state.put" => {
            let path = args
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| "state.put requires 'path'".to_owned())?
                .to_owned();
            let value = args.get("value").cloned().unwrap_or(Value::Null);
            let prio = match args.get("priority").and_then(Value::as_str) {
                Some("warn") => AttentionLevel::Warn,
                Some("page") => AttentionLevel::Page,
                _ => AttentionLevel::Info,
            };
            let undo = state.world.commit_tx(
                format!("put {path}"),
                actor,
                vec![StateOp::Put(StateLeaf::new(
                    path.clone(),
                    value.clone(),
                    actor,
                    prio,
                    None,
                ))],
            );
            tape_out.push(TapePayload::StateDelta {
                path: path.clone(),
                value: value.clone(),
                source: actor.to_owned(),
                priority: prio,
                ttl_ms: None,
            });
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Updated {path}."),
                undo_token: Some(undo.token),
                ui_card: None,
                state_rev: undo.state_rev,
                pending_approval_id: None,
                data: json!({ "path": path, "value": value }),
            })
        }
        "state.diff" => {
            let leaves = if let Some(since) = args.get("since_rev").and_then(Value::as_u64) {
                state.world.diff_since(since)
            } else {
                state.world.diff_untold()
            };
            let summary: Vec<String> = leaves
                .iter()
                .take(6)
                .map(|l| format!("{} is {}", l.path, l.value))
                .collect();
            let spoken = if summary.is_empty() {
                "Nothing has changed since I last checked.".to_owned()
            } else {
                format!("Changed: {}.", summary.join("; "))
            };
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "changed_count": leaves.len(), "items": summary }),
            })
        }
        "watch.add" => {
            let prefix = args
                .get("path_prefix")
                .and_then(Value::as_str)
                .ok_or_else(|| "watch.add requires 'path_prefix'".to_owned())?
                .to_owned();
            let op_str = args.get("op").and_then(Value::as_str).unwrap_or("changed");
            let op = parse_watch_op(op_str, args.get("value"))?;
            let tpl = args
                .get("speak_template")
                .and_then(Value::as_str)
                .unwrap_or("Watch alert: {{path}} is now {{value}}.")
                .to_owned();
            let cooldown_ms = args
                .get("cooldown_ms")
                .and_then(Value::as_u64)
                .unwrap_or(30_000);
            let id = state.watches.add(WatchSpec {
                id: String::new(),
                path_prefix: prefix.clone(),
                op,
                speak_template: tpl,
                priority: AttentionLevel::Warn,
                cooldown_ms,
                last_fired_at: None,
                enabled: true,
            });
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Watching {prefix} ({op_str})."),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "watch_id": id, "path_prefix": prefix }),
            })
        }
        "watch.list" => {
            let list = state.watches.list();
            let spoken = if list.is_empty() {
                "No active watches.".to_owned()
            } else {
                format!("{} active watch(es).", list.len())
            };
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: serde_json::to_value(list).unwrap_or(Value::Null),
            })
        }
        "watch.remove" => {
            let id = args.get("id").and_then(Value::as_str).unwrap_or("");
            let removed = state.watches.remove(id);
            Ok(ActionReceipt {
                ok: removed,
                tool_name: name.to_owned(),
                spoken_summary: if removed {
                    format!("Removed watch {id}.")
                } else {
                    format!("Watch {id} not found.")
                },
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "removed": removed }),
            })
        }

        // --- 5. Briefings & Conversation ---
        "brief.catch_up" => {
            let mut parts = Vec::new();
            let now = Utc::now();
            if !state.timers.is_empty() {
                let t_str: Vec<String> = state
                    .timers
                    .iter()
                    .map(|t| {
                        let rem = t.fires_at.signed_duration_since(now).num_seconds().max(0) as u64;
                        format!("{} with {} left", t.label, format_duration_spoken(rem))
                    })
                    .collect();
                parts.push(format!("Timers: {}.", t_str.join(", ")));
            }
            if !state.pending_approvals.is_empty() {
                parts.push(format!(
                    "{} pending approval(s) waiting.",
                    state.pending_approvals.len()
                ));
            }
            let alerts: Vec<String> = state
                .world
                .query_prefix("")
                .into_iter()
                .filter(|l| l.priority >= AttentionLevel::Warn)
                .take(4)
                .map(|l| format!("{} is {}", l.path, l.value))
                .collect();
            if !alerts.is_empty() {
                parts.push(format!("Alerts: {}.", alerts.join("; ")));
            }
            if parts.is_empty() {
                parts.push(format!(
                    "All quiet. {} state leaves tracked, {} tools ready, theme is {}.",
                    state.world.len(),
                    state.tools.list().len(),
                    state.solved_theme.seed.preset
                ));
            }
            let spoken = parts.join(" ");
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken.clone(),
                undo_token: None,
                ui_card: Some(ActionCard {
                    title: "J.A.R.V.I.S. Briefing".into(),
                    summary: spoken,
                    badge: "BRIEF".into(),
                    undo_token: None,
                    details: json!({
                        "timers": state.timers.len(),
                        "approvals": state.pending_approvals.len(),
                        "alerts": alerts.len(),
                    }),
                }),
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "alerts": alerts }),
            })
        }
        "convo.stop" => {
            let reason = args.get("reason").and_then(Value::as_str).unwrap_or("stop");
            state.generation_id += 1;
            state.floor.agent = AgentTrack::Idle;
            voice_out.push(LiveVoiceCommand::Interrupt {
                reason: reason.to_owned(),
                generation_id: state.generation_id,
            });
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: String::new(),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "stopped": true, "generation_id": state.generation_id }),
            })
        }
        "convo.continue" => {
            let spoken = if !state.last_unspoken_text.trim().is_empty() {
                std::mem::take(&mut state.last_unspoken_text)
            } else {
                "Nothing left pending from my last reply.".to_owned()
            };
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "continued": true }),
            })
        }
        "convo.repeat" => {
            let spoken = if !state.last_spoken_text.trim().is_empty() {
                state.last_spoken_text.clone()
            } else {
                "I haven't said anything yet.".to_owned()
            };
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "repeated": true }),
            })
        }
        "convo.new" => {
            state.conversation_id = format!("c_{}", Uuid::new_v4().simple());
            state.clear_dialogue();
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: "Started a fresh conversation.".into(),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "conversation_id": state.conversation_id }),
            })
        }

        // --- 6. Time, Timers, Focus & Calc ---
        "time.now" => {
            let spoken = chrono::Local::now()
                .format("It is %I:%M %p on %A, %B %-d.")
                .to_string();
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken.clone(),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "spoken": spoken }),
            })
        }
        "timer.set" => {
            let secs = args
                .get("seconds")
                .and_then(Value::as_u64)
                .ok_or_else(|| "timer.set requires positive integer 'seconds'".to_owned())?
                .clamp(1, 86_400);
            let label = args
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or("timer")
                .to_owned();
            let id = format!("tmr_{}", &Uuid::new_v4().simple().to_string()[..6]);
            let now = Utc::now();
            let fires_at = now + Duration::seconds(secs as i64);
            state.timers.push(ActiveTimer {
                id: id.clone(),
                label: label.clone(),
                fires_at,
                created_at: now,
                is_focus: false,
            });
            let undo = state.world.commit_tx(
                format!("timer {label}"),
                actor,
                vec![StateOp::Put(StateLeaf::new(
                    format!("timers/{id}"),
                    json!({"label": label, "fires_at": fires_at.to_rfc3339()}),
                    actor,
                    AttentionLevel::Info,
                    None,
                ))],
            );
            let dur_str = format_duration_spoken(secs);
            let spoken = format!("Timer set for {dur_str}.");
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken.clone(),
                undo_token: Some(undo.token.clone()),
                ui_card: Some(ActionCard {
                    title: format!("Timer: {label}"),
                    summary: spoken,
                    badge: dur_str,
                    undo_token: Some(undo.token),
                    details: json!({ "id": id, "seconds": secs }),
                }),
                state_rev: undo.state_rev,
                pending_approval_id: None,
                data: json!({ "id": id, "label": label, "seconds": secs }),
            })
        }
        "timer.list" => {
            let now = Utc::now();
            let items: Vec<Value> = state
                .timers
                .iter()
                .map(|t| {
                    let rem = t.fires_at.signed_duration_since(now).num_seconds().max(0) as u64;
                    json!({"id": t.id, "label": t.label, "remaining_seconds": rem, "is_focus": t.is_focus})
                })
                .collect();
            let spoken = if state.timers.is_empty() {
                "No active timers.".to_owned()
            } else {
                let descs: Vec<String> = state
                    .timers
                    .iter()
                    .map(|t| {
                        let rem = t.fires_at.signed_duration_since(now).num_seconds().max(0) as u64;
                        format!("{} has {} left", t.label, format_duration_spoken(rem))
                    })
                    .collect();
                descs.join(", ") + "."
            };
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "timers": items }),
            })
        }
        "timer.cancel" => {
            let all = args.get("all").and_then(Value::as_bool).unwrap_or(false);
            let label = args.get("label").and_then(Value::as_str);
            let before = state.timers.len();
            if all || label.is_none() {
                for t in &state.timers {
                    state.world.remove(&format!("timers/{}", t.id));
                }
                state.timers.clear();
            } else if let Some(lbl) = label {
                state.timers.retain(|t| {
                    let keep = !t.label.eq_ignore_ascii_case(lbl) && t.id != lbl;
                    if !keep {
                        state.world.remove(&format!("timers/{}", t.id));
                    }
                    keep
                });
            }
            let removed = before.saturating_sub(state.timers.len());
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: if removed > 0 {
                    format!("Cancelled {removed} timer(s).")
                } else {
                    "No matching timer to cancel.".to_owned()
                },
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "cancelled": removed }),
            })
        }
        "focus.start" => {
            let secs = args
                .get("seconds")
                .and_then(Value::as_u64)
                .unwrap_or(25 * 60)
                .clamp(60, 14_400);
            let label = args
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or("deep work")
                .to_owned();
            let now = Utc::now();
            let fires_at = now + Duration::seconds(secs as i64);
            let id = format!("foc_{}", &Uuid::new_v4().simple().to_string()[..6]);
            state.timers.push(ActiveTimer {
                id: id.clone(),
                label: label.clone(),
                fires_at,
                created_at: now,
                is_focus: true,
            });
            state.cfg.initiative.dnd = true;
            let _ = state.settings.set("initiative.dnd", json!(true));
            let undo = state.world.commit_tx(
                format!("focus {label}"),
                actor,
                vec![StateOp::Put(StateLeaf::new(
                    "focus/active",
                    json!({"label": label, "fires_at": fires_at.to_rfc3339()}),
                    actor,
                    AttentionLevel::Info,
                    None,
                ))],
            );
            let dur = format_duration_spoken(secs);
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Focus mode on for {dur}. Do not disturb enabled."),
                undo_token: Some(undo.token),
                ui_card: None,
                state_rev: undo.state_rev,
                pending_approval_id: None,
                data: json!({ "id": id, "seconds": secs, "dnd": true }),
            })
        }
        "focus.end" => {
            state.timers.retain(|t| !t.is_focus);
            state.cfg.initiative.dnd = false;
            let _ = state.settings.set("initiative.dnd", json!(false));
            state.world.remove("focus/active");
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: "Focus mode ended. Notifications restored.".into(),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "focus": false, "dnd": false }),
            })
        }
        "know.calc" => {
            let expr = args.get("expr").and_then(Value::as_str).unwrap_or("");
            let val = eval_arithmetic(expr)?;
            let pretty = format_number_spoken(val);
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("{pretty}."),
                undo_token: None,
                ui_card: Some(ActionCard {
                    title: "Calculator".into(),
                    summary: format!("{expr} = {pretty}"),
                    badge: "CALC".into(),
                    undo_token: None,
                    details: json!({ "expr": expr, "result": val }),
                }),
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "expr": expr, "result": val, "spoken": pretty }),
            })
        }

        // --- 7. Voice ---
        "voice.set_speed" => {
            let raw = args
                .get("speed")
                .and_then(Value::as_str)
                .unwrap_or("reset")
                .trim()
                .to_ascii_lowercase();
            let cur = state.persona.voice.speed;
            let next = match raw.as_str() {
                "faster" | "up" => (cur + 0.15).clamp(0.5, 2.0),
                "slower" | "down" => (cur - 0.15).clamp(0.5, 2.0),
                "reset" | "normal" => 1.5,
                other => other.parse::<f32>().unwrap_or(cur).clamp(0.5, 2.0),
            };
            state.persona.voice.speed = next;
            let _ = state.settings.set("voice.speed", json!(next));
            let undo = state.world.commit_tx(
                format!("speed {next:.2}"),
                actor,
                vec![StateOp::Put(StateLeaf::new(
                    "isr/voice/speed",
                    json!(next),
                    actor,
                    AttentionLevel::Info,
                    None,
                ))],
            );
            voice_out.push(LiveVoiceCommand::VoiceSpeedSync { speed: next });
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Speaking speed set to {next:.2}x."),
                undo_token: Some(undo.token),
                ui_card: None,
                state_rev: undo.state_rev,
                pending_approval_id: None,
                data: json!({ "speed": next }),
            })
        }
        "voice.set_voice" => {
            let raw = args.get("voice").and_then(Value::as_str).unwrap_or("next");
            let next = if raw.eq_ignore_ascii_case("next") {
                (state.persona.voice.speaker + 1) % 8
            } else {
                raw.parse::<usize>().unwrap_or(0).min(32)
            };
            state.persona.voice.speaker = next;
            let _ = state.settings.set("voice.speaker", json!(next));
            let undo = state.world.commit_tx(
                format!("voice {next}"),
                actor,
                vec![StateOp::Put(StateLeaf::new(
                    "isr/voice/speaker",
                    json!(next),
                    actor,
                    AttentionLevel::Info,
                    None,
                ))],
            );
            voice_out.push(LiveVoiceCommand::VoiceSpeakerSync { speaker: next });
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Switched to voice {next}."),
                undo_token: Some(undo.token),
                ui_card: None,
                state_rev: undo.state_rev,
                pending_approval_id: None,
                data: json!({ "speaker": next }),
            })
        }

        // --- 8. Memory & Lessons ---
        "memory.save" => {
            let fact = args
                .get("fact")
                .or_else(|| args.get("query"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if fact.is_empty() {
                return Err("memory.save requires non-empty 'fact'".to_owned());
            }
            let id = state
                .memory
                .propose(MemoryKind::Fact, fact, actor, turn_id, true);
            let st = state
                .memory
                .get(&id)
                .map(|m| m.state)
                .unwrap_or(MemoryPromotionState::Proposed);
            tape_out.push(TapePayload::MemoryTransition {
                item_id: id.clone(),
                text: fact.to_owned(),
                state: st,
                evidence_turn_ids: vec![turn_id.to_owned()],
                proposer: actor.to_owned(),
            });
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Noted: {fact}."),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "id": id, "state": st }),
            })
        }
        "memory.search" => {
            let q = args.get("query").and_then(Value::as_str).unwrap_or("");
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(5) as usize;
            let items = state.memory.retrieve_facts(q, limit);
            let spoken = if items.is_empty() {
                format!("No promoted memories matching '{q}'.")
            } else {
                items
                    .iter()
                    .map(|m| m.text.clone())
                    .collect::<Vec<_>>()
                    .join("; ")
            };
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: serde_json::to_value(&items).unwrap_or(Value::Null),
            })
        }
        "memory.pin" => {
            let id = args.get("id").and_then(Value::as_str).unwrap_or("");
            let pinned = match args.get("pinned") {
                None => true,
                Some(value) => value
                    .as_bool()
                    .ok_or("memory.pin requires a boolean pinned flag")?,
            };
            state.memory.set_pinned(id, pinned)?;
            tape_out.push(TapePayload::MemoryPin {
                item_id: id.to_owned(),
                pinned,
            });
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: if pinned {
                    "Pinned memory.".into()
                } else {
                    "Unpinned memory.".into()
                },
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "id": id, "pinned": pinned }),
            })
        }
        "memory.forget" => {
            let target_id = if let Some(id) = args.get("id").and_then(Value::as_str) {
                Some(id.to_owned())
            } else if let Some(q) = args.get("query").and_then(Value::as_str) {
                state.memory.find_by_text(q).first().map(|m| m.id.clone())
            } else {
                None
            };
            if let Some(id) = target_id {
                let entry = state.memory.forget(&id)?;
                tape_out.push(TapePayload::MemoryTransition {
                    item_id: entry.id.clone(),
                    text: entry.text.clone(),
                    state: MemoryPromotionState::Expired,
                    evidence_turn_ids: entry.evidence_turn_ids.clone(),
                    proposer: actor.to_owned(),
                });
                Ok(ActionReceipt {
                    ok: true,
                    tool_name: name.to_owned(),
                    spoken_summary: format!("Forgot '{}'.", entry.text),
                    undo_token: None,
                    ui_card: None,
                    state_rev: state.world.state_rev(),
                    pending_approval_id: None,
                    data: json!({ "id": id, "forgotten": true }),
                })
            } else {
                Ok(ActionReceipt {
                    ok: false,
                    tool_name: name.to_owned(),
                    spoken_summary: "No matching memory found.".into(),
                    undo_token: None,
                    ui_card: None,
                    state_rev: state.world.state_rev(),
                    pending_approval_id: None,
                    data: json!({ "forgotten": false }),
                })
            }
        }
        "memory.explain" => {
            let id = args.get("id").and_then(Value::as_str).unwrap_or("");
            let spoken = state
                .memory
                .explain(id)
                .ok_or_else(|| format!("memory '{id}' not found"))?;
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "id": id }),
            })
        }
        "lesson.promote" => {
            let id = args.get("id").and_then(Value::as_str).unwrap_or("");
            state.memory.promote(id, actor)?;
            if let Some(e) = state.memory.get(id) {
                tape_out.push(TapePayload::MemoryTransition {
                    item_id: e.id.clone(),
                    text: e.text.clone(),
                    state: MemoryPromotionState::Promoted,
                    evidence_turn_ids: e.evidence_turn_ids.clone(),
                    proposer: actor.to_owned(),
                });
            }
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Promoted {id}."),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "id": id, "state": "promoted" }),
            })
        }
        "lesson.quarantine" => {
            let id = args.get("id").and_then(Value::as_str).unwrap_or("");
            state.memory.quarantine(id, turn_id)?;
            if let Some(e) = state.memory.get(id) {
                tape_out.push(TapePayload::MemoryTransition {
                    item_id: e.id.clone(),
                    text: e.text.clone(),
                    state: MemoryPromotionState::Quarantined,
                    evidence_turn_ids: e.evidence_turn_ids.clone(),
                    proposer: actor.to_owned(),
                });
            }
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Quarantined {id}."),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "id": id, "state": "quarantined" }),
            })
        }

        // --- 9. Macros ---
        "macro.define" => {
            let mname = args
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| "macro.define requires 'name'".to_owned())?
                .trim()
                .to_ascii_lowercase();
            let steps: Vec<MacroStep> = args
                .get("steps")
                .cloned()
                .map(serde_json::from_value)
                .transpose()
                .map_err(|e| format!("invalid macro steps: {e}"))?
                .unwrap_or_default();
            if steps.is_empty() {
                return Err("macro.define requires at least one step".to_owned());
            }
            let count = steps.len();
            state.macros.insert(
                mname.clone(),
                VoiceMacro {
                    name: mname.clone(),
                    steps: steps.clone(),
                },
            );
            let undo = state.world.commit_tx(
                format!("define macro {mname}"),
                actor,
                vec![StateOp::Put(StateLeaf::new(
                    format!("macros/{mname}"),
                    serde_json::to_value(&steps).unwrap_or(Value::Null),
                    actor,
                    AttentionLevel::Info,
                    None,
                ))],
            );
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Saved macro '{mname}' with {count} step(s)."),
                undo_token: Some(undo.token),
                ui_card: None,
                state_rev: undo.state_rev,
                pending_approval_id: None,
                data: json!({ "name": mname, "steps": count }),
            })
        }
        "macro.run" => {
            let mname = args
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let mac = state
                .macros
                .get(&mname)
                .cloned()
                .ok_or_else(|| format!("unknown macro '{mname}'"))?;
            *macro_steps_out = Some(mac.steps);
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Running macro '{mname}'."),
                undo_token: None,
                ui_card: Some(ActionCard {
                    title: format!("Macro: {mname}"),
                    summary: format!("Executed macro {mname}"),
                    badge: "MACRO".into(),
                    undo_token: None,
                    details: json!({ "name": mname }),
                }),
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "name": mname }),
            })
        }
        "macro.list" => {
            let names: Vec<String> = state.macros.keys().cloned().collect();
            let spoken = if names.is_empty() {
                "No macros defined yet.".to_owned()
            } else {
                format!("Defined macros: {}.", names.join(", "))
            };
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "macros": names }),
            })
        }

        // --- 10. Safety, Hub, Learning & Reasoning ---
        "safety.read_only" => {
            let enabled = args.get("enabled").and_then(Value::as_bool).unwrap_or(true);
            state.safety_read_only = enabled;
            let _ = state.settings.set("safety.read_only", json!(enabled));
            let undo = state.world.commit_tx(
                if enabled {
                    "lock read-only"
                } else {
                    "unlock read-only"
                },
                actor,
                vec![StateOp::Put(StateLeaf::new(
                    "safety/read_only",
                    json!(enabled),
                    actor,
                    AttentionLevel::Warn,
                    None,
                ))],
            );
            voice_out.push(LiveVoiceCommand::ReadOnlySync { enabled });
            let spoken = if enabled {
                "Read-only safety lock enabled. All write tools are blocked."
            } else {
                "Read-only safety lock disabled. Write tools allowed."
            };
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken.to_owned(),
                undo_token: Some(undo.token),
                ui_card: Some(ActionCard {
                    title: "Safety Lock".into(),
                    summary: spoken.into(),
                    badge: if enabled { "READ-ONLY" } else { "UNLOCKED" }.into(),
                    undo_token: None,
                    details: json!({ "read_only": enabled }),
                }),
                state_rev: undo.state_rev,
                pending_approval_id: None,
                data: json!({ "read_only": enabled }),
            })
        }
        "hub.health" | "runtime.diagnostics" => {
            let spoken = format!(
                "Systems green. Floor is {}, {} state leaves, {} tools, theme is {} ({}).",
                state.floor.badge_state().badge(),
                state.world.len(),
                state.tools.list().len(),
                state.solved_theme.seed.preset,
                state.solved_theme.resolved_polarity.label(),
            );
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({
                    "floor": state.floor.badge_state().badge(),
                    "state_leaves": state.world.len(),
                    "tools": state.tools.list().len(),
                    "private_mode": state.private_mode,
                    "read_only": state.safety_read_only,
                    "theme": state.solved_theme.seed.preset,
                }),
            })
        }
        "hub.capabilities" => {
            let total = state.tools.list().len();
            let presets: Vec<&str> = all_presets().into_iter().map(|p| p.id).collect();
            let spoken = format!(
                "I have {total} tools ready: instant light and dark OKLCH themes, universal undo, timers, focus mode, live world state watches, memory, macros, privacy lock, and connected MCP servers."
            );
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "tool_count": total, "presets": presets }),
            })
        }
        "hub.approvals" => {
            state.expire_plugin_approvals();
            let items: Vec<&PendingApproval> = state.pending_approvals.values().collect();
            let spoken = if items.is_empty() {
                "No pending approvals.".to_owned()
            } else {
                format!("{} action(s) waiting for approval.", items.len())
            };
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: spoken,
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: serde_json::to_value(&items).unwrap_or(Value::Null),
            })
        }
        "learn.label" => {
            let decision = args
                .get("decision")
                .and_then(Value::as_str)
                .unwrap_or("accepted")
                .to_owned();
            let edited = args
                .get("edited_text")
                .and_then(Value::as_str)
                .map(str::to_owned);
            tape_out.push(TapePayload::HumanLabel {
                target_turn_id: turn_id.to_owned(),
                decision: decision.clone(),
                edited_text: edited,
                blind_pair_choice: None,
            });
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Recorded training label '{decision}'."),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "decision": decision }),
            })
        }
        "tools.search" => {
            let q = args.get("query").and_then(Value::as_str).unwrap_or("");
            let found: Vec<_> = state
                .tools
                .shortlist_for_utterance(q, 8)
                .into_iter()
                .map(|t| json!({"name": t.name, "description": t.description}))
                .collect();
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: format!("Found {} matching tools.", found.len()),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "tools": found }),
            })
        }
        "think" => {
            let query = args.get("query").and_then(Value::as_str).unwrap_or("");
            Ok(ActionReceipt {
                ok: true,
                tool_name: name.to_owned(),
                spoken_summary: String::new(),
                undo_token: None,
                ui_card: None,
                state_rev: state.world.state_rev(),
                pending_approval_id: None,
                data: json!({ "escalate_deliberate": true, "query": query }),
            })
        }
        other => Err(format!("builtin tool '{other}' is not implemented")),
    }
}

fn sync_setting_side_effects(
    key: &str,
    val: &Value,
    state: &mut RuntimeState,
    voice_out: &mut Vec<LiveVoiceCommand>,
) {
    match key {
        "voice.speed" => {
            if let Some(s) = val.as_f64() {
                state.persona.voice.speed = s as f32;
                voice_out.push(LiveVoiceCommand::VoiceSpeedSync { speed: s as f32 });
            }
        }
        "voice.speaker" => {
            if let Some(s) = val.as_u64() {
                state.persona.voice.speaker = s as usize;
                voice_out.push(LiveVoiceCommand::VoiceSpeakerSync {
                    speaker: s as usize,
                });
            }
        }
        "audio.muted" => {
            if let Some(m) = val.as_bool() {
                voice_out.push(LiveVoiceCommand::MuteSync { muted: m });
            }
        }
        "audio.barge_in" => {
            if let Some(b) = val.as_bool() {
                voice_out.push(LiveVoiceCommand::BargeInSync { enabled: b });
            }
        }
        "initiative.dnd" => {
            if let Some(d) = val.as_bool() {
                state.cfg.initiative.dnd = d;
            }
        }
        "safety.read_only" => {
            if let Some(ro) = val.as_bool() {
                state.safety_read_only = ro;
                voice_out.push(LiveVoiceCommand::ReadOnlySync { enabled: ro });
            }
        }
        "ui.layout" => {
            if let Some(l) = val.as_str() {
                voice_out.push(LiveVoiceCommand::LayoutSync {
                    layout: l.to_owned(),
                });
            }
        }
        _ => {}
    }
}

fn resync_after_undo_redo(
    state: &mut RuntimeState,
    affected_paths: &[String],
    voice_out: &mut Vec<LiveVoiceCommand>,
) {
    if affected_paths.iter().any(|p| p.starts_with("ui/theme/")) {
        if let Some(leaf) = state.world.get("ui/theme/seed") {
            if let Ok(seed) = serde_json::from_value::<ThemeSeed>(leaf.value.clone()) {
                let solved = solve_theme(&seed, ResolvedPolarity::Dark);
                state.theme_seed = seed;
                state.solved_theme = solved.clone();
                voice_out.push(LiveVoiceCommand::ThemeSync { solved });
            }
        }
    }
    for p in affected_paths {
        if let Some(k) = p.strip_prefix("settings/") {
            if let Some(leaf) = state.world.get(p) {
                let val = leaf.value.clone();
                let _ = state.settings.set(k, val.clone());
                sync_setting_side_effects(k, &val, state, voice_out);
            }
        }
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
            json!("417/600 running"),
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

    #[test]
    fn reflex_theme_switch_undo_and_restart_hydration_work() {
        let dir = std::env::temp_dir().join(format!("isr-rt-theme-{}", Uuid::new_v4()));
        let mut cfg = LayeredConfig::default();
        cfg.paths.data_dir = dir.display().to_string();

        {
            let rt = RuntimeHandle::start(cfg.clone(), PersonaConfig::default()).expect("start");
            let r1 = rt
                .try_reflex("switch to light mode", "user", Some(1), None)
                .expect("reflex")
                .expect("matched");
            assert!(r1.ok);
            assert_eq!(
                rt.solved_theme().expect("theme").resolved_polarity,
                ResolvedPolarity::Light
            );

            // Undo reverts back to Dark Obsidian
            let r2 = rt
                .try_reflex("undo that", "user", Some(2), None)
                .expect("undo")
                .expect("matched");
            assert!(r2.ok);
            assert_eq!(
                rt.solved_theme().expect("theme").resolved_polarity,
                ResolvedPolarity::Dark
            );

            // Switch to paper and leave persisted for restart hydration check
            let _ = rt
                .try_reflex("use paper theme", "user", Some(3), None)
                .expect("paper");
            let id = rt
                .propose_memory("Owner loves concise briefings.", "owner", "t1", true)
                .expect("propose");
            rt.promote_memory(&id, "owner").expect("promote");
        }

        // Restart runtime on same data_dir -> hydrates theme & promoted memory from Tape!
        let rt2 = RuntimeHandle::start(cfg, PersonaConfig::default()).expect("restart");
        assert_eq!(rt2.solved_theme().expect("theme").seed.preset, "paper");
        assert_eq!(
            rt2.solved_theme().expect("theme").resolved_polarity,
            ResolvedPolarity::Light
        );
        let mems = rt2.search_memory("briefings", 4).expect("search");
        assert_eq!(mems.len(), 1);

        drop(rt2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
