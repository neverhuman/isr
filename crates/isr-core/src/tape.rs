//! Canonical 6-lane causal interaction log (`isr.tape/v2`): Heard · Known · Thought · Did · Said · Meta.
//!
//! Pure data contracts with deterministic SHA-256 hash chaining and `TurnView` (`isr.turn/v2`) projection.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::events::{AsrWordInfo, LatencyStats};

pub const TAPE_SCHEMA_VERSION: &str = "isr.tape/v2";
pub const TURN_V2_SCHEMA_VERSION: &str = "isr.turn/v2";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TapeLane {
    Heard,
    Known,
    Thought,
    Did,
    Said,
    Meta,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnOutcome {
    Completed,
    Interrupted,
    Merged,
    Abandoned,
    Errored,
    Private,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlapClass {
    Echo,
    Backchannel,
    FloorTake,
    SideSpeech,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryAlignment {
    Marks,
    AsrPrefix,
    Interp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryEvidenceGrade {
    RenderedPcm,
    PipeBuffered,
    EstimatedDevicePresentation,
    ObservedLoopback,
    HeadlessSilent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionLevel {
    Info,
    Warn,
    Page,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceRiskLevel {
    Low,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPromotionState {
    Shadow,
    Proposed,
    Promoted,
    Expired,
    Quarantined,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsentScope {
    Normal,
    Private,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputEvidenceLevel {
    IsrRequestExact,
    RuntimeContextOnly,
    HostAttested,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InitiativeDisposition {
    SpeakNow,
    WaitForGap,
    EarconOnly,
    QueueForNextTurn,
    Drop,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TapeWordConfidence {
    pub word: String,
    /// Honest nullable confidence (`None` when ASR backend did not compute token confidence).
    pub confidence: Option<f32>,
}

impl From<AsrWordInfo> for TapeWordConfidence {
    fn from(w: AsrWordInfo) -> Self {
        Self {
            word: w.word,
            confidence: if w.confidence.is_finite() {
                Some(w.confidence)
            } else {
                None
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TapePayload {
    // ── Meta lane ────────────────────────────────────────────────────────────
    SessionStart {
        isr_git_sha: String,
        jsr_rev: String,
        xsr_rev: String,
        config_sha256: String,
        persona_id: String,
        mic_label: String,
        sink_label: String,
    },
    /// Active document hashes for a session (no turn ID) or an individual turn.
    /// A separate event preserves the exact serialization of legacy hash preimages.
    ProfileBound {
        persona_sha256: String,
        mission_sha256: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        instant_table_sha256: Option<String>,
    },
    ClockAnchor {
        t_mono_ns: u64,
        mic_sample: u64,
        spk_sample: u64,
        capture_latency_ns: u64,
        playout_latency_ns: u64,
    },
    TurnOpen {
        trigger: String,
    },
    TurnClose {
        outcome: TurnOutcome,
        latencies: LatencyStats,
        tokens: usize,
        tool_hops: u32,
        segments: u32,
    },
    ConfigChange {
        key: String,
        old_sha256: String,
        new_sha256: String,
    },
    Consent {
        scope: ConsentScope,
        actor: String,
    },
    TapeOverflow {
        spilled_events: u64,
        overflow_path: String,
    },
    LegacyTurn {
        raw_json: serde_json::Value,
    },

    // ── Heard lane (ASR — what was heard) ────────────────────────────────────
    GateWake {
        reason: String,
        preroll_samples: usize,
    },
    GateSleep {
        sleep_duty_pct: f32,
    },
    MicGap {
        mic_sample_start: u64,
        mic_sample_end: u64,
        dropped_chunks: u64,
        reason: String,
    },
    AsrPartial {
        text: String,
        mic_sample: u64,
    },
    AsrEndpoint {
        raw_live_text: String,
        mic_sample_start: u64,
        mic_sample_end: u64,
        live_ms: f64,
        hangover_ms: u32,
    },
    AsrCommit {
        text: String,
        words: Vec<TapeWordConfidence>,
        commit_ms: f64,
    },
    HeardAddressed {
        wake_word: Option<String>,
        stripped_text: String,
        window_open: bool,
    },
    HeardOverlap {
        class: OverlapClass,
        text: String,
        duration_ms: u32,
        mic_rms: f32,
        ref_rms: f32,
    },
    InputTyped {
        text: String,
    },
    AsrPhones {
        phones: String,
        sample_start: u64,
        sample_end: u64,
    },
    AudioClipRef {
        channel: String,
        relpath: String,
        sha256: String,
        sample_start: u64,
        sample_end: u64,
    },
    NearEndDecision {
        mic_sample: u64,
        p_near: f32,
        p_owner: Option<f32>,
        p_backchannel: f32,
        class: String,
        action: String,
        detector: String,
    },

    // ── Known lane (World State — what the system knew) ──────────────────────
    StateSnapshot {
        blob_sha256: String,
        leaf_count: usize,
    },
    StateBatch {
        source: String,
        cursor: String,
        put_count: usize,
        del_count: usize,
        blob_sha256: String,
    },
    StateDelta {
        path: String,
        value: serde_json::Value,
        source: String,
        priority: AttentionLevel,
        ttl_ms: Option<u64>,
    },
    StateRemove {
        path: String,
        source: String,
    },
    ToolCatalog {
        catalog_sha256: String,
        tool_count: usize,
        added: Vec<String>,
        removed: Vec<String>,
        changed: Vec<String>,
    },
    MemoryContext {
        fact_ids: Vec<String>,
        lesson_ids: Vec<String>,
    },
    StateDigest {
        state_rev: u64,
        digest_sha256: String,
        shown_paths: Vec<String>,
        omitted_count: usize,
    },

    // ── Thought lane (Reasoning, Timing & Initiative) ────────────────────────
    EotDecision {
        p_done: f32,
        hangover_ms: u32,
        scorer_version: String,
        reason: String,
    },
    ReflexHit {
        reflex_id: String,
        score: f32,
        margin: f32,
        state_rev: u64,
        paths: Vec<String>,
        cited_utterance_seq: Option<u64>,
    },
    RouteDecision {
        reason: String,
        target_role: String,
        speculative: bool,
    },
    TurnMerge {
        merged_turn_ids: Vec<String>,
        combined_text: String,
    },
    LlmRequest {
        role: String,
        model_id: String,
        adapter_gen: Option<String>,
        prompt_format_id: String,
        prompt_blob_sha256: String,
        catalog_sha256: String,
        digest_sha256: String,
        state_digest_preview: String,
        evidence_level: InputEvidenceLevel,
        observed_through_seq: u64,
    },
    LlmFirstToken {
        ttft_any_ms: f64,
        ttft_answer_ms: f64,
    },
    LlmResponse {
        raw_blob_sha256: String,
        preview: String,
        tokens: usize,
        cancelled: bool,
        shadow: bool,
    },
    InitiativeDecision {
        title: String,
        level: AttentionLevel,
        disposition: InitiativeDisposition,
        reason: String,
    },
    ProgramEvaluated {
        program_id: String,
        state: String,
        reads: Vec<ProgramReadSample>,
        outcome: String,
        eval_us: u64,
    },

    // ── Did lane (Tools & Actions) ───────────────────────────────────────────
    ToolCall {
        call_id: String,
        operation_id: String,
        tool_name: String,
        args: serde_json::Value,
        codec: String,
        card_sha256: String,
        tainted: bool,
        cited_utterance_seq: Option<u64>,
    },
    ToolConfirm {
        operation_id: String,
        tier: String,
        question: String,
        approved: bool,
        channel: String,
        asr_confidence: Option<f32>,
    },
    ToolResult {
        call_id: String,
        operation_id: String,
        ok: bool,
        outcome_unknown: bool,
        result_blob_sha256: String,
        preview: String,
        latency_ms: f64,
        state_writes: Vec<String>,
    },
    TaskProgress {
        handle: String,
        state: String,
        percent: Option<f32>,
        summary: String,
    },
    CommandFired {
        command_id: String,
        matched_by: String,
        phase: String,
        scope: String,
        asr_conf: Option<f32>,
        owner_prob: Option<f32>,
        reverted: bool,
    },

    // ── Said lane (TTS — what actually left the speaker) ─────────────────────
    TtsSegmentStart {
        segment_index: u32,
        speaker_id: usize,
        speed: f32,
        source: String,
    },
    TtsMark {
        segment_index: u32,
        byte_start: usize,
        byte_end: usize,
        spk_sample_start: u64,
        spk_sample_end: u64,
    },
    TtsFirstAudio {
        ttfa_ms: f64,
        audible_onset_ms: Option<f64>,
    },
    TtsDuck {
        gain: f32,
        reason: String,
    },
    TtsCancel {
        reason: String,
        spk_sample: u64,
    },
    TtsPlayed {
        spoken_text: String,
        unspoken_text: String,
        played_samples: u64,
        alignment: DeliveryAlignment,
        evidence_grade: DeliveryEvidenceGrade,
        device_latency_ms: f32,
        loopback_wer: Option<f32>,
    },
    Earcon {
        earcon: String,
    },

    // ── Learning / Meta events ───────────────────────────────────────────────
    /// A local, provisional ASR/target proposal. It grants no training or tool authority.
    TrainingReview {
        report_blob_sha256: String,
    },
    CriticSignals {
        turn_id: String,
        signals: Vec<String>,
        dossier_sha256: String,
    },
    CriticVerdict {
        turn_id: String,
        review_blob_sha256: String,
        status: String,
        decided_by: String,
        margin: f32,
        agreement: f32,
        ccr_clean: bool,
    },
    CriticEgress {
        provider: String,
        bytes_sent: usize,
        redaction_policy_sha256: String,
    },
    HumanLabel {
        target_turn_id: String,
        decision: String,
        edited_text: Option<String>,
        blind_pair_choice: Option<String>,
    },
    MemoryPin {
        item_id: String,
        pinned: bool,
    },
    MemoryTransition {
        item_id: String,
        text: String,
        state: MemoryPromotionState,
        evidence_turn_ids: Vec<String>,
        proposer: String,
    },
    LessonTransition {
        lesson_id: String,
        rule_text: String,
        state: MemoryPromotionState,
        evidence_turn_ids: Vec<String>,
    },
    DatasetSnapshot {
        snapshot_id: String,
        manifest_sha256: String,
        train_rows: usize,
        dev_rows: usize,
        confirm_rows: usize,
    },
    AdapterTransition {
        adapter_id: String,
        stage: String,
        receipt_sha256: String,
        reason: String,
    },
    UiChange {
        surface: String,
        summary: String,
        theme_digest: Option<String>,
        undo_token: Option<String>,
    },
    UndoApply {
        target_undo_token: String,
        summary: String,
        restored_rev: u64,
    },
    SettingChange {
        key: String,
        old_value: serde_json::Value,
        new_value: serde_json::Value,
        undo_token: String,
    },
    LoopOutcome {
        turn_id: String,
        reward: f32,
        signals: Vec<String>,
        verified: bool,
    },
    ProgramTransition {
        program_id: String,
        from: String,
        to: String,
        reason: String,
        evidence: serde_json::Value,
    },
    DocSessionEvent {
        kind_tag: String,
        doc_id: String,
        session_id: String,
        phase: String,
        draft_rev: String,
        idea_count: usize,
        op_count: usize,
    },
    DreamJob {
        job: String,
        status: String,
        items_in: usize,
        items_out: usize,
        model: String,
        tokens: usize,
        duration_ms: u64,
        proposals: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramReadSample {
    pub path: String,
    pub ver: u64,
    pub age_ms: u64,
}

impl TapePayload {
    pub fn lane(&self) -> TapeLane {
        match self {
            Self::GateWake { .. }
            | Self::GateSleep { .. }
            | Self::MicGap { .. }
            | Self::AsrPartial { .. }
            | Self::AsrEndpoint { .. }
            | Self::AsrCommit { .. }
            | Self::HeardAddressed { .. }
            | Self::HeardOverlap { .. }
            | Self::InputTyped { .. }
            | Self::AsrPhones { .. }
            | Self::AudioClipRef { .. }
            | Self::NearEndDecision { .. } => TapeLane::Heard,
            Self::StateSnapshot { .. }
            | Self::StateBatch { .. }
            | Self::StateDelta { .. }
            | Self::StateRemove { .. }
            | Self::ToolCatalog { .. }
            | Self::MemoryContext { .. }
            | Self::StateDigest { .. } => TapeLane::Known,
            Self::EotDecision { .. }
            | Self::ReflexHit { .. }
            | Self::RouteDecision { .. }
            | Self::TurnMerge { .. }
            | Self::LlmRequest { .. }
            | Self::LlmFirstToken { .. }
            | Self::LlmResponse { .. }
            | Self::InitiativeDecision { .. }
            | Self::ProgramEvaluated { .. } => TapeLane::Thought,
            Self::ToolCall { .. }
            | Self::ToolConfirm { .. }
            | Self::ToolResult { .. }
            | Self::TaskProgress { .. }
            | Self::CommandFired { .. } => TapeLane::Did,
            Self::TtsSegmentStart { .. }
            | Self::TtsMark { .. }
            | Self::TtsFirstAudio { .. }
            | Self::TtsDuck { .. }
            | Self::TtsCancel { .. }
            | Self::TtsPlayed { .. }
            | Self::Earcon { .. } => TapeLane::Said,
            Self::SessionStart { .. }
            | Self::ProfileBound { .. }
            | Self::ClockAnchor { .. }
            | Self::TurnOpen { .. }
            | Self::TurnClose { .. }
            | Self::ConfigChange { .. }
            | Self::Consent { .. }
            | Self::TapeOverflow { .. }
            | Self::LegacyTurn { .. }
            | Self::TrainingReview { .. }
            | Self::CriticSignals { .. }
            | Self::CriticVerdict { .. }
            | Self::CriticEgress { .. }
            | Self::HumanLabel { .. }
            | Self::MemoryPin { .. }
            | Self::MemoryTransition { .. }
            | Self::LessonTransition { .. }
            | Self::DatasetSnapshot { .. }
            | Self::AdapterTransition { .. }
            | Self::UiChange { .. }
            | Self::UndoApply { .. }
            | Self::SettingChange { .. }
            | Self::LoopOutcome { .. }
            | Self::ProgramTransition { .. }
            | Self::DocSessionEvent { .. }
            | Self::DreamJob { .. } => TapeLane::Meta,
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::SessionStart { .. } => "session.start",
            Self::ProfileBound { .. } => "profile.bound",
            Self::ClockAnchor { .. } => "clock.anchor",
            Self::TurnOpen { .. } => "turn.open",
            Self::TurnClose { .. } => "turn.close",
            Self::ConfigChange { .. } => "config.change",
            Self::Consent { .. } => "consent",
            Self::TapeOverflow { .. } => "tape.overflow",
            Self::LegacyTurn { .. } => "legacy.turn",
            Self::GateWake { .. } => "gate.wake",
            Self::GateSleep { .. } => "gate.sleep",
            Self::MicGap { .. } => "mic.gap",
            Self::AsrPartial { .. } => "asr.partial",
            Self::AsrEndpoint { .. } => "asr.endpoint",
            Self::AsrCommit { .. } => "asr.commit",
            Self::HeardAddressed { .. } => "heard.addressed",
            Self::HeardOverlap { .. } => "heard.overlap",
            Self::InputTyped { .. } => "input.typed",
            Self::AsrPhones { .. } => "asr.phones",
            Self::AudioClipRef { .. } => "audio.clip_ref",
            Self::NearEndDecision { .. } => "near_end.decision",
            Self::StateSnapshot { .. } => "state.snapshot",
            Self::StateBatch { .. } => "state.batch",
            Self::StateDelta { .. } => "state.delta",
            Self::StateRemove { .. } => "state.remove",
            Self::ToolCatalog { .. } => "tool.catalog",
            Self::MemoryContext { .. } => "memory.context",
            Self::StateDigest { .. } => "state.digest",
            Self::EotDecision { .. } => "eot.decision",
            Self::ReflexHit { .. } => "reflex.hit",
            Self::RouteDecision { .. } => "route.decision",
            Self::TurnMerge { .. } => "turn.merge",
            Self::LlmRequest { .. } => "llm.request",
            Self::LlmFirstToken { .. } => "llm.first_token",
            Self::LlmResponse { .. } => "llm.response",
            Self::InitiativeDecision { .. } => "initiative.decision",
            Self::ProgramEvaluated { .. } => "program.evaluated",
            Self::ToolCall { .. } => "tool.call",
            Self::ToolConfirm { .. } => "tool.confirm",
            Self::ToolResult { .. } => "tool.result",
            Self::TaskProgress { .. } => "task.progress",
            Self::CommandFired { .. } => "command.fired",
            Self::TtsSegmentStart { .. } => "tts.segment_start",
            Self::TtsMark { .. } => "tts.mark",
            Self::TtsFirstAudio { .. } => "tts.first_audio",
            Self::TtsDuck { .. } => "tts.duck",
            Self::TtsCancel { .. } => "tts.cancel",
            Self::TtsPlayed { .. } => "tts.played",
            Self::Earcon { .. } => "earcon",
            Self::TrainingReview { .. } => "training.review",
            Self::CriticSignals { .. } => "critic.signals",
            Self::CriticVerdict { .. } => "critic.verdict",
            Self::CriticEgress { .. } => "critic.egress",
            Self::HumanLabel { .. } => "human.label",
            Self::MemoryPin { .. } => "memory.pin",
            Self::MemoryTransition { .. } => "memory.transition",
            Self::LessonTransition { .. } => "lesson.transition",
            Self::DatasetSnapshot { .. } => "dataset.snapshot",
            Self::AdapterTransition { .. } => "adapter.transition",
            Self::UiChange { .. } => "ui.change",
            Self::UndoApply { .. } => "undo.apply",
            Self::SettingChange { .. } => "setting.change",
            Self::LoopOutcome { .. } => "loop.outcome",
            Self::ProgramTransition { .. } => "program.transition",
            Self::DocSessionEvent { .. } => "doc.session",
            Self::DreamJob { .. } => "dream.job",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TapeEvent {
    pub schema: String,
    pub seq: u64,
    pub prev_sha256: String,
    pub entry_sha256: String,
    pub t_mono_ns: u64,
    pub t_wall: DateTime<Utc>,
    pub session_id: String,
    pub conversation_id: String,
    pub turn_id: Option<String>,
    pub generation_id: u64,
    pub lane: TapeLane,
    pub trace_id: String,
    pub src: String,
    pub payload: TapePayload,
}

impl TapeEvent {
    /// Construct and seal a hash-chained `TapeEvent`.
    #[allow(clippy::too_many_arguments)]
    pub fn seal(
        seq: u64,
        prev_sha256: String,
        t_mono_ns: u64,
        t_wall: DateTime<Utc>,
        session_id: String,
        conversation_id: String,
        turn_id: Option<String>,
        generation_id: u64,
        trace_id: String,
        src: String,
        payload: TapePayload,
    ) -> Result<Self, String> {
        let lane = payload.lane();
        let mut ev = Self {
            schema: TAPE_SCHEMA_VERSION.to_owned(),
            seq,
            prev_sha256,
            entry_sha256: String::new(),
            t_mono_ns,
            t_wall,
            session_id,
            conversation_id,
            turn_id,
            generation_id,
            lane,
            trace_id,
            src,
            payload,
        };
        ev.entry_sha256 = ev.compute_hash()?;
        Ok(ev)
    }

    /// Recompute the deterministic SHA-256 digest of this event envelope (with `entry_sha256` cleared).
    pub fn compute_hash(&self) -> Result<String, String> {
        let mut copy = self.clone();
        copy.entry_sha256.clear();
        let bytes = serde_json::to_vec(&copy).map_err(|e| format!("tape hash serialize: {e}"))?;
        let digest = Sha256::digest(&bytes);
        Ok(hex_encode(&digest))
    }

    pub fn verify_hash(&self) -> Result<bool, String> {
        Ok(self.compute_hash()? == self.entry_sha256)
    }
}

/// Pure projection of all Tape events sharing a `turn_id` (`isr.turn/v2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnView {
    pub schema: String,
    pub turn_id: String,
    pub session_id: String,
    pub conversation_id: String,
    pub opened_seq: u64,
    pub closed_seq: Option<u64>,
    pub opened_at: DateTime<Utc>,
    // Heard (ASR)
    pub asr_live_raw: String,
    pub asr_addressed: Option<String>,
    pub asr_commit: Option<String>,
    pub asr_words: Vec<TapeWordConfidence>,
    pub overlaps: Vec<(OverlapClass, String)>,
    // Known (System State)
    pub state_digest_preview: Option<String>,
    pub state_digest_sha256: Option<String>,
    pub tool_catalog_sha256: Option<String>,
    // Thought (Model)
    pub model_id: Option<String>,
    pub adapter_gen: Option<String>,
    pub prompt_format_id: Option<String>,
    pub prompt_blob_sha256: Option<String>,
    pub llm_response_preview: Option<String>,
    // Did (Tools)
    pub tool_calls: Vec<ToolCallSummary>,
    // Said (TTS)
    pub spoken_text: String,
    pub unspoken_text: String,
    pub played_samples: u64,
    pub alignment: Option<DeliveryAlignment>,
    pub evidence_grade: Option<DeliveryEvidenceGrade>,
    pub loopback_wer: Option<f32>,
    // Outcome & Meta
    pub outcome: Option<TurnOutcome>,
    pub latencies: LatencyStats,
    pub signals: Vec<String>,
    pub critic_status: Option<String>,
    pub ccr_clean: Option<bool>,
    pub human_decision: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallSummary {
    pub call_id: String,
    pub operation_id: String,
    pub tool_name: String,
    pub args: serde_json::Value,
    pub ok: Option<bool>,
    pub outcome_unknown: bool,
    pub latency_ms: Option<f64>,
    pub result_preview: Option<String>,
}

impl TurnView {
    /// Fold an ordered slice of Tape events for a single turn into a canonical `TurnView`.
    pub fn project(turn_id: &str, events: &[TapeEvent]) -> Option<Self> {
        let first = events
            .iter()
            .find(|e| e.turn_id.as_deref() == Some(turn_id))?;
        let mut view = Self {
            schema: TURN_V2_SCHEMA_VERSION.to_owned(),
            turn_id: turn_id.to_owned(),
            session_id: first.session_id.clone(),
            conversation_id: first.conversation_id.clone(),
            opened_seq: first.seq,
            closed_seq: None,
            opened_at: first.t_wall,
            asr_live_raw: String::new(),
            asr_addressed: None,
            asr_commit: None,
            asr_words: Vec::new(),
            overlaps: Vec::new(),
            state_digest_preview: None,
            state_digest_sha256: None,
            tool_catalog_sha256: None,
            model_id: None,
            adapter_gen: None,
            prompt_format_id: None,
            prompt_blob_sha256: None,
            llm_response_preview: None,
            tool_calls: Vec::new(),
            spoken_text: String::new(),
            unspoken_text: String::new(),
            played_samples: 0,
            alignment: None,
            evidence_grade: None,
            loopback_wer: None,
            outcome: None,
            latencies: LatencyStats::default(),
            signals: Vec::new(),
            critic_status: None,
            ccr_clean: None,
            human_decision: None,
        };

        for ev in events {
            let matches_turn = ev.turn_id.as_deref() == Some(turn_id)
                || matches!(
                    &ev.payload,
                    TapePayload::CriticSignals { turn_id: t, .. }
                        | TapePayload::CriticVerdict { turn_id: t, .. }
                        | TapePayload::HumanLabel { target_turn_id: t, .. }
                        if t == turn_id
                );
            if !matches_turn {
                continue;
            }
            match &ev.payload {
                TapePayload::AsrEndpoint { raw_live_text, .. } => {
                    view.asr_live_raw = raw_live_text.clone();
                }
                TapePayload::InputTyped { text } if view.asr_live_raw.is_empty() => {
                    view.asr_live_raw = text.clone();
                }
                TapePayload::HeardAddressed { stripped_text, .. } => {
                    view.asr_addressed = Some(stripped_text.clone());
                }
                TapePayload::AsrCommit { text, words, .. } => {
                    view.asr_commit = Some(text.clone());
                    view.asr_words = words.clone();
                }
                TapePayload::HeardOverlap { class, text, .. } => {
                    view.overlaps.push((*class, text.clone()));
                }
                TapePayload::LlmRequest {
                    model_id,
                    adapter_gen,
                    prompt_format_id,
                    prompt_blob_sha256,
                    catalog_sha256,
                    digest_sha256,
                    state_digest_preview,
                    ..
                } => {
                    view.model_id = Some(model_id.clone());
                    view.adapter_gen = adapter_gen.clone();
                    view.prompt_format_id = Some(prompt_format_id.clone());
                    view.prompt_blob_sha256 = Some(prompt_blob_sha256.clone());
                    view.tool_catalog_sha256 = Some(catalog_sha256.clone());
                    view.state_digest_sha256 = Some(digest_sha256.clone());
                    view.state_digest_preview = Some(state_digest_preview.clone());
                }
                TapePayload::LlmResponse {
                    preview, shadow, ..
                } if !*shadow => {
                    view.llm_response_preview = Some(preview.clone());
                }
                TapePayload::ToolCall {
                    call_id,
                    operation_id,
                    tool_name,
                    args,
                    ..
                } => {
                    view.tool_calls.push(ToolCallSummary {
                        call_id: call_id.clone(),
                        operation_id: operation_id.clone(),
                        tool_name: tool_name.clone(),
                        args: args.clone(),
                        ok: None,
                        outcome_unknown: false,
                        latency_ms: None,
                        result_preview: None,
                    });
                }
                TapePayload::ToolResult {
                    call_id,
                    ok,
                    outcome_unknown,
                    preview,
                    latency_ms,
                    ..
                } => {
                    if let Some(tc) = view.tool_calls.iter_mut().find(|c| c.call_id == *call_id) {
                        tc.ok = Some(*ok);
                        tc.outcome_unknown = *outcome_unknown;
                        tc.latency_ms = Some(*latency_ms);
                        tc.result_preview = Some(preview.clone());
                    }
                }
                TapePayload::TtsPlayed {
                    spoken_text,
                    unspoken_text,
                    played_samples,
                    alignment,
                    evidence_grade,
                    loopback_wer,
                    ..
                } => {
                    view.spoken_text = spoken_text.clone();
                    view.unspoken_text = unspoken_text.clone();
                    view.played_samples = *played_samples;
                    view.alignment = Some(*alignment);
                    view.evidence_grade = Some(*evidence_grade);
                    view.loopback_wer = *loopback_wer;
                }
                TapePayload::TurnClose {
                    outcome, latencies, ..
                } => {
                    view.closed_seq = Some(ev.seq);
                    view.outcome = Some(*outcome);
                    view.latencies = latencies.clone();
                }
                TapePayload::CriticSignals { signals, .. } => {
                    view.signals = signals.clone();
                }
                TapePayload::CriticVerdict {
                    status, ccr_clean, ..
                } => {
                    view.critic_status = Some(status.clone());
                    view.ccr_clean = Some(*ccr_clean);
                }
                TapePayload::HumanLabel { decision, .. } => {
                    view.human_decision = Some(decision.clone());
                }
                _ => {}
            }
        }

        Some(view)
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex_encode(&Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_binding_preserves_legacy_turn_open_bytes() {
        let legacy = r#"{"kind":"turn_open","trigger":"typed"}"#;
        let old: TapePayload = serde_json::from_str(legacy).expect("old payload");
        assert_eq!(serde_json::to_string(&old).unwrap(), legacy);
        let payload = TapePayload::ProfileBound {
            persona_sha256: sha256_hex(b"persona"),
            mission_sha256: sha256_hex(b"mission"),
            instant_table_sha256: None,
        };
        assert_eq!(payload.lane(), TapeLane::Meta);
        assert_eq!(payload.kind_name(), "profile.bound");
        let bytes = serde_json::to_vec(&payload).unwrap();
        assert_eq!(
            serde_json::from_slice::<TapePayload>(&bytes).unwrap(),
            payload
        );
    }

    #[test]
    fn tape_event_hash_chain_and_turn_view_projection_work() {
        let t0 = Utc::now();
        let e1 = TapeEvent::seal(
            1,
            "genesis".into(),
            1000,
            t0,
            "s1".into(),
            "c1".into(),
            Some("t1".into()),
            1,
            "00-trace-01".into(),
            "isr-asr".into(),
            TapePayload::AsrEndpoint {
                raw_live_text: "How's the run on xbabe2?".into(),
                mic_sample_start: 0,
                mic_sample_end: 24_000,
                live_ms: 42.0,
                hangover_ms: 240,
            },
        )
        .expect("seal e1");
        assert!(e1.verify_hash().expect("verify e1"));

        let e2 = TapeEvent::seal(
            2,
            e1.entry_sha256.clone(),
            2000,
            t0,
            "s1".into(),
            "c1".into(),
            Some("t1".into()),
            1,
            "00-trace-01".into(),
            "isr-tts".into(),
            TapePayload::TtsPlayed {
                spoken_text: "417 of 600 are done.".into(),
                unspoken_text: "It should finish in ten minutes.".into(),
                played_samples: 19_200,
                alignment: DeliveryAlignment::AsrPrefix,
                evidence_grade: DeliveryEvidenceGrade::EstimatedDevicePresentation,
                device_latency_ms: 18.5,
                loopback_wer: Some(0.0),
            },
        )
        .expect("seal e2");
        assert!(e2.verify_hash().expect("verify e2"));
        assert_eq!(e2.prev_sha256, e1.entry_sha256);

        let view = TurnView::project("t1", &[e1, e2]).expect("project turn");
        assert_eq!(view.asr_live_raw, "How's the run on xbabe2?");
        assert_eq!(view.spoken_text, "417 of 600 are done.");
        assert_eq!(view.unspoken_text, "It should finish in ten minutes.");
        assert_eq!(view.alignment, Some(DeliveryAlignment::AsrPrefix));
    }
}
