//! Pure v2 domain contracts (`isr.toolcard/v1`, `isr.persona/v1`, `isr.review/v2`,
//! `isr.example/v1`, JMCP-style `AgentError`) plus deterministic JSON Schema & TypeScript
//! contract generation for zero Rust <-> TypeScript drift (HLT-007).

use serde::{Deserialize, Serialize};

pub const TOOLCARD_SCHEMA_VERSION: &str = "isr.toolcard/v1";
pub const PERSONA_SCHEMA_VERSION: &str = "isr.persona/v1";
pub const REVIEW_V2_SCHEMA_VERSION: &str = "isr.review/v2";
pub const EXAMPLE_SCHEMA_VERSION: &str = "isr.example/v1";
pub const INSTANT_SCHEMA_VERSION: &str = "isr.instant/v1";
pub const INTERRUPT_V2_SCHEMA_VERSION: &str = "isr.interrupt/v2";
pub const DUPLEX_BENCH_SCHEMA_VERSION: &str = "isr.duplex_bench/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LatencyClass {
    Instant,
    Quick,
    Slow,
    Task,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SideEffectClass {
    Read,
    WriteReversible,
    WriteIrreversible,
    ExternalComms,
    Spend,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmTier {
    None,
    Announce,
    Readback,
    SecondChannel,
}

impl ConfirmTier {
    /// Escalate one tier when arguments are derived from untrusted/tainted text (§8.4).
    pub fn escalate_for_taint(self) -> Self {
        match self {
            Self::None => Self::Announce,
            Self::Announce => Self::Readback,
            Self::Readback | Self::SecondChannel => Self::SecondChannel,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolExample {
    pub user: String,
    pub args: serde_json::Value,
}

/// Voice metadata card for any native, MCP, or command tool (`isr.toolcard/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceCard {
    #[serde(default = "default_toolcard_schema")]
    pub schema: String,
    pub tool: String,
    pub speakable: String,
    pub latency_class: LatencyClass,
    pub side_effect: SideEffectClass,
    pub confirm: ConfirmTier,
    #[serde(default = "default_true_bool")]
    pub interruptible: bool,
    #[serde(default)]
    pub filler: Vec<String>,
    #[serde(default)]
    pub result_say: Option<String>,
    #[serde(default)]
    pub state_writes: Vec<String>,
    #[serde(default)]
    pub examples: Vec<ToolExample>,
    #[serde(default = "default_awake")]
    pub enabled_when: String,
}

fn default_toolcard_schema() -> String {
    TOOLCARD_SCHEMA_VERSION.to_owned()
}
fn default_true_bool() -> bool {
    true
}
fn default_awake() -> String {
    "awake".to_owned()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrevityBudget {
    pub target_seconds: f32,
    pub max_seconds: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaVoice {
    pub speaker: usize,
    pub speed: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaInitiative {
    pub budget_per_hour: u32,
    pub quiet_hours: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaSampling {
    pub temperature: f32,
    pub max_tokens: u32,
}

/// Data-driven persona specification (`isr.persona/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaConfig {
    #[serde(default = "default_persona_schema")]
    pub schema: String,
    pub name: String,
    #[serde(default)]
    pub address: String,
    pub register: String,
    pub brevity: BrevityBudget,
    pub rules: Vec<String>,
    pub avoid: Vec<String>,
    pub fillers: Vec<String>,
    pub acks: Vec<String>,
    pub voice: PersonaVoice,
    pub initiative: PersonaInitiative,
    pub sampling: PersonaSampling,
}

fn default_persona_schema() -> String {
    PERSONA_SCHEMA_VERSION.to_owned()
}

impl Default for PersonaConfig {
    fn default() -> Self {
        Self {
            schema: PERSONA_SCHEMA_VERSION.to_owned(),
            name: "Jarvis".to_owned(),
            address: String::new(),
            register: "dry, composed, quietly witty, warm and direct; never effusive".to_owned(),
            brevity: BrevityBudget {
                target_seconds: 4.0,
                max_seconds: 12.0,
            },
            rules: vec![
                "Answer first, context second.".to_owned(),
                "Write plain spoken English only: zero markdown, bullets, code blocks, or web links."
                    .to_owned(),
                "After an interruption, never repeat words the user already heard.".to_owned(),
            ],
            avoid: vec![
                "Certainly!".to_owned(),
                "Great question".to_owned(),
                "As an AI".to_owned(),
            ],
            fillers: vec![
                "One moment.".to_owned(),
                "Checking.".to_owned(),
                "On it.".to_owned(),
            ],
            acks: vec!["Yes?".to_owned(), "Go ahead.".to_owned()],
            voice: PersonaVoice {
                speaker: 0,
                speed: 1.5,
            },
            initiative: PersonaInitiative {
                budget_per_hour: 6,
                quiet_hours: "23:00-07:00".to_owned(),
            },
            sampling: PersonaSampling {
                temperature: 0.6,
                max_tokens: 160,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoMetrics {
    /// Unknown measurements serialize as null. Legacy measured values still decode.
    pub speech_seconds: Option<f32>,
    /// Onset relative to playback start, when word marks cover the played prefix.
    pub first_content_word_ms: Option<u32>,
    pub repeat_of_heard: Option<f32>,
    pub opener_repeat: bool,
    pub ungrounded: Option<Vec<String>>,
    pub hygiene_leak: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CriticCandidate {
    pub id: String,
    pub source: String,
    pub trace: Vec<TraceStep>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum TraceStep {
    Say {
        text: String,
    },
    Call {
        name: String,
        args: serde_json::Value,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairwiseJudgment {
    pub judge: String,
    pub pair: [String; 2],
    pub order: String,
    pub winner: String,
    pub confidence: f32,
    pub why: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AggregateVerdict {
    pub winner: String,
    pub margin: f32,
    pub agreement: f32,
    pub n_judgments: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakabilityCheck {
    pub round_trip_wer: f32,
    pub speech_seconds: Option<f32>,
    pub ok: bool,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmissionDecision {
    pub status: String,
    pub decided_by: String,
    pub reasons: Vec<String>,
}

/// Critic v2 structured review record (`isr.review/v2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CriticReviewV2 {
    pub schema: String,
    pub turn_id: String,
    pub dossier_sha256: String,
    pub rubric_id: String,
    pub persona_id: String,
    pub signals: Vec<String>,
    pub auto_metrics: AutoMetrics,
    pub candidates: Vec<CriticCandidate>,
    pub judgments: Vec<PairwiseJudgment>,
    pub aggregate: AggregateVerdict,
    pub speakability: SpeakabilityCheck,
    pub decision: AdmissionDecision,
    pub lessons: Vec<String>,
    pub memory_proposals: Vec<String>,
}

/// Canonical Forge training example (`isr.example/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForgeExample {
    pub schema: String,
    pub id: String,
    pub conversation_id: String,
    pub prompt_format_id: String,
    pub context_messages_blob: String,
    pub chosen: Vec<TraceStep>,
    pub rejected: Option<Vec<TraceStep>>,
    pub weight: f32,
    pub persona_tag: String,
    /// Present only when the served turn explicitly bound both profile documents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persona_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mission_sha256: Option<String>,
    pub interrupted: bool,
    pub tools: Vec<String>,
    pub source: String,
    pub turn_id: String,
    pub margin: f32,
    pub agreement: f32,
}

/// JMCP-aligned agent-readable error shape (§18).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentError {
    pub code: String,
    pub purpose: String,
    pub reason: String,
    pub common_fixes: Vec<String>,
    pub repair_hint: String,
}

/// Deterministic JSON Schema artifacts exported into `contracts/schemas/`.
pub fn canonical_json_schemas() -> Vec<(&'static str, serde_json::Value)> {
    let mut schemas = vec![
        ("isr.feed.v1.schema.json", crate::feed::schema()),
        (
            "isr.tape.v1.schema.json",
            serde_json::json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$id": "https://neverhuman.dev/schemas/isr.tape.v1.schema.json",
                "title": "TapeEvent",
                "type": "object",
                "required": ["schema", "seq", "prev_sha256", "entry_sha256", "t_mono_ns", "t_wall", "session_id", "conversation_id", "generation_id", "lane", "trace_id", "src", "payload"],
                "properties": {
                    "schema": { "const": "isr.tape/v1" },
                    "seq": { "type": "integer", "minimum": 0 },
                    "prev_sha256": { "type": "string" },
                    "entry_sha256": { "type": "string" },
                    "t_mono_ns": { "type": "integer", "minimum": 0 },
                    "t_wall": { "type": "string", "format": "date-time" },
                    "session_id": { "type": "string" },
                    "conversation_id": { "type": "string" },
                    "turn_id": { "type": ["string", "null"] },
                    "generation_id": { "type": "integer", "minimum": 0 },
                    "lane": { "enum": ["heard", "known", "thought", "did", "said", "meta"] },
                    "trace_id": { "type": "string" },
                    "src": { "type": "string" },
                    "payload": { "type": "object", "required": ["kind"] }
                }
            }),
        ),
        (
            "isr.turn.v2.schema.json",
            serde_json::json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$id": "https://neverhuman.dev/schemas/isr.turn.v2.schema.json",
                "title": "TurnView",
                "type": "object",
                "required": ["schema", "turn_id", "session_id", "conversation_id", "opened_seq", "opened_at", "asr_live_raw", "spoken_text", "unspoken_text", "played_samples", "latencies"],
                "properties": {
                    "schema": { "const": "isr.turn/v2" },
                    "turn_id": { "type": "string" },
                    "session_id": { "type": "string" },
                    "conversation_id": { "type": "string" },
                    "opened_seq": { "type": "integer", "minimum": 0 },
                    "closed_seq": { "type": ["integer", "null"] },
                    "asr_live_raw": { "type": "string" },
                    "asr_commit": { "type": ["string", "null"] },
                    "spoken_text": { "type": "string" },
                    "unspoken_text": { "type": "string" },
                    "played_samples": { "type": "integer", "minimum": 0 },
                    "outcome": { "type": ["string", "null"], "enum": ["completed", "interrupted", "merged", "abandoned", "errored", "private", null] }
                }
            }),
        ),
        (
            "isr.toolcard.v1.schema.json",
            serde_json::json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$id": "https://neverhuman.dev/schemas/isr.toolcard.v1.schema.json",
                "title": "VoiceCard",
                "type": "object",
                "required": ["schema", "tool", "speakable", "latency_class", "side_effect", "confirm"],
                "properties": {
                    "schema": { "const": "isr.toolcard/v1" },
                    "tool": { "type": "string" },
                    "speakable": { "type": "string" },
                    "latency_class": { "enum": ["instant", "quick", "slow", "task"] },
                    "side_effect": { "enum": ["read", "write_reversible", "write_irreversible", "external_comms", "spend"] },
                    "confirm": { "enum": ["none", "announce", "readback", "second_channel"] }
                }
            }),
        ),
        (
            "isr.review.v2.schema.json",
            serde_json::json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$id": "https://neverhuman.dev/schemas/isr.review.v2.schema.json",
                "title": "CriticReviewV2",
                "type": "object",
                "required": ["schema", "turn_id", "dossier_sha256", "rubric_id", "persona_id", "signals", "auto_metrics", "candidates", "judgments", "aggregate", "speakability", "decision"],
                "properties": {
                    "schema": { "const": "isr.review/v2" },
                    "turn_id": { "type": "string" },
                    "dossier_sha256": { "type": "string" }
                }
            }),
        ),
        (
            "isr.example.v1.schema.json",
            serde_json::json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$id": "https://neverhuman.dev/schemas/isr.example.v1.schema.json",
                "title": "ForgeExample",
                "type": "object",
                "required": ["schema", "id", "conversation_id", "prompt_format_id", "context_messages_blob", "chosen", "weight", "turn_id"],
                "properties": {
                    "schema": { "const": "isr.example/v1" },
                    "id": { "type": "string" },
                    "conversation_id": { "type": "string" },
                    "prompt_format_id": { "type": "string" }
                }
            }),
        ),
    ];
    let mut v2 = schemas
        .iter()
        .find(|(name, _)| *name == "isr.tape.v1.schema.json")
        .expect("Tape v1")
        .1
        .clone();
    schemas.push(("isr.reflex.v1.schema.json", crate::reflex_schema::schema()));
    schemas.push((
        "isr.instant.v1.schema.json",
        serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://neverhuman.dev/schemas/isr.instant.v1.schema.json",
            "title": "InstantTableV1",
            "type": "object",
            "required": ["schema"],
            "properties": {
                "schema": { "const": "isr.instant/v1" },
                "command": { "type": "array", "items": { "type": "object" } },
                "answer": { "type": "array", "items": { "type": "object" } }
            }
        }),
    ));
    schemas.push((
        "isr.mission.v1.schema.json",
        serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://neverhuman.dev/schemas/isr.mission.v1.schema.json",
            "title": "MissionDocV1",
            "type": "object",
            "required": ["schema", "purpose", "priority_order", "standing_orders_speech_only"],
            "properties": {
                "schema": { "const": "isr.mission/v1" },
                "purpose": { "type": "string" },
                "priority_order": { "type": "array", "items": { "type": "string" } },
                "initiative": { "type": "array", "items": { "type": "string" } },
                "success": { "type": "array", "items": { "type": "string" } },
                "non_goals": { "type": "array", "items": { "type": "string" } },
                "standing_orders_speech_only": { "type": "boolean" }
            }
        }),
    ));
    schemas.push((
        "isr.doc_patch.v1.schema.json",
        serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://neverhuman.dev/schemas/isr.doc_patch.v1.schema.json",
            "title": "DocPatchV1",
            "type": "object",
            "required": ["schema", "doc_kind", "base_revision", "ideas", "ops", "token_delta", "spoken_summary"],
            "properties": {
                "schema": { "const": "isr.doc_patch/v1" },
                "doc_kind": { "enum": ["personality", "mission"] },
                "base_revision": { "type": "string" },
                "ideas": { "type": "array" },
                "ops": { "type": "array" },
                "token_delta": { "type": "integer" },
                "spoken_summary": { "type": "string" }
            }
        }),
    ));
    schemas.push((
        "isr.surface.v1.schema.json",
        serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://neverhuman.dev/schemas/isr.surface.v1.schema.json",
            "title": "SurfacePanelV1",
            "type": "object",
            "required": ["schema", "panel_id", "kind", "title", "revision", "phase", "token_delta", "checks_status", "regions", "actions"],
            "properties": {
                "schema": { "const": "isr.surface/v1" },
                "panel_id": { "type": "string" },
                "kind": { "type": "string" },
                "title": { "type": "string" },
                "revision": { "type": "string" },
                "phase": { "type": "string" },
                "regions": { "type": "array" },
                "actions": { "type": "array" }
            }
        }),
    ));
    schemas.push((
        "isr.interrupt.v2.schema.json",
        serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://neverhuman.dev/schemas/isr.interrupt.v2.schema.json",
            "title": "InterruptEventV2",
            "type": "object",
            "required": ["schema", "mic_sample", "action", "detector", "p_near", "p_backchannel"],
            "properties": {
                "schema": { "const": "isr.interrupt/v2" },
                "mic_sample": { "type": "integer", "minimum": 0 },
                "action": { "enum": ["none", "lean", "yield", "resume"] },
                "detector": { "type": "string" },
                "p_near": { "type": "number" },
                "p_owner": { "type": ["number", "null"] },
                "p_backchannel": { "type": "number" }
            }
        }),
    ));
    schemas.push((
        "isr.duplex_bench.v1.schema.json",
        serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://neverhuman.dev/schemas/isr.duplex_bench.v1.schema.json",
            "title": "DuplexBenchV1",
            "type": "object",
            "required": ["schema", "scenarios", "total_hops", "p99_hop_us", "self_stops", "echo_only_writes", "passed"],
            "properties": {
                "schema": { "const": "isr.duplex_bench/v1" },
                "scenarios": { "type": "integer", "minimum": 1 },
                "total_hops": { "type": "integer", "minimum": 1 },
                "p99_hop_us": { "type": "number" },
                "self_stops": { "type": "integer", "minimum": 0 },
                "echo_only_writes": { "type": "integer", "minimum": 0 },
                "passed": { "type": "boolean" }
            }
        }),
    ));
    v2["$id"] = serde_json::json!("https://neverhuman.dev/schemas/isr.tape.v2.schema.json");
    v2["properties"]["schema"]["const"] = serde_json::json!(crate::TAPE_SCHEMA_VERSION);
    schemas.push(("isr.tape.v2.schema.json", v2));
    schemas
}

/// Deterministic TypeScript definitions + runtime guards exported into `packages/isr-contracts/src/generated/index.ts`.
pub fn canonical_typescript_contracts() -> String {
    r#"// GENERATED FILE — DO NOT HAND-EDIT (agent/generated-zones.toml, HLT-002 / HLT-007).
// Regenerate via: cargo run -p isr-cli -- schema-export

export const TAPE_SCHEMA_VERSION = "isr.tape/v2" as const;
export const TURN_V2_SCHEMA_VERSION = "isr.turn/v2" as const;
export const TOOLCARD_SCHEMA_VERSION = "isr.toolcard/v1" as const;
export const PERSONA_SCHEMA_VERSION = "isr.persona/v1" as const;
export const REVIEW_V2_SCHEMA_VERSION = "isr.review/v2" as const;
export const EXAMPLE_SCHEMA_VERSION = "isr.example/v1" as const;
export const INSTANT_SCHEMA_VERSION = "isr.instant/v1" as const;
export const MISSION_SCHEMA_VERSION = "isr.mission/v1" as const;
export const DOC_PATCH_SCHEMA_VERSION = "isr.doc_patch/v1" as const;
export const SURFACE_SCHEMA_VERSION = "isr.surface/v1" as const;
export const INTERRUPT_V2_SCHEMA_VERSION = "isr.interrupt/v2" as const;
export const DUPLEX_BENCH_SCHEMA_VERSION = "isr.duplex_bench/v1" as const;

export type TapeLane = "heard" | "known" | "thought" | "did" | "said" | "meta";

export type TurnOutcome =
  | "completed"
  | "interrupted"
  | "merged"
  | "abandoned"
  | "errored"
  | "private";

export type OverlapClass = "echo" | "backchannel" | "floor_take" | "side_speech";

export type DeliveryAlignment = "marks" | "asr_prefix" | "interp";

export type DeliveryEvidenceGrade =
  | "rendered_pcm"
  | "pipe_buffered"
  | "estimated_device_presentation"
  | "observed_loopback"
  | "headless_silent";

export type AttentionLevel = "info" | "warn" | "page";

export type MemoryPromotionState =
  | "shadow"
  | "proposed"
  | "promoted"
  | "expired"
  | "quarantined";

export type LatencyClass = "instant" | "quick" | "slow" | "task";

export type SideEffectClass =
  | "read"
  | "write_reversible"
  | "write_irreversible"
  | "external_comms"
  | "spend";

export type ConfirmTier = "none" | "announce" | "readback" | "second_channel";

export interface TapeWordConfidence {
  readonly word: string;
  readonly confidence: number | null;
}

export interface LatencyStats {
  readonly asr_live_ms: number;
  readonly asr_commit_ms: number | null;
  readonly llm_ttft_ms: number;
  readonly llm_total_ms: number;
  readonly llm_tokens: number;
  readonly tts_ttfa_ms: number;
  readonly e2e_speech_to_audio_ms: number;
}

export interface TapePayloadBase {
  readonly kind: string;
  readonly [key: string]: unknown;
}

export interface TapeEvent {
  readonly schema: typeof TAPE_SCHEMA_VERSION | "isr.tape/v1";
  readonly seq: number;
  readonly prev_sha256: string;
  readonly entry_sha256: string;
  readonly t_mono_ns: number;
  readonly t_wall: string;
  readonly session_id: string;
  readonly conversation_id: string;
  readonly turn_id: string | null;
  readonly generation_id: number;
  readonly lane: TapeLane;
  readonly trace_id: string;
  readonly src: string;
  readonly payload: TapePayloadBase;
}

export interface ToolCallSummary {
  readonly call_id: string;
  readonly operation_id: string;
  readonly tool_name: string;
  readonly args: Record<string, unknown>;
  readonly ok: boolean | null;
  readonly outcome_unknown: boolean;
  readonly latency_ms: number | null;
  readonly result_preview: string | null;
}

export interface TurnView {
  readonly schema: typeof TURN_V2_SCHEMA_VERSION;
  readonly turn_id: string;
  readonly session_id: string;
  readonly conversation_id: string;
  readonly opened_seq: number;
  readonly closed_seq: number | null;
  readonly opened_at: string;
  readonly asr_live_raw: string;
  readonly asr_addressed: string | null;
  readonly asr_commit: string | null;
  readonly asr_words: readonly TapeWordConfidence[];
  readonly overlaps: readonly (readonly [OverlapClass, string])[];
  readonly state_digest_preview: string | null;
  readonly state_digest_sha256: string | null;
  readonly tool_catalog_sha256: string | null;
  readonly model_id: string | null;
  readonly adapter_gen: string | null;
  readonly prompt_format_id: string | null;
  readonly prompt_blob_sha256: string | null;
  readonly llm_response_preview: string | null;
  readonly tool_calls: readonly ToolCallSummary[];
  readonly spoken_text: string;
  readonly unspoken_text: string;
  readonly played_samples: number;
  readonly alignment: DeliveryAlignment | null;
  readonly evidence_grade: DeliveryEvidenceGrade | null;
  readonly loopback_wer: number | null;
  readonly outcome: TurnOutcome | null;
  readonly latencies: LatencyStats;
  readonly signals: readonly string[];
  readonly critic_status: string | null;
  readonly ccr_clean: boolean | null;
  readonly human_decision: string | null;
}

export interface VoiceCard {
  readonly schema: typeof TOOLCARD_SCHEMA_VERSION;
  readonly tool: string;
  readonly speakable: string;
  readonly latency_class: LatencyClass;
  readonly side_effect: SideEffectClass;
  readonly confirm: ConfirmTier;
  readonly interruptible: boolean;
  readonly filler: readonly string[];
  readonly result_say: string | null;
  readonly state_writes: readonly string[];
  readonly examples: readonly { readonly user: string; readonly args: Record<string, unknown> }[];
  readonly enabled_when: string;
}

export interface AgentError {
  readonly code: string;
  readonly purpose: string;
  readonly reason: string;
  readonly common_fixes: readonly string[];
  readonly repair_hint: string;
}

export interface SurfaceAction {
  readonly id: string;
  readonly label: string;
  readonly key?: string;
  readonly say?: string;
  readonly tool: string;
  readonly args: Record<string, unknown>;
  readonly enabled: boolean;
  readonly destructive: boolean;
}

export interface SurfacePanel {
  readonly schema: typeof SURFACE_SCHEMA_VERSION;
  readonly panel_id: string;
  readonly kind: string;
  readonly title: string;
  readonly revision: string;
  readonly phase: string;
  readonly badges: readonly string[];
  readonly token_delta: number;
  readonly checks_status: string;
  readonly regions: readonly Record<string, unknown>[];
  readonly actions: readonly SurfaceAction[];
}
"#
    .to_owned()
}
