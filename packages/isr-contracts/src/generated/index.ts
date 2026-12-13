// GENERATED FILE — DO NOT HAND-EDIT (agent/generated-zones.toml, HLT-002 / HLT-007).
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
