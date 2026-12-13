export * from "./generated/index.js";

import {
  TAPE_SCHEMA_VERSION,
  TURN_V2_SCHEMA_VERSION,
  type TapeEvent,
  type TapeLane,
  type TurnView
} from "./generated/index.js";

const VALID_LANES: ReadonlySet<string> = new Set<TapeLane>([
  "heard",
  "known",
  "thought",
  "did",
  "said",
  "meta"
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** Strict runtime boundary validator for `TapeEvent` (`isr.tape/v1`, HLT-023). */
export function parseTapeEvent(raw: unknown): TapeEvent {
  if (!isRecord(raw)) {
    throw new Error("TapeEvent must be an object");
  }
  if (raw["schema"] !== TAPE_SCHEMA_VERSION && raw["schema"] !== "isr.tape/v1") {
    throw new Error(`Unexpected TapeEvent schema: ${String(raw["schema"])}`);
  }
  if (typeof raw["seq"] !== "number" || !Number.isSafeInteger(raw["seq"]) || raw["seq"] < 0) {
    throw new Error("TapeEvent.seq must be a non-negative safe integer");
  }
  if (typeof raw["lane"] !== "string" || !VALID_LANES.has(raw["lane"])) {
    throw new Error(`Invalid TapeEvent.lane: ${String(raw["lane"])}`);
  }
  if (typeof raw["entry_sha256"] !== "string" || raw["entry_sha256"].length < 8) {
    throw new Error("TapeEvent.entry_sha256 missing");
  }
  if (!isRecord(raw["payload"]) || typeof raw["payload"]["kind"] !== "string") {
    throw new Error("TapeEvent.payload.kind must be a string");
  }
  return raw as unknown as TapeEvent;
}

/** Strict runtime boundary validator for `TurnView` (`isr.turn/v2`, HLT-023). */
export function parseTurnView(raw: unknown): TurnView {
  if (!isRecord(raw)) {
    throw new Error("TurnView must be an object");
  }
  if (raw["schema"] !== TURN_V2_SCHEMA_VERSION) {
    throw new Error(`Unexpected TurnView schema: ${String(raw["schema"])}`);
  }
  if (typeof raw["turn_id"] !== "string" || raw["turn_id"].length === 0) {
    throw new Error("TurnView.turn_id must be a non-empty string");
  }
  if (typeof raw["asr_live_raw"] !== "string" || typeof raw["spoken_text"] !== "string") {
    throw new Error("TurnView missing asr_live_raw or spoken_text");
  }
  return raw as unknown as TurnView;
}
