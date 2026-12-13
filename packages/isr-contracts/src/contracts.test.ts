import test from "node:test";
import assert from "node:assert/strict";
import {
  TAPE_SCHEMA_VERSION,
  TURN_V2_SCHEMA_VERSION,
  parseTapeEvent,
  parseTurnView
} from "./index.js";

test("parseTapeEvent accepts both Tape versions and rejects invalid schema", () => {
  const valid = parseTapeEvent({
    schema: TAPE_SCHEMA_VERSION,
    seq: 1,
    prev_sha256: "genesis",
    entry_sha256: "abcdef0123456789",
    t_mono_ns: 1000,
    t_wall: "2026-12-05T19:00:00Z",
    session_id: "s1",
    conversation_id: "c1",
    turn_id: "t1",
    generation_id: 1,
    lane: "heard",
    trace_id: "00-trace-01",
    src: "isr-asr",
    payload: { kind: "asr_endpoint", raw_live_text: "hello" }
  });
  assert.equal(valid.lane, "heard");
  assert.equal(parseTapeEvent({ ...valid, schema: "isr.tape/v1" }).seq, 1);
  assert.throws(() => parseTapeEvent({ schema: "bad/v0" }));
});

test("parseTurnView validates isr.turn/v2 contract", () => {
  const tv = parseTurnView({
    schema: TURN_V2_SCHEMA_VERSION,
    turn_id: "t1",
    session_id: "s1",
    conversation_id: "c1",
    opened_seq: 1,
    closed_seq: 4,
    opened_at: "2026-12-05T19:00:00Z",
    asr_live_raw: "How is xbabe2?",
    asr_addressed: null,
    asr_commit: null,
    asr_words: [],
    overlaps: [],
    state_digest_preview: null,
    state_digest_sha256: null,
    tool_catalog_sha256: null,
    model_id: "4b",
    adapter_gen: null,
    prompt_format_id: null,
    prompt_blob_sha256: null,
    llm_response_preview: null,
    tool_calls: [],
    spoken_text: "417 of 600 done.",
    unspoken_text: "",
    played_samples: 12000,
    alignment: "asr_prefix",
    evidence_grade: "estimated_device_presentation",
    loopback_wer: 0,
    outcome: "completed",
    latencies: {
      asr_live_ms: 40,
      asr_commit_ms: null,
      llm_ttft_ms: 90,
      llm_total_ms: 180,
      llm_tokens: 6,
      tts_ttfa_ms: 20,
      e2e_speech_to_audio_ms: 150
    },
    signals: [],
    critic_status: null,
    ccr_clean: null,
    human_decision: null
  });
  assert.equal(tv.spoken_text, "417 of 600 done.");
  assert.throws(() => parseTurnView({ schema: TURN_V2_SCHEMA_VERSION, turn_id: "" }));
});
