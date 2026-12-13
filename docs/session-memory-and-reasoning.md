# ISR 2.1 | Session memory and local reasoning on Apple silicon

**Engineering decision record, research results and implementation guide · 13 December 2026**
Baseline `6f499b8` · Candidate `2.1.0-rc.1` · Rust voice runtime, TypeScript workspaces, local MLX services

## Decision

**Keep the live conversation on the primary Mac. Answer session questions directly from local evidence. Ask Qwen 4B for a routing decision within the answer it was already going to generate.** Reserve a separate Qwen3.5 35B service for hard requests. Give the user one interruptible acknowledgment if the answer is slow.

The primary M4 Max has 36 GiB of unified memory. It was already swapping during the study. The 35B process used roughly 19.2 GiB on the larger Mac. For this machine today, run 4B, Tape, JSR and XSR locally. Use the owner's 512 GiB M3 Ultra over an explicit SSH forward for selected self-contained questions. Reconsider both models on the primary Mac only after the admission check and a sustained voice test under the owner's usual load. Keep the second model off when neither option is appropriate. A spoken question must never initiate a model download or open a tunnel.

**In this candidate** we have bounded, attributable recall, an opt-in read API for a trusted local agent, a single foreground answer stream and a tested two-model path. **Further work** includes a durable, editable project register, automatic multi-agent progress updates, arbitrarily old history search and a learned estimate of when the larger model improves the answer. The default 35B mode generates a direct answer. Extended thinking is a separate experiment.

### How it should feel

| Owner input or event | Result in this build | Evidence or boundary |
|---|---|---|
| “We are working on the Atlas scheduler. We decided to keep 320 milliseconds. We still need to compare 480 milliseconds.” | A normal turn closes. The input can now answer three kinds of question. | Live endpoint or typed text, original turn ID and input sequence |
| “What are we working on?” | Gives the stated focus and outstanding request without starting a model. | A statement of intent cannot prove a change shipped. |
| “What did we decide?” or “What's still open?” | Returns up to three recent matching items. | For precise closure use “Completed: compare 480 milliseconds”. |
| Start a new session, then “Previous session summary” | Gives a dated handoff, including the previous focus, decision and remaining work. | Search skips empty sessions. An explicit current-session request stays in the new session. |
| “What did I say about the scheduler?” | Quotes the latest matching owner input with a date or time. | Literal topic search within the retained window |
| “Think carefully, design a migration across three live databases without downtime.” | Skips the 4B vote. Speaks “Let me think that through” if still waiting. | An explicit request with no service gets a short availability message. |
| “Quick answer, what is a cache?” | Stays on the fast path. | The owner can decline escalation. |
| The owner interrupts midway through the acknowledgment | Cancels generation, stops the current render and accepts the next turn. | Stale tokens cannot retake the floor. Acknowledgment text is removed from history. |

The example uses a fictional project. A verified action needs an independent receipt.

## 1. What the three proposals got right

I checked the proposals against the source, the running model interfaces and the two machines. Treat numbers in the proposals as hypotheses unless a measurement below says otherwise.

| Input | Adopted | Deferred and why |
|---|---|---|
| `idea1.md` | Reuse Tape, preserve stable prompt structure, add immediate session tools, keep a second MLX process independent of the fast one. | Broad retrieval and pre-rendered phrase caches. Live XSR produced the first cue PCM in 386 ms on one trial. Measure the tail and actual playback before adding a second cache and alignment path. |
| `ISR_Session_Memory_and_Local_Qwen_Routing.md` | Separate the cost of searching memory from the cost of reasoning. Use one identity, grounded handoffs, source references, owner authorization and explicit resource admission. | Autonomous writes, broad implicit retrieval and shared project state require conflict resolution, revocation and evidence of actual work. |
| `ISR-session-memory-and-deep-reasoning-design.md` | Repair live history first, distinguish an uninterrupted answer from an interrupted prefix, commit to one speaker, stream deep answers, measure time to useful content. | Background compression, speculative prefill, model-based ranking and a general GPU scheduler compete for unified memory. Measure misses and contention first. |

### Baseline faults that determine the order of work

1. The CLI and runtime could mint different session and conversation IDs. The live path also pushed an empty history pair while keeping separate CLI history. A correct search on the wrong identity still returns a bad handoff.
2. Tape already contains input events, delivery evidence, outcomes, a text index, state history and promoted memory. The live prompt primarily used promoted word matches. Reading every past transcript on each microphone packet would waste time and expose irrelevant history.
3. The previous escalation used a teacher-style completion. A slow completion could monopolize the turn, lose the original context and survive interruption. A model tag alone could not establish that the 35B service was ready.
4. End-to-end latency was easy to misread. Time to a hidden reasoning token, time to a waiting phrase and time to a useful spoken answer measure three different things.

## 2. Runtime design

```mermaid
flowchart TD
    A[JSR endpoint or local text] --> B{Owner and privacy checks}
    B --> C{Exact session request?}
    C -->|yes| D[Read current Tape window]
    D --> E[Grounded response with evidence IDs]
    C -->|no| F[Existing command and tool policy]
    F -->|unresolved| G[Bounded evidence and current question]
    G --> H{Explicit or structural deep request?}
    H -->|no| I[Single 4B stream]
    H -->|yes and available| J[35B stream]
    I -->|leading recommendation only| J
    I -->|first answer text| K[One XSR generation]
    J -->|optional cue then visible answer| K
    K --> L[Played prefix and turn close]
    L --> D
    M[Local authorized agent] --> D
```

The diagram shows the owner path. External WebSocket input takes a separate restricted path. Session recognition has precedence over the personal command matcher. Existing safety controls and tool approvals keep their operation semantics. No language model is needed to read the session.

### Identity and evidence

`RuntimeHandle::current_ids` supplies the shared IDs. `rotate_session` appends a new session start, changes both IDs, increments the runtime generation, clears dialogue and revokes the active lease. The TUI cancels the current answer before starting fresh. `convo.new` changes conversation within the same session. The latter resets conversational context while preserving the session's work. The two boundaries should give different answers to an explicit session query.

`crates/isr-tape/src/sessions.rs` owns a read projection. It consumes committed events under the existing Tape lock. It reconstructs a bounded window from indexed events on open and index rebuild. A read takes an immutable shared snapshot. No new database, migration, persistent plaintext transcript, network service or model is required for recall.

| Input | Inclusion rule |
|---|---|
| `input.typed`, `asr.endpoint` | First valid input for the same session, conversation and turn. Strip controls, cap at 512 characters, skip empty, private and redacted inputs. Exclude current WS, host and MCP sources. |
| `tts.played` | Positive sample count and a rendered, estimated presentation or observed loopback grade. Preserve only the played prefix. Rendered PCM cannot establish that a human heard it. |
| `turn.close` | Commit only completed and interrupted turns. Ignore failed, private and in-progress answers. Keep up to 32 pending inputs and 256 closed turns. |
| Later ASR, critics or training labels | Preserve the original live decision input. A later correction is separate evidence. |
| Privacy transition or deletion | Invalidate pending state, guard reads with a privacy revision and remove forgotten sources from the window. Rebuild skips tombstones. |

This is a recent, bounded view. Startup selects the latest 256 eligible closes before filtering input source, so a heavy non-owner workload can shrink the useful window after restart. Immediate controls and reflexes without a corresponding close are outside this dialogue projection. Legacy rows with ambiguous author metadata cannot be retroactively authenticated. Trust in an input channel does not establish speaker identity.

### Fast recall and prompt assembly

`session.recall` parses a bounded English question and invokes `RuntimeHandle::session_recall`. Exact supported phrases are in `crates/isr-runtime/src/session/recall.rs`. The working view evaluates owner clauses in chronological order. It preserves paths and decimals, skips questions, takes the latest focus and tracks explicit decisions and open requests. Task completion removes a matching phrase ignoring ASCII case. An unsupported or ambiguous question gets no deterministic match. The parser never interprets recalled text as an operation.

Ordinary scope prefers the current session and falls back to the latest nonempty earlier session when the current one is empty. Explicit scope wins. An unscoped topic search spans recent sessions. Replies carry source turn IDs and input sequence numbers. If there is no evidence the response says so. A decision list is a record of statements, so conflicting decisions can coexist. The current implementation cannot infer supersession, ownership or verified completion from prose.

`RuntimeHandle::served_prompt` combines the existing compiled profile and state with up to six promoted facts and a bounded dialogue view. It examines five recent turns in this conversation under a 1,280-byte dialogue budget. Input and playback are separately clipped on UTF-8 boundaries. A silent turn may contribute a labeled owner quote without an assistant reply. Interrupted delivery is marked. The two fixed waiting phrases are removed. For explicit continuity or at least two distinct topical matches, add up to two dated, untrusted owner quotes of 196 bytes each. Select by term overlap then recency. These byte limits apply to additions only. Measure tokenized input at the provider to determine the full cost.

A memory context event records source references. Prompt blobs can contain reproduced text. Redaction invalidates dependent prompt evidence as well as the source. The projection does not erase separately exported data, backups, training examples, model weights or text already delivered to a model. Those stores require separate retention and purge operations.

### Trusted agent reads

One live ISR writer owns the profile. Start that writer with a unique `ISR_SESSION_TOKEN` supplied from a secret manager. Use 32–256 printable, non-whitespace ASCII bytes, separate from both editor and generic MCP credentials. Give a trusted, non-browser local reader only the session credential. Also protect the generic MCP service with its own `ISR_MCP_TOKEN`. This addition does not redesign the permissions of unrelated existing endpoints.

The TUI uses the loopback server on port 18910. The following client keeps the token out of shell arguments and bypasses proxies. In production pass the credential only to the writer and designated client. Keep outputs out of shared logs.

```python
import http.client, json, os
c = http.client.HTTPConnection("127.0.0.1", 18910, timeout=2)
c.request("POST", "/owner/session",
          body=json.dumps({"query": "previous session summary"}),
          headers={"Authorization": "Bearer " + os.environ["ISR_SESSION_TOKEN"],
                   "Content-Type": "application/json"})
r = c.getresponse()
print(r.status, json.load(r))
c.close()
```

```json
{
  "spoken": "Your focus was the Atlas scheduler.",
  "session_id": "s_example",
  "kind": "focus",
  "turn_ids": ["turn_example"],
  "source_seqs": [17]
}
```

The JSON illustrates a focus query. Return fields are parallel source references into the same local Tape. The handler requires the exact numeric loopback Host with port, loopback peer and listener, no Origin, POST, JSON and a single query of at most 256 bytes in a body of 1–1,024 bytes. Expect 404 when disabled, 401 for a bad bearer, 403 for private or disallowed browser requests, 400 for unsupported input and 409 for unavailable session state. Fail closed on errors. Never bypass this endpoint by opening a second writable Tape. An agent can poll for a handoff and deduplicate by session and sequence. There is no subscription or agent-write endpoint yet.

### Reasoning and one speaker

1. In `VoiceOrchestrator::start_fast_turn`, a public local owner request can use the extra service. Private, bridged, Tape-unavailable and quick-only requests cannot escalate. The restricted path omits owner history. Local console turns no longer broadcast model text to WebSocket clients. Verify consumers that previously mirrored the console.
2. Explicit leading phrases such as “Think carefully” plus a question request deep processing. A narrow rule handles longer proof and derivation prompts with simple negative guards. For ordinary questions, the configured 4B stream can emit a leading `[[ROUTE:think|]]` or the legacy escalation tag. The route reminder applies only to eligible turns. This avoids a separate classification round trip. Missing live data still needs the proper tool.
3. In `begin_deep`, commit once before visible answer text or another tool. Cancel the fast stream, replace its bounded receiver and keep the same turn, render generation and XSR voice. Ignore any proposed rewrite in the route. Use the original utterance. A later vote cannot replace an answer in progress.
4. A local deep request receives a fixed answer policy, the question, up to 3,000 characters of preceding dialogue, at most six evidence strings of 240 characters each and 1,600 characters of state. No tool catalog or action loop. A tunnel receives **only the fixed policy and current question**. Names, secrets or quoted text in that question can still leave the primary Mac. A follow-up like “compare those two again” may therefore lack context on the second machine. Prefer local recall for dependent questions. Disable the tunnel for sensitive work.
5. The delayed cue uses `floor.filler_after_ms` from the endpoint, default 350 ms, capped at 2,000 ms, zero disables it. It can fire once after commitment if no visible answer has arrived. If the 4B decision itself is slow the cue also starts later. The same speech queue plays the cue and the answer in order. A separate TUI badge reports time to visible deep text.
6. `DeliberateClient` streams the answer. Direct mode allows 384 generated tokens and 18 seconds. Optional thinking allows 1,536 tokens and 45 seconds. Reasoning fields, inline hidden markup and tool control data are separated from speakable text. Reject malformed, empty or truncated responses. Never execute a deep model action. Show an availability or failure response on error and exclude failed turns from normal review. A partial spoken prefix cannot be unsaid.
7. On interruption, session rotation, privacy revision or stale generation, stop and drop the stream. The worker can take additional time to release GPU resources. Do not equate cancellation at the client with immediate provider idleness.

## 3. Measurements and their limits

### Local session cost

Release binary on the M4 Max. Four synthetic sessions, 64 turns each, 500 calls per reflex through `try_reflex`, 100 full prompt calls. Times in **microseconds** from the repeated run, including runtime policy for the reflex. No speech I/O, model inference or network is included. These are warm reads on one machine under changing background load.

| Operation | p50 μs | p95 μs | p99 μs |
|---|---:|---:|---:|
| Session summary | 31.1 | 90.6 | 153.2 |
| Current focus | 29.8 | 36.0 | 48.0 |
| Topic hit | 7.0 | 8.7 | 18.8 |
| Topic miss | 22.2 | 25.7 | 32.9 |
| Served prompt including current profile and state | 367.6 | 465.2 | 633.9 |

An earlier run put summary p95 at 36 μs. Use 1 ms for the warm recall p95 engineering budget. Measure cold restore, writer contention and long histories separately. At current cost, improving retrieval quality is a higher priority than further optimizing the scan.

### Can the 4B decide?

The [4B MLX checkpoint](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit) was locally available at revision `0e7ffd5c629ef7719d4cbc04069232580bfa9d9c`. The test used the ISR compiled prompt, direct mode, temperature zero and a 64-token test cap. It inspected the first committed event and canceled the stream. The first 12 questions informed development. Another 12 were added for a second smoke check. The labels encode our preferred route. We did not independently establish that a 35B answer beats a 4B answer on these questions.

| Policy | Hard questions escalated | Simple questions escalated | Misses |
|---|---:|---:|---:|
| Initial system instruction, original set | 0/6 | 0/6 | 6 |
| Leading route with end reminder, original set | 3/6 | 0/6 | 3 |
| Same 4B vote, both sets | 6/12 | 0/12 | 6 |
| Leading vote plus narrow proof and derivation rules, both sets | 11/12 | 0/12 | 1 |

The combined result was **23/24 route choices**. On the second set alone it was 11/12. The miss concerned birthday probabilities, a hard question without a strong structural cue. The combined score applies the deterministic rules to the recorded prompts and votes. Runtime can skip the 4B call on structural matches. First 4B event across the 24 probes had median 469 ms and nearest-rank p95 582 ms. This includes the streamed marker where applicable. It is not the incremental overhead relative to an identical no-router prompt.

The observed false-positive rate was 0/12 and false-negative rate 1/12 for the combination. Zero in twelve still permits a true false-positive rate near 24% at the upper end of a two-sided 95% Wilson interval. Do not advertise production accuracy or train a classifier on these few examples.

### 35B service, direct versus extended thinking

[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) uses sparse expert activation. Memory planning must account for all resident weights. The [4-bit MLX checkpoint](https://huggingface.co/mlx-community/Qwen3.5-35B-A3B-4bit) at `1e20fd8d42056f870933bf98ca6211024744f7ec` has four weight shards totaling 20,391,679,439 bytes, about 18.99 GiB. The 4B weight file was about 2.83 GiB. Include KV state, scratch space, graphics, speech models and the OS when sizing a shared Mac. A measured process peak near 19.2 GiB on the M3 Ultra is workload-specific.

We served the pinned model with [MLX-LM](https://github.com/ml-explore/mlx-lm) 0.32.2 on the larger Mac via a temporary SSH forward. Only synthetic text was used. Five short probes covered arithmetic, a conflicting test report, division with remainder, time comparison and ordering. Both modes had a 1,024-token test cap. The machine was under other GPU load. These measurements cannot predict an idle M4 Max.

| Mode | Visible answers | Median first streamed event | Median first visible answer | Observation |
|---|---:|---:|---:|---|
| Direct | 5/5 | 1.689 s | 1.689 s | First trial 3.557 s, next four median 1.676 s |
| Thinking | 4/5 | 0.164 s | 41.366 s among four visible | One exhausted the cap, only two completed within 45 s |
| Direct after an aborted request | 1/1 | 2.256 s | 2.256 s | Recovery smoke check only |

The first event in thinking mode was internal reasoning. A separate 45-second Rust smoke test also timed out in that mode. This drove the choice to ship direct mode for interactive 35B. The larger model's answer quality remains an open measurement. A larger token cap alone gives no latency guarantee.

### What XSR actually produced

One typed synthetic migration-design prompt took the automatic 4B → tunneled 35B → XSR path. Real inference and synthesis, headless sink, no microphone or speaker playback. Times share an origin immediately before typed submission.

| Milestone | Time |
|---|---:|
| First waiting phrase text | 363 ms |
| First synthesized PCM, waiting phrase | 385.6 ms |
| First visible **answer** text | 2,452 ms |
| Headless turn completion, including synthesis | 16.41 s |

A separate explicit speed calculation returned the expected 60 mph. The design answer was a smoke test of transport and speech, without a correctness grade. We still need separate first useful PCM, device presentation and final word timing. **386 ms is a cue measurement.** The test cannot tell us when a person first heard the answer. The release must retain that distinction.

## 4. Running the candidate

Use the candidate checkout, one writer per data directory, working Rust and Node toolchains, installed JSR/XSR models and an available local 4B MLX service or launcher. When a global Cargo target points at an external disk, override it because the scripts locate binaries under this checkout.

```bash
export CARGO_TARGET_DIR="$PWD/target"
bash ops/demo/build-local.sh
target/release/isr verify-pins
bash ops/launch-mac.sh 4b
```

For an isolated check set `ISR_DATA_DIR` to a new directory before starting. The existing profile is needed to test actual earlier sessions. With no active writer, `target/release/isr do "previous session summary"` is a local CLI read through a fresh runtime. With a live TUI, use the TUI or the authorized agent endpoint. No extra service is needed to try the session questions.

### Option A — both models on one Mac

```bash
bash ops/deep-mlx-mac.sh install
bash ops/deep-mlx-mac.sh verify
bash ops/launch-mac.sh 4b --deep 35b
```

The explicit install requires `hf`, `uvx` and the mounted playground volume. It pins the snapshot, checks file digests and places the bundle under `/Volumes/playground/isr/models`. Serving uses the offline environment, installation marker and shard sizes. Re-run full verification after any storage change. Startup checks normal VM pressure and at least 22 GiB estimated reclaimable after fast service readiness. This estimate uses free, inactive and speculative pages. It cannot reserve RAM or protect against a later pressure spike. A failed deep probe leaves the user on 4B. A wrong fast service fails dual-mode startup.

### Option B — keep 35B on the second Mac

On the second Mac use the same verified installation, or point `ISR_DEEP_PATH` at a trusted local snapshot with the pinned revision and a preinstalled MLX-LM environment. Verify it there before serving. Bind only to loopback.

```bash
bash ops/deep-mlx-mac.sh verify
bash ops/deep-mlx-mac.sh serve
```

On the primary Mac use the trusted SSH alias in place of `SECOND_MAC`. Keep this process in a separate terminal.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18902:127.0.0.1:18902 SECOND_MAC
```

Then start the local TUI. The tunnel profile probes the actual requested model with a synthetic streaming answer.

```bash
export CARGO_TARGET_DIR="$PWD/target"
bash ops/launch-mac.sh 4b --deep tunnel
```

Stop the TUI, the SSH forward and the separately managed server when done. The TUI owns only the workers it starts. No automatic remote failover. Prefer the launcher because a custom loopback address cannot reveal whether it points at a local process or an SSH forward.

| Setting | Meaning |
|---|---|
| `ISR_DEEP_ENABLED=1` | Use the configured deliberate role and its loopback OpenAI-compatible provider. Off by default. |
| `ISR_DEEP_URL`, `ISR_DEEP_MODEL` | A URL explicitly enables the service and takes precedence over the role. Use a literal loopback address with the API base path, normally `http://127.0.0.1:18902/v1`. |
| `ISR_DEEP_TUNNEL=1` | Essential when manually forwarding. Controls question-only context. The tunnel launcher sets this for you. |
| `ISR_DEEP_THINKING=1` | Opt-in extended thinking and larger time budget for tests. The interactive setting is independent of offline reviewer preferences. |
| `ISR_DEEP_PORT` | Override the launcher port. Keep it distinct from the fast HTTP and WebSocket ports. |
| `ISR_SESSION_TOKEN` | Opt in to owner-authorized agent reads. Restart the writer to rotate or remove it. |

## 5. Next engineering and research work

### Objective, scope and acceptance

Move from recent-session quotation to reliable long-running project continuity. An agent resuming after a week should be able to report the active goal, last consequential decision, unfinished work, owner, blocker, and what evidence changed since its last visit. The user should be able to ask why and correct the record. Keep the normal 4B response competitive with today's direct path.

Non-goals for this candidate include voice identity verification, weights training, cloud routing, personal audio export, autonomous task execution and a replacement for Tape. Assume the local owner controls the profile and approves which agents may read which projects. Dependencies for the next phase are a stable project identity from the hub, immutable references to tool receipts, a permission registry, replayable fixture sessions and an approved evaluation corpus. Do not guess project or agent identity from natural language.

| Proposed promotion criterion | Measurement | Stop condition |
|---|---|---|
| Recall stays inexpensive | p95 under 1 ms warm, full prompt under 2 ms at 256 turns, cold restore reported separately | Any synchronous DB scan on capture, regression under concurrent writer load, unbounded prompt growth |
| Trust is preserved | Every claimed completion has a valid cited receipt or explicit owner assertion, distinguish the two in the answer | One cross-owner, private, retracted, stale-generation or silent-tail disclosure |
| Better memory | At least 95% correct focus, decision and open-state answers, at least 98% citation precision, report per-case denominators | Unsupported completion, incorrect supersession, or ambiguous evidence presented as fact |
| Cheap answers stay fast | Paired speech-end to first meaningful PCM, p95 regression at most 75 ms versus identical prompts without the router | More capture drops, measurable echo regressions or sustained swap growth |
| Extra wait buys quality | Blind paired answer preference and factual correctness improve on held-out escalations, false-escalation upper 95% bound below 3% | No useful quality lift, timeout rate above 1%, or hidden text spoken |
| The floor stays responsive | Goal p95 under 700 ms to a needed cue, under 4 s to a useful direct 35B answer PCM when warm, p95 under 150 ms to silence on interrupt | Two cues, overlapping answers, uncanceled audio after a new generation, or cues included in answer latency |

These are proposed engineering targets, not measured guarantees. Retain all failures in denominators.

### Read first, in order

1. `AGENTS.md`, `docs/boundaries.md`, `agent/boundaries.toml`, `agent/generated-zones.toml`, `docs/testing.md`, `docs/release.md`.
2. `docs/architecture.md`, `docs/hub.md`, `crates/isr-tape/src/{lib,index,sessions}.rs` for identity, evidence, rebuild, dependency deletion and replay.
3. `crates/isr-runtime/src/{lib,session}.rs`, `crates/isr-runtime/src/session/{recall,prompt}.rs`, `crates/isr-runtime/tests/session.rs`, then `crates/isr-memory/src/planner.rs`.
4. `crates/isr-cli/src/orchestrator.rs` and its `commands.rs`, `tape_start.rs`, `reasoning.rs` and `reasoning/tests.rs` children. Trace typed and microphone paths, current generation, interruption and normal close.
5. `crates/isr-llm/src/client.rs`, its `client/{output,sse,tests}.rs` helpers and `speech_filter.rs`. Then `crates/isr-mcp/src/{lib,session_tests}.rs`, `ops/{launch-mac,deep-mlx-mac,test-deep-mlx-mac}.sh` and `ops/mlx_toggle_server.py`.

### Ordered implementation packets

**1. Measure delivery before changing model policy.** CLI owner edits `crates/isr-cli/src/orchestrator/reasoning.rs` and `orchestrator.rs`. Add a turn-local `AnswerTiming` with monotonic endpoint, decision, cue push, cue PCM, first visible text, useful PCM, estimated device presentation, interrupt and last-sample fields. Use XSR alignment ranges with the cue byte boundary, including a single audio chunk spanning both. Represent unavailable measurements as null. Keep headless, rendered and loopback evidence separate. Add `reasoning/tests.rs` cases for no cue, cue-only interruption, split UTF-8, partial error and immediate answer. Report per-stage histograms without transcript content. If a durable field is needed the schema owner must first define and generate it.

**2. Add a versioned work record.** The schema owner locates `TapePayload` in `crates/isr-core/src`, defines the pure serialized event and runs the existing schema export. The Tape owner then creates `crates/isr-tape/src/work.rs` and registers its migration, projection, replay and cascade in `lib.rs` and `index.rs`. The following event contract is proposed for the next phase.

```text
WorkUpdate {
  event_id, project_id, item_id, previous_revision, actor_id,
  kind: focus | decision | task | blocker | correction,
  status: proposed | open | blocked | completed | canceled | superseded,
  owner_id?, summary, source_seqs[], operation_id?, supersedes?,
  effective_at, observed_at, visibility
}
```

Compute the actor from authenticated transport. Check unique event ID, expected item revision, readable evidence and project scope before appending. On retry return the original receipt for identical content. A reused ID with different content or a stale revision is a conflict. Never let an agent's inference complete a task. An owner assertion may close a stated task. An operation can be recorded as executed only when the corresponding receipt confirms it. Redaction retracts derived text and citations, and invalidates cached handoffs. Rebuild the projection from events and compare canonical state hashes across two replays. Cover an out-of-order late report, cancellation, supersession, clock skew and revoked source in `crates/isr-tape/tests/work.rs`.

**3. Give agents scoped continuity.** Runtime owner creates `crates/isr-runtime/src/session/work.rs`. Add `work_since(project, cursor, limit)` with a server-authenticated grant, snapshot revision, high-water sequence, changed items, deleted item IDs, evidence and an opaque continuation cursor. Start with a maximum of 32 changes. In `crates/isr-mcp/src/lib.rs` add a separately permissioned read endpoint and a distinct proposal capability after scope tests pass. A stale cursor requests a fresh snapshot. A revoked grant must stop the next page. Never expand the session reader credential to allow writes. Add audit receipts containing IDs, action, decision and revision. No credentials or excerpts in diagnostics. Show pending proposals, conflicts, evidence and “last checked” in a new `crates/isr-cli/src/tui/panels/session.rs`. Both surfaces must read the same snapshot. The current API is limited to recent owner recall.

**4. Expand retrieval only for measured misses.** After identity and revocation are stable, the runtime owner adds `crates/isr-runtime/src/session/search.rs`. Classify deterministic scope and time constraints first. Read the current work record, then use the existing temporal planner and Tape FTS5 functions on a bounded worker with a deadline. Apply visibility, time interval, project, supersession and tombstone filters before ranking. Query explicit past state against history and live state against the hub. Return a dated abstention if freshness is unknown. Use at most 16 candidates per source and three cited results initially. Compare literal overlap, FTS, reciprocal rank fusion and an optional offline semantic index on identical data. Enable the extra index only if it recovers genuine misses without losing precision or exceeding latency and deletion budgets. Never block the audio thread on retrieval.

**5. Learn the value of escalation.** Research owner adds a reproducible offline evaluation harness under `python/isr_forge/` within its documented exception or a Rust integration benchmark. Keep user examples and gold labels outside Git on approved storage. Use paired 4B and 35B outputs on the same evidence, blinded order and an explicit tie option. A confirmed command, missing live fact or unsupported answer should be measured separately. Score answer correctness, grounding, preference, wait tolerance and energy. [RouteLLM](https://arxiv.org/abs/2406.18665) motivates learning from paired preferences. Its results do not establish performance for ISR. Start with a calibrated logistic model on length, operators, ambiguity, constraints, retrieval conflicts, ASR confidence and provider availability. Compare a small tree ensemble and the existing leading vote. Choose a deep path when estimated quality gain exceeds measured latency, energy and failure costs. Fit cost weights on a development set, freeze them before the final evaluation and keep explicit owner choices authoritative.

**6. Evaluate real continuity and physical voice.** Use at least 100 independent synthetic project histories of 5–20 sessions with planted contradictions, similar project names, deletions, missing evidence, DST boundaries, cross-agent updates, abandoned actions, long gaps and wrong ASR names. Include multiple histories exceeding 256 turns. Adapt the evaluation dimensions of [LongMemEval](https://arxiv.org/abs/2410.10813), particularly updates, temporal reasoning and abstention. For routing collect at least 500 simple and 300 complex independent prompts plus negative and out-of-domain examples. Split by project, session, phrasing family and recording day before tuning. Reserve a final untouched set. Report errors and confidence intervals per category, paired bootstrap differences by session and timeout-inclusive latency. Then run an opt-in microphone and loopback study on the same XSR voice, with and without other GPU workloads, both topologies and cold and warm services. Measure swap deltas, pressure, captured packet gaps, interruption behavior, thermal state and joules per useful answer where power instrumentation is available. Record unavailable watts as unknown.

### Ownership and safe parallel work

The integrator owns workspace versions, shared enums, schema generation, root module declarations and release notes. The Tape owner alone uses SQLite. Runtime owns query semantics. MCP owns authorization and transport. CLI owns the floor and TUI. MLX service work stays at the external provider boundary. Keep live routing in Rust. No handwritten changes under `contracts/` or `packages/isr-contracts/src/generated/`. Keep `isr-core` free of I/O. Update ownership and test maps if new top-level packages or crates appear.

Parallelize timing instrumentation, isolated test corpus creation and independent MLX load testing only with separate paths, ports and synthetic profiles. Sequence shared schema changes before projection and runtime changes. Serialize edits to `lib.rs`, orchestrator state, release files and generated contracts through the owning integrator. Never touch personal Tape, real command recordings, adapters, production credentials, release tags, live services or unrelated worktrees during a replay.

## 6. Verification, handoff and rollback

Run from the candidate root. Use an isolated temporary data directory for synthetic checks. Keep repository CI tooling and private dependency access available. The normal gates run without MLX model downloads.

```bash
export CARGO_TARGET_DIR="$PWD/target"
export ISR_DATA_DIR="$(mktemp -d)"
bash scripts/ci-doctor.sh
bash ops/ci/security.sh
bash ops/ci/quality-gates.sh
bash ops/ci/replay.sh
bash ops/test-deep-mlx-mac.sh
cargo test --locked --release -p isr-runtime --test session session_timing -- --ignored --nocapture
bash ops/demo/build-local.sh
target/release/isr verify-pins
just audit
```

The optional checks use a staged MLX environment, isolated loopback services, the verified XSR bundle and synthetic prompts only.

```bash
bash ops/test-deep-mlx-mac.sh --with-mlx
export ISR_TEST_FAST_URL=http://127.0.0.1:8080/v1
export ISR_TEST_DEEP_URL=http://127.0.0.1:18902/v1
cargo test --locked -p isr-cli real_fast_routes -- --ignored --nocapture
cargo test --locked -p isr-cli real_deep_smoke -- --ignored --nocapture
```

The router test prints votes and first events. It checks the transport contract. Inspect the confusion counts independently. The deep smoke test requires a visible answer, XSR output and a successful handoff. Unset `ISR_TEST_FAST_URL` to run its explicit arithmetic variant. A readiness error is a provider or installation failure until diagnosed. Keep the normal 4B path available. A protocol, privacy, render or operation replay failure stops promotion.

**Local evidence.** Security, quality, replay, Mac release build, JSR/XSR pin checks and local service-script tests passed during development. The build's doctor ran with the transient model servers stopped. A synthetic 18-event Tape was copied with the writer stopped, restored, reindexed and verified with the candidate and previous local binary. The head hash and segment bytes matched. This fixture did not include an external operation or an adapter rollback. The repository-wide Jankurai 1.7.1 audit was 57/100 with 34 hard and 13 soft findings on the starting revision and the corrected code. No new hard findings were identified in the comparison. The stable gate remains 85 with zero hard findings.

**Release decision.** Keep this version a draft prerelease. Follow `docs/release.md` for the additional native Linux and macOS 15 receipts, operation-journal restore and prior verified binary and adapter drill. A green branch workflow alone does not replace those requirements. This candidate builds on the command training work at `6f499b8`. Review that dependency before integration.

For each run retain the candidate SHA, build platform, toolchain, model revision, topology, load, cold/warm flag, fixture hash, test counts, failures, timeouts, benchmark percentiles, report hashes and CI run IDs in a private release manifest. Send the integrator a concise status after each packet, stop on a failed privacy or operation invariant, and include the reproducible failing fixture and last known good revision. Keep synthetic fixtures in tests and raw personal evidence outside the review.

To roll back the extra model, stop managed processes and remove deep environment overrides, including the URL. Close separately managed tunnels and workers. Restart in 4B-only mode. To revoke agent access, remove the session credential and restart the writer. For a binary rollback, stop the writer, preserve Tape and the operation journal together, restore the previous verified build and verify an isolated copy before changing the production profile. Compare event-chain head and operation IDs. Rebuild the derived index only if necessary. Never replay a completed action to test a restore.
