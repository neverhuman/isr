# Engineering hub operator guide

## Start with a saved snapshot

Use a development build from this checkout. The check command uses an isolated temporary Tape and never connects to a producer.

```sh
cargo run -p isr-cli -- feed check --snapshot admiralty.json --snapshot jeryu.json --snapshot jankurai.json --ask 'list projects' --ask 'the first one' --ask 'go deeper'
```

The contract lives in [isr.feed/v1](../contracts/schemas/isr.feed.v1.schema.json). A snapshot replaces only its own source. A delta applies in full or leaves the previous state unchanged. The reader expects decimal sequences, a stable generation and contiguous updates. It rejects leaves over 4 KiB, frames over 4 MiB, more than 20,000 leaves per source and deltas over 256 operations. A gap triggers a new snapshot. A disconnected source loses action eligibility. After restart the last facts remain available for replay and live sources must reconnect.

## Connect a source

Use the commented feed entries in [isr.example.toml](../isr.example.toml). The TUI loads isr.toml in the working directory. Pass its data directory explicitly with `--data-dir` when using a separate instance. Only one process may open a given Tape for writing, including the status and tail commands. Use an isolated data directory for diagnostics.

```sh
isr feed status --config isr.toml
isr feed tail --source jeryu --config isr.toml
```

Admiralty supplies work and fleet observations. Jeryu supplies delivery and governed quality. Both serve bearer-authenticated GET requests at `/hub/v1/snapshot` and `/hub/v1/events?after=generation:sequence`. Use an IP literal on loopback or a private network. Use HTTPS off loopback. Keep tokens in secret references and use separate read and command credentials. Jankurai supplies local observations via a configured NDJSON subprocess. Supply explicit paths for configuration because the child gets only PATH.

A successful snapshot or heartbeat makes a link live for 15 seconds. Leaf TTL is independent of the link. Inspect durable status separately from visibility. The reader exposes a validated batch in memory before flushing its content-addressed blob and Tape event. It blocks writes until persistence succeeds and invalidates the link on failure. Measure sustained traffic separately because disk latency can delay subsequent batches.

## Name a project

Place universe.toml inside the data directory. An example for two producers with the same forge reference follows.

```toml
[project.widgets]
say = "Widgets"
aliases = ["widgets backend", "widget service"]
[project.widgets.refs]
forge = "dee/widgets"
```

Refresh the snapshots after changing a mapping. Ask “what needs me”, “status on widgets” and “go deeper”. The latter includes evidence paths. Fuzzy pronunciation matching is for recall. Drafting requires an exact unambiguous project name or alias, an enrolled project and a live Admiralty feed.

## Review an action

Inspect the server command or URL before connecting. Discovery itself executes a configured stdio program. Keep its executable and dependencies under local control. Use `isr tool catalog admiralty --config isr.toml` to see the full tools/list result and its SHA-256. Check the schema, set pin_sha256 manually and restrict allow and trusted_reads to the exact wire names you reviewed. The digest covers the compact serde_json encoding of the result. A changed catalog requires fresh review. Verify the program's identity separately from its catalog. Keep operator access restricted.

A request such as “draft work for widgets to investigate CI” uses the original text as its scope. Inspect the project, action and arguments before Shift+A. Shift+D denies. Pending decisions expire after 60 seconds. Only review-mode drafts are accepted. Plan approval and PR review additionally require exact current offers from the relevant source. The gateway records an operation before sending it. An uncertain review can issue one pinned operation_get lookup. If no conclusive matching receipt exists, inspect the owning service before attempting any further action. The read-only Jeryu producer alone cannot authorize reviews. Merge, deployment and privilege changes are outside this action set.

## Local speech study

Audio and phone retention are off by default. To opt in on a dedicated test instance set `audio.retain_audio = "keep"` and `audio.retain_phones = true`. A local JSR phone head is required for phone evidence. Private mode suppresses capture. Run `isr tape speech-study --data-dir DIR` after stopping the TUI. It verifies the Tape and PCM digests, matches up to 2,048 turns with aligned phone and sample bounds, and compares text, phone and audio-envelope nearest neighbors from other sessions. Output counts route agreement with the recorded router. It measures imitation. Reasoning quality requires independent evaluation. It exports no samples and trains or promotes no model. Keep retained audio local and use `isr tape redact --turn ID --data-dir DIR` for removal.

## Reproduce local verification

Run `bash ops/ci/quality-gates.sh` and `bash ops/ci/security.sh`. The simulated scenario in `cargo test -p isr-mcp --test operation` uses loopback HTTP and synthetic work, delivery and static evidence. It verifies stale review rejection, a lost reply, receipt lookup and failed staging after merge. Run `cargo test -p isr-runtime --test hub -- --nocapture` for ingestion and recall timings. These checks do not qualify production authentication, sustained fleet performance, real audio latency or release readiness.

## Local answers and memory

Run `bash ops/ci/reflex-fast.sh` for the model-free checks. The full workspace, security checks and device tests have separate coverage. The built-in power question reads current telemetry. CPU utilization and memory use cannot establish a watt reading. Missing, anomalous or expired values cause fallback or abstention. First, second, next and previous refer to the last project list. Global observations carry no project ordinal. After choosing a project, “yesterday” reads its leading observation at the same local time one calendar day earlier. “As known yesterday” additionally excludes later arrivals. “What changed since yesterday” compares endpoints only.

Keep `reflexes.d/*.toml` under owner control. These local read-only configurations use `isr.reflex/v1`. Stop the writer and run `isr tape mine-reflexes --data-dir DIR` for local candidate JSON from verified query turns. Output may include private questions. Mining never installs a card. Twenty agreements across three readings are a sampling minimum. Promotion stays disabled pending independent replay, mutation, negative testing and owner review. Three successive failed evaluations demote a card in memory. Restarting reloads the owner files.

On first import, valid legacy `memory.json` entries become shadow proposals. The runtime records the import in Tape and leaves the source file untouched. Explicitly review proposals before promotion. Audio, voice saves and model promotion remain disabled by default. See [Studio](../packages/isr-studio/README.md) for optional owner editing. In the TUI use “edit personality” or “edit mission”, then “review changes”, “try it” and a typed “save”. A competing edit expires the previous revision.

## V2 Operator Commands

```sh
isr memory reindex --data-dir DIR
isr answer list --data-dir DIR
isr answer approve <ID> --data-dir DIR
isr answer demote <ID> --data-dir DIR
isr bench-duplex
```

`isr memory reindex` deterministically rebuilds all secondary SQLite indexes (`ev_time`, `leaf_history`, `text_fts` FTS5, `ev_entity`) from the append-only Tape while respecting turn redactions. `isr answer` manages persistent owner review state and canary audit counters (`answers/review-state.json`). `isr bench-duplex` replays the deterministic offline full-duplex suite (`isr.duplex_bench/v1`), verifying `<= 100 us/hop`, zero self-stops, and zero echo-only writes. Physical acoustic rig tests (N5 hardware) and consented speech-to-reasoning experiments (N6) remain explicitly opt-in and are tracked separately from offline CI gates.
