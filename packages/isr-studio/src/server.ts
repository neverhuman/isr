import http from "node:http";
import { fileURLToPath } from "node:url";

export interface StudioOptions {
  readonly port?: number;
  readonly isrdUrl?: string;
}

/**
 * Render the accessible, dark-mode ISR Curation & Forensic Studio HTML cockpit (HLT-013/014).
 * Connects live to `isrd` / `isr tui` via Streamable HTTP (`POST /mcp`) + SSE (`GET /events`).
 */
export function renderStudioHtml(isrdUrl: string): string {
  const safeUrl = isrdUrl.replace(/[<>"'&]/g, "");
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ISR Studio — Heard · Known · Said</title>
  <style>
    :root { --bg: #0b0f17; --card: #131a26; --fg: #e6edf7; --muted: #8fa1b9; --accent: #38bdf8; --ok: #34d399; --warn: #fbbf24; --err: #f87171; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.5; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.75rem; padding: 1rem 1.5rem; border-bottom: 1px solid #1f2a3c; }
    .kpis { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; }
    .pill { background: #182234; border: 1px solid #2b3c57; border-radius: 999px; padding: 0.2rem 0.65rem; font-size: 0.78rem; color: var(--fg); }
    .pill-live { border-color: var(--ok); color: var(--ok); }
    main { display: grid; grid-template-columns: 1.35fr 1fr; gap: 1rem; padding: 1.25rem 1.5rem; max-width: 1480px; margin: 0 auto; }
    @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
    section { background: var(--card); border: 1px solid #1f2a3c; border-radius: 10px; padding: 1rem 1.25rem; }
    h1, h2 { margin: 0 0 0.75rem; font-weight: 600; }
    h1 { font-size: 1.25rem; }
    h2 { font-size: 1rem; }
    .lane { display: inline-block; padding: 0.1rem 0.45rem; border-radius: 4px; font-size: 0.72rem; font-weight: 700; text-transform: uppercase; margin-right: 0.4rem; }
    .lane-heard { background: #1e3a5f; color: #7dd3fc; }
    .lane-known { background: #1e3f35; color: #6ee7b7; }
    .lane-thought { background: #3b2a54; color: #d8b4fe; }
    .lane-did { background: #4a3519; color: #fcd34d; }
    .lane-said { background: #143d4d; color: #67e8f9; }
    .lane-meta { background: #263042; color: #cbd5e1; }
    .chip { display: inline-block; padding: 0.08rem 0.4rem; border-radius: 4px; font-size: 0.72rem; background: #2c1e24; color: var(--warn); margin-right: 0.3rem; }
    .turn { border-top: 1px solid #1f2a3c; padding: 0.75rem 0; }
    .turn-row { margin: 0.2rem 0; }
    .unspoken { color: var(--err); text-decoration: line-through; opacity: 0.85; }
    button { background: #1d2b40; color: var(--fg); border: 1px solid #334866; border-radius: 6px; padding: 0.45rem 0.85rem; cursor: pointer; font-weight: 600; margin: 0.2rem 0.35rem 0.2rem 0; }
    button:hover, button:focus-visible { outline: 2px solid var(--accent); background: #263954; }
    input[type="text"] { background: #080c13; color: var(--fg); border: 1px solid #334866; border-radius: 6px; padding: 0.45rem 0.65rem; font-size: 0.88rem; width: 100%; margin-bottom: 0.45rem; }
    input[type="text"]:focus-visible { outline: 2px solid var(--accent); }
    .meta { color: var(--muted); font-size: 0.82rem; }
    pre { background: #080c13; padding: 0.75rem; border-radius: 6px; overflow-x: auto; font-size: 0.78rem; max-height: 240px; }
    .console-grid { display: grid; gap: 0.45rem; margin-top: 0.5rem; }
  </style>
</head>
<body>
  <header role="banner">
    <div>
      <h1>ISR Studio — Heard · Known · Said</h1>
      <div class="meta">Daemon: <code id="isrd-url">${safeUrl}</code></div>
    </div>
    <div class="kpis" role="status" aria-live="polite">
      <span class="pill" id="sse-badge">SSE: connecting</span>
      <span class="pill" id="kpi-seq">Tape seq: —</span>
      <span class="pill" id="kpi-tools">Tools: —</span>
      <span class="pill" id="kpi-private">Mode: normal</span>
      <button type="button" id="btn-refresh">Refresh (R)</button>
      <button type="button" id="btn-private">Toggle Private (P)</button>
    </div>
  </header>
  <main role="main">
    <section aria-labelledby="turns-heading">
      <h2 id="turns-heading">6-Lane Causal Turn Timeline (ASR · State · Thought · Tools · TTS · Meta)</h2>
      <div id="turns-list" role="region" aria-live="polite">Connecting to isrd...</div>
    </section>
    <div style="display:flex;flex-direction:column;gap:1rem;">
      <section aria-labelledby="arena-heading">
        <h2 id="arena-heading">Blind A/B Human Calibration Arena</h2>
        <p class="meta">Hotkeys: <strong>A</strong> / <strong>B</strong> / <strong>T</strong> (tie) / <strong>N</strong> (neither) — persists <code>human.label</code> directly to the hash-chained Tape.</p>
        <div role="group" aria-label="Blind A/B voting">
          <button type="button" data-vote="A">Choose A (A)</button>
          <button type="button" data-vote="B">Choose B (B)</button>
          <button type="button" data-vote="tie">Tie (T)</button>
          <button type="button" data-vote="neither">Neither (N)</button>
        </div>
      </section>
      <section aria-labelledby="console-heading">
        <h2 id="console-heading">Interactive Live Test Console</h2>
        <form id="say-form" class="console-grid" aria-label="Speak or inject state">
          <label for="say-input" class="meta">Speak via <code>isr_say</code> or inject World State (<code>path=value</code>):</label>
          <input id="say-input" type="text" aria-label="Text to speak or path=value state update" />
          <div>
            <button type="submit" id="btn-say">Speak (isr_say)</button>
            <button type="button" id="btn-state-demo">Push Demo State (xbabe2)</button>
          </div>
        </form>
      </section>
      <section aria-labelledby="state-heading">
        <h2 id="state-heading">Live World State (Known Lane)</h2>
        <pre id="state-json">{}</pre>
      </section>
    </div>
  </main>
  <script type="module">
    const ISRD = ${JSON.stringify(safeUrl)};
    async function callIsr(name, args = {}) {
      const r = await fetch(ISRD + "/mcp", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", id: Date.now(), method: "tools/call", params: { name, arguments: args } })
      });
      const j = await r.json();
      return j.result?.structuredContent;
    }
    let selectedTurnId = null;
    let privateMode = false;

    function makeSpan(cls, text) {
      const el = document.createElement("span");
      el.className = cls;
      el.textContent = text;
      return el;
    }

    function makeLaneRow(laneCls, laneLabel, text, extraNode) {
      const row = document.createElement("div");
      row.className = "turn-row";
      row.append(makeSpan("lane " + laneCls, laneLabel), document.createTextNode(" " + String(text ?? "")));
      if (extraNode) {
        row.append(document.createTextNode(" "), extraNode);
      }
      return row;
    }

    async function refresh() {
      try {
        const [turns, state, health] = await Promise.all([
          callIsr("isr_conversation_recent", { limit: 25 }),
          callIsr("isr_state_get", {}),
          callIsr("isr_health_get", {})
        ]);
        if (health) {
          privateMode = Boolean(health.private_mode);
          document.getElementById("kpi-seq").textContent = "Tape seq: " + String(health.tape_head_seq ?? 0);
          document.getElementById("kpi-tools").textContent = "Tools: " + String(health.registered_tools ?? 0);
          document.getElementById("kpi-private").textContent = privateMode ? "Mode: PRIVATE" : "Mode: normal";
        }
        document.getElementById("state-json").textContent = JSON.stringify(state ?? {}, null, 2);
        const list = document.getElementById("turns-list");
        if (!Array.isArray(turns) || turns.length === 0) {
          list.textContent = "No turns recorded on The Tape yet. Speak in isr tui or use the Live Test Console.";
          return;
        }
        selectedTurnId = turns[0].turn_id;
        const nodes = turns.map((t) => {
          const art = document.createElement("article");
          art.className = "turn";
          const commitNode = t.asr_commit && t.asr_commit !== t.asr_live_raw
            ? makeSpan("meta", "(commit: " + String(t.asr_commit) + ")")
            : null;
          art.append(makeLaneRow("lane-heard", "Heard", t.asr_live_raw, commitNode));
          if (t.state_digest_preview) {
            art.append(makeLaneRow("lane-known", "Known", t.state_digest_preview, null));
          }
          if (t.model_id) {
            const blobNode = t.prompt_blob_sha256
              ? makeSpan("meta", "prompt=" + String(t.prompt_blob_sha256).slice(0, 10))
              : null;
            art.append(makeLaneRow("lane-thought", "Thought", t.model_id, blobNode));
          }
          if (Array.isArray(t.tool_calls) && t.tool_calls.length > 0) {
            const summary = t.tool_calls
              .map((c) => String(c.tool_name) + (c.ok === false ? " [ERR]" : " [OK]"))
              .join(" · ");
            art.append(makeLaneRow("lane-did", "Did", summary, null));
          }
          const unspokenNode = t.unspoken_text ? makeSpan("unspoken", String(t.unspoken_text)) : null;
          art.append(makeLaneRow("lane-said", "Said", t.spoken_text, unspokenNode));
          if (Array.isArray(t.signals) && t.signals.length > 0) {
            const sigRow = document.createElement("div");
            sigRow.className = "turn-row";
            for (const s of t.signals) {
              sigRow.append(makeSpan("chip", String(s)));
            }
            art.append(sigRow);
          }
          const metaRow = document.createElement("div");
          metaRow.className = "meta";
          const metaText = " turn=" + String(t.turn_id) +
            " outcome=" + String(t.outcome ?? "open") +
            (t.human_decision ? " label=" + String(t.human_decision) : "");
          metaRow.append(makeSpan("lane lane-meta", "Meta"), document.createTextNode(metaText));
          art.append(metaRow);
          return art;
        });
        list.replaceChildren(...nodes);
      } catch (e) {
        document.getElementById("turns-list").textContent = "Waiting for isrd / isr tui at " + ISRD + " (" + String(e) + ")";
      }
    }

    async function vote(choice) {
      if (!selectedTurnId) return;
      await callIsr("isr_feedback_record", { turn_id: selectedTurnId, decision: "calibrated", blind_pair_choice: choice });
      await refresh();
    }

    // Live SSE Tape subscription (GET /events) for real-time updates as you speak.
    function connectSse() {
      const badge = document.getElementById("sse-badge");
      try {
        const es = new EventSource(ISRD + "/events");
        es.onopen = () => { badge.textContent = "SSE: live"; badge.classList.add("pill-live"); };
        es.onmessage = () => { void refresh(); };
        es.onerror = () => { badge.textContent = "SSE: reconnecting"; badge.classList.remove("pill-live"); };
      } catch {
        badge.textContent = "SSE: polling";
      }
    }

    document.getElementById("btn-refresh").addEventListener("click", refresh);
    document.getElementById("btn-private").addEventListener("click", async () => {
      await callIsr("isr_private_mode", { enabled: !privateMode });
      await refresh();
    });
    document.getElementById("say-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const inp = document.getElementById("say-input");
      const text = inp.value.trim();
      if (!text) return;
      await callIsr("isr_say", { text });
      inp.value = "";
      await refresh();
    });
    document.getElementById("btn-state-demo").addEventListener("click", async () => {
      await callIsr("isr_state_put", {
        path: "fleet/xbabe2/run",
        value: { run_id: "R7", completed: 512, total: 600, phase: "running" }
      });
      await refresh();
    });
    document.querySelectorAll("[data-vote]").forEach((btn) => {
      btn.addEventListener("click", () => vote(btn.getAttribute("data-vote")));
    });
    window.addEventListener("keydown", (ev) => {
      if (document.activeElement && document.activeElement.tagName === "INPUT") return;
      const k = ev.key.toLowerCase();
      if (k === "r") void refresh();
      if (k === "p") { void callIsr("isr_private_mode", { enabled: !privateMode }).then(refresh); }
      if (k === "a") void vote("A");
      if (k === "b") void vote("B");
      if (k === "t") void vote("tie");
      if (k === "n") void vote("neither");
    });

    connectSse();
    void refresh();
  </script>
</body>
</html>`;
}

export function createStudioServer(options: StudioOptions = {}): http.Server {
  const isrdUrl = options.isrdUrl ?? "http://127.0.0.1:18910";
  const html = renderStudioHtml(isrdUrl);

  return http.createServer((req, res) => {
    if (req.url === "/health") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, isrdUrl }));
      return;
    }
    res.writeHead(200, {
      "Content-Type": "text/html; charset=utf-8",
      "X-Content-Type-Options": "nosniff"
    });
    res.end(html);
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const port = Number(process.env["ISR_STUDIO_PORT"] ?? "18911");
  const isrdUrl = process.env["ISR_DAEMON_URL"] ?? "http://127.0.0.1:18910";
  const srv = createStudioServer({ port, isrdUrl });
  srv.listen(port, "127.0.0.1", () => {
    console.error(`[isr-studio] serving cockpit at http://127.0.0.1:${port} -> ${isrdUrl}`);
  });
}
