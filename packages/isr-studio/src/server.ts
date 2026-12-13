import { proxyEditor } from "./editor.js";
import { editorPanel, mountEditor } from "./panels.js";
import http from "node:http";
import https from "node:https";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

export interface StudioOptions {
  readonly port?: number;
  readonly isrdUrl?: string;
}

/**
 * Render the accessible, OKLCH Light/Dark theme-synchronized ISR Studio v2 cockpit (HLT-013/014).
 * Connects live to `isrd` / `isr tui` via Streamable HTTP (`POST /mcp`) + SSE (`GET /events`).
 */
export function renderStudioHtml(isrdUrl: string): string {
  const safeUrl = /^(?:https?):\/\/[a-zA-Z0-9.:[\]-]+$/.test(isrdUrl) ? isrdUrl : "http://127.0.0.1:18910";
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ISR Studio v2.0 — J.A.R.V.I.S. Main Hub</title>
  <style>
    :root {
      --isr-bg: #0b0f17;
      --isr-panel: #131a26;
      --isr-border: #25334a;
      --isr-fg: #e6edf7;
      --isr-dim: #97aac4;
      --isr-accent: #38bdf8;
      --isr-user: #60a5fa;
      --isr-assistant: #34d399;
      --isr-teacher: #c084fc;
      --isr-ok: #34d399;
      --isr-warn: #fbbf24;
      --isr-danger: #f87171;
      --isr-ind-private: #f59e0b;
    }
    #editor { grid-column: 1 / -1; min-width: 0; }
    #actions { border: 1px solid var(--isr-border); min-width: 0; }
    #editor pre { white-space: pre-wrap; overflow-wrap: anywhere; }
    #editor button { margin: 0.2rem 0; }
    #additions { color: var(--isr-ok); }
    .compare { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(21rem, 100%), 1fr)); gap: 1rem; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--isr-bg); color: var(--isr-fg); line-height: 1.5; transition: background 150ms ease, color 150ms ease; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.75rem; padding: 1rem 1.5rem; border-bottom: 1px solid var(--isr-border); background: var(--isr-panel); }
    .kpis { display: flex; flex-wrap: wrap; gap: 0.45rem; align-items: center; }
    .pill { background: var(--isr-bg); border: 1px solid var(--isr-border); border-radius: 999px; padding: 0.2rem 0.65rem; font-size: 0.78rem; color: var(--isr-fg); }
    .pill-live { border-color: var(--isr-ok); color: var(--isr-ok); }
    .pill-priv { border-color: var(--isr-ind-private); color: var(--isr-ind-private); font-weight: 700; }
    main { display: grid; grid-template-columns: 1.35fr 1fr; gap: 1rem; padding: 1.25rem 1.5rem; max-width: 1560px; margin: 0 auto; }
    @media (max-width: 980px) { main { grid-template-columns: 1fr; } }
    section { background: var(--isr-panel); border: 1px solid var(--isr-border); border-radius: 10px; padding: 1rem 1.25rem; }
    h1, h2 { margin: 0 0 0.65rem; font-weight: 650; }
    h1 { font-size: 1.22rem; }
    h2 { font-size: 0.98rem; }
    .lane { display: inline-block; padding: 0.1rem 0.45rem; border-radius: 4px; font-size: 0.72rem; font-weight: 700; text-transform: uppercase; margin-right: 0.4rem; border: 1px solid var(--isr-border); }
    .lane-heard { color: var(--isr-user); }
    .lane-known { color: var(--isr-ok); }
    .lane-thought { color: var(--isr-teacher); }
    .lane-did { color: var(--isr-warn); }
    .lane-said { color: var(--isr-assistant); }
    .lane-meta { color: var(--isr-dim); }
    .chip { display: inline-block; padding: 0.08rem 0.4rem; border-radius: 4px; font-size: 0.72rem; border: 1px solid var(--isr-warn); color: var(--isr-warn); margin-right: 0.3rem; }
    .turn { border-top: 1px solid var(--isr-border); padding: 0.75rem 0.5rem; cursor: pointer; border-radius: 6px; }
    .turn.selected { outline: 2px solid var(--isr-accent); background: color-mix(in srgb, var(--isr-accent) 10%, transparent); }
    .turn-row { margin: 0.2rem 0; }
    .unspoken { color: var(--isr-danger); text-decoration: line-through; opacity: 0.85; }
    .ab-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; margin: 0.6rem 0; }
    .ab-card { background: var(--isr-bg); border: 1px solid var(--isr-border); border-radius: 8px; padding: 0.65rem; font-size: 0.86rem; }
    .theme-row { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-bottom: 0.5rem; }
    button { background: var(--isr-bg); color: var(--isr-fg); border: 1px solid var(--isr-border); border-radius: 6px; padding: 0.4rem 0.75rem; cursor: pointer; font-weight: 600; font-size: 0.82rem; }
    button:hover, button:focus-visible { outline: 2px solid var(--isr-accent); border-color: var(--isr-accent); }
    input[type="text"], textarea { background: var(--isr-bg); color: var(--isr-fg); border: 1px solid var(--isr-border); border-radius: 6px; padding: 0.45rem 0.65rem; font-size: 0.88rem; width: 100%; margin-bottom: 0.45rem; }
    input[type="text"]:focus-visible, textarea:focus-visible { outline: 2px solid var(--isr-accent); }
    .meta { color: var(--isr-dim); font-size: 0.82rem; }
    pre { background: var(--isr-bg); padding: 0.75rem; border-radius: 6px; border: 1px solid var(--isr-border); overflow-x: auto; font-size: 0.78rem; max-height: 220px; }
    .console-grid { display: grid; gap: 0.45rem; margin-top: 0.5rem; }
    .list-item { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; padding: 0.4rem 0; border-top: 1px solid var(--isr-border); font-size: 0.84rem; }
  </style>
</head>
<body>
  <header role="banner">
    <div>
      <h1>ISR Studio v2.0 — Heard · Known · Said</h1>
      <div class="meta">Daemon: <code id="isrd-url">${safeUrl}</code> · <span id="theme-contrast">OKLCH WCAG</span></div>
    </div>
    <div class="kpis" role="status" aria-live="polite">
      <span class="pill" id="sse-badge">SSE: connecting</span>
      <span class="pill" id="kpi-seq">Tape seq: —</span>
      <span class="pill" id="kpi-tools">Tools: —</span>
      <span class="pill" id="kpi-theme">Theme: obsidian</span>
      <span class="pill" id="kpi-private">Mode: normal</span>
      <button type="button" id="btn-undo">Undo (U)</button>
      <button type="button" id="btn-refresh">Refresh (R)</button>
      <button type="button" id="btn-private">Enable Private (P)</button>
    </div>
  </header>
  <main role="main">
    ${editorPanel}
    <section id="surface-panels" aria-label="Active surface panels" aria-live="polite" hidden></section>
    <section aria-labelledby="turns-heading">
      <h2 id="turns-heading">6-Lane Causal Turn Timeline (Click a turn to inspect / calibrate)</h2>
      <div id="turns-list" role="region" aria-live="polite">Connecting to isrd...</div>
    </section>
    <div style="display:flex;flex-direction:column;gap:1rem;">
      <section aria-labelledby="theme-heading">
        <h2 id="theme-heading">Live OKLCH Theme Lab (Light · Dark · Auto · WCAG Solver)</h2>
        <div class="theme-row" role="group" aria-label="Theme polarity">
          <button type="button" data-theme-mode="light">Light Mode</button>
          <button type="button" data-theme-mode="dark">Dark Mode</button>
          <button type="button" data-theme-mode="auto">Auto</button>
          <button type="button" data-theme-tweak="warmer">Warmer</button>
          <button type="button" data-theme-tweak="cooler">Cooler</button>
          <button type="button" data-theme-tweak="dim">Fix Grey Text</button>
          <button type="button" data-theme-tweak="cvd">Colorblind Safe</button>
        </div>
        <div class="theme-row" role="group" aria-label="Theme presets">
          <button type="button" data-preset="obsidian">Obsidian</button>
          <button type="button" data-preset="paper">Paper</button>
          <button type="button" data-preset="ember">Ember</button>
          <button type="button" data-preset="solar">Solar</button>
          <button type="button" data-preset="phosphor">Phosphor</button>
          <button type="button" data-preset="nord">Nord</button>
          <button type="button" data-preset="slate-light">Slate Light</button>
          <button type="button" data-preset="oled">OLED</button>
        </div>
        <div class="meta" id="theme-explain">Solving OKLCH contrast floors...</div>
      </section>
      <section aria-labelledby="arena-heading">
        <h2 id="arena-heading">Blind A/B Human Calibration Arena</h2>
        <p class="meta">Hotkeys: <strong>A</strong> / <strong>B</strong> / <strong>T</strong> (tie) / <strong>N</strong> (neither) — persists <code>human.label</code> directly to the hash-chained Tape.</p>
        <div class="ab-grid">
          <div class="ab-card"><strong>Candidate A (Live Spoken)</strong><div id="cand-a" class="meta">Select a turn</div></div>
          <div class="ab-card"><strong>Candidate B (Rewrite / Edit)</strong><textarea id="cand-b" rows="2" placeholder="Optional tighter spoken rewrite..."></textarea></div>
        </div>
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
          <label for="say-input" class="meta">Enter text to speak, <code>path=value</code> for World State, <code>/do &lt;reflex&gt;</code>, <code>/theme &lt;preset&gt;</code>, or <code>/undo</code>:</label>
          <input id="say-input" type="text" aria-label="Text to speak or path=value state update" placeholder="Try: light mode | /do undo that | fleet/gpu/temp=74 | Hello Jarvis" />
          <div>
            <button type="submit" id="btn-say">Dispatch</button>
          </div>
        </form>
        <div class="meta" id="console-status"></div>
      </section>
      <section aria-labelledby="approvals-heading">
        <h2 id="approvals-heading">Pending Approvals &amp; Memory Promotion</h2>
        <div id="approvals-list" class="meta">No pending approvals.</div>
        <div id="memory-list" class="meta" style="margin-top:0.5rem;">No memory items yet.</div>
      </section>
      <section aria-labelledby="state-heading">
        <h2 id="state-heading">Live World State (Known Lane)</h2>
        <pre id="state-json">{}</pre>
      </section>
    </div>
  </main>
  <script type="module">
    import { mountHubStatus } from "/ui/stream.js";
    const container = document.getElementById("surface-panels");
    if (container && typeof EventSource === "function") {
      let stop = mountHubStatus(container);
      window.addEventListener("pagehide", () => stop());
      window.addEventListener("pageshow", event => {
        if (event.persisted) stop = mountHubStatus(container);
      });
    }
  </script>
  <script type="module">
    const lockEditor = (${mountEditor.toString()})();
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
    let cachedTurns = [];
    let refreshTimer = null;

    function applySolvedTheme(themeResp) {
      if (!themeResp || !themeResp.css_vars) return;
      const root = document.documentElement;
      for (const [k, v] of Object.entries(themeResp.css_vars)) {
        root.style.setProperty(k, String(v));
      }
      const solved = themeResp.solved;
      if (solved && solved.seed && solved.report) {
        document.getElementById("kpi-theme").textContent = "Theme: " + solved.seed.preset + " (" + solved.resolved_polarity + ")";
        document.getElementById("theme-contrast").textContent =
          "WCAG FG " + Number(solved.report.fg_on_panel_contrast).toFixed(1) + ":1 · DIM " + Number(solved.report.dim_on_panel_contrast).toFixed(1) + ":1";
      }
      if (themeResp.explanation) {
        document.getElementById("theme-explain").textContent = String(themeResp.explanation);
      }
    }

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
      if (extraNode) row.append(document.createTextNode(" "), extraNode);
      return row;
    }

    function syncArena() {
      const cur = cachedTurns.find((t) => t.turn_id === selectedTurnId) ?? cachedTurns[0];
      const a = document.getElementById("cand-a");
      if (!cur) {
        a.textContent = "Select a turn";
        return;
      }
      selectedTurnId = cur.turn_id;
      a.textContent = cur.spoken_text || "(no spoken text)";
    }

    async function refresh() {
      try {
        const [turns, state, health, theme, approvals, memories] = await Promise.all([
          callIsr("isr_conversation_recent", { limit: 25 }),
          callIsr("isr_state_get", {}),
          callIsr("isr_health_get", {}),
          callIsr("isr_theme_get", {}),
          callIsr("isr_approvals_list", {}),
          callIsr("isr_memory_list", {})
        ]);
        applySolvedTheme(theme);
        if (health) {
          privateMode = Boolean(health.private_mode);
          if (privateMode) lockEditor();
          document.getElementById("btn-private").disabled = privateMode;
          document.getElementById("kpi-seq").textContent = "Tape seq: " + String(health.tape_head_seq ?? 0);
          document.getElementById("kpi-tools").textContent = "Tools: " + String(health.registered_tools ?? 0);
          const privEl = document.getElementById("kpi-private");
          privEl.textContent = privateMode ? "Mode: PRIVATE" : (health.safety_read_only ? "Mode: READ-ONLY" : "Mode: normal");
          privEl.classList.toggle("pill-priv", privateMode || Boolean(health.safety_read_only));
        }
        document.getElementById("state-json").textContent = JSON.stringify(state ?? {}, null, 2);

        // Render Approvals
        const apprEl = document.getElementById("approvals-list");
        if (Array.isArray(approvals) && approvals.length > 0) {
          apprEl.replaceChildren(...approvals.map((a) => {
            const row = document.createElement("div");
            row.className = "list-item";
            const info = document.createElement("span");
            info.textContent = String(a.tool_name) + " — " + String(a.reason);
            const btns = document.createElement("span");
            const okBtn = document.createElement("button");
            okBtn.type = "button";
            okBtn.textContent = "Approve";
            okBtn.addEventListener("click", async () => { await callIsr("isr_approval_resolve", { id: a.id, approve: true }); void refresh(); });
            const noBtn = document.createElement("button");
            noBtn.type = "button";
            noBtn.textContent = "Deny";
            noBtn.addEventListener("click", async () => { await callIsr("isr_approval_resolve", { id: a.id, approve: false }); void refresh(); });
            btns.append(okBtn, noBtn);
            row.append(info, btns);
            return row;
          }));
        } else {
          apprEl.textContent = "No pending approvals.";
        }

        // Render Memory Promotion Queue
        const memEl = document.getElementById("memory-list");
        if (Array.isArray(memories) && memories.length > 0) {
          memEl.replaceChildren(...memories.slice(0, 8).map((m) => {
            const row = document.createElement("div");
            row.className = "list-item";
            const info = document.createElement("span");
            info.textContent = "[" + String(m.state) + "] " + String(m.text);
            const btns = document.createElement("span");
            if (m.state !== "promoted") {
              const pBtn = document.createElement("button");
              pBtn.type = "button";
              pBtn.textContent = "Promote";
              pBtn.addEventListener("click", async () => { await callIsr("isr_memory_promote", { id: m.id }); void refresh(); });
              btns.append(pBtn);
            }
            if (m.state !== "quarantined") {
              const qBtn = document.createElement("button");
              qBtn.type = "button";
              qBtn.textContent = "Quarantine";
              qBtn.addEventListener("click", async () => { await callIsr("isr_memory_quarantine", { id: m.id }); void refresh(); });
              btns.append(qBtn);
            }
            row.append(info, btns);
            return row;
          }));
        } else {
          memEl.textContent = "No memory items yet.";
        }

        const list = document.getElementById("turns-list");
        if (!Array.isArray(turns) || turns.length === 0) {
          cachedTurns = [];
          list.textContent = "No turns recorded on The Tape yet. Speak in isr tui or use the Live Test Console.";
          syncArena();
          return;
        }
        cachedTurns = turns;
        if (!selectedTurnId || !turns.some((t) => t.turn_id === selectedTurnId)) {
          selectedTurnId = turns[0].turn_id;
        }
        syncArena();

        const nodes = turns.map((t) => {
          const art = document.createElement("article");
          art.className = "turn" + (t.turn_id === selectedTurnId ? " selected" : "");
          art.addEventListener("click", () => {
            selectedTurnId = t.turn_id;
            syncArena();
            list.querySelectorAll(".turn").forEach((el) => el.classList.remove("selected"));
            art.classList.add("selected");
          });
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
            for (const s of t.signals) sigRow.append(makeSpan("chip", String(s)));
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

    function scheduleRefresh() {
      if (refreshTimer !== null) return;
      refreshTimer = setTimeout(() => {
        refreshTimer = null;
        void refresh();
      }, 250);
    }

    async function vote(choice) {
      if (!selectedTurnId) return;
      const editedText = document.getElementById("cand-b").value.trim();
      const args = { turn_id: selectedTurnId, decision: "calibrated", blind_pair_choice: choice };
      if (editedText.length > 0) args.edited_text = editedText;
      await callIsr("isr_feedback_record", args);
      await refresh();
    }

    function connectSse() {
      const badge = document.getElementById("sse-badge");
      try {
        const es = new EventSource(ISRD + "/events");
        es.onopen = () => { badge.textContent = "SSE: live"; badge.classList.add("pill-live"); };
        es.onmessage = (ev) => {
          try {
            const parsed = JSON.parse(ev.data);
            if (parsed?.payload?.kind === "ui.change" || parsed?.payload?.kind === "undo.apply") {
              void callIsr("isr_theme_get", {}).then(applySolvedTheme);
            }
          } catch {}
          scheduleRefresh();
        };
        es.onerror = () => { badge.textContent = "SSE: reconnecting"; badge.classList.remove("pill-live"); };
      } catch {
        badge.textContent = "SSE: polling";
      }
    }

    document.getElementById("btn-refresh").addEventListener("click", refresh);
    document.getElementById("btn-undo").addEventListener("click", async () => {
      await callIsr("isr_undo", {});
      await refresh();
    });
    document.getElementById("btn-private").addEventListener("click", async () => {
      lockEditor();
      await callIsr("isr_private_mode", { enabled: true });
      await refresh();
    });
    document.querySelectorAll("[data-theme-mode]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await callIsr("isr_theme_set", { mode: btn.getAttribute("data-theme-mode") });
        await refresh();
      });
    });
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await callIsr("isr_theme_set", { preset: btn.getAttribute("data-preset") });
        await refresh();
      });
    });
    document.querySelectorAll("[data-theme-tweak]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const k = btn.getAttribute("data-theme-tweak");
        const args =
          k === "warmer" ? { warmth_delta: 0.25 } :
          k === "cooler" ? { warmth_delta: -0.25 } :
          k === "dim" ? { dim_boost: true, contrast_delta: 0.15 } :
          { cvd: "deuteranopia" };
        await callIsr("isr_theme_set", args);
        await refresh();
      });
    });
    document.getElementById("say-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const inp = document.getElementById("say-input");
      const status = document.getElementById("console-status");
      const text = inp.value.trim();
      if (!text) return;
      if (text === "/undo") {
        const r = await callIsr("isr_undo", {});
        status.textContent = r?.spoken_summary ?? "Undone.";
      } else if (text.startsWith("/theme ")) {
        const val = text.slice(7).trim();
        const args = (val === "light" || val === "dark" || val === "auto") ? { mode: val } : { preset: val };
        const r = await callIsr("isr_theme_set", args);
        status.textContent = r?.spoken_summary ?? "Theme updated.";
      } else if (text.startsWith("/do ")) {
        const r = await callIsr("isr_do", { utterance: text.slice(4).trim() });
        status.textContent = r?.spoken_summary ?? JSON.stringify(r);
      } else if (text.includes("=") && !text.includes(" ")) {
        const eq = text.indexOf("=");
        const p = text.slice(0, eq).trim();
        const rawV = text.slice(eq + 1).trim();
        let val = rawV;
        try { val = JSON.parse(rawV); } catch {}
        await callIsr("isr_state_put", { path: p, value: val });
        status.textContent = "Updated state " + p;
      } else {
        await callIsr("isr_say", { text });
        status.textContent = "Spoke via isr_say.";
      }
      inp.value = "";
      await refresh();
    });
    document.querySelectorAll("[data-vote]").forEach((btn) => {
      btn.addEventListener("click", () => vote(btn.getAttribute("data-vote")));
    });
    window.addEventListener("keydown", (ev) => {
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      const k = ev.key.toLowerCase();
      if (k === "r") void refresh();
      if (k === "u") { void callIsr("isr_undo", {}).then(refresh); }
      if (k === "p") document.getElementById("btn-private").click();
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
  const target = new URL(options.isrdUrl ?? "http://127.0.0.1:18910");
  if (!["http:", "https:"].includes(target.protocol) || target.username || target.password ||
      target.pathname !== "/" || target.search || target.hash) throw new Error("Expected a daemon origin");
  const isrdUrl = target.origin;
  const html = renderStudioHtml(isrdUrl);
  const streamModule = readFileSync(new URL("./stream.js", import.meta.url));

  return http.createServer((req, res) => {
    res.setHeader("Cache-Control", "no-store");
    res.setHeader("Referrer-Policy", "no-referrer");
    res.setHeader("X-Frame-Options", "DENY");
    if (req.url === "/owner/editor") {
      void proxyEditor(req, res, isrdUrl);
      return;
    }
    if (req.method === "GET" && req.url === "/ui/stream.js") {
      res.writeHead(200, { "Content-Type": "text/javascript; charset=utf-8", "X-Content-Type-Options": "nosniff" });
      res.end(streamModule);
      return;
    }
    if (req.method === "GET" && req.url === "/ui/events") {
      const transport = target.protocol === "https:" ? https : http;
      const upstream = transport.get(isrdUrl + "/ui/events", (upRes) => {
        res.writeHead(upRes.statusCode ?? 200, {
          "Content-Type": "text/event-stream",
          "Cache-Control": "no-store",
        });
        upRes.on("error", () => res.destroy());
        upRes.pipe(res);
      });
      upstream.on("error", () => {
        if (!res.headersSent) res.writeHead(502);
        res.end();
      });
      res.on("close", () => upstream.destroy());
      return;
    }
    if (req.url === "/health") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, version: "2.1.0-rc.1", isrdUrl }));
      return;
    }
    if (req.method !== "GET" || !["/", "/docs/persona", "/docs/mission"].includes(req.url ?? "")) {
      res.writeHead(404).end();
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
