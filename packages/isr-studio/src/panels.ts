/** Server-rendered owner panel. Document contents arrive only after unlock. */
export const editorPanel = `
<section id="editor" aria-labelledby="editor-title" translate="no" spellcheck="false">
  <h2 id="editor-title">Personality and mission</h2>
  <div id="credentials">
    <label for="owner-key">Owner token</label>
    <input id="owner-key" type="password" autocomplete="off" maxlength="256" />
    <button id="unlock">Unlock</button>
  </div>
  <div id="editor-session" hidden>
    <div class="theme-row">
      <button id="lock">Lock</button><button id="reload">Refresh draft</button>
      <span id="version" class="pill"></span>
    </div>
    <div id="held" hidden>
      Unsent idea from a previous revision. Copy it manually if it still applies.
      <pre id="unsent"></pre><button id="clear-held">Clear unsent idea</button>
    </div>
    <fieldset id="actions">
      <legend id="document"></legend>
      <div id="start">
        <button data-edit="edit personality">Edit personality</button>
        <button data-edit="edit mission">Edit mission</button>
        <button data-edit="restore previous">Restore previous profile</button>
      </div>
      <div id="draft" hidden>
        <div class="compare">
          <div>Current<pre id="current"></pre></div>
          <div>Proposed additions<pre id="additions"></pre></div>
        </div>
        <div id="ideas">
          <label for="idea">One idea at a time</label>
          <input type="text" id="idea" autocomplete="off" autocorrect="off" spellcheck="false" maxlength="16383" />
          <button id="append">Add idea</button>
          <button data-edit="undo sentence">Undo last idea</button>
        </div>
        <button data-edit="review changes">Review changes</button>
        <span id="review">
          <button data-edit="try it">Try it</button>
          <button data-edit="keep editing">Keep editing</button>
          <button id="save" disabled data-edit="save">Save changes</button>
        </span>
        <button data-edit="discard">Discard draft</button>
      </div>
    </fieldset>
  </div>
  <p id="impact" role="status">Set ISR_EDITOR_TOKEN on the local runtime to enable editing.</p>
</section>`;

interface EditorView {
  revision: string;
  document: string | null;
  current: string;
  additions: string;
  review: boolean;
  reply: string | null;
}

/** Self-contained browser entry point. Never interpolate secrets into the shell. */
export function mountEditor(): () => void {
  const el = (id: string) => document.getElementById(id)!;
  const key = el("owner-key") as HTMLInputElement;
  const idea = el("idea") as HTMLInputElement;
  const actions = el("actions") as HTMLFieldSetElement;
  const status = el("impact");
  const save = el("save") as HTMLButtonElement;
  let token = "";
  let revision = "";
  let pending: AbortController | undefined;
  let stale = false;

  function lock(message: string) {
    pending?.abort();
    pending = undefined;
    token = revision = key.value = idea.value = "";
    stale = false;
    save.disabled = el("held").hidden = true;
    el("unsent").textContent = "";
    for (const name of ["document", "version", "current", "additions"]) el(name).textContent = "";
    el("credentials").hidden = false;
    el("editor-session").hidden = true;
    status.textContent = message;
  }

  function render(view: EditorView, command?: string) {
    // A review made on another surface cannot silently enable local Save.
    save.disabled = !view.review || !(command === "review changes" || (command === "try it" && !save.disabled));
    if (view.revision !== revision && idea.value) {
      el("unsent").textContent = idea.value;
      el("held").hidden = false;
      idea.value = "";
    }
    revision = view.revision;
    stale = actions.disabled = false;
    el("credentials").hidden = true;
    el("editor-session").hidden = false;
    el("document").textContent = view.document ?? "Choose a document";
    el("version").textContent = "Revision " + revision.slice(0, 8);
    el("start").hidden = !!view.document;
    el("draft").hidden = !view.document;
    el("current").textContent = view.current || "Empty";
    el("additions").textContent = view.additions || "No additions yet";
    el("ideas").hidden = view.review;
    el("review").hidden = !view.review;
    status.textContent = view.reply ?? (view.review ? "Review open. Review changes again to see their impact." : "In sync with the local runtime.");
  }

  function decodeView(value: unknown): EditorView {
    if (!value || typeof value !== "object"
      || !("revision" in value) || typeof value.revision !== "string" || !value.revision || value.revision.length > 256
      || !("document" in value) || (value.document !== null && value.document !== "personality.md" && value.document !== "mission.md")
      || !("current" in value) || typeof value.current !== "string"
      || !("additions" in value) || typeof value.additions !== "string"
      || !("review" in value) || typeof value.review !== "boolean"
      || (value.review && value.document === null)) throw new Error("Invalid editor state");
    const reply = "reply" in value ? value.reply : null;
    if (reply !== null && typeof reply !== "string") throw new Error("Invalid editor reply");
    return { revision: value.revision, document: value.document, current: value.current,
      additions: value.additions, review: value.review, reply };
  }

  async function request(text?: string, poll = false) {
    if (!token || (stale && text) || (text === "save" && save.disabled)) return;
    if (pending) {
      if (poll || actions.disabled) return;
      pending.abort();
    }
    const controller = pending = new AbortController();
    if (!poll) actions.disabled = true;
    try {
      const response = await fetch("/owner/editor", {
        method: text ? "POST" : "GET",
        headers: { Authorization: "Bearer " + token, "Content-Type": "application/json", "X-ISR-Editor": "1" },
        ...(text ? { body: JSON.stringify({ revision, text }) } : {}),
        redirect: "error", credentials: "omit", cache: "no-store", signal: controller.signal
      });
      if (controller.signal.aborted) return;
      if (response.status === 409 && text) {
        stale = true;
        status.textContent = "Edit declined or revision changed. Refresh the draft before proceeding.";
        return;
      }
      if (!response.ok) return lock("Editor locked. Check the owner token and runtime privacy settings.");
      const view = decodeView(await response.json());
      if (controller.signal.aborted || (poll && (stale || revision === view.revision))) return;
      if (poll && idea.value) {
        stale = actions.disabled = true;
        status.textContent = "Draft changed elsewhere. Refresh and review your unsent idea.";
        return;
      }
      if (text && !el("ideas").hidden && idea.value.trim() === text) idea.value = "";
      render(view, text);
    } catch {
      if (!controller.signal.aborted) lock("Connection interrupted. Unlock to check the latest revision before retrying.");
    } finally {
      if (pending === controller) pending = undefined;
    }
  }
  el("unlock").onclick = () => {
    if (pending) return;
    token = key.value;
    key.value = "";
    void request();
  };
  el("clear-held").onclick = () => {
    el("unsent").textContent = "";
    el("held").hidden = true;
  };
  el("lock").onclick = () => lock("Locked.");
  window.addEventListener("pagehide", () => lock("Locked."));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && token) lock("Editor locked while the tab was hidden.");
  });
  el("reload").onclick = () => void request();
  el("append").onclick = () => {
    const text = idea.value.trim();
    if (!text || /^(save( changes)?|discard|restore previous|undo .+|cancel|review changes|finish editing|differences|read changes|keep editing|try it)[.!?]*$/i.test(text)) {
      status.textContent = "Enter an idea. Use the buttons for editor commands.";
      return;
    }
    void request(text);
  };
  actions.querySelectorAll<HTMLButtonElement>("[data-edit]").forEach((button) => {
    button.onclick = () => {
      const text = button.dataset.edit!;
      if (idea.value) {
        status.textContent = "Add or clear your unsent idea first.";
        return;
      }
      if (["restore previous", "discard", "save"].includes(text) && !window.confirm(button.textContent + "?")) return;
      void request(text);
    };
  });
  window.setInterval(() => {
    if (revision && !document.hidden) void request(undefined, true);
  }, 1000);
  return () => lock("Editor locked for private mode.");
}
