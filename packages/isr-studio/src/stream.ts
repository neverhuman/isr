/**
 * Incremental `/ui/events` SSE consumer for `isr.surface/v1` panels (N2 / U5.4).
 * Applies `panel_open`, `panel_patch`, and `panel_close` events without full-page refresh.
 */
import type { SurfacePanel } from "@isr/contracts";

export type SurfaceUiEvent =
  | { readonly event: "panel_open"; readonly panel: SurfacePanel }
  | {
      readonly event: "panel_patch";
      readonly panel_id: string;
      readonly revision: string;
      readonly panel: SurfacePanel;
    }
  | { readonly event: "panel_close"; readonly panel_id: string };

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function validPanel(value: unknown): value is SurfacePanel {
  if (!record(value) || value.schema !== "isr.surface/v1") return false;
  return typeof value.panel_id === "string" && value.panel_id.length > 0 &&
    typeof value.revision === "string" && value.revision.length > 0 &&
    typeof value.kind === "string" && typeof value.title === "string" &&
    typeof value.phase === "string" && typeof value.checks_status === "string" &&
    Number.isSafeInteger(value.token_delta) &&
    Array.isArray(value.badges) && value.badges.every(item => typeof item === "string") &&
    Array.isArray(value.regions) && value.regions.every(record) &&
    Array.isArray(value.actions) && value.actions.every((a: unknown) =>
      record(a) && typeof a.id === "string" && typeof a.label === "string" &&
      typeof a.tool === "string" && record(a.args) && typeof a.enabled === "boolean" &&
      typeof a.destructive === "boolean" && (a.key === undefined || typeof a.key === "string") &&
      (a.say === undefined || typeof a.say === "string"));
}

export function decodeUiEvent(data: string): SurfaceUiEvent | null {
  let input: unknown;
  try {
    input = JSON.parse(data);
  } catch {
    return null;
  }
  if (!record(input)) return null;
  if (input.event === "panel_close" && typeof input.panel_id === "string" && input.panel_id) {
    return { event: "panel_close", panel_id: input.panel_id };
  }
  const panel = input.panel;
  if (!validPanel(panel)) return null;
  if (input.event === "panel_open") return { event: "panel_open", panel };
  if (input.event === "panel_patch" && input.panel_id === panel.panel_id &&
      input.revision === panel.revision) {
    return { event: "panel_patch", panel_id: panel.panel_id, revision: panel.revision, panel };
  }
  return null;
}

export class SurfacePanelStore {
  private readonly panels = new Map<string, SurfacePanel>();

  apply(ev: SurfaceUiEvent): SurfacePanel | null {
    switch (ev.event) {
      case "panel_open":
        this.panels.set(ev.panel.panel_id, ev.panel);
        return ev.panel;
      case "panel_patch": {
        const existing = this.panels.get(ev.panel_id);
        if (!existing) return null;
        if (existing.revision === ev.revision) {
          return existing;
        }
        this.panels.set(ev.panel_id, ev.panel);
        return ev.panel;
      }
      case "panel_close":
        this.panels.delete(ev.panel_id);
        return null;
    }
  }

  clear(): void {
    this.panels.clear();
  }

  get(panelId: string): SurfacePanel | undefined {
    return this.panels.get(panelId);
  }

  list(): readonly SurfacePanel[] {
    return [...this.panels.values()];
  }
}

export function connectUiEventStream(
  url: string,
  store: SurfacePanelStore,
  onUpdate: (panels: readonly SurfacePanel[]) => void,
): { close: () => void } {
  const es = new EventSource(url);
  es.onmessage = (msg: MessageEvent<string>) => {
    const event = decodeUiEvent(msg.data);
    if (!event) return;
    store.apply(event);
    onUpdate(store.list());
  };
  const reset = () => {
    store.clear();
    onUpdate([]);
  };
  es.onerror = reset;
  return { close: () => { es.close(); reset(); } };
}

/** Only show the public daemon status. The owner editor has a separate unlock flow. */
export function mountHubStatus(container: Pick<HTMLElement, "textContent" | "hidden">): () => void {
  const stream = connectUiEventStream("/ui/events", new SurfacePanelStore(), panels => {
    const status = panels.find(p => p.panel_id === "hub_status" && p.kind === "status");
    container.textContent = status ? [status.title, status.phase, ...status.badges].join(" · ") : "";
    container.hidden = !status;
  });
  return () => stream.close();
}
