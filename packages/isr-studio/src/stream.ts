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

export class SurfacePanelStore {
  private readonly panels = new Map<string, SurfacePanel>();

  apply(ev: SurfaceUiEvent): SurfacePanel | null {
    switch (ev.event) {
      case "panel_open":
        this.panels.set(ev.panel.panel_id, ev.panel);
        return ev.panel;
      case "panel_patch": {
        const existing = this.panels.get(ev.panel_id);
        if (existing && existing.revision === ev.revision) {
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
    try {
      const parsed = JSON.parse(msg.data) as SurfaceUiEvent;
      store.apply(parsed);
      onUpdate(store.list());
    } catch {
      // Ignore malformed keepalive frames.
    }
  };
  return { close: () => es.close() };
}
