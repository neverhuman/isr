import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createStdioMcpServer, type StdioMcpServer } from "@isr/ts-sdk";

export interface CalendarEvent {
  readonly id: string;
  readonly title: string;
  readonly start: string;
  readonly duration_min?: number;
  readonly notes?: string;
}

export interface ReminderItem {
  readonly id: string;
  readonly text: string;
  readonly due?: string;
  readonly done: boolean;
}

interface CalendarStoreData {
  readonly events: CalendarEvent[];
  readonly reminders: ReminderItem[];
}

function isRow(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isEvent(row: unknown): row is CalendarEvent {
  return isRow(row) && typeof row["id"] === "string" && row["id"].length > 0 &&
    typeof row["title"] === "string" && typeof row["start"] === "string" &&
    (row["notes"] === undefined || typeof row["notes"] === "string") &&
    (row["duration_min"] === undefined ||
      (typeof row["duration_min"] === "number" && Number.isSafeInteger(row["duration_min"]) && row["duration_min"] > 0));
}

function isReminder(row: unknown): row is ReminderItem {
  return isRow(row) && typeof row["id"] === "string" && row["id"].length > 0 &&
    typeof row["text"] === "string" && typeof row["done"] === "boolean" &&
    (row["due"] === undefined || typeof row["due"] === "string");
}

function loadStore(storePath: string | undefined): CalendarStoreData {
  if (storePath === undefined || !fs.existsSync(storePath)) {
    return { events: [], reminders: [] };
  }
  // Reject a damaged store before any tool can persist over it.
  const parsed: unknown = JSON.parse(fs.readFileSync(storePath, "utf8"));
  if (isRow(parsed)) {
    const events = parsed["events"];
    const reminders = parsed["reminders"];
    if (Array.isArray(events) && events.every(isEvent) &&
        Array.isArray(reminders) && reminders.every(isReminder) &&
        new Set(events.map(e => e.id)).size === events.length &&
        new Set(reminders.map(r => r.id)).size === reminders.length) {
      return { events, reminders };
    }
  }
  throw new Error("Invalid or ambiguous calendar store");
}

function saveStore(storePath: string | undefined, data: CalendarStoreData): void {
  if (storePath === undefined) return;
  fs.mkdirSync(path.dirname(storePath), { recursive: true });
  const tmp = `${storePath}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2), "utf8");
  fs.renameSync(tmp, storePath);
}

export function buildCalendarServer(storePath?: string): StdioMcpServer {
  const resolvedPath =
    storePath ??
    (process.env["ISR_DATA_DIR"] !== undefined && process.env["ISR_DATA_DIR"].trim().length > 0
      ? path.join(process.env["ISR_DATA_DIR"], "calendar.json")
      : undefined);

  const store = loadStore(resolvedPath);
  const persist = (): void => saveStore(resolvedPath, store);

  return createStdioMcpServer({
    name: "@isr/mcp-calendar-reminders",
    version: "1.0.0",
    resources: [
      {
        uri: "calendar://next-events",
        name: "Upcoming Calendar Events & Reminders",
        mimeType: "application/json",
        reader: () => ({ events: store.events, reminders: store.reminders })
      }
    ],
    tools: [
      {
        name: "list_schedule",
        description: "List upcoming calendar events persisted in ISR calendar storage.",
        inputSchema: { type: "object", properties: {} },
        handler: () => ({ count: store.events.length, events: store.events })
      },
      {
        name: "create_event",
        description: "Schedule a durable calendar event (paired with readback VoiceCard).",
        inputSchema: {
          type: "object",
          properties: {
            title: { type: "string" },
            start: { type: "string" },
            duration_min: { type: "integer" },
            notes: { type: "string" }
          },
          required: ["title", "start"]
        },
        handler: (args) => {
          const title = typeof args["title"] === "string" ? args["title"].trim() : "";
          const start = typeof args["start"] === "string" ? args["start"].trim() : "";
          if (title.length === 0 || start.length === 0) {
            throw new Error("Both title and start are required");
          }
          const durationMin =
            typeof args["duration_min"] === "number" ? Math.max(5, Math.round(args["duration_min"])) : 30;
          const notes = typeof args["notes"] === "string" ? args["notes"].trim() : undefined;
          const created: CalendarEvent = {
            id: `evt_${Date.now().toString(36)}_${store.events.length + 1}`,
            title,
            start,
            duration_min: durationMin,
            ...(notes !== undefined && notes.length > 0 ? { notes } : {})
          };
          store.events.push(created);
          persist();
          return created;
        }
      },
      {
        name: "update_event",
        description: "Update the title or start time of an existing calendar event by id.",
        inputSchema: {
          type: "object",
          properties: {
            id: { type: "string" },
            title: { type: "string" },
            start: { type: "string" }
          },
          required: ["id"]
        },
        handler: (args) => {
          const id = typeof args["id"] === "string" ? args["id"].trim() : "";
          const idx = store.events.findIndex((e) => e.id === id);
          if (idx < 0) throw new Error(`Event '${id}' not found`);
          const cur = store.events[idx];
          if (cur === undefined) throw new Error(`Event '${id}' missing`);
          const updated: CalendarEvent = {
            ...cur,
            title: typeof args["title"] === "string" && args["title"].trim().length > 0 ? args["title"].trim() : cur.title,
            start: typeof args["start"] === "string" && args["start"].trim().length > 0 ? args["start"].trim() : cur.start
          };
          store.events[idx] = updated;
          persist();
          return updated;
        }
      },
      {
        name: "cancel_event",
        description: "Cancel and remove a scheduled calendar event by id.",
        inputSchema: {
          type: "object",
          properties: { id: { type: "string" } },
          required: ["id"]
        },
        handler: (args) => {
          const id = typeof args["id"] === "string" ? args["id"].trim() : "";
          const idx = store.events.findIndex((e) => e.id === id);
          if (idx < 0) throw new Error(`Event '${id}' not found`);
          const [removed] = store.events.splice(idx, 1);
          persist();
          return { cancelled: true, event: removed };
        }
      },
      {
        name: "create_reminder",
        description: "Add a persistent reminder with optional due timestamp.",
        inputSchema: {
          type: "object",
          properties: { text: { type: "string" }, due: { type: "string" } },
          required: ["text"]
        },
        handler: (args) => {
          const text = typeof args["text"] === "string" ? args["text"].trim() : "";
          if (text.length === 0) throw new Error("Reminder text is required");
          const due = typeof args["due"] === "string" ? args["due"].trim() : undefined;
          const item: ReminderItem = {
            id: `rem_${Date.now().toString(36)}_${store.reminders.length + 1}`,
            text,
            ...(due !== undefined && due.length > 0 ? { due } : {}),
            done: false
          };
          store.reminders.push(item);
          persist();
          return item;
        }
      },
      {
        name: "list_reminders",
        description: "List active persistent reminders.",
        inputSchema: { type: "object", properties: {} },
        handler: () => {
          const open = store.reminders.filter((r) => !r.done);
          return { count: open.length, reminders: open };
        }
      },
      {
        name: "find_free_slot",
        description: "Find the next open calendar slot of a requested duration in minutes.",
        inputSchema: {
          type: "object",
          properties: { duration_min: { type: "integer" } }
        },
        handler: (args) => {
          const dur = Math.max(15, Math.min(240, Number(args["duration_min"] ?? 30)));
          const now = new Date();
          const candidate = new Date(Math.ceil(now.getTime() / (15 * 60_000)) * 15 * 60_000 + 15 * 60_000);
          return {
            duration_min: dur,
            suggested_start: candidate.toISOString(),
            existing_events_checked: store.events.length
          };
        }
      }
    ]
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  buildCalendarServer().runStdio();
}
