import { fileURLToPath } from "node:url";
import { createStdioMcpServer, type StdioMcpServer } from "@isr/ts-sdk";

export interface CalendarEvent {
  readonly id: string;
  readonly title: string;
  readonly start: string;
}

export function buildCalendarServer(): StdioMcpServer {
  const events: CalendarEvent[] = [];

  return createStdioMcpServer({
    name: "@isr/mcp-calendar-reminders",
    version: "0.2.0",
    resources: [
      {
        uri: "calendar://next-events",
        name: "Upcoming Calendar Events",
        mimeType: "application/json",
        reader: () => events
      }
    ],
    tools: [
      {
        name: "list_schedule",
        description: "List upcoming calendar events.",
        inputSchema: { type: "object", properties: {} },
        handler: () => ({ count: events.length, events })
      },
      {
        name: "create_event",
        description: "Schedule a calendar event (paired with readback VoiceCard).",
        inputSchema: {
          type: "object",
          properties: { title: { type: "string" }, start: { type: "string" } },
          required: ["title", "start"]
        },
        handler: (args) => {
          const title = typeof args["title"] === "string" ? args["title"].trim() : "";
          const start = typeof args["start"] === "string" ? args["start"].trim() : "";
          if (title.length === 0 || start.length === 0) {
            throw new Error("Both title and start are required");
          }
          const created: CalendarEvent = {
            id: `evt_${events.length + 1}`,
            title,
            start
          };
          events.push(created);
          return created;
        }
      }
    ]
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  buildCalendarServer().runStdio();
}
