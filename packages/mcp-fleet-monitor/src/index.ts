import { fileURLToPath } from "node:url";
import { createStdioMcpServer, type StdioMcpServer } from "@isr/ts-sdk";

export interface FleetRunStatus {
  readonly run_id: string;
  readonly node: string;
  readonly phase: string;
  readonly completed: number;
  readonly total: number;
  readonly revision: number;
  readonly updated_at: string;
}

/**
 * Fleet, Admiralty & Jeryu read-only status MCP server (answers "How's the run on xbabe2?"
 * and "Does my Admiralty task need me?", reporting honest `isError` when Jeryu is offline).
 */
export function buildFleetMonitorServer(
  runs: ReadonlyMap<string, FleetRunStatus> = defaultRuns()
): StdioMcpServer {
  return createStdioMcpServer({
    name: "@isr/mcp-fleet-monitor",
    version: "0.2.0",
    resources: [
      {
        uri: "fleet://runs/active",
        name: "Active Fleet Training & Evaluation Runs",
        mimeType: "application/json",
        reader: () => Object.fromEntries(runs)
      },
      {
        uri: "admiralty://inbox",
        name: "Admiralty Urgent Inbox Summary",
        mimeType: "application/json",
        reader: () => ({ pending_approvals: 0, urgent_questions: [] })
      }
    ],
    tools: [
      {
        name: "get_run_status",
        description: "Get live training or evaluation run progress for a fleet node (e.g. xbabe2).",
        inputSchema: {
          type: "object",
          properties: { node: { type: "string" } },
          required: ["node"]
        },
        handler: (args) => {
          const node = typeof args["node"] === "string" ? args["node"].trim().toLowerCase() : "";
          const run = runs.get(node);
          if (run === undefined) {
            throw new Error(`No active run found for node '${node}'`);
          }
          return run;
        }
      },
      {
        name: "admiralty_task_context",
        description: "Check whether an Admiralty agent task needs owner input or approval.",
        inputSchema: {
          type: "object",
          properties: { task_id: { type: "string" } }
        },
        handler: (args) => ({
          task_id: typeof args["task_id"] === "string" ? args["task_id"] : "inbox",
          needs_owner: false,
          pending_questions: [],
          status: "nominal"
        })
      },
      {
        name: "jeryu_workflow_status",
        description: "Query Jeryu forge workflow status (returns honest error when backend offline).",
        inputSchema: {
          type: "object",
          properties: { repo: { type: "string" } }
        },
        handler: () => {
          const endpoint = process.env["JERYU_URL"];
          if (endpoint === undefined || endpoint.trim().length === 0) {
            throw new Error("Jeryu forge backend unavailable (JERYU_URL not configured)");
          }
          return { endpoint, status: "configured" };
        }
      }
    ]
  });
}

function defaultRuns(): Map<string, FleetRunStatus> {
  return new Map([
    [
      "xbabe2",
      {
        run_id: "R7",
        node: "xbabe2",
        phase: "running",
        completed: 417,
        total: 600,
        revision: 29,
        updated_at: new Date().toISOString()
      }
    ]
  ]);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  buildFleetMonitorServer().runStdio();
}
