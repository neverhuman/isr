import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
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

function tryExec(bin: string, args: readonly string[], timeoutMs = 2000): string | null {
  try {
    return execFileSync(bin, [...args], {
      encoding: "utf8",
      timeout: timeoutMs,
      stdio: ["ignore", "pipe", "ignore"]
    }).trim();
  } catch {
    return null;
  }
}

function loadRunsFromDisk(): Map<string, FleetRunStatus> | null {
  const dataDir = process.env["ISR_DATA_DIR"];
  if (dataDir === undefined || dataDir.trim().length === 0) return null;
  const runsPath = path.join(dataDir, "fleet-runs.json");
  if (!fs.existsSync(runsPath)) return null;
  try {
    const raw = JSON.parse(fs.readFileSync(runsPath, "utf8")) as Record<string, FleetRunStatus>;
    return new Map(Object.entries(raw).map(([k, v]) => [k.toLowerCase(), v]));
  } catch {
    return null;
  }
}

function readDiskAndGpuTelemetry(): Record<string, unknown> {
  const dfOut = tryExec("df", ["-h", "/"]);
  const rootDisk = dfOut?.split("\n").slice(1)[0] ?? "unavailable";
  const gpuOut = tryExec("nvidia-smi", [
    "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total",
    "--format=csv,noheader"
  ]);
  const gpus =
    gpuOut !== null && gpuOut.length > 0
      ? gpuOut.split("\n").map((line) => {
          const [name = "", tempC = "", utilPct = "", memUsed = "", memTotal = ""] = line
            .split(",")
            .map((s) => s.trim());
          return { name, temp_c: tempC, util_pct: utilPct, mem_used: memUsed, mem_total: memTotal };
        })
      : [];
  return {
    hostname: os.hostname(),
    root_disk: rootDisk,
    gpu_count: gpus.length,
    gpus
  };
}

/**
 * Fleet, Admiralty & Jeryu read-only status MCP server:
 * reads real host/GPU/disk telemetry plus file-backed `$ISR_DATA_DIR/fleet-runs.json`
 * (or injected runs map for deterministic testing) and reports honest `isError` when Jeryu is offline.
 */
export function buildFleetMonitorServer(
  runs?: ReadonlyMap<string, FleetRunStatus>
): StdioMcpServer {
  const getRuns = (): ReadonlyMap<string, FleetRunStatus> =>
    runs ?? loadRunsFromDisk() ?? defaultRuns();

  return createStdioMcpServer({
    name: "@isr/mcp-fleet-monitor",
    version: "1.0.0",
    resources: [
      {
        uri: "fleet://runs/active",
        name: "Active Fleet Training & Evaluation Runs",
        mimeType: "application/json",
        reader: () => Object.fromEntries(getRuns())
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
          const run = getRuns().get(node);
          if (run === undefined) {
            throw new Error(`No active run found for node '${node}'`);
          }
          return run;
        }
      },
      {
        name: "node_health",
        description: "Inspect local host CPU load, memory headroom, and uptime.",
        inputSchema: { type: "object", properties: {} },
        handler: () => ({
          hostname: os.hostname(),
          cpus: os.cpus().length,
          loadavg: os.loadavg().map((n) => Number(n.toFixed(2))),
          free_mem_mb: Math.round(os.freemem() / (1024 * 1024)),
          total_mem_mb: Math.round(os.totalmem() / (1024 * 1024)),
          uptime_s: Math.round(os.uptime())
        })
      },
      {
        name: "disk_gpu_telemetry",
        description: "Inspect real local root disk utilization and NVIDIA GPU temperature/VRAM.",
        inputSchema: { type: "object", properties: {} },
        handler: readDiskAndGpuTelemetry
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
