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

function isRecord(row: unknown): row is Record<string, unknown> {
  return typeof row === "object" && row !== null && !Array.isArray(row);
}

function count(n: unknown): n is number {
  return typeof n === "number" && Number.isSafeInteger(n) && n >= 0;
}

function isRun(row: unknown): row is FleetRunStatus {
  return isRecord(row) && typeof row["run_id"] === "string" && row["run_id"].length > 0 &&
    typeof row["node"] === "string" && typeof row["phase"] === "string" &&
    count(row["completed"]) && count(row["total"]) && row["completed"] <= row["total"] &&
    count(row["revision"]) && typeof row["updated_at"] === "string" &&
    Number.isFinite(Date.parse(row["updated_at"]));
}

export function parseRuns(raw: unknown): Map<string, FleetRunStatus> | null {
  if (!isRecord(raw)) return null;
  const runs = new Map<string, FleetRunStatus>();
  for (const [key, value] of Object.entries(raw)) {
    const node = key.trim().toLowerCase();
    if (!node || runs.has(node) || !isRun(value) || value.node.toLowerCase() !== node) return null;
    runs.set(node, value);
  }
  return runs;
}

function loadRunsFromDisk(): Map<string, FleetRunStatus> | null {
  const dataDir = process.env["ISR_DATA_DIR"];
  if (dataDir === undefined || dataDir.trim().length === 0) return null;
  const runsPath = path.join(dataDir, "fleet-runs.json");
  if (!fs.existsSync(runsPath)) return null;
  try {
    return parseRuns(JSON.parse(fs.readFileSync(runsPath, "utf8")));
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
    gpu_count: gpuOut === null ? null : gpus.length,
    gpus
  };
}

export function buildFleetMonitorServer(
  runs?: ReadonlyMap<string, FleetRunStatus>
): StdioMcpServer {
  const getRuns = (): ReadonlyMap<string, FleetRunStatus> => {
    const observed = runs ?? loadRunsFromDisk();
    if (observed === null) throw new Error("Missing or unreadable ISR_DATA_DIR/fleet-runs.json");
    return observed;
  };

  return createStdioMcpServer({
    name: "@isr/mcp-fleet-monitor",
    version: "1.0.0",
    resources: [
      {
        uri: "fleet://runs/active",
        name: "Active Fleet Training & Evaluation Runs",
        mimeType: "application/json",
        reader: () => Object.fromEntries(getRuns())
      }
    ],
    tools: [
      {
        name: "get_run_status",
        description: "Get live training or evaluation run progress for a fleet node.",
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
      }
    ]
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  buildFleetMonitorServer().runStdio();
}
