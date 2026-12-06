import os from "node:os";
import { fileURLToPath } from "node:url";
import { createStdioMcpServer, type StdioMcpServer } from "@isr/ts-sdk";

export function buildMacosContextServer(): StdioMcpServer {
  const snapshot = (): Record<string, unknown> => ({
    hostname: os.hostname(),
    platform: os.platform(),
    arch: os.arch(),
    uptime_s: Math.round(os.uptime()),
    loadavg_1m: Number((os.loadavg()[0] ?? 0).toFixed(2)),
    free_mem_mb: Math.round(os.freemem() / (1024 * 1024)),
    total_mem_mb: Math.round(os.totalmem() / (1024 * 1024))
  });

  return createStdioMcpServer({
    name: "@isr/mcp-macos-context",
    version: "0.2.0",
    resources: [
      {
        uri: "os://power-thermal",
        name: "Host System Power & Memory Telemetry",
        mimeType: "application/json",
        reader: snapshot
      },
      {
        uri: "os://active-window",
        name: "Active Desktop Context",
        mimeType: "application/json",
        reader: () => ({ platform: os.platform(), active_app: "Terminal" })
      }
    ],
    tools: [
      {
        name: "get_system_context",
        description: "Read local host load, free memory, and uptime for ambient system state.",
        inputSchema: { type: "object", properties: {} },
        handler: snapshot
      }
    ]
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  buildMacosContextServer().runStdio();
}
