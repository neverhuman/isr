import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { createStdioMcpServer, type StdioMcpServer } from "@isr/ts-sdk";

/** Strictly confine file reads inside `allowedRoot` (prevents path traversal, HLT-023). */
export function resolveScopedPath(allowedRoot: string, relPath: string): string {
  const root = path.resolve(allowedRoot);
  const candidate = path.resolve(root, relPath);
  if (candidate !== root && !candidate.startsWith(root + path.sep)) {
    throw new Error(`Path escapes allowed workspace root: ${relPath}`);
  }
  return candidate;
}

export function buildDevWorkspaceServer(allowedRoot: string = process.cwd()): StdioMcpServer {
  const gitStatus = (): Record<string, unknown> => {
    try {
      const branch = execFileSync("git", ["rev-parse", "--abbrev-ref", "HEAD"], {
        cwd: allowedRoot,
        encoding: "utf8"
      }).trim();
      const short = execFileSync("git", ["status", "-sb"], {
        cwd: allowedRoot,
        encoding: "utf8"
      }).trim();
      return { branch, status: short };
    } catch (err: unknown) {
      return { error: err instanceof Error ? err.message : String(err) };
    }
  };

  return createStdioMcpServer({
    name: "@isr/mcp-dev-workspace",
    version: "0.2.0",
    resources: [
      {
        uri: "dev://git-status",
        name: "Workspace Git Branch & Status",
        mimeType: "application/json",
        reader: gitStatus
      }
    ],
    tools: [
      {
        name: "git_status_diff",
        description: "Inspect active git branch and modified files in the workspace.",
        inputSchema: { type: "object", properties: {} },
        handler: gitStatus
      },
      {
        name: "read_file_lines",
        description: "Read a bounded line range from an allowlisted workspace file.",
        inputSchema: {
          type: "object",
          properties: {
            path: { type: "string" },
            start_line: { type: "integer" },
            end_line: { type: "integer" }
          },
          required: ["path"]
        },
        handler: (args) => {
          const rel = typeof args["path"] === "string" ? args["path"] : "";
          const abs = resolveScopedPath(allowedRoot, rel);
          const start = Math.max(1, Number(args["start_line"] ?? 1));
          const end = Math.max(start, Math.min(start + 200, Number(args["end_line"] ?? start + 40)));
          const lines = fs.readFileSync(abs, "utf8").split("\n");
          return {
            path: rel,
            start_line: start,
            end_line: Math.min(end, lines.length),
            content: lines.slice(start - 1, end).join("\n")
          };
        }
      }
    ]
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  buildDevWorkspaceServer(process.env["ISR_WORKSPACE_ROOT"] ?? process.cwd()).runStdio();
}
