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

const SKIP_DIRS = new Set([".git", "node_modules", "target", "dist", ".next"]);

const ALLOWLISTED_CHECKS: Readonly<Record<string, readonly [string, readonly string[]]>> = {
  git_status: ["git", ["status", "-sb"]],
  git_diff_stat: ["git", ["diff", "--stat"]],
  hygiene: ["bash", ["ops/ci/hygiene.sh"]],
  ts_typecheck: ["npm", ["run", "typecheck"]]
};

function searchFilesBounded(
  root: string,
  needle: string,
  maxMatches: number
): readonly { readonly file: string; readonly line: number; readonly text: string }[] {
  const lowerNeedle = needle.toLowerCase();
  const hits: { file: string; line: number; text: string }[] = [];

  const walk = (dir: string, depth: number): void => {
    if (depth > 6 || hits.length >= maxMatches) return;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const ent of entries) {
      if (hits.length >= maxMatches) return;
      if (SKIP_DIRS.has(ent.name)) continue;
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) {
        walk(full, depth + 1);
      } else if (ent.isFile()) {
        try {
          const stat = fs.statSync(full);
          if (stat.size > 512 * 1024) continue;
          const raw = fs.readFileSync(full, "utf8");
          if (raw.includes("\0")) continue;
          const lines = raw.split("\n");
          for (let i = 0; i < lines.length && hits.length < maxMatches; i++) {
            const lineText = lines[i] ?? "";
            if (lineText.toLowerCase().includes(lowerNeedle)) {
              hits.push({
                file: path.relative(root, full),
                line: i + 1,
                text: lineText.trim().slice(0, 160)
              });
            }
          }
        } catch {
          // Skip unreadable files cleanly
        }
      }
    }
  };

  walk(path.resolve(root), 0);
  return hits;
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
      const diffStat = execFileSync("git", ["diff", "--stat"], {
        cwd: allowedRoot,
        encoding: "utf8"
      }).trim();
      return { branch, status: short, diff_stat: diffStat };
    } catch (err: unknown) {
      return { error: err instanceof Error ? err.message : String(err) };
    }
  };

  return createStdioMcpServer({
    name: "@isr/mcp-dev-workspace",
    version: "1.0.0",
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
        description: "Inspect active git branch, modified files, and diff stats in the workspace.",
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
      },
      {
        name: "git_log_recent",
        description: "List the most recent git commits (hash, relative time, subject).",
        inputSchema: {
          type: "object",
          properties: { limit: { type: "integer" } }
        },
        handler: (args) => {
          const limit = Math.max(1, Math.min(25, Number(args["limit"] ?? 8)));
          const raw = execFileSync(
            "git",
            ["log", `-n${limit}`, "--pretty=format:%h|%cr|%an|%s"],
            { cwd: allowedRoot, encoding: "utf8" }
          ).trim();
          const commits = raw
            .split("\n")
            .filter((l) => l.length > 0)
            .map((line) => {
              const [sha = "", when = "", author = "", ...rest] = line.split("|");
              return { sha, when, author, subject: rest.join("|") };
            });
          return { count: commits.length, commits };
        }
      },
      {
        name: "code_search",
        description: "Search workspace source files for a literal substring (bounded & scoped).",
        inputSchema: {
          type: "object",
          properties: {
            query: { type: "string" },
            max_matches: { type: "integer" }
          },
          required: ["query"]
        },
        handler: (args) => {
          const query = typeof args["query"] === "string" ? args["query"].trim() : "";
          if (query.length < 2) {
            throw new Error("code_search requires query of at least 2 characters");
          }
          const maxMatches = Math.max(1, Math.min(50, Number(args["max_matches"] ?? 20)));
          const matches = searchFilesBounded(allowedRoot, query, maxMatches);
          return { query, count: matches.length, matches };
        }
      },
      {
        name: "repo_pulse",
        description: "Return a concise spoken executive pulse of branch, dirty files, and latest commit.",
        inputSchema: { type: "object", properties: {} },
        handler: () => {
          const branch = execFileSync("git", ["rev-parse", "--abbrev-ref", "HEAD"], {
            cwd: allowedRoot,
            encoding: "utf8"
          }).trim();
          const porcelain = execFileSync("git", ["status", "--porcelain"], {
            cwd: allowedRoot,
            encoding: "utf8"
          })
            .trim()
            .split("\n")
            .filter((l) => l.length > 0);
          const lastCommit = execFileSync("git", ["log", "-n1", "--pretty=format:%h %s (%cr)"], {
            cwd: allowedRoot,
            encoding: "utf8"
          }).trim();
          const spoken = `Branch ${branch} has ${porcelain.length} modified file${porcelain.length === 1 ? "" : "s"}. Latest commit: ${lastCommit}.`;
          return { branch, dirty_files: porcelain.length, last_commit: lastCommit, spoken };
        }
      },
      {
        name: "run_allowlisted_check",
        description: "Run one strictly allowlisted read-only verification check (git_status, git_diff_stat, hygiene, ts_typecheck).",
        inputSchema: {
          type: "object",
          properties: { check: { type: "string" } },
          required: ["check"]
        },
        handler: (args) => {
          const name = typeof args["check"] === "string" ? args["check"].trim() : "";
          const entry = ALLOWLISTED_CHECKS[name];
          if (entry === undefined) {
            throw new Error(
              `Check '${name}' is not allowlisted. Allowed: ${Object.keys(ALLOWLISTED_CHECKS).join(", ")}`
            );
          }
          const [bin, cmdArgs] = entry;
          const output = execFileSync(bin, [...cmdArgs], {
            cwd: allowedRoot,
            encoding: "utf8",
            timeout: 30_000
          });
          return { check: name, ok: true, output: output.slice(0, 4000) };
        }
      }
    ]
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  buildDevWorkspaceServer(process.env["ISR_WORKSPACE_ROOT"] ?? process.cwd()).runStdio();
}
