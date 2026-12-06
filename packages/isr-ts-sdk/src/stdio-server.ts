import readline from "node:readline";

export interface McpToolDef {
  readonly name: string;
  readonly description: string;
  readonly inputSchema: Record<string, unknown>;
  readonly handler: (args: Record<string, unknown>) => Promise<unknown> | unknown;
}

export interface McpResourceDef {
  readonly uri: string;
  readonly name: string;
  readonly mimeType: string;
  readonly reader: () => Promise<unknown> | unknown;
}

export interface StdioMcpServerConfig {
  readonly name: string;
  readonly version: string;
  readonly tools: readonly McpToolDef[];
  readonly resources: readonly McpResourceDef[];
}

export interface StdioMcpServer {
  handleRequest(req: Record<string, unknown>): Promise<Record<string, unknown> | null>;
  runStdio(): void;
}

/** Shared MCP 2026-07-28 + 2025-11-25 JSON-RPC stdio server helper (avoids duplication per HLT-043). */
function toPlainRecord(val: unknown): Record<string, unknown> {
  if (val === null || typeof val !== "object" || Array.isArray(val)) {
    return {};
  }
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(val)) {
    out[k] = v;
  }
  return out;
}

export function createStdioMcpServer(config: StdioMcpServerConfig): StdioMcpServer {
  const sortedTools = [...config.tools].sort((a, b) => a.name.localeCompare(b.name));
  const toolMap = new Map(sortedTools.map((t) => [t.name, t]));
  const resourceMap = new Map(config.resources.map((r) => [r.uri, r]));

  async function handleRequest(
    req: Record<string, unknown>
  ): Promise<Record<string, unknown> | null> {
    const id = req["id"] ?? null;
    const method = typeof req["method"] === "string" ? req["method"] : "";
    const params = toPlainRecord(req["params"]);

    if (method === "notifications/initialized") {
      return null;
    }
    if (method === "initialize") {
      return {
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: "2025-11-25",
          capabilities: { tools: {}, resources: {} },
          serverInfo: { name: config.name, version: config.version }
        }
      };
    }
    if (method === "server/discover") {
      return {
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: "2026-07-28",
          supportedVersions: ["2026-07-28", "2025-11-25"],
          serverCard: { name: config.name, version: config.version }
        }
      };
    }
    if (method === "tools/list") {
      return {
        jsonrpc: "2.0",
        id,
        result: {
          tools: sortedTools.map((t) => ({
            name: t.name,
            description: t.description,
            inputSchema: t.inputSchema
          })),
          ttlMs: 60000,
          cacheScope: "private"
        }
      };
    }
    if (method === "tools/call") {
      const name = typeof params["name"] === "string" ? params["name"] : "";
      const args = toPlainRecord(params["arguments"]);
      const tool = toolMap.get(name);
      if (tool === undefined) {
        return {
          jsonrpc: "2.0",
          id,
          result: {
            content: [{ type: "text", text: `Unknown tool: ${name}` }],
            isError: true
          }
        };
      }
      try {
        const out = await tool.handler(args);
        return {
          jsonrpc: "2.0",
          id,
          result: {
            content: [{ type: "text", text: JSON.stringify(out) }],
            structuredContent: out,
            isError: false
          }
        };
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        return {
          jsonrpc: "2.0",
          id,
          result: {
            content: [{ type: "text", text: msg }],
            isError: true
          }
        };
      }
    }
    if (method === "resources/list") {
      return {
        jsonrpc: "2.0",
        id,
        result: {
          resources: config.resources.map((r) => ({
            uri: r.uri,
            name: r.name,
            mimeType: r.mimeType
          }))
        }
      };
    }
    if (method === "resources/read") {
      const uri = typeof params["uri"] === "string" ? params["uri"] : "";
      const res = resourceMap.get(uri);
      if (res === undefined) {
        return {
          jsonrpc: "2.0",
          id,
          error: { code: -32002, message: `Unknown resource URI: ${uri}` }
        };
      }
      const data = await res.reader();
      return {
        jsonrpc: "2.0",
        id,
        result: {
          contents: [{ uri, mimeType: res.mimeType, text: JSON.stringify(data) }]
        }
      };
    }
    return {
      jsonrpc: "2.0",
      id,
      error: { code: -32601, message: `Method not found: ${method}` }
    };
  }

  function runStdio(): void {
    const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
    rl.on("line", (line) => {
      const trimmed = line.trim();
      if (trimmed.length === 0) return;
      void (async () => {
        try {
          const raw: unknown = JSON.parse(trimmed);
          const parsed = toPlainRecord(raw);
          const reply = await handleRequest(parsed);
          if (reply !== null) {
            process.stdout.write(JSON.stringify(reply) + "\n");
          }
        } catch {
          process.stdout.write(
            JSON.stringify({
              jsonrpc: "2.0",
              id: null,
              error: { code: -32700, message: "Parse error" }
            }) + "\n"
          );
        }
      })();
    });
  }

  return { handleRequest, runStdio };
}
