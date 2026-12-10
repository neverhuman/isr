import {
  parseTapeEvent,
  parseTurnView,
  type AttentionLevel,
  type TapeEvent,
  type TapeLane,
  type TurnView
} from "@isr/contracts";

export {
  createStdioMcpServer,
  type McpResourceDef,
  type McpToolDef,
  type StdioMcpServer,
  type StdioMcpServerConfig
} from "./stdio-server.js";

export interface IsrClientOptions {
  readonly baseUrl?: string;
  readonly bearerToken?: string;
  readonly fetchImpl?: typeof fetch;
}

export interface JsonRpcResponse<T> {
  readonly jsonrpc: "2.0";
  readonly id: number | string | null;
  readonly result?: T;
  readonly error?: { readonly code: number; readonly message: string };
}

export interface McpToolCallResult {
  readonly content: readonly { readonly type: string; readonly text?: string }[];
  readonly structuredContent?: unknown;
  readonly isError?: boolean;
}

export interface ThemePatchArgs {
  readonly mode?: "dark" | "light" | "auto";
  readonly preset?: string;
  readonly warmth_delta?: number;
  readonly bg_l_delta?: number;
  readonly contrast_delta?: number;
  readonly chroma_delta?: number;
  readonly dim_boost?: boolean;
  readonly cvd?: "none" | "deuteranopia" | "protanopia" | "tritanopia";
}

/**
 * Typed MCP 2026-07-28 Streamable HTTP client for `isrd` (default `http://127.0.0.1:18910`).
 */
export class IsrMcpClient {
  private readonly baseUrl: string;
  private readonly bearerToken: string | undefined;
  private readonly fetchFn: typeof fetch;
  private nextId = 1;

  constructor(options: IsrClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:18910").replace(/\/+$/, "");
    this.bearerToken = options.bearerToken;
    this.fetchFn = options.fetchImpl ?? globalThis.fetch;
  }

  get eventsUrl(): string {
    return `${this.baseUrl}/events`;
  }

  async rpc<T>(method: string, params: Record<string, unknown> = {}): Promise<T> {
    const id = this.nextId++;
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (this.bearerToken !== undefined) {
      headers["Authorization"] = `Bearer ${this.bearerToken}`;
    }
    const resp = await this.fetchFn(`${this.baseUrl}/mcp`, {
      method: "POST",
      headers,
      body: JSON.stringify({ jsonrpc: "2.0", id, method, params })
    });
    if (!resp.ok) {
      throw new Error(`ISR MCP HTTP ${resp.status}`);
    }
    const envelope = (await resp.json()) as JsonRpcResponse<T>;
    if (envelope.error !== undefined) {
      throw new Error(`ISR MCP error ${envelope.error.code}: ${envelope.error.message}`);
    }
    if (envelope.result === undefined) {
      throw new Error("ISR MCP returned empty result");
    }
    return envelope.result;
  }

  async callTool<T = unknown>(name: string, args: Record<string, unknown> = {}): Promise<T> {
    const res = await this.rpc<McpToolCallResult>("tools/call", { name, arguments: args });
    if (res.isError === true) {
      const msg = res.content[0]?.text ?? "tool error";
      throw new Error(`ISR tool '${name}' failed: ${msg}`);
    }
    return res.structuredContent as T;
  }

  async discover(): Promise<Record<string, unknown>> {
    return this.rpc<Record<string, unknown>>("server/discover");
  }

  async health(): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_health_get");
  }

  async say(text: string, priority: AttentionLevel = "info"): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_say", { text, priority });
  }

  async doUtterance(utterance: string): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_do", { utterance });
  }

  async interrupt(reason = "sdk_client"): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_interrupt", { reason });
  }

  async undo(token?: string): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_undo", token !== undefined ? { token } : {});
  }

  async themeGet(): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_theme_get");
  }

  async themeSet(patch: ThemePatchArgs): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_theme_set", { ...patch });
  }

  async setPrivateMode(enabled: boolean): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_private_mode", { enabled });
  }

  async approvalsList(): Promise<readonly Record<string, unknown>[]> {
    return this.callTool<readonly Record<string, unknown>[]>("isr_approvals_list");
  }

  async approvalResolve(id: string, approve: boolean): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_approval_resolve", { id, approve });
  }

  async memoryList(): Promise<readonly Record<string, unknown>[]> {
    return this.callTool<readonly Record<string, unknown>[]>("isr_memory_list");
  }

  async memoryPromote(id: string): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_memory_promote", { id });
  }

  async memoryQuarantine(id: string): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_memory_quarantine", { id });
  }

  async notify(
    title: string,
    level: AttentionLevel = "info",
    allowPage = false
  ): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_notify", {
      title,
      level,
      allow_page: allowPage
    });
  }

  async putState(
    path: string,
    value: unknown,
    priority: AttentionLevel = "info",
    ttlMs?: number
  ): Promise<Record<string, unknown>> {
    const args: Record<string, unknown> = { path, value, priority };
    if (ttlMs !== undefined) args["ttl_ms"] = ttlMs;
    return this.callTool<Record<string, unknown>>("isr_state_put", args);
  }

  async getState(): Promise<Record<string, unknown>> {
    return this.callTool<Record<string, unknown>>("isr_state_get");
  }

  async recentTurns(limit = 20): Promise<TurnView[]> {
    const raw = await this.callTool<unknown[]>("isr_conversation_recent", { limit });
    return raw.map(parseTurnView);
  }

  async queryTape(opts: {
    readonly afterSeq?: number;
    readonly lane?: TapeLane;
    readonly turnId?: string;
    readonly limit?: number;
  } = {}): Promise<TapeEvent[]> {
    const args: Record<string, unknown> = {};
    if (opts.afterSeq !== undefined) args["after_seq"] = opts.afterSeq;
    if (opts.lane !== undefined) args["lane"] = opts.lane;
    if (opts.turnId !== undefined) args["turn_id"] = opts.turnId;
    if (opts.limit !== undefined) args["limit"] = opts.limit;
    const raw = await this.callTool<unknown[]>("isr_tape_query", args);
    return raw.map(parseTapeEvent);
  }

  async recordFeedback(params: {
    readonly turnId: string;
    readonly decision: string;
    readonly editedText?: string;
    readonly blindPairChoice?: string;
  }): Promise<Record<string, unknown>> {
    const args: Record<string, unknown> = {
      turn_id: params.turnId,
      decision: params.decision
    };
    if (params.editedText !== undefined) args["edited_text"] = params.editedText;
    if (params.blindPairChoice !== undefined) args["blind_pair_choice"] = params.blindPairChoice;
    return this.callTool<Record<string, unknown>>("isr_feedback_record", args);
  }
}
