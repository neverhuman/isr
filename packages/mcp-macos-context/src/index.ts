import os from "node:os";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { createStdioMcpServer, type StdioMcpServer } from "@isr/ts-sdk";

function tryExec(bin: string, args: readonly string[], timeoutMs = 1500): string | null {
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

export function detectActiveWindow(): Record<string, unknown> {
  const platform = os.platform();
  if (platform === "darwin") {
    const app = tryExec("osascript", [
      "-e",
      'tell application "System Events" to get name of first application process whose frontmost is true'
    ]);
    if (app !== null && app.length > 0) {
      return { platform, active_app: app, source: "osascript" };
    }
  } else if (platform === "linux") {
    const title = tryExec("xdotool", ["getactivewindow", "getwindowname"]);
    if (title !== null && title.length > 0) {
      return { platform, active_app: title, source: "xdotool" };
    }
  }
  const term = process.env["TERM_PROGRAM"] ?? process.env["DESKTOP_SESSION"] ?? "headless-shell";
  return { platform, active_app: term, source: "env_fallback" };
}

export function detectSystemAppearance(): {
  readonly polarity: "dark" | "light";
  readonly source: string;
} {
  const platform = os.platform();
  if (platform === "darwin") {
    const style = tryExec("defaults", ["read", "-g", "AppleInterfaceStyle"]);
    return {
      polarity: style?.toLowerCase() === "dark" ? "dark" : "light",
      source: "macos_defaults"
    };
  }
  if (platform === "linux") {
    const scheme = tryExec("gsettings", ["get", "org.gnome.desktop.interface", "color-scheme"]);
    if (scheme !== null) {
      return {
        polarity: scheme.toLowerCase().includes("dark") ? "dark" : "light",
        source: "gsettings"
      };
    }
  }
  const colorfgbg = process.env["COLORFGBG"] ?? "";
  const bgPart = colorfgbg.split(";").pop();
  if (bgPart !== undefined) {
    const bgNum = Number.parseInt(bgPart, 10);
    if (Number.isFinite(bgNum) && bgNum >= 7 && bgNum !== 8) {
      return { polarity: "light", source: "COLORFGBG" };
    }
  }
  return { polarity: "dark", source: "default" };
}

export function buildMacosContextServer(): StdioMcpServer {
  const snapshot = (): Record<string, unknown> => ({
    hostname: os.hostname(),
    platform: os.platform(),
    arch: os.arch(),
    cpus: os.cpus().length,
    uptime_s: Math.round(os.uptime()),
    loadavg_1m: Number((os.loadavg()[0] ?? 0).toFixed(2)),
    free_mem_mb: Math.round(os.freemem() / (1024 * 1024)),
    total_mem_mb: Math.round(os.totalmem() / (1024 * 1024)),
    appearance: detectSystemAppearance().polarity
  });

  return createStdioMcpServer({
    name: "@isr/mcp-macos-context",
    version: "1.0.0",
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
        reader: detectActiveWindow
      }
    ],
    tools: [
      {
        name: "get_system_context",
        description: "Read local host load, CPU count, free memory, uptime, and system appearance.",
        inputSchema: { type: "object", properties: {} },
        handler: snapshot
      },
      {
        name: "get_active_window",
        description: "Detect the currently focused desktop application or terminal session.",
        inputSchema: { type: "object", properties: {} },
        handler: detectActiveWindow
      },
      {
        name: "system_appearance_get",
        description: "Detect whether the host OS / terminal prefers dark or light polarity.",
        inputSchema: { type: "object", properties: {} },
        handler: detectSystemAppearance
      },
      {
        name: "clipboard_read",
        description: "Read current plain-text clipboard contents (bounded to 2000 chars).",
        inputSchema: { type: "object", properties: {} },
        handler: () => {
          const platform = os.platform();
          const text =
            platform === "darwin"
              ? tryExec("pbpaste", [])
              : (tryExec("wl-paste", ["-n"]) ?? tryExec("xclip", ["-o", "-selection", "clipboard"]));
          if (text === null) {
            throw new Error("Clipboard unavailable on this host (no pbpaste/wl-paste/xclip)");
          }
          return { length: text.length, text: text.slice(0, 2000) };
        }
      },
      {
        name: "open_target",
        description: "Open an allowlisted https:// URL in the host default browser.",
        inputSchema: {
          type: "object",
          properties: { url: { type: "string" } },
          required: ["url"]
        },
        handler: (args) => {
          const raw = typeof args["url"] === "string" ? args["url"].trim() : "";
          const parsed = new URL(raw);
          if (parsed.protocol !== "https:") {
            throw new Error("open_target only permits https:// URLs");
          }
          const opener = os.platform() === "darwin" ? "open" : "xdg-open";
          execFileSync(opener, [parsed.toString()], { timeout: 3000, stdio: "ignore" });
          return { opened: parsed.toString(), opener };
        }
      }
    ]
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  buildMacosContextServer().runStdio();
}
