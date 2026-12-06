#!/usr/bin/env node
// Strict Jankurai TypeScript hygiene linter (HLT-031 / HLT-001).
import fs from "node:fs";
import path from "node:path";

const root = path.resolve(import.meta.dirname, "..", "packages");
const forbidden = [
  { re: /:\s*any\b|\bas\s+any\b/, msg: "forbidden explicit `any` type (HLT-031)" },
  { re: /@ts-ignore|@ts-nocheck/, msg: "forbidden TypeScript suppression comment (HLT-031)" },
  { re: /\b(TODO|FIXME|XXX|HACK)\b/, msg: "forbidden dead marker (HLT-001)" }
];

const violations = [];

function walk(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === "dist" || entry.name === "node_modules") continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(full);
    } else if (entry.name.endsWith(".ts")) {
      const content = fs.readFileSync(full, "utf8");
      const lines = content.split("\n");
      lines.forEach((line, idx) => {
        for (const rule of forbidden) {
          if (rule.re.test(line)) {
            violations.push(`${path.relative(process.cwd(), full)}:${idx + 1}: ${rule.msg}`);
          }
        }
      });
    }
  }
}

if (fs.existsSync(root)) walk(root);
if (violations.length > 0) {
  console.error("TypeScript lint violations:\n" + violations.join("\n"));
  process.exit(1);
}
console.log("OK: TypeScript strict hygiene lint passed (0 violations)");
