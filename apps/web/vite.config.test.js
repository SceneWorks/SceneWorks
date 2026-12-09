import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const webRoot = process.cwd();
const packageJson = JSON.parse(readFileSync(path.join(webRoot, "package.json"), "utf8"));
const VITE_SMOKE_TIMEOUT_MS = 30_000;

describe("Vite safe development boundary", () => {
  it("binds npm dev and preview to loopback unless --host explicitly overrides them", () => {
    expect(packageJson.scripts.dev).toBe("vite --host 127.0.0.1");
    expect(packageJson.scripts.preview).toBe("vite preview --host 127.0.0.1");
  });

  // The smoke script starts a real Vite dev server: 2-4.5 s idle and over 5 s under full-suite
  // load, so Vitest's 5 s default is the wrong bound. spawnSync's own timeout SIGKILLs the child
  // (and the server it holds) before the test's timeout can fire.
  it("rejects sensitive /@fs reads from a LAN-bound Vite process", { timeout: VITE_SMOKE_TIMEOUT_MS + 10_000 }, () => {
    const env = { ...process.env, VITEST: "1" };
    const result = spawnSync(process.execPath, ["scripts/vite-safe-dev-smoke.mjs"], {
      cwd: webRoot,
      encoding: "utf8",
      env,
      killSignal: "SIGKILL",
      timeout: VITE_SMOKE_TIMEOUT_MS,
    });

    expect(result.error, result.stderr || result.stdout).toBeUndefined();
    expect(result.status, result.stderr || result.stdout).toBe(0);
  });
});
