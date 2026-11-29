import assert from "node:assert/strict";
import test from "node:test";
import { legacyPowerShellEnvironment } from "../../../apps/desktop/scripts/check-installed-image-analysis.mjs";
import { assertNativeNumerator, countMissingDetectorAdmissions } from "./witness.mjs";

test("reads the actual displayed score numerator, not another number in the native dialog", () => {
  const names = (...items) => items.map(name => ({ name }));
  assert.doesNotThrow(() => assertNativeNumerator(names("AI evidence score", "42.5 / 100"), 42.5));
  assert.doesNotThrow(() => assertNativeNumerator(names("AI evidence score", "42.5", "/ 100"), 42.5));
  assert.throws(() => assertNativeNumerator(names("100", "AI evidence score", "0", "/ 100"), 100), /numerator/);
  assert.throws(() => assertNativeNumerator(names("AI evidence score", "0 / 100"), 100), /numerator/);
});

test("counts both real native HTTP refusal events without counting polling or fixture work", () => {
  const admission = { event: "api_request_duration", method: "POST", status: 409,
    route: "/api/v1/projects/:project_id/ai-analysis/jobs" };
  const trace = [
    admission, { ...admission, status: 200 }, { ...admission, method: "GET" },
    { ...admission, route: "/api/v1/models/detector/download" }, admission,
  ].map(value => JSON.stringify(value)).join("\n") + "\nunterminated";
  assert.equal(countMissingDetectorAdmissions(trace), 2);
});

test("replaces case-insensitive inherited module paths with the selected legacy PowerShell modules", () => {
  const inherited = Object.freeze({
    PSModulePath: "C:\\Program Files\\PowerShell\\Modules",
    psmodulepath: "C:\\Users\\runneradmin\\Documents\\PowerShell\\Modules",
    SystemRoot: "D:\\Windows",
    SW_UIA_APP_PID: "1234",
  });
  const executable = "D:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";
  assert.deepEqual(legacyPowerShellEnvironment(executable, inherited), {
    SystemRoot: "D:\\Windows",
    SW_UIA_APP_PID: "1234",
    PSModulePath: "D:\\Windows\\System32\\WindowsPowerShell\\v1.0\\Modules",
  });
});
