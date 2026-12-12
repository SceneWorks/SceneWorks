import assert from "node:assert/strict";
import test from "node:test";
import { legacyPowerShellEnvironment } from "../../../apps/desktop/scripts/check-installed-image-analysis.mjs";
import { assertNativeNumerator, assertNativeResult, countMissingDetectorAdmissions, decodeNativeValue, directEditorSource, editorUploadControl, ensureInterfaceMode, readNativeSnapshot } from "./witness.mjs";

test("distinguishes a closed native panel and empty snapshot from a malformed control", () => {
  const control = { name: "Analyze for AI", role: "ControlType.Window" };
  assert.equal(decodeNativeValue("panel", null), null);
  assert.equal(decodeNativeValue("panel", "pending"), undefined);
  assert.equal(decodeNativeValue("panel", control), control);
  assert.equal(decodeNativeValue("find", control), control);
  assert.deepEqual(decodeNativeValue("snapshot", []), []);
  assert.deepEqual(decodeNativeValue("snapshot", [control]), [control]);
  assert.equal(decodeNativeValue("invoke", true), true);
  assert.equal(decodeNativeValue("focus", false), false);
  assert.throws(() => decodeNativeValue("panel", {}), /invalid native panel/);
  assert.throws(() => decodeNativeValue("find", "pending"), /invalid native find/);
  assert.throws(() => decodeNativeValue("find", undefined), /invalid native find/);
  assert.throws(() => decodeNativeValue("snapshot", [{}]), /invalid native control snapshot/);
});

test("selects the native input exposed inside Image Editor's File tab", () => {
  const tab = { name: "File", role: "ControlType.TabItem", selected: true, offscreen: false };
  const row = (name, role = "ControlType.Button") => ({ name, role, enabled: true, offscreen: false });
  const label = row("Browse files", "ControlType.Text");
  const upload = row("Browse files: No file chosen");
  const native = row("Choose File");
  assert.equal(editorUploadControl([tab, label, upload, row("Open")]), upload);
  assert.equal(editorUploadControl([tab, native]), native);
  assert.equal(editorUploadControl([tab, label]), null);
  assert.equal(editorUploadControl([tab, upload, native]), null);
  assert.equal(editorUploadControl([{ ...tab, selected: false }, upload]), null);
  assert.equal(editorUploadControl([tab, { ...upload, offscreen: true }]), null);
  assert.equal(editorUploadControl([row("File"), upload]), null);
});

test("recognizes the native direct JPEG with a grouped or split proxy note", () => {
  const visibleText = (name) => ({ name, role: "ControlType.Text" });
  const analyze = { name: "Analyze for AI", role: "ControlType.Button" };
  const catalog = { name: "Source", role: "ControlType.Button" };
  const editor = [visibleText("original.jpg"), analyze];
  const split = ["Large source scaled from", "2304", " x", "4608"].map(visibleText);
  const grouped = visibleText("Large source scaled from 2304 x 4608 to 2048 x 4096");
  assert.equal(directEditorSource([...editor, ...split], "original.jpg"), true);
  assert.equal(directEditorSource([...editor, grouped], "original.jpg"), true);
  assert.equal(directEditorSource([...editor, grouped, catalog], "original.jpg"), false);
  assert.equal(directEditorSource([...editor, grouped], "other.jpg"), false);
  assert.equal(directEditorSource(editor, "original.jpg"), false);
});

test("discards a transient malformed snapshot and records its bounded wire shape", async () => {
  const stale = { name: "Model Manager", role: "ControlType.Button" };
  const fresh = { name: "Models", role: "ControlType.Button" };
  const values = [[stale, {}, null], "pending", [fresh]];
  const recorded = [];
  const result = await readNativeSnapshot(() => values.shift(), (shape) => recorded.push(shape), async () => {});
  assert.deepEqual(result, [fresh]);
  assert.deepEqual(recorded, [{ type: "array", count: 3, invalidItems: [
    { index: 1, shape: { type: "object", fields: [] } }, { index: 2, shape: { type: "null" } },
  ] }, { type: "pending" }]);
});

test("fails on persistent placeholders and never retries a malformed named control", async () => {
  const recorded = [];
  const record = (shape) => recorded.push(shape);
  await assert.rejects(readNativeSnapshot(() => [{}], record, async () => {}), /invalid native control snapshot/);
  assert.equal(recorded.length, 4);
  recorded.length = 0;
  await assert.rejects(readNativeSnapshot(() => "pending", record, async () => {}), /invalid native control snapshot/);
  assert.deepEqual(recorded, Array.from({ length: 4 }, () => ({ type: "pending" })));
  recorded.length = 0;
  await assert.rejects(readNativeSnapshot(() => [{ name: "Models", role: null }], record, async () => {}), /invalid native control snapshot/);
  assert.deepEqual(recorded, [{ type: "array", count: 1, invalidItems: [{ index: 0, shape: {
    type: "object", fields: [{ key: "name", type: "string" }, { key: "role", type: "null" }],
  } }] }]);
});

test("reads the actual displayed score numerator, not another number in the native dialog", () => {
  const names = (...items) => items.map(name => ({ name }));
  assert.doesNotThrow(() => assertNativeNumerator(names("AI evidence score", "42.5 / 100"), 42.5));
  assert.doesNotThrow(() => assertNativeNumerator(names("AI evidence score", "42.5", "/ 100"), 42.5));
  assert.throws(() => assertNativeNumerator(names("100", "AI evidence score", "0", "/ 100"), 100), /numerator/);
  assert.throws(() => assertNativeNumerator(names("AI evidence score", "0 / 100"), 100), /numerator/);
});

test("verifies the exact visible analysis result across grouped and split Chromium names", () => {
  const names = (...items) => items.map(name => ({ name, role: "ControlType.Text", offscreen: false }));
  const result = { score: 42.5, interpretation: "inconclusive", detectorVersion: "frontier-detectra-2026-08-v2" };
  const detector = `Detector ${result.detectorVersion}`;
  assert.doesNotThrow(() => assertNativeResult(names(`AI evidence score42.5 / 100\nInconclusive\n${detector}`), result));
  assert.doesNotThrow(() => assertNativeResult(names("AI evidence", "score", "42.5", "/", "100", "Inconclusive", "Detector", result.detectorVersion), result));
  assert.throws(() => assertNativeResult(names("AI evidence score 0 / 100 Inconclusive", detector), result), /numerator/);
  assert.throws(() => assertNativeResult(names("AI evidence score 42.5 / 100 Low evidence", detector), result), /interpretation/);
  assert.throws(() => assertNativeResult(names("AI evidence score 42.5 / 100 Inconclusive", `${detector}.1`), result), /version/);
  assert.throws(() => assertNativeResult([
    ...names("AI evidence score 42.5 / 100 Inconclusive"), { name: detector, offscreen: true },
  ], result), /version/);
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

test("selects explicit native Simple and Advanced interfaces using mounted shell labels", async () => {
  let current = "Simple";
  const actions = [];
  const ui = {
    async snapshot(panel, options) {
      assert.equal(panel, null);
      assert.equal(options.includeOffscreen, true);
      return [
        { name: "Assets", role: "ControlType.Button", offscreen: false },
        { name: current === "Simple" ? "Models" : "Model Manager", role: "ControlType.Text" },
        { name: current === "Simple" ? "Model Manager" : "Models", role: "ControlType.Button", offscreen: true },
        { name: "Assets", role: "ControlType.Button", offscreen: false },
      ];
    },
    async find(target) {
      if (target.name === "Switch to Advanced UI" || target.name === "Simple" && current === "Advanced") {
        return { name: target.name, enabled: true };
      }
      return null;
    },
    async act(action, target) {
      assert.equal(action, "invoke");
      assert.equal(target.reveal, true);
      actions.push(target.name);
      current = target.name === "Switch to Advanced UI" ? "Advanced" : "Simple";
    },
  };
  assert.equal((await ensureInterfaceMode(ui, "Advanced")).navigation.name, "Models");
  assert.equal((await ensureInterfaceMode(ui, "Advanced")).mode, "Advanced");
  assert.equal((await ensureInterfaceMode(ui, "Simple")).navigation.name, "Model Manager");
  assert.deepEqual(actions, ["Switch to Advanced UI", "Simple"]);
});
