import assert from "node:assert/strict";
import test from "node:test";
import { STARVECTOR_MODELS_ROOT, main, requireMetricsPython, starvectorTerminalRoots } from "./starvector-terminal-host-roots.mjs";

const hostRun = (calls) => (bin, args) => {
  calls.push([bin, ...args]);
  return "/dev-host-root/hosts/mac-a/locks\n";
};

test("terminal roots default to the models share and this host's dev-host cache", () => {
  const calls = [];
  const out = main(["terminal"], { DEV_HOST_ROOT: "/dev-host-root", DEV_HOST_BIN: "/bin/dev-host" }, hostRun(calls));
  assert.deepEqual(calls, [["/bin/dev-host", "lock-dir"]]);
  assert.equal(out, [
    `STARVECTOR_TERMINAL_ROOT=${STARVECTOR_MODELS_ROOT}/starvector-terminal`,
    `STARVECTOR_TERMINAL_WEIGHTS_ROOT=${STARVECTOR_MODELS_ROOT}/starvector-terminal/weights`,
    `STARVECTOR_TERMINAL_METRICS_ROOT=${STARVECTOR_MODELS_ROOT}/starvector-terminal/metrics`,
    "STARVECTOR_TERMINAL_METRICS_VENV=/dev-host-root/hosts/mac-a/cache/sceneworks/starvector-metrics",
    "STARVECTOR_TERMINAL_METRICS_PYTHON=/dev-host-root/hosts/mac-a/cache/sceneworks/starvector-metrics/bin/python",
    "",
  ].join("\n"));
});

test("runner environment overrides win over each default", () => {
  const roots = starvectorTerminalRoots({ STARVECTOR_TERMINAL_ROOT: "/r", STARVECTOR_TERMINAL_WEIGHTS_ROOT: "/w", STARVECTOR_TERMINAL_METRICS_PYTHON: "/venv/bin/python" }, () => assert.fail("host folder is not needed"));
  assert.deepEqual(roots, { STARVECTOR_TERMINAL_ROOT: "/r", STARVECTOR_TERMINAL_WEIGHTS_ROOT: "/w", STARVECTOR_TERMINAL_METRICS_ROOT: "/r/metrics", STARVECTOR_TERMINAL_METRICS_VENV: "/venv", STARVECTOR_TERMINAL_METRICS_PYTHON: "/venv/bin/python" });
  assert.throws(() => starvectorTerminalRoots({ STARVECTOR_TERMINAL_METRICS_VENV: "/a", STARVECTOR_TERMINAL_METRICS_PYTHON: "/b/bin/python" }, () => "/h"), /must be bin\/python inside/);
  assert.throws(() => starvectorTerminalRoots({ STARVECTOR_TERMINAL_ROOT: "relative" }, () => "/h"), /absolute single-line/);
});

test("a missing DEV_HOST_ROOT fails naming it, and the source root needs no host folder", () => {
  assert.throws(() => main(["terminal"], {}, () => assert.fail("dev-host must not run")), /DEV_HOST_ROOT is not set/);
  assert.throws(() => main(["owned-metrics-venv"], {}, () => assert.fail("dev-host must not run")), /DEV_HOST_ROOT is not set/);
  assert.equal(main(["source"], {}), `STARVECTOR_SOURCE_ROOT=${STARVECTOR_MODELS_ROOT}/starvector-terminal-source\n`);
  assert.equal(main(["source"], { STARVECTOR_SOURCE_ROOT: "/s" }), "STARVECTOR_SOURCE_ROOT=/s\n");
  assert.equal(main(["owned-metrics-venv"], { DEV_HOST_ROOT: "/dev-host-root", DEV_HOST_BIN: "/bin/dev-host" }, hostRun([])), "/dev-host-root/hosts/mac-a/cache/sceneworks/starvector-metrics\n");
  assert.throws(() => main(["bogus"], {}), /usage/);
});

test("readiness and terminal jobs fail clearly when this host has no metrics venv", () => {
  const env = { STARVECTOR_TERMINAL_METRICS_PYTHON: "/h/cache/sceneworks/starvector-metrics/bin/python" };
  assert.throws(() => requireMetricsPython(env, () => false), /metrics Python \/h\/cache\/sceneworks\/starvector-metrics\/bin\/python is missing on this host.*run starvector-terminal-provision\.yml on this host/);
  assert.equal(requireMetricsPython(env, () => true), "");
  assert.throws(() => requireMetricsPython({}, () => true), /STARVECTOR_TERMINAL_METRICS_PYTHON is not set/);
  assert.throws(() => main(["require-metrics-python"], { STARVECTOR_TERMINAL_METRICS_PYTHON: "/nonexistent-starvector-fixture/bin/python" }), /missing on this host/);
});
