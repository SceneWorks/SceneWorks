import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { assertFixtureChildSucceeded, externalFixtureSkip, platformFixtureSkip } from "./test-platform-capabilities.mjs";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";

import { validateWatchdogEventChain } from "./run-ltx-safety-canary.mjs";

// Only real POSIX process/socket fixtures need this contract. Parser/injected
// telemetry tests below remain ordinary tests on Windows; Linux is NOT excluded.
const posixProcessFixture = { skip: platformFixtureSkip("posix-processes") };

const execFileAsync = promisify(execFile);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const WATCHDOG = path.join(ROOT, "scripts/memory-calibration-watchdog.py");

// The wall-clock ceiling is a backstop behind the serialized attestation barriers, never
// the property a test asserts. A flat budget quietly turns into a real deadline as the
// parallel suite grows, so derive it the way the provider-phase test already does: the
// startup window plus one aggregate telemetry window per barrier (payload, ACK, GO, DONE,
// BYE and the spawn itself) and per advertised provider phase. The historical flat value
// stays as a floor so runs configured with a tight telemetry timeout keep their slack.
const ATTESTATION_HANDSHAKE_BARRIERS = 6;
const MIN_MAX_RUNTIME_SECONDS = 2;
// The production tolerance window is 60 s of wall clock (sc-22738). A suite cannot wait that out,
// so every harness that drives a fault to its escalation passes an explicit short window; the
// property under test is the WINDOW, never its production length.
const TEST_TELEMETRY_FAULT_WINDOW = "0.25";
// Every guard this suite drives reads its POLICY timing — sample cadence, telemetry fault window,
// runtime ceiling, child-attestation window — from a quantized clock. The waits stay real, so the
// guarded process group, the sentinel and the SIGTERM->SIGKILL escalation are the production ones;
// what stops being real is the READING. A tick advances the guard's clock by exactly the interval
// it asked for rather than by the interval a loaded host actually delivered, so "how many faults
// fit in a 0.25 s window" is a property of the watchdog rather than of the runner's scheduler.
// Before this, one 0.15 s hiccup on a shared runner burned a whole window in two ticks (sc-22738).
const VIRTUAL_CLOCK = "SCENEWORKS_WATCHDOG_TEST_CLOCK";
const SAMPLE_INTERVAL = 0.02;
// Fault window for the timeline tests. Short enough that a run reaches its end in ten ticks, and
// a round multiple of the sample interval so "the tick that filled the window" is one exact tick.
const TIMELINE_FAULT_WINDOW = 0.2;
function withVirtualClock(environment = process.env) {
  return { ...environment, [VIRTUAL_CLOCK]: "quantized" };
}

const fixtureRoots = new Set();

async function fixture() {
  const root = await mkdtemp(path.join(tmpdir(), "sc19642-watchdog-"));
  fixtureRoots.add(root);
  const program = path.join(root, "tree.py");
  await writeFile(program, String.raw`import os, signal, subprocess, sys, time
mode, pid_file, telemetry_file, event_file = sys.argv[1:]
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child_code = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_DFL); time.sleep(60)" if mode in ("complete", "complete-on-release") else "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
child = None if mode == "delayed-child" else subprocess.Popen([sys.executable, "-c", child_code])
if mode == "delayed-hold":
    time.sleep(3)
with open(pid_file, "w") as output:
    output.write(f"{os.getpid()}\n")
    if child:
        output.write(f"{child.pid}\n")
    output.flush()
if mode == "delayed-child":
    time.sleep(0.05)
    child = subprocess.Popen([sys.executable, "-c", child_code])
    with open(pid_file, "a") as output:
        output.write(f"{child.pid}\n")
        output.flush()
elif mode == "high":
    time.sleep(0.15)
    open(telemetry_file, "w").write("100\n")
elif mode == "lost":
    time.sleep(0.15)
    os.unlink(telemetry_file)
elif mode in ("complete", "complete-on-release"):
    if mode == "complete":
        time.sleep(0.3)
    else:
        while not os.path.exists(event_file + ".complete"):
            time.sleep(0.01)
    child.terminate()
    child.wait()
    raise SystemExit(0)
elif mode == "root-exit":
    raise SystemExit(7)
elif mode == "event-failure":
    # The monitor may not have written its first event when this child starts
    # on a busy CI host. Wait for the file before replacing it with a directory.
    deadline = time.monotonic() + 5
    while not os.path.isfile(event_file) and time.monotonic() < deadline:
        time.sleep(0.01)
    os.unlink(event_file)
    os.mkdir(event_file)
time.sleep(60)
`);
  return {
    root,
    program,
    pids: path.join(root, "pids"),
    telemetry: path.join(root, "telemetry"),
    events: path.join(root, "events"),
  };
}

async function teardownFixtures() {
  const roots = [...fixtureRoots];
  fixtureRoots.clear();
  await Promise.all(roots.map((root) => rm(root, { recursive: true, force: true })));
}

test.after(teardownFixtures);

async function run(
  mode, ceiling, telemetry = 1, maxRuntimeSeconds = null, sampleInterval = "0.02",
  { recordingSleep = false } = {},
) {
  const files = await fixture();
  await writeFile(files.telemetry, `${telemetry}\n`);
  const args = [
    WATCHDOG,
    "--max-footprint-bytes", `${ceiling}`,
    "--sample-interval", sampleInterval,
    "--telemetry-timeout", "0.2",
    "--telemetry-fault-window", TEST_TELEMETRY_FAULT_WINDOW,
    "--term-grace", "0.1",
    "--event-file", files.events,
    "--telemetry-file", files.telemetry,
    "--allow-synthetic-telemetry",
    "--", "python3", files.program, mode, files.pids, files.telemetry, files.events,
  ];
  if (maxRuntimeSeconds !== null) {
    args.splice(3, 0, "--max-runtime-seconds", `${maxRuntimeSeconds}`);
  }
  let status = 0;
  let recorded = null;
  if (recordingSleep) {
    ({ status, recorded } = await runRecordingSleep(files, args));
  } else {
    try {
      await execFileAsync("python3", args, { timeout: 60_000, env: withVirtualClock() });
    } catch (error) {
      status = error.code;
    }
  }
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
  // No elapsed figure is returned on purpose: nothing in this suite may assert on how long a
  // run took. Every timing claim is read out of the guard's own event log instead.
  return { status, events, pids, recorded };
}

// Drive the guard through a recording launcher: it wraps CLOCK.sleep to record every requested
// policy sleep AND synchronize on the guarded child's PID file before the FIRST sleep without
// advancing the virtual clock. The wait is fixture synchronization, not timeout inflation — the
// runtime deadline is still charged to CLOCK alone, so a host that takes a beat to start the real
// child cannot turn "correct guard, missing pids file" into an ENOENT residue assertion. Used only
// by the short-runtime wall-clock tests (--max-runtime-seconds well below a cold interpreter's
// startup), never by the ceiling/telemetry tests.
async function runRecordingSleep(files, args) {
  const launcher = `${files.program}.recording-sleep.py`;
  await writeFile(launcher, String.raw`import importlib.util, json, os, sys, time
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
recorded = []
original_sleep = module.CLOCK.sleep
sync = {"ready": False}
def recording_sleep(seconds):
    recorded.append(seconds)
    if not sync["ready"]:
        sync["ready"] = True
        deadline = time.monotonic() + 60
        while not os.path.exists(${JSON.stringify(files.pids)}):
            if time.monotonic() >= deadline:
                raise RuntimeError("fixture PID readiness exceeded harness backstop")
            time.sleep(0.02)
    return original_sleep(seconds)
module.CLOCK.sleep = recording_sleep
sys.argv = ${JSON.stringify(args)}
status = module.guard(module.parse_args())
print(json.dumps(recorded))
raise SystemExit(status)
`);
  let status = 0;
  let stdout = "";
  try {
    ({ stdout } = await execFileAsync("python3", [launcher],
      { timeout: 60_000, env: withVirtualClock() }));
  } catch (error) {
    status = error.code;
    stdout = error.stdout ?? "";
  }
  return { status, recorded: JSON.parse(stdout) };
}

async function waitForJsonEvent(file, predicate) {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    const bytes = await readFile(file, "utf8").catch(() => "");
    const events = bytes.trim() ? bytes.trim().split("\n").map(JSON.parse) : [];
    const found = events.find(predicate);
    if (found) return found;
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  throw new Error(`event never appeared in ${file}`);
}

async function waitForFile(file) {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (await readFile(file, "utf8").catch(() => "")) return;
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  throw new Error(`file never appeared: ${file}`);
}

const HARNESS_BACKSTOP_MS = 60_000;

function withBackstop(promise, label) {
  let timer;
  const backstop = new Promise((_, reject) => {
    timer = setTimeout(
      () => reject(new Error(
        `watchdog ${label} overran the ${HARNESS_BACKSTOP_MS}ms harness backstop`)),
      HARNESS_BACKSTOP_MS,
    );
  });
  return Promise.race([promise, backstop]).finally(() => clearTimeout(timer));
}

async function awaitReadiness(check, label, closed) {
  const deadline = Date.now() + HARNESS_BACKSTOP_MS;
  for (;;) {
    const found = await check();
    if (found) return found;
    if (Date.now() >= deadline) {
      throw new Error(`watchdog ${label} overran the ${HARNESS_BACKSTOP_MS}ms harness backstop`);
    }
    let timer;
    const tick = new Promise((resolve) => { timer = setTimeout(resolve, 20); });
    const outcome = await Promise.race([closed.then(() => "exited"), tick])
      .finally(() => clearTimeout(timer));
    if (outcome === "exited") {
      throw new Error(`watchdog exited before ${label}`);
    }
  }
}

async function killOwnedFixtureGroup(child, files) {
  // The sentinel waits for its root after release; monitor death alone does NOT reap the group.
  // Reuse the production exact-identity checks before signalling any numeric process group.
  await execFileAsync("python3", ["-c", String.raw`import importlib.util, json, os, signal, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
event_file = Path(${JSON.stringify(files.events)})
events = [json.loads(line) for line in event_file.read_text().splitlines()] if event_file.is_file() else []
started = next((event for event in events if event.get("event") == "started"), None)
anchors = [module.Identity(item["pid"], item["pgid"], "", item["started"])
           for item in started["processIdentities"]] if started else []
if not anchors:
    # A launch can fail before emitting started. Its unreaped, direct session-leader child is
    # still owned by this live guard, not inferred from a stale fixture PID file.
    for pid, parent in module.parent_pids().items():
        if parent == ${JSON.stringify(child.pid ?? null)}:
            identity = module.process_identity(pid)
            if identity and identity.pgid == identity.pid:
                anchors.append(identity)
for pgid in {anchor.pgid for anchor in anchors}:
    if not any(module.identity_is_live(anchor) for anchor in anchors if anchor.pgid == pgid):
        continue
    members = module.group_identities(pgid)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 60
    while any(module.identity_is_live(member) for member in members):
        if time.monotonic() >= deadline:
            raise RuntimeError("owned fixture group survived cleanup")
        time.sleep(0.02)
`], { timeout: HARNESS_BACKSTOP_MS, env: withVirtualClock() });
}

async function stopWatchdog(child, closed, files, force = false) {
  if (!child.pid) return await closed;
  if (child.exitCode === null && child.signalCode === null) {
    child.kill("SIGTERM"); // graceful: the guard's own group.terminate reaps the exact owned group
  }
  try {
    if (force) throw new Error("injected unresponsive guard");
    return await withBackstop(closed, `${child.pid} close`);
  } catch {
    let status;
    try { await killOwnedFixtureGroup(child, files); }
    finally {
      child.kill("SIGKILL");
      status = await withBackstop(closed, `${child.pid} close after SIGKILL`);
    }
    return status;
  }
}

async function controlled(mode, action, { python = "python3" } = {}) {
  const files = await fixture();
  await writeFile(files.telemetry, "1\n");
  const child = spawn(python, [
    WATCHDOG,
    "--max-footprint-bytes", "100",
    "--sample-interval", "0.02",
    "--telemetry-timeout", "0.2",
    "--telemetry-fault-window", TEST_TELEMETRY_FAULT_WINDOW,
    "--term-grace", "0.1",
    "--event-file", files.events,
    "--telemetry-file", files.telemetry,
    "--allow-synthetic-telemetry",
    "--", "python3", files.program, mode, files.pids, files.telemetry, files.events,
  ], { stdio: "ignore", env: withVirtualClock() });
  // Install the error/close observers before any await: a spawn failure rejects, a normal exit
  // resolves, and once-listeners self-remove so nothing lingers on the child.
  const closed = new Promise((resolve, reject) => {
    child.once("error", reject);
    child.once("close", resolve);
  });
  // Readiness starts with asynchronous file IO. Handle spawn rejection now, not after that IO.
  // The original promise still rejects for every caller that awaits it.
  closed.catch(() => {});
  try {
    const started = await awaitReadiness(async () => {
      const bytes = await readFile(files.events, "utf8").catch(() => "");
      const events = bytes.trim() ? bytes.trim().split("\n").map(JSON.parse) : [];
      return events.find((event) => event.event === "started");
    }, "started", closed);
    await awaitReadiness(async () => {
      const bytes = await readFile(files.events, "utf8").catch(() => "");
      const events = bytes.trim() ? bytes.trim().split("\n").map(JSON.parse) : [];
      return events.find((event) => event.event === "sample");
    }, "sample", closed);
    await awaitReadiness(
      async () => (await readFile(files.pids, "utf8").catch(() => "")), "pids", closed);
    await withBackstop(action(child, started, files), "action");
    // Happy path: the action delivered its own signal, so the guard closes itself; do not SIGTERM
    // it here. Kept inside the try so a close that never arrives still routes through stopWatchdog
    // instead of leaking the live watchdog.
    const status = await withBackstop(closed, `${child.pid} close`);
    const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
    const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
    return { status, pids, events };
  } catch (error) {
    // Every failure path (including a missed "started" or a close that never arrives) shuts the
    // owned group down, then surfaces the original error.
    await stopWatchdog(child, closed, files);
    throw error;
  }
}

function assertGone(pid) {
  assert.throws(() => process.kill(pid, 0), (error) => error.code === "ESRCH", `pid ${pid} survived`);
}

async function runWithMockedProductionTelemetry(files, childCommand, options = {}) {
  const {
    telemetryTimeout = 0.5, actualHostMemory = 1000, requestedHostMemory = 1000,
    childAttestationTimeout = 1, maxRuntimeSeconds = null,
    telemetryFaultWindow = TEST_TELEMETRY_FAULT_WINDOW,
    requireProviderPhases = false,
    providerPhaseProfile = "campaign-entry",
    memoryFreePercent = 90, memoryFreeBytes = 900, swapFreeBytes = 900,
    pressureSamples = [[memoryFreePercent, memoryFreeBytes, swapFreeBytes]],
    pressureFailureAt = null,
    environment = process.env,
  } = options;
  const pressureFailureAtPython = pressureFailureAt === null ? "None" : String(pressureFailureAt);
  // The phase count comes from the watchdog's own profile table, so the derived deadline
  // cannot drift from the protocol it bounds.
  const providerPhaseProfilePython = requireProviderPhases
    ? JSON.stringify(providerPhaseProfile) : "None";
  const providerPhaseCountPython =
    `len(module.PROVIDER_PHASE_PROFILES.get(${providerPhaseProfilePython}, ()))`;
  const maxRuntimePython = maxRuntimeSeconds === null
    ? `max(${MIN_MAX_RUNTIME_SECONDS}, ${childAttestationTimeout}`
      + ` + (${providerPhaseCountPython} + ${ATTESTATION_HANDSHAKE_BARRIERS})`
      + ` * ${telemetryTimeout})`
    : String(maxRuntimeSeconds);
  // Harness backstop only: it must stay clear of the watchdog's own derived deadline so a
  // real hard stop, not this timeout, is always what a test observes. The longest phase
  // profile today is ten phases; the bound is deliberately looser than that.
  // The FLOOR is what a slow runner tests. Under the quantized clock the guard's deadlines are
  // counted in ticks, and a tick costs real seconds — a census subprocess plus a socket poll —
  // so a 75-tick startup window that takes four seconds on an idle laptop takes multiples of
  // that on a cold hosted runner, with the guard having been exactly as patient in its own time
  // base. A ten-second floor turned that into a SIGTERM the assertions read as the wrong exit
  // status (sc-22738). The floor is now an order of magnitude past the local timing; nothing
  // asserts on it, so its only cost is how long a genuine hang takes to surface.
  const harnessTimeoutMs = Math.max(60_000, Math.round(1_000 * (6 + (maxRuntimeSeconds
    ?? Math.max(MIN_MAX_RUNTIME_SECONDS, childAttestationTimeout
      + (16 + ATTESTATION_HANDSHAKE_BARRIERS) * telemetryTimeout)))));
  const launcher = `${files.program}.production-watchdog.py`;
  await writeFile(launcher, String.raw`import importlib.util, sys
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
class Footprint:
    def sample(self, pids, timeout, required=()): return 1
class Pressure:
    def __init__(self, host_memory_bytes): self.index = 0
    def sample(self, timeout):
        if self.index == ${pressureFailureAtPython}:
            raise RuntimeError("injected startup pressure failure")
        samples = ${JSON.stringify(pressureSamples)}
        values = samples[min(self.index, len(samples) - 1)]
        self.index += 1
        return module.HostPressure(*values)
module.DarwinFootprintSampler = Footprint
module.DarwinHostPressureSampler = Pressure
module.DarwinHostPressureSampler.actual_host_memory_bytes = staticmethod(
    lambda timeout: ${actualHostMemory})
sys.argv = [${JSON.stringify(WATCHDOG)},
    "--max-footprint-bytes", "100", "--max-runtime-seconds",
    str(${maxRuntimePython}),
    "--host-memory-bytes", ${JSON.stringify(String(requestedHostMemory))},
    "--min-memory-free-bytes", "100",
    "--sample-interval", "0.02",
    "--telemetry-timeout", ${JSON.stringify(String(telemetryTimeout))},
    "--telemetry-fault-window", ${JSON.stringify(String(telemetryFaultWindow))},
    "--child-attestation-timeout", ${JSON.stringify(String(childAttestationTimeout))},
    "--term-grace", "0.1", "--event-file", ${JSON.stringify(files.events)},
    "--require-child-attestation", ${requireProviderPhases
      ? `"--require-provider-phases", "--provider-phase-profile", ${JSON.stringify(providerPhaseProfile)},`
      : ""}
    "--", *${JSON.stringify(childCommand)}]
raise SystemExit(module.guard(module.parse_args()))
`);
  return execFileAsync("python3", [launcher],
    { timeout: harnessTimeoutMs, env: withVirtualClock(environment) });
}

test("physical-footprint hard stop terminates the responsive owned group with no residue", posixProcessFixture, async () => {
  const result = await run("high", 100);
  assert.equal(result.status, 97);
  assert.ok(result.events.some((event) =>
    event.event === "hard_stop" && event.reason.includes("physical_footprint")));
  assert.equal(result.events.at(-1).event, "terminated");
  // "The group came down promptly" is a claim about the guard's own record, not about the
  // seconds a loaded runner spent scheduling it: nothing is sampled, tolerated or re-observed
  // between the stop and the escalation. A wall-clock bound here said less and flaked more.
  const names = result.events.map((event) => event.event);
  assert.equal(names.indexOf("terminated") - names.indexOf("hard_stop"), 1);
  result.pids.forEach(assertGone);
});

test("loss of telemetry fails closed and terminates the owned group", posixProcessFixture, async () => {
  const result = await run("lost", 100);
  assert.equal(result.status, 97);
  assert.ok(result.events.some((event) =>
    event.event === "hard_stop" && event.reason.includes("telemetry_lost")));
  result.pids.forEach(assertGone);
});

test("the ceiling comparison is mutation-sensitive at the exact boundary", posixProcessFixture, async () => {
  const below = await run("complete", 100, 99);
  assert.equal(below.status, 0);
  const at = await run("high", 99, 98);
  assert.equal(at.status, 97);
  assert.ok(at.events.some((event) => event.reason?.includes("at_or_above_99")));
  at.pids.forEach(assertGone);
});

test("a wall-time ceiling caps the requested policy sleep and removes the owned group", async () => {
  // The property is the policy sleep the guard ASKS for, never how many real seconds a loaded
  // runner spent: event timestamps are time.time() wall clock, so a "< 2" bound on them measured
  // the scheduler, not the cap. run() with `recordingSleep` records every requested CLOCK.sleep
  // (while also synchronizing on the guarded child's PID file, so a slow host cannot ENOENT), and
  // asserts the 2 s sample interval is capped at the 0.2 s runtime deadline by the same virtual
  // clock the other timing assertions read.
  const result = await run("hold", 100, 1, 0.2, "2", { recordingSleep: true });
  assert.equal(result.status, 97);
  const stopped = result.events.find((event) =>
    event.event === "hard_stop" && event.reason.includes("runtime_at_or_above_0.2s"));
  assert.ok(stopped);
  assert.ok(result.recorded.length >= 1, "the guard never requested a runtime sleep");
  assert.ok(result.recorded.every((seconds) => seconds <= 0.2),
    `a requested policy sleep overran the runtime ceiling: ${JSON.stringify(result.recorded)}`);
  result.pids.forEach(assertGone);
});

test("a slow guarded child that writes its PID file after the virtual deadline is still observed", async () => {
  // The guarded child deliberately delays its PID write (0.3 s) past the 0.2 s virtual runtime
  // deadline. Without run()'s fixture-synchronization wait — real and clock-free, so the policy
  // sleep is still capped at exactly 0.2 s — the residue assertion below would ENOENT on any host.
  const result = await run("delayed-hold", 100, 1, 0.2, "2", { recordingSleep: true });
  assert.equal(result.status, 97);
  assert.ok(result.recorded.every((seconds) => seconds <= 0.2),
    `a requested policy sleep overran the runtime ceiling: ${JSON.stringify(result.recorded)}`);
  result.pids.forEach(assertGone);
});

test("a probe stopped by its wall-clock budget takes the ceiling stop's exact path, and says so in the runner's spelling", posixProcessFixture, async () => {
  // sc-22738: this is the trigger `scripts/measure-memory-catalog.mjs` now arms on every guarded
  // probe (`--max-runtime-seconds`, from `--probe-budget-minutes`). Two properties are asserted
  // together because the runner depends on both:
  //
  //   1. the SPELLING. The runner classifies the stop by parsing this reason
  //      (`RUNTIME_BUDGET_STOP_PATTERN`); the two scripts agree on a string and nothing else would
  //      notice it drifting. Note the FLOAT: argparse types the budget as a float, so a 3-second
  //      budget spells `runtime_at_or_above_3.0s`, not `_3s`.
  //   2. the PATH. A runtime stop is not a second kill path bolted on beside the ceiling's: the
  //      hard stop is emitted, the group takes the same SIGTERM→SIGKILL escalation, the same
  //      `terminated` event closes the log, and the same 97 leaves the shell. A wedged probe is
  //      being killed through a live Metal command buffer, and there is exactly one way to do that.
  const budget = await run("hold", 100, 1, 0.2, "2", { recordingSleep: true });
  const ceilingStop = await run("high", 99, 98);
  assert.equal(budget.status, 97);
  assert.equal(budget.status, ceilingStop.status, "both stops leave the same status");
  const stopped = budget.events.find((event) => event.event === "hard_stop");
  assert.equal(stopped.reason, "runtime_at_or_above_0.2s");
  // The runner's own parser, spelled here so a change to either side reds this test.
  assert.match(`watchdog hard stop: ${stopped.reason}`, /^watchdog hard stop: runtime_at_or_above_(\d+(?:\.\d+)?)s$/);
  for (const result of [budget, ceilingStop]) {
    const events = result.events.map((event) => event.event);
    assert.equal(events.at(-1), "terminated", "the same terminal event closes both logs");
    assert.equal(
      events.indexOf("terminated") - events.indexOf("hard_stop"), 1,
      "the stop is followed immediately by the escalation, on both",
    );
    result.pids.forEach(assertGone);
  }
});

test("cleanup crossing the deadline cannot relabel an earlier telemetry failure", posixProcessFixture, async () => {
  const files = await fixture();
  const launcher = `${files.program}.predeadline-failure.py`;
  // The cleanup that crosses the deadline is charged to the guard's OWN clock, not to a real
  // sleep. The guard reads every policy deadline through CLOCK, so a real sleep never actually
  // moved the runtime deadline under this suite's quantized clock — it only made the run long
  // enough for the tick accumulation to reach it, which is a property of the runner's scheduler
  // and cost a hosted runner ten seconds of `ps` spawns (sc-22738). Advancing the clock inside
  // the delayed refresh states the timeline exactly: the deadline is crossed DURING the cleanup
  // that follows the telemetry failure, in the only time base the guard can observe.
  await writeFile(launcher, String.raw`import importlib.util, sys
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
state = {"samples": 0, "failed": False, "delayed": False}
class Footprint:
    def sample(self, pids, timeout, required=()):
        state["samples"] += 1
        if state["samples"] == 1: return 1
        state["failed"] = True
        raise RuntimeError("predeadline_source_failure")
original_refresh = module.OwnedGroup.refresh
def delayed_refresh(self):
    if state["failed"] and not state["delayed"]:
        state["delayed"] = True
        module.CLOCK.advance(1.1)
    return original_refresh(self)
module.DarwinFootprintSampler = Footprint
module.OwnedGroup.refresh = delayed_refresh
sys.argv = [${JSON.stringify(WATCHDOG)},
    "--max-footprint-bytes", "100", "--max-runtime-seconds", "1",
    "--sample-interval", "0.02", "--telemetry-timeout", "0.2",
    "--term-grace", "0.1", "--event-file", ${JSON.stringify(files.events)},
    "--", "python3", ${JSON.stringify(files.program)}, "hold",
    ${JSON.stringify(files.pids)}, ${JSON.stringify(files.telemetry)},
    ${JSON.stringify(files.events)}]
raise SystemExit(module.guard(module.parse_args()))
`);
  let status = 0;
  try {
    // Harness backstop only, never the property under test: the guard's own virtual deadline
    // ends this run inside a handful of ticks, so this bound is an order of magnitude past the
    // local timing purely so a cold hosted interpreter cannot turn a slow start into a SIGTERM
    // that the assertion below would read as the wrong exit status.
    await execFileAsync("python3", [launcher],
      { timeout: 60_000, env: withVirtualClock() });
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 97);
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  const stopped = events.find((event) => event.event === "hard_stop");
  assert.match(stopped.reason, /^telemetry_lost:RuntimeError:predeadline_source_failure$/);
  assert.doesNotMatch(stopped.reason, /runtime_at_or_above/);
  const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
  pids.forEach(assertGone);
});

test("host memory and swap floors are enforced inside the owned-group watchdog", posixProcessFixture, async () => {
  const files = await fixture();
  const pressure = `${files.pids}.pressure`;
  await writeFile(files.telemetry, "1\n");
  await writeFile(pressure, JSON.stringify({
    memoryFreePercent: 49,
    memoryFreeBytes: 99,
    swapFreeBytes: 100,
  }));
  let status = 0;
  try {
    await execFileAsync("python3", [
      WATCHDOG, "--max-footprint-bytes", "1000",
      "--host-memory-bytes", "1000", "--min-memory-free-bytes", "100",
      "--min-swap-free-bytes", "100", "--sample-interval", "0.02",
      "--telemetry-timeout", "0.2", "--term-grace", "0.1",
      "--event-file", files.events, "--telemetry-file", files.telemetry,
      "--host-pressure-file", pressure, "--allow-synthetic-telemetry",
      "--", "python3", files.program, "hold", files.pids, files.telemetry, files.events,
    ], { timeout: 60_000, env: withVirtualClock() });
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 97);
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.ok(events.some((event) =>
    event.event === "hard_stop" && event.reason.includes("host_memory_free_below_100")));
  assert.equal(
    await readFile(files.pids, "utf8").catch(() => ""), "",
    "unsafe initial host pressure must refuse before the guarded command starts",
  );
});

test("the monitor samples before child release and requires ACK before allocation release", posixProcessFixture, async () => {
  const files = await fixture();
  const attester = `${files.program}.attest.py`;
  const launched = `${files.pids}.launched`;
  await writeFile(attester, String.raw`import json, os, socket, sys
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
def line():
    data = b""
    while not data.endswith(b"\n"): data += sock.recv(1)
    return data.decode().strip()
payload = json.loads(line())
assert "minSwapFreeBytes" not in payload
assert "minInitialMemoryFreePercent" not in payload
nonce = payload["nonce"]
sock.sendall(f"ACK {nonce}\n".encode())
release = line()
assert release == f"GO {nonce}"
open(sys.argv[1], "w").write("released\n")
sock.sendall(f"DONE {nonce}\n".encode())
while True:
    message = line()
    if message == f"BYE {nonce}": break
    assert message == f"PING {nonce}"
`);
  await runWithMockedProductionTelemetry(files, ["python3", attester, launched], {
    swapFreeBytes: 0,
  });
  assert.equal(await readFile(launched, "utf8"), "released\n");
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  const attested = events.findIndex((event) => event.event === "child_attested");
  assert.ok(attested > 0);
  assert.ok(events.slice(0, attested).some((event) =>
    event.event === "sample" && event.phase === "before_child_release"));
  assert.ok(events.slice(0, attested).some((event) =>
    event.event === "sample" && event.phase === "child_attested_before_allocation"));
  assert.ok(events.some((event) => event.event === "child_completed"));
  assert.ok(events.some((event) => event.event === "sample" && event.swapFreeBytes === 0),
    "swap telemetry remains present without imposing an arbitrary free-capacity floor");
});

test("authenticated provider phases are exact, monotonic and bound to terminal evidence", posixProcessFixture, async () => {
  const files = await fixture();
  const attester = `${files.program}.phases.py`;
  const phases = [
    "common_load", "primary_conditioning", "primary_denoise", "primary_decode",
    "lifecycle_warm_repeat", "lifecycle_cancel", "lifecycle_cancel_recovery",
    "lifecycle_error", "lifecycle_error_recovery", "cleanup",
  ];
  const telemetryTimeoutSeconds = 0.5;
  // Bound startup, each serialized phase/ACK barrier, and completion independently.
  const maxRuntimeSeconds = (phases.length + 2) * telemetryTimeoutSeconds;
  await writeFile(attester, String.raw`import json, os, socket
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
def line():
    data = b""
    while not data.endswith(b"\n"): data += sock.recv(1)
    return data.decode().strip()
payload = json.loads(line()); nonce = payload["nonce"]
assert payload["providerPhaseProtocol"] == "sceneworks-provider-phase-v1"
assert payload["providerPhaseProfile"] == "campaign-entry"
assert payload["providerPhases"] == ${JSON.stringify(phases)}
sock.sendall(f"ACK {nonce}\n".encode()); assert line() == f"GO {nonce}"
for sequence, name in enumerate(payload["providerPhases"], 1):
    sock.sendall(f"PHASE {nonce} {sequence} {name}\n".encode())
    while True:
        acknowledgement = line()
        if acknowledgement == f"PING {nonce}": continue
        assert acknowledgement == f"PHASE_ACK {nonce} {sequence} {name}"
        break
sock.sendall(f"DONE {nonce}\n".encode())
while True:
    message = line()
    if message == f"BYE {nonce}": break
    assert message == f"PING {nonce}"
`);
  try {
    await runWithMockedProductionTelemetry(files, ["python3", attester], {
      requireProviderPhases: true,
      maxRuntimeSeconds,
    });
  } catch (error) {
    const events = (await readFile(files.events, "utf8").catch(() => "")).trim()
      .split("\n").filter(Boolean).map(JSON.parse);
    const hardStops = events.filter((event) => event.event === "hard_stop")
      .map((event) => event.reason);
    assert.fail(
      `provider-phase watchdog unexpectedly exited ${error.code}; hard_stop=${JSON.stringify(hardStops)}; events=${JSON.stringify(events)}`,
    );
  }
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  const markers = events.filter((event) => event.event === "provider_phase");
  assert.deepEqual(markers.map((event) => event.providerPhase.name), phases);
  assert.ok(markers.every((event) => event.authenticated === true));
  const completed = events.find((event) => event.event === "child_completed");
  assert.deepEqual(completed.providerPhase, { sequence: 10, name: "cleanup" });
  for (const event of events.filter((event) => event.event === "sample"
      && event.providerPhase !== null)) {
    const preceding = markers.filter((marker) => marker.at <= event.at).at(-1);
    assert.deepEqual(event.providerPhase, preceding.providerPhase);
  }
  assert.deepEqual(events.map((event) => event.eventSequence),
    events.map((_, index) => index + 1));
  assert.equal(events[0].previousEventHash, "0".repeat(64));
  for (let index = 1; index < events.length; index += 1) {
    assert.equal(events[index].previousEventHash, events[index - 1].eventHash);
  }
  assert.ok(events.every((event) => /^[0-9a-f]{64}$/.test(event.eventHash)));
  assert.equal(events.some((event) => event.event === "hard_stop"), false);
  validateWatchdogEventChain(events);
});

test("bounded carrier profile advertises and acknowledges exactly five phases", posixProcessFixture, async () => {
  const files = await fixture();
  const attester = `${files.program}.bounded-phases.py`;
  const phases = [
    "common_load", "primary_conditioning", "primary_denoise", "primary_decode", "cleanup",
  ];
  await writeFile(attester, String.raw`import json, os, socket
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
def line():
    data = b""
    while not data.endswith(b"\n"): data += sock.recv(1)
    return data.decode().strip()
payload = json.loads(line()); nonce = payload["nonce"]
assert payload["providerPhaseProtocol"] == "sceneworks-provider-phase-v1"
assert payload["providerPhaseProfile"] == "bounded-carrier"
assert payload["providerPhases"] == ${JSON.stringify(phases)}
sock.sendall(f"ACK {nonce}\n".encode()); assert line() == f"GO {nonce}"
for sequence, name in enumerate(payload["providerPhases"], 1):
    sock.sendall(f"PHASE {nonce} {sequence} {name}\n".encode())
    while True:
        acknowledgement = line()
        if acknowledgement == f"PING {nonce}": continue
        assert acknowledgement == f"PHASE_ACK {nonce} {sequence} {name}"
        break
sock.sendall(f"DONE {nonce}\n".encode())
while True:
    message = line()
    if message == f"BYE {nonce}": break
    assert message == f"PING {nonce}"
`);
  await runWithMockedProductionTelemetry(files, ["python3", attester], {
    requireProviderPhases: true,
    providerPhaseProfile: "bounded-carrier",
  });
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.deepEqual(
    events.filter((event) => event.event === "provider_phase")
      .map((event) => event.providerPhase.name),
    phases,
  );
  assert.deepEqual(
    events.find((event) => event.event === "child_completed").providerPhase,
    { sequence: 5, name: "cleanup" },
  );
});

test("bounded campaign entry profile advertises and acknowledges exactly five phases", posixProcessFixture, async () => {
  const files = await fixture();
  const attester = `${files.program}.bounded-campaign-phases.py`;
  const phases = [
    "common_load", "primary_conditioning", "primary_denoise", "primary_decode", "cleanup",
  ];
  await writeFile(attester, String.raw`import json, os, socket
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
def line():
    data = b""
    while not data.endswith(b"\n"): data += sock.recv(1)
    return data.decode().strip()
payload = json.loads(line()); nonce = payload["nonce"]
assert payload["providerPhaseProtocol"] == "sceneworks-provider-phase-v1"
assert payload["providerPhaseProfile"] == "bounded-campaign-entry"
assert payload["providerPhases"] == ${JSON.stringify(phases)}
sock.sendall(f"ACK {nonce}\n".encode()); assert line() == f"GO {nonce}"
for sequence, name in enumerate(payload["providerPhases"], 1):
    sock.sendall(f"PHASE {nonce} {sequence} {name}\n".encode())
    while True:
        acknowledgement = line()
        if acknowledgement == f"PING {nonce}": continue
        assert acknowledgement == f"PHASE_ACK {nonce} {sequence} {name}"
        break
sock.sendall(f"DONE {nonce}\n".encode())
while True:
    message = line()
    if message == f"BYE {nonce}": break
    assert message == f"PING {nonce}"
`);
  await runWithMockedProductionTelemetry(files, ["python3", attester], {
    requireProviderPhases: true,
    providerPhaseProfile: "bounded-campaign-entry",
  });
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.deepEqual(
    events.filter((event) => event.event === "provider_phase")
      .map((event) => event.providerPhase.name),
    phases,
  );
  assert.deepEqual(
    events.find((event) => event.event === "child_completed").providerPhase,
    { sequence: 5, name: "cleanup" },
  );
  assert.equal(events.some((event) => event.event === "hard_stop"), false);
  validateWatchdogEventChain(events);
});

test("bounded campaign entry phase omissions and reordering hard-stop before completion", posixProcessFixture, async () => {
  const phases = [
    "common_load", "primary_conditioning", "primary_denoise", "primary_decode", "cleanup",
  ];
  for (const [mode, expectedReason] of [
    ["missing", /child_completed_before_provider_phase_sequence:observed_4/],
    ["reordered", /child_returned_reordered_provider_phase:expected_1:observed_2/],
  ]) {
    const files = await fixture();
    const attester = `${files.program}.bad-bounded-campaign-phase.py`;
    await writeFile(attester, String.raw`import json, os, socket, sys, time
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
def line():
    data = b""
    while not data.endswith(b"\n"): data += sock.recv(1)
    return data.decode().strip()
payload = json.loads(line()); nonce = payload["nonce"]
sock.sendall(f"ACK {nonce}\n".encode()); assert line() == f"GO {nonce}"
if sys.argv[1] == "missing":
    for sequence, name in enumerate(payload["providerPhases"][:-1], 1):
        sock.sendall(f"PHASE {nonce} {sequence} {name}\n".encode())
        while True:
            acknowledgement = line()
            if acknowledgement == f"PING {nonce}": continue
            assert acknowledgement == f"PHASE_ACK {nonce} {sequence} {name}"
            break
    sock.sendall(f"DONE {nonce}\n".encode())
else:
    sock.sendall(f"PHASE {nonce} 2 ${phases[1]}\n".encode())
time.sleep(60)
`);
    let status = 0;
    try {
      await runWithMockedProductionTelemetry(files, ["python3", attester, mode], {
        requireProviderPhases: true,
        providerPhaseProfile: "bounded-campaign-entry",
      });
    } catch (error) {
      status = error.code;
    }
    assert.equal(status, 97);
    const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
    assert.match(events.find((event) => event.event === "hard_stop").reason, expectedReason);
    assert.equal(events.at(-1).event, "terminated");
  }
});

test("an unknown provider phase profile is rejected before the guarded command starts", async () => {
  const files = await fixture();
  let status = 0;
  try {
    await runWithMockedProductionTelemetry(
      files,
      ["python3", files.program, "complete", files.pids, files.telemetry, files.events],
      { requireProviderPhases: true, providerPhaseProfile: "foreign-campaign-profile" },
    );
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 2);
  assert.equal(await readFile(files.pids, "utf8").catch(() => ""), "");
  assert.equal(await readFile(files.events, "utf8").catch(() => ""), "");
});

test("reordered or foreign provider phases hard-stop the owned group", posixProcessFixture, async () => {
  for (const [statement, expectedReason] of [
    ['sock.sendall(f"PHASE {nonce} 2 primary_conditioning\\n".encode())', /reordered_provider_phase/],
    ['sock.sendall(b"PHASE foreign 1 common_load\\n")', /foreign_provider_phase_nonce/],
  ]) {
    const files = await fixture();
    const attester = `${files.program}.bad-phase.py`;
    await writeFile(attester, String.raw`import json, os, socket, time
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
def line():
    data = b""
    while not data.endswith(b"\n"): data += sock.recv(1)
    return data.decode().strip()
payload = json.loads(line()); nonce = payload["nonce"]
sock.sendall(f"ACK {nonce}\n".encode()); assert line() == f"GO {nonce}"
${statement}
time.sleep(60)
`);
    let status = 0;
    try {
      await runWithMockedProductionTelemetry(files, ["python3", attester], {
        requireProviderPhases: true,
      });
    } catch (error) {
      status = error.code;
    }
    assert.equal(status, 97);
    const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
    assert.match(events.find((event) => event.event === "hard_stop").reason, expectedReason);
    assert.equal(events.at(-1).event, "terminated");
  }
});

test("child attestation uses a short socket path when TMPDIR is a long external path", async (t) => {
  if (process.platform !== "darwin") {
    t.skip("the production safety canary is categorically Darwin-only");
    return;
  }
  const files = await fixture();
  const longTmpRoot = await mkdtemp(path.join(tmpdir(), "sc19741-long-external-tmp-"));
  t.after(() => rm(longTmpRoot, { recursive: true, force: true }));
  const longTmp = path.join(
    longTmpRoot,
    "nested-external-campaign-directory".repeat(4),
  );
  await mkdir(longTmp, { recursive: true });
  const attester = `${files.program}.long-tmp-attest.py`;
  const socketRecord = `${files.pids}.socket`;
  await writeFile(attester, String.raw`import json, os, socket, sys
socket_path = os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"]
open(sys.argv[1], "w").write(socket_path + "\n")
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(socket_path)
def line():
    data = b""
    while not data.endswith(b"\n"): data += sock.recv(1)
    return data.decode().strip()
payload = json.loads(line()); nonce = payload["nonce"]
sock.sendall(f"ACK {nonce}\n".encode())
assert line() == f"GO {nonce}"
sock.sendall(f"DONE {nonce}\n".encode())
while True:
    message = line()
    if message == f"BYE {nonce}": break
    assert message == f"PING {nonce}"
`);
  await runWithMockedProductionTelemetry(files, ["python3", attester, socketRecord], {
    environment: { ...process.env, TMPDIR: longTmp },
  });
  const socketPath = (await readFile(socketRecord, "utf8")).trim();
  assert.equal(path.dirname(path.dirname(socketPath)), "/tmp");
  assert.ok(socketPath.length < 104, `socket path is ${socketPath.length} bytes`);
  assert.equal(socketPath.startsWith(longTmp), false);
});

test("a cold child gets a separately bounded startup window while strict telemetry continues", posixProcessFixture, async () => {
  const files = await fixture();
  const attester = `${files.program}.delayed-attest.py`;
  const telemetryTimeoutSeconds = 0.5;
  const childConnectDelaySeconds = 1.1;
  await writeFile(attester, String.raw`import json, os, socket, time
time.sleep(${childConnectDelaySeconds})
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
def line():
    data = b""
    while not data.endswith(b"\n"): data += sock.recv(1)
    return data.decode().strip()
payload = json.loads(line()); nonce = payload["nonce"]
sock.sendall(f"ACK {nonce}\n".encode())
assert line() == f"GO {nonce}"
sock.sendall(f"DONE {nonce}\n".encode())
while True:
    message = line()
    if message == f"BYE {nonce}": break
    assert message == f"PING {nonce}"
`);
  try {
    await runWithMockedProductionTelemetry(files, ["python3", attester], {
      telemetryTimeout: telemetryTimeoutSeconds,
      childAttestationTimeout: 3,
      maxRuntimeSeconds: 5,
    });
  } catch (error) {
    const events = (await readFile(files.events, "utf8").catch(() => "")).trim()
      .split("\n").filter(Boolean).map(JSON.parse);
    const hardStops = events.filter((event) => event.event === "hard_stop")
      .map((event) => event.reason);
    assert.fail(
      `cold child watchdog unexpectedly exited ${error.code}; hard_stop=${JSON.stringify(hardStops)}; events=${JSON.stringify(events)}`,
    );
  }
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  const waiting = events.filter((event) =>
    event.event === "sample" && event.phase === "awaiting_child_attestation");
  assert.ok(waiting.length >= 2, `expected repeated startup samples, saw ${waiting.length}`);
  assert.ok(
    waiting.at(-1).at - waiting[0].at > telemetryTimeoutSeconds,
    "startup samples did not span more than one aggregate telemetry window",
  );
  assert.ok(events.some((event) => event.event === "child_attested"));
  assert.ok(events.some((event) => event.event === "child_completed"));
  assert.equal(events.some((event) => event.event === "hard_stop"), false);
});

test("child startup never weakens the strict pre-allocation pressure floor", posixProcessFixture, async () => {
  const files = await fixture();
  const attester = `${files.program}.pressured-delayed-attest.py`;
  await writeFile(attester, String.raw`import os, socket, time
time.sleep(0.35)
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
time.sleep(60)
`);
  let status = 0;
  try {
    await runWithMockedProductionTelemetry(files, ["python3", attester], {
      telemetryTimeout: 0.1,
      childAttestationTimeout: 1,
      pressureSamples: [[90, 900, 900], [69, 150, 900]],
    });
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 97);
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.ok(events.some((event) =>
    event.reason?.includes("initial_host_memory_free_below_210")));
  assert.equal(events.some((event) => event.event === "child_attested"), false);
});

test("a child that cannot attest is terminated with no owned residue", posixProcessFixture, async () => {
  const files = await fixture();
  // A round multiple of the sample interval, so "the startup window, and not one tick past it"
  // is an exact tick count rather than a rounding.
  const childAttestationTimeout = 0.24;
  let status = 0;
  try {
    await runWithMockedProductionTelemetry(files, [
      "python3", files.program, "hold", files.pids, files.telemetry, files.events,
    ], { telemetryTimeout: 0.2, childAttestationTimeout });
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 97);
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.ok(events.some((event) =>
    event.reason === `child_attestation_timeout_at_or_above_${childAttestationTimeout}s`));
  // The startup window did not drift toward the far larger runtime deadline. A real-elapsed
  // bound was the flake: a cold hosted runner made the same ticks take longer in seconds without
  // the guard having been one tick more patient (sc-22738). The guard's own clock fixes the
  // count exactly — the startup window divided by the sample interval — so the assertion is on
  // the ticks the guard spent waiting, which is the quantity the claim is actually about.
  const startupSamples = events.filter((event) => event.event === "sample"
    && event.phase === "awaiting_child_attestation");
  assert.equal(startupSamples.length, Math.round(childAttestationTimeout / SAMPLE_INTERVAL));
  const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
  pids.forEach(assertGone);
});

test("a connected child that stalls before ACK remains monitored until the hard startup deadline", posixProcessFixture, async () => {
  const files = await fixture();
  const staller = `${files.program}.stall-before-ack.py`;
  await writeFile(staller, String.raw`import os, signal, socket, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1], "w").write(f"{os.getpid()}\n")
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
while not sock.recv(4096).endswith(b"\n"): pass
time.sleep(60)
`);
  const childAttestationTimeout = 1.5;
  let status = 0;
  try {
    await runWithMockedProductionTelemetry(files, ["python3", staller, files.pids], {
      telemetryTimeout: 0.1,
      childAttestationTimeout,
    });
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 97);
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.ok(events.some((event) => event.phase === "awaiting_child_ack"));
  assert.ok(events.some((event) =>
    event.reason === `child_attestation_timeout_at_or_above_${childAttestationTimeout}s`));
  // The stalled child is monitored to the deadline and not one tick past it. Which of the startup
  // ticks fall before the connection and which after it is a real-process race, so the assertion
  // is on the TOTAL, which the guard's own clock fixes exactly: the startup window divided by the
  // sample interval. A real-elapsed bound here was the flake — a loaded runner made the same 75
  // ticks take longer in seconds without the guard having been one tick less patient.
  const startupSamples = events.filter((event) => event.event === "sample"
    && ["awaiting_child_attestation", "awaiting_child_ack"].includes(event.phase));
  assert.equal(startupSamples.length, Math.round(childAttestationTimeout / SAMPLE_INTERVAL));
  assertGone(Number((await readFile(files.pids, "utf8")).trim()));
});

test("telemetry loss during child startup preserves its exact forensic category", posixProcessFixture, async () => {
  const files = await fixture();
  const delayed = `${files.program}.telemetry-loss-startup.py`;
  await writeFile(delayed, "import time; time.sleep(60)\n");
  let status = 0;
  try {
    await runWithMockedProductionTelemetry(files, ["python3", delayed], {
      telemetryTimeout: 0.1,
      childAttestationTimeout: 1,
      pressureFailureAt: 1,
    });
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 97);
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.ok(events.some((event) => event.reason?.startsWith(
    "child_attestation_telemetry_lost:RuntimeError:injected startup pressure failure")));
});

test("sentinel loss during child startup preserves the launch-sentinel category", posixProcessFixture, async () => {
  const files = await fixture();
  const killer = `${files.program}.kill-sentinel-during-startup.py`;
  await writeFile(killer, String.raw`import os, signal, sys, time
open(sys.argv[1], "w").write(f"{os.getpid()}\n")
time.sleep(0.08)
os.kill(os.getppid(), signal.SIGKILL)
time.sleep(60)
`);
  let status = 0;
  try {
    await runWithMockedProductionTelemetry(files, ["python3", killer, files.pids], {
      telemetryTimeout: 0.1,
      childAttestationTimeout: 1,
    });
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 97);
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.ok(events.some((event) => event.reason?.startsWith("launch_sentinel_lost:status_-")));
  assertGone(Number((await readFile(files.pids, "utf8")).trim()));
});

test("loss of the held attestation lease after GO hard-stops the owned group", posixProcessFixture, async () => {
  const files = await fixture();
  const disconnect = `${files.program}.disconnect.py`;
  await writeFile(disconnect, String.raw`import json, os, signal, socket, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
def line():
    data = b""
    while not data.endswith(b"\n"): data += sock.recv(1)
    return data.decode().strip()
payload = json.loads(line()); nonce = payload["nonce"]
sock.sendall(f"ACK {nonce}\n".encode())
assert line() == f"GO {nonce}"
open(sys.argv[1], "w").write(f"{os.getpid()}\n")
sock.close()
time.sleep(60)
`);
  let status = 0;
  try {
    await runWithMockedProductionTelemetry(files, ["python3", disconnect, files.pids]);
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 97);
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.ok(events.some((event) => event.reason?.includes("attestation_channel_lost")));
  const pid = Number((await readFile(files.pids, "utf8")).trim());
  assertGone(pid);
});

test("child attestation categorically rejects every synthetic telemetry surface", async () => {
  const files = await fixture();
  await writeFile(files.telemetry, "1\n");
  let status = 0;
  try {
    await execFileAsync("python3", [
      WATCHDOG, "--max-footprint-bytes", "1000", "--max-runtime-seconds", "2",
      "--host-memory-bytes", "1000", "--min-memory-free-bytes", "100",
      "--min-swap-free-bytes", "100", "--telemetry-file", files.telemetry,
      "--allow-synthetic-telemetry", "--require-child-attestation", "--",
      "python3", files.program, "hold", files.pids, files.telemetry, files.events,
    ], { timeout: 60_000, env: withVirtualClock() });
  } catch (error) {
    status = error.code;
    assert.match(error.stderr, /requires production Darwin telemetry and launch controls/);
  }
  assert.equal(status, 2);
  assert.equal(await readFile(files.pids, "utf8").catch(() => ""), "");
});

test("child attestation binds actual RAM and the two-boundary initial release floor", posixProcessFixture, async () => {
  const mismatch = await fixture();
  await assert.rejects(
    () => runWithMockedProductionTelemetry(mismatch, [
      "python3", mismatch.program, "hold", mismatch.pids, mismatch.telemetry, mismatch.events,
    ], { actualHostMemory: 999 }),
    /does not match hw\.memsize 999/,
  );
  assert.equal(await readFile(mismatch.pids, "utf8").catch(() => ""), "");

  const pressured = await fixture();
  let status = 0;
  try {
    await runWithMockedProductionTelemetry(pressured, [
      "python3", pressured.program, "hold", pressured.pids,
      pressured.telemetry, pressured.events,
    ], { memoryFreePercent: 69, memoryFreeBytes: 209 });
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 97);
  const events = (await readFile(pressured.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.ok(events.some((event) =>
    event.reason?.includes("initial_host_memory_free_below_210")));
  assert.equal(await readFile(pressured.pids, "utf8").catch(() => ""), "");
});

test("the second pre-allocation sample cannot fall back to the runtime-only floor", posixProcessFixture, async () => {
  const files = await fixture();
  const attester = `${files.program}.second-sample.py`;
  const allocated = `${files.pids}.allocated`;
  await writeFile(attester, String.raw`import json, os, socket, sys
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
def line():
    data = b""
    while not data.endswith(b"\n"):
        chunk = sock.recv(1)
        if not chunk: raise SystemExit(7)
        data += chunk
    return data.decode().strip()
payload = json.loads(line()); nonce = payload["nonce"]
sock.sendall(f"ACK {nonce}\n".encode())
assert line() == f"GO {nonce}"
open(sys.argv[1], "w").write("allocation-released\n")
`);
  let status = 0;
  try {
    await runWithMockedProductionTelemetry(files, ["python3", attester, allocated], {
      pressureSamples: [[90, 900, 900], [60, 150, 900]],
    });
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 97);
  assert.equal(await readFile(allocated, "utf8").catch(() => ""), "");
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.ok(events.some((event) => event.reason?.includes("initial_host_memory_free_below_210")));
});

test("Darwin host-pressure parsers fail closed on malformed or partial telemetry", async () => {
  const probe = await execFileAsync("python3", ["-c", String.raw`
import importlib.util, sys
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
sampler = module.DarwinHostPressureSampler
assert sampler.parse_memory_free_percent("System-wide memory free percentage: 92%\n") == 92
assert sampler.parse_swap_free_bytes("vm.swapusage: total = 4.00G used = 2.00G free = 2.00G") == 2 * 1024 ** 3
for malformed in ["", "System-wide memory free percentage: 101%", "System-wide memory free percentage: 92"]:
    try: sampler.parse_memory_free_percent(malformed)
    except (RuntimeError, ValueError): pass
    else: raise AssertionError("malformed memory pressure accepted")
try: sampler.parse_swap_free_bytes("vm.swapusage unavailable")
except RuntimeError: pass
else: raise AssertionError("missing swap telemetry accepted")
print("host pressure parsers fail closed")
`]);
  assert.match(probe.stdout, /host pressure parsers fail closed/);
});

test("every telemetry probe gets its own full budget under an aggregate staleness deadline", posixProcessFixture, async () => {
  // sc-22738, measured 2026-09-06: the census, the footprint sample and the host-pressure sample
  // drew from ONE `--telemetry-timeout`, so a slow census handed `/usr/bin/footprint` an arbitrary
  // residue of it — 0.31 s of a 1 s budget on a 38 GB process — and starved the host-pressure
  // probe to zero, manufacturing both fault kinds that then hard-stopped a 57-minute render.
  const probe = await execFileAsync("python3", ["-c", String.raw`
import importlib.util, os, sys, time
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
identity = module.process_identity(os.getpid())
# Each probe CHARGES the guard's clock for the time it claims to have spent instead of sleeping
# through it, so the staleness arithmetic below is an exact quantity rather than whatever the
# host's scheduler delivered around three real sleeps.
module.CLOCK = module.QuantizedClock()
budgets = []
class SlowCensusGroup:
    def refresh(self): module.CLOCK.advance(0.06); return [identity]
    def root_pids(self, live): return [identity.pid]
class Footprint:
    def sample(self, pids, timeout, required=()):
        budgets.append(timeout); module.CLOCK.advance(0.06); return 1
class Pressure:
    def sample(self, timeout):
        budgets.append(timeout); module.CLOCK.advance(0.06)
        return module.HostPressure(90, 900, 900)
# Three probes at 0.06s each cross a 0.1s per-probe budget in aggregate, and each still received
# the WHOLE budget: a slow census never shortens the probes that follow it.
live, footprint, pressure, elapsed = module.observe_group(
    SlowCensusGroup(), Footprint(), Pressure(), 0.1)
assert footprint == 1, footprint
assert budgets == [0.1, 0.1], budgets
assert elapsed == 0.18, elapsed
# The aggregate remains a real staleness deadline: it is exactly TELEMETRY_PROBE_BUDGETS full
# budgets, so it can never be shorter than one full sample.
assert module.TELEMETRY_PROBE_BUDGETS == 3
class Stalled:
    def sample(self, pids, timeout, required=()): module.CLOCK.advance(0.2); return 1
class StalledPressure:
    def sample(self, timeout):
        module.CLOCK.advance(0.2); return module.HostPressure(90, 900, 900)
# 0.06 + 0.2 + 0.2 = 0.46s against a 0.3s aggregate: over by a margin no jitter can close.
try: module.observe_group(SlowCensusGroup(), Stalled(), StalledPressure(), 0.1)
except TimeoutError as error: assert "0.460s of a 0.300s deadline" in str(error), error
else: raise AssertionError("the aggregate staleness deadline was not enforced")
print("independent probe budgets under one staleness deadline")
`]);
  assert.match(probe.stdout, /independent probe budgets under one staleness deadline/);
});

test("SIGINT and SIGTERM preserve shell status while cleaning the exact owned group", posixProcessFixture, async () => {
  for (const [signalName, expected] of [["SIGINT", 130], ["SIGTERM", 143]]) {
    const result = await controlled("hold", async (watchdog) => watchdog.kill(signalName));
    assert.equal(result.status, expected, signalName);
    result.pids.forEach(assertGone);
  }
});

test("a guard that exits inside the action is still observed", async () => {
  // The close observer is installed before the action runs; a guard that fully reaps during the
  // action cannot strand the awaited status (the pre-fix shape attached once("close") after the
  // action and hung here).
  const result = await controlled("hold", async (watchdog) => {
    watchdog.kill("SIGTERM");
    await new Promise((resolve) => watchdog.once("close", resolve));
  });
  assert.equal(result.status, 143);
  result.pids.forEach(assertGone);
});

// A stop signal can land anywhere in the guard, including inside the Popen bookkeeping each census
// runs. Deliver one at the two points where raising out of the handler used to lose it.
const STOP_DELIVERIES = {
  // Python discards an exception raised in a destructor: the guard ran on to its runtime ceiling.
  "in a destructor": "SignalledWhileDropped()",
  // An exception raised once Popen holds its wait lock leaves the lock held: the guard could no
  // longer reap its own group, and hung or failed with the wrong status.
  "under the wait lock": "self.child._waitpid_lock = SignalledWhileLocked()",
};
for (const [point, deliver] of Object.entries(STOP_DELIVERIES)) test(`a stop signal delivered ${point} still stops the guard`, posixProcessFixture, async () => {
  const files = await fixture();
  await writeFile(files.telemetry, "1\n");
  const args = [
    WATCHDOG,
    "--max-footprint-bytes", "100",
    "--max-runtime-seconds", "1",
    "--sample-interval", "0.02",
    "--telemetry-timeout", "0.2",
    "--telemetry-fault-window", TEST_TELEMETRY_FAULT_WINDOW,
    "--term-grace", "0.1",
    "--event-file", files.events,
    "--telemetry-file", files.telemetry,
    "--allow-synthetic-telemetry",
    "--", "python3", files.program, "hold", files.pids, files.telemetry, files.events,
  ];
  const launcher = `${files.program}.stop-delivery.py`;
  await writeFile(launcher, String.raw`import importlib.util, os, signal, sys, threading, time
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
class SignalledWhileDropped:
    def __del__(self):
        signal.raise_signal(signal.SIGTERM)
        time.sleep(0.01)
class SignalledWhileLocked:
    def __init__(self):
        self.lock = threading.Lock(); self.signalled = False
    def acquire(self, *args):
        acquired = self.lock.acquire(*args)
        if acquired and not self.signalled:
            self.signalled = True
            signal.raise_signal(signal.SIGTERM)
        return acquired
    def release(self): self.lock.release()
    def __enter__(self): self.acquire()
    def __exit__(self, *_): self.release()
original_release = module.OwnedGroup.release
def release(self):
    original_release(self)
    deadline = time.monotonic() + 60
    while not os.path.exists(${JSON.stringify(files.pids)}):
        if time.monotonic() >= deadline:
            raise RuntimeError("fixture PID readiness exceeded harness backstop")
        time.sleep(0.02)
    ${deliver}
module.OwnedGroup.release = release
sys.argv = ${JSON.stringify(args)}
raise SystemExit(module.guard(module.parse_args()))
`);
  let result;
  await assert.rejects(
    execFileAsync("python3", [launcher], { timeout: 60_000, env: withVirtualClock() }),
    (error) => { result = error; return true; },
  );
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  assert.equal(events.find((event) => event.event === "hard_stop")?.reason, "monitor_signal_SIGTERM");
  assert.equal(result.code, 143);
  (await readFile(files.pids, "utf8")).trim().split("\n").map(Number).forEach(assertGone);
});

test("an action that throws still removes the owned group", async () => {
  let fixtureFiles;
  await assert.rejects(
    () => controlled("hold", (_watchdog, _started, files) => {
      fixtureFiles = files;
      throw new Error("action blew up");
    }),
    /action blew up/,
  );
  const pids = (await readFile(fixtureFiles.pids, "utf8")).trim().split("\n").map(Number);
  assert.ok(pids.length > 0, "no owned pids were recorded");
  pids.forEach(assertGone);
});

test("a spawn failure is handled before asynchronous readiness IO", async () => {
  const files = await fixture();
  await assert.rejects(() => controlled("hold", () => {}, {
    python: path.join(files.root, "missing-python"),
  }), { code: "ENOENT" });
});

test("forced cleanup reaps the owned group even when the guard and root are stopped", async () => {
  let pids;
  await assert.rejects(() => controlled("hold", async (watchdog, started, files) => {
    pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
    pids.push(...started.processIdentities.map((identity) => identity.pid));
    process.kill(pids[0], "SIGSTOP");
    watchdog.kill("SIGSTOP");
    const closed = new Promise((resolve) => watchdog.once("close", resolve));
    await stopWatchdog(watchdog, closed, files, true);
    assert.equal(watchdog.signalCode, "SIGKILL");
    throw new Error("injected stopped-guard failure");
  }), /injected stopped-guard failure/);
  // Killed descendants are reparented for reaping; await the resource condition, not a settle sleep.
  await awaitReadiness(async () => pids.every((pid) => {
    try { process.kill(pid, 0); return false; }
    catch (error) { if (error.code === "ESRCH") return true; throw error; }
  }), "owned group reaped", new Promise(() => {}));
  pids.forEach(assertGone);
});

test("fixture directories are removed by teardown", async () => {
  const files = await fixture();
  assert.ok((await stat(files.root)).isDirectory());
  await teardownFixtures();
  await assert.rejects(() => stat(files.root), (error) => error.code === "ENOENT");
});

test("a signal delivered in the blocked spawn window is cleaned after the sentinel is anchored", async () => {
  const files = await fixture();
  const launchReady = `${files.pids}.launch-ready`;
  await writeFile(files.telemetry, "1\n");
  const watchdog = spawn("python3", [
    WATCHDOG, "--max-footprint-bytes", "100", "--sample-interval", "0.02",
    "--telemetry-timeout", "0.2", "--term-grace", "0.1",
    "--telemetry-file", files.telemetry, "--allow-synthetic-telemetry",
    "--synthetic-launch-ready-file", launchReady, "--synthetic-spawn-delay", "0.2",
    "--", "python3", files.program, "hold",
    files.pids, files.telemetry, files.events,
  ], { stdio: "ignore", env: withVirtualClock() });
  await waitForFile(launchReady);
  watchdog.kill("SIGTERM");
  const status = await new Promise((resolve) => watchdog.once("close", resolve));
  assert.equal(status, 143);
  const pgrep = await execFileAsync("pgrep", ["-f", files.program]).catch((error) => error);
  assert.equal((pgrep.stdout ?? "").trim(), "", `spawn-window signal leaked: ${pgrep.stdout}`);
});

test("an early-exiting command root cannot leak its TERM-resistant descendant", posixProcessFixture, async () => {
  const result = await run("root-exit", 100);
  assert.equal(result.status, 7);
  result.pids.forEach(assertGone);
});

test("loss of the stable launch sentinel fails closed and removes retained descendants", posixProcessFixture, async () => {
  const result = await controlled("hold", async (_watchdog, started) => {
    process.kill(started.pid, "SIGKILL");
  });
  assert.equal(result.status, 97);
  assert.ok(result.events.some((event) => event.reason?.includes("launch_sentinel_lost")));
  result.pids.forEach(assertGone);
});

test("immediate sentinel loss cannot hide a descendant spawned after the last census", posixProcessFixture, async () => {
  const files = await fixture();
  await writeFile(files.telemetry, "1\n");
  const watchdog = spawn("python3", [
    WATCHDOG, "--max-footprint-bytes", "100", "--sample-interval", "0.2",
    "--telemetry-timeout", "0.2", "--term-grace", "0.1",
    "--event-file", files.events, "--telemetry-file", files.telemetry,
    "--allow-synthetic-telemetry", "--", "python3", files.program, "delayed-child",
    files.pids, files.telemetry, files.events,
  ], { stdio: "ignore", env: withVirtualClock() });
  const started = await waitForJsonEvent(files.events, (event) => event.event === "started");
  await waitForFile(files.pids);
  for (let attempt = 0; attempt < 100; attempt += 1) {
    const pids = (await readFile(files.pids, "utf8")).trim().split("\n");
    if (pids.length === 2) break;
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  process.kill(started.pid, "SIGKILL");
  const status = await new Promise((resolve) => watchdog.once("close", resolve));
  assert.equal(status, 97);
  await waitForFile(files.pids);
  const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
  assert.equal(pids.length, 2, "delayed descendant never exercised the post-census race");
  pids.forEach(assertGone);
});

test("event-log failure is a monitor failure and still leaves no owned residue", posixProcessFixture, async () => {
  const files = await fixture();
  await writeFile(files.telemetry, "1\n");
  let status = 0;
  try {
    await execFileAsync("python3", [
      WATCHDOG, "--max-footprint-bytes", "100", "--sample-interval", "0.02",
      "--telemetry-timeout", "0.2", "--term-grace", "0.1",
      "--event-file", files.events, "--telemetry-file", files.telemetry,
      "--allow-synthetic-telemetry", "--", "python3", files.program, "event-failure",
      files.pids, files.telemetry, files.events,
    ], { timeout: 60_000, env: withVirtualClock() });
  } catch (error) {
    status = error.code;
  }
  assert.equal(status, 97);
  const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
  pids.forEach(assertGone);
});

test("stale start identity is never treated as the live PID", posixProcessFixture, async () => {
  const probe = await execFileAsync("python3", ["-c", String.raw`
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
live = module.process_identity(os.getpid())
stale = module.Identity(live.pid, live.pgid, live.state, "Thu Jan  1 00:00:00 1970")
assert not module.identity_is_live(stale)
group = module.OwnedGroup.__new__(module.OwnedGroup)
group.pgid = live.pgid
group.leader = stale
group.anchors = (stale,)
group.retained = {stale}
class Finished:
    returncode = 0
    def wait(self, timeout=None): return 0
group.child = Finished()
module.group_identities = lambda pgid: (_ for _ in ()).throw(AssertionError("blind PGID census"))
module.os.killpg = lambda pgid, sig: (_ for _ in ()).throw(AssertionError("blind PGID signal"))
assert group.refresh() == []
group.terminate(0.01)
print("stale identity refused")
`]);
  assert.match(probe.stdout, /stale identity refused/);
});

test("footprint parser sums the survivors and refuses only foreign, duplicate or empty telemetry", async () => {
  // sc-22738, measured 2026-09-06: a real MLX capture spawns and reaps compiler/`xcrun` helpers
  // constantly, so PIDs enumerated by the group census routinely exit before `footprint` reads
  // them. Treating that as a PID-set mismatch SIGKILLed live renders (`krea_2_raw:bf16` at 274 s
  // with missing=[16262, 39495], `krea_2_raw:q4` at 167 s with missing=[40001]).
  const probe = await execFileAsync("python3", ["-c", String.raw`
import importlib.util, sys
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
parse = module.DarwinFootprintSampler.parse_processes
payload = {"processes": [
    {"pid": 11, "auxiliary": {"phys_footprint": 40}},
    {"pid": 22, "auxiliary": {"phys_footprint": 60}},
]}
assert parse([11, 22], payload) == 100
assert parse([11, 22], payload, [11, 22]) == 100
# A tracked PID that vanished between the census and the sample is DROPPED, and the survivors are
# summed: the sample proceeds, the next tick re-enumerates the group.
assert parse([11, 22], {"processes": payload["processes"][:1]}) == 40
assert parse([11, 22, 33], payload, [22]) == 100
for mutated, required in [
    ({"processes": [payload["processes"][0], payload["processes"][0]]}, ()),
    ({"processes": [*payload["processes"], {"pid": 33, "auxiliary": {"phys_footprint": 1}}]}, ()),
    ({"processes": []}, ()),
]:
    try:
        parse([11, 22], mutated, required)
    except RuntimeError:
        pass
    else:
        raise AssertionError("duplicate, foreign, or empty PID telemetry was accepted")
# Losing the guarded ROOT is telemetry loss, and it is its own category so the tolerance cannot
# swallow it.
try:
    parse([11, 22], {"processes": payload["processes"][1:]}, [11])
except module.RootTelemetryLost:
    pass
else:
    raise AssertionError("the guarded root vanishing from its own sample was accepted")
assert issubclass(module.RootTelemetryLost, RuntimeError)
print("survivor sum with root parity required")
`]);
  assert.match(probe.stdout, /survivor sum with root parity required/);
});

test("a transient child exiting mid-sample is tolerated; the guarded root vanishing is not", async () => {
  // The end-to-end shape of the same defect, through `observe_group` and the guard loop: the
  // census enumerates a helper that exits before the sampler reads it. `required` carries only the
  // guarded root, so the tick proceeds on the survivors.
  const probe = await execFileAsync("python3", ["-c", String.raw`
import importlib.util, sys
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
root = module.Identity(101, 100, "S", "root")
helper = module.Identity(202, 100, "S", "helper")
class Group:
    def refresh(self): return [root, helper]
    def root_pids(self, live): return [root.pid]
class Footprint:
    """The transient helper exits between the census and the sample."""
    def sample(self, pids, timeout, required=()):
        assert list(required) == [root.pid], required
        payload = {"processes": [{"pid": root.pid, "auxiliary": {"phys_footprint": 7}}]}
        return module.DarwinFootprintSampler.parse_processes(pids, payload, required)
live, footprint, pressure, _ = module.observe_group(Group(), Footprint(), None, 1.0)
assert footprint == 7, footprint
assert [item.pid for item in live] == [root.pid, helper.pid]
class RootGone:
    def sample(self, pids, timeout, required=()):
        payload = {"processes": [{"pid": helper.pid, "auxiliary": {"phys_footprint": 7}}]}
        return module.DarwinFootprintSampler.parse_processes(pids, payload, required)
try:
    module.observe_group(Group(), RootGone(), None, 1.0)
except module.RootTelemetryLost:
    pass
else:
    raise AssertionError("the guarded root vanishing from its sample did not stop the guard")
print("transient child tolerated, root loss stops")
`]);
  assert.match(probe.stdout, /transient child tolerated, root loss stops/);
});

/**
 * Drive the guard with a scripted footprint sampler. `outcome` is the body of a Python
 * `def outcome(n)` called with the 1-based sample number: it returns a footprint or raises.
 * Everything else is production code — the real group, the real loop, the real escalation rule.
 */
async function runWithScriptedFootprint(files, name, outcome, options = {}) {
  const {
    mode = "hold", ceiling = 100, maxRuntimeSeconds = "30",
    telemetryFaultWindow = null, timeoutMs = 20_000,
  } = options;
  const launcher = `${files.program}.${name}.py`;
  const windowArgument = telemetryFaultWindow === null
    ? "" : `"--telemetry-fault-window", ${JSON.stringify(String(telemetryFaultWindow))},`;
  await writeFile(launcher, String.raw`import importlib.util, subprocess, sys, time
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
def footprint_timeout():
    return subprocess.TimeoutExpired(cmd=["/usr/bin/footprint", "-p", "1"], timeout=10.0)
def aggregate_deadline():
    return TimeoutError("aggregate host-pressure telemetry deadline expired")
${outcome}
state = {"samples": 0}
class Footprint:
    def sample(self, pids, timeout, required=()):
        state["samples"] += 1
        return outcome(state["samples"])
module.DarwinFootprintSampler = Footprint
sys.argv = [${JSON.stringify(WATCHDOG)},
    "--max-footprint-bytes", ${JSON.stringify(String(ceiling))},
    "--max-runtime-seconds", ${JSON.stringify(String(maxRuntimeSeconds))},
    "--sample-interval", "0.02", "--telemetry-timeout", "0.2",
    ${windowArgument}
    "--term-grace", "0.1", "--event-file", ${JSON.stringify(files.events)},
    "--", "python3", ${JSON.stringify(files.program)}, ${JSON.stringify(mode)},
    ${JSON.stringify(files.pids)}, ${JSON.stringify(files.telemetry)},
    ${JSON.stringify(files.events)}]
raise SystemExit(module.guard(module.parse_args()))
`);
  let status = 0;
  try {
    await execFileAsync("python3", [launcher], { timeout: timeoutMs, env: withVirtualClock() });
  } catch (error) {
    status = error.code;
  }
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  return {
    status,
    events,
    faults: events.filter((event) => event.event === "telemetry_fault"),
    stopped: events.find((event) => event.event === "hard_stop") ?? null,
  };
}

/**
 * The guard's virtual timeline, which every scripted-sampler test below asserts against exactly.
 *
 * The pre-release observation is footprint sample #1 and is taken at virtual t = 0; the runtime
 * deadline is armed there. Every runtime iteration then advances the clock by exactly one
 * `--sample-interval`, whether its sample was good or faulted, so runtime sample #k (k >= 2) is
 * taken at exactly `(k - 2) * SAMPLE_INTERVAL` and a `--max-runtime-seconds` of R produces exactly
 * `R / SAMPLE_INTERVAL` runtime observations. Both quantities used to be host-load lotteries.
 *
 * `ticks(n)` is n sample intervals, rounded the way the guard rounds `faultElapsedSeconds`.
 */
const ticks = (n) => Number((n * SAMPLE_INTERVAL).toFixed(3));
const sampleAt = (k) => ticks(k - 2);
const runtimeSampleCount = (maxRuntimeSeconds) =>
  Math.round(Number(maxRuntimeSeconds) / SAMPLE_INTERVAL);

test("a footprint timeout followed by a good sample is never telemetry loss", posixProcessFixture, async () => {
  // sc-22738, measured 2026-09-06: `bernini:q4:mlx` rendered 56.8 minutes at a steady 38 GB
  // against a 94.8 GB ceiling and was SIGKILLed by a `/usr/bin/footprint` timeout. One failed
  // probe is not a reading, and a false process-group SIGKILL through a live Metal command buffer
  // is strictly worse for this host than a late stop.
  const files = await fixture();
  const maxRuntimeSeconds = "0.2";
  const result = await runWithScriptedFootprint(files, "single-footprint-timeout", String.raw`
def outcome(n):
    if n == 2: raise footprint_timeout()
    return 1
`, { maxRuntimeSeconds });
  // The guard runs to its own wall-time ceiling: the tolerated fault left no mark on the stop.
  assert.equal(result.status, 97);
  assert.equal(result.stopped.reason, `runtime_at_or_above_${maxRuntimeSeconds}s`);
  assert.equal(result.faults.length, 1);
  assert.equal(result.faults[0].consecutiveFaults, 1);
  // The first runtime tick is the fault, so the run opens at virtual zero and is one tick long.
  assert.equal(result.faults[0].faultElapsedSeconds, sampleAt(2));
  assert.match(result.faults[0].reason, /^TimeoutExpired:/);
  // Exactly the ticks the ceiling buys, minus the one that faulted: the guard neither stopped
  // sampling after the tolerated fault nor sampled a tick more than its budget allowed.
  const runtimeSamples = result.events.filter((event) =>
    event.event === "sample" && event.phase === "runtime");
  assert.equal(runtimeSamples.length, runtimeSampleCount(maxRuntimeSeconds) - 1);
  assert.ok(runtimeSamples.at(-1).eventSequence > result.faults[0].eventSequence);
});

test("heterogeneous sampler faults in one run share the window; none escalates on its own", posixProcessFixture, async () => {
  // The measured escalation: ONE `/usr/bin/footprint` timeout plus the SEPARATE aggregate
  // host-pressure deadline inside the same fault run exhausted a three-TICK tolerance in 1.2 s.
  // Five alternating faults well inside the window must all be tolerated, whatever their kind.
  const files = await fixture();
  const maxRuntimeSeconds = "0.2";
  const result = await runWithScriptedFootprint(files, "mixed-fault-run", String.raw`
def outcome(n):
    if n in (2, 4, 6): raise footprint_timeout()
    if n in (3, 5): raise aggregate_deadline()
    return 1
`, { maxRuntimeSeconds });
  assert.equal(result.status, 97);
  assert.equal(result.stopped.reason, `runtime_at_or_above_${maxRuntimeSeconds}s`,
    "a tolerated fault run must not become the stop reason");
  assert.deepEqual(result.faults.map((event) => event.consecutiveFaults), [1, 2, 3, 4, 5],
    "one unbroken fault run of five, tolerated on wall clock rather than tick count");
  // The whole point of the fix is that this run is measured in SECONDS, so the elapsed figures are
  // asserted exactly: five consecutive ticks, one sample interval apart, all inside the window.
  assert.deepEqual(result.faults.map((event) => event.faultElapsedSeconds),
    [2, 3, 4, 5, 6].map((n) => sampleAt(n) - sampleAt(2)));
  assert.deepEqual(
    [...new Set(result.faults.map((event) => event.reason.split(":")[0]))],
    ["TimeoutExpired", "TimeoutError"],
    "both measured fault kinds went through the one tolerance",
  );
  assert.ok(result.faults.every((event) => event.faultElapsedSeconds < event.faultWindowSeconds));
});

test("a transient sampling fault is re-enumerated; one past the wall-clock window is telemetry loss", posixProcessFixture, async () => {
  const files = await fixture();
  // A short run then a recovery that resets the window, followed by a permanent failure: the
  // guard rides out the first run and stops only once a run occupies the whole window.
  const result = await runWithScriptedFootprint(files, "transient-fault", String.raw`
def outcome(n):
    if n in (2, 3) or n >= 5: raise RuntimeError("transient_source_failure")
    return 1
`, { telemetryFaultWindow: TIMELINE_FAULT_WINDOW, maxRuntimeSeconds: "1.0" });
  assert.equal(result.status, 97);
  const runs = result.faults.map((event) => event.consecutiveFaults);
  // The surviving run opens at sample #5 and is tolerated tick by tick until it has occupied the
  // WHOLE window, so its length is exactly the window divided by the sample interval.
  const toleratedTicks = Math.round(TIMELINE_FAULT_WINDOW / SAMPLE_INTERVAL);
  assert.deepEqual(runs, [1, 2, ...Array.from({ length: toleratedTicks }, (_, i) => i + 1)],
    "two tolerated ticks, a recovery that resets the run, then a fresh run to the window's end");
  // A tick COUNT cannot be what stopped it: the surviving run rode out every tick the window
  // buys, which is many more than the three-tick tolerance that SIGKILLed a healthy render in 1.2 s.
  assert.ok(runs.at(-1) > 3, `the final fault run was only ${runs.at(-1)} ticks`);
  assert.ok(result.faults.every((event) =>
    event.reason === "RuntimeError:transient_source_failure"));
  assert.ok(result.faults.every((event) => event.lastGoodPhysicalFootprintBytes === 1),
    "a tolerated fault must keep the previous good sample as the current reading");
  assert.match(result.stopped.reason, /^telemetry_lost:RuntimeError:transient_source_failure$/);
  assert.equal(result.stopped.telemetryFaultHistory.windowSeconds, TIMELINE_FAULT_WINDOW);
  assert.equal(result.stopped.telemetryFaultHistory.elapsedSeconds, TIMELINE_FAULT_WINDOW,
    "the run escalated on the exact tick that filled the window, neither early nor late");
  assert.equal(result.stopped.telemetryFaultHistory.faults, runs.at(-1) + 1);
  const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
  pids.forEach(assertGone);
});

test("a good sample re-anchors the window, so a later fault gets the whole window again", posixProcessFixture, async () => {
  // The window is measured from the first fault of the CURRENT run, never from an ancient one: a
  // capture that sampled cleanly for minutes must not be one unlucky probe away from a SIGKILL.
  const files = await fixture();
  // Both bursts are placed on the guard's OWN clock, so their positions are timestamps rather
  // than a race with the host's scheduler: burst A occupies four ticks well inside the window,
  // a healthy stretch follows, and burst B opens a full window's worth of seconds after burst A
  // began. Without the re-anchor, burst B's first fault reads 0.28 s of elapsed fault time
  // against a 0.2 s window and SIGKILLs the group on its first unlucky probe.
  const maxRuntimeSeconds = "0.5";
  const result = await runWithScriptedFootprint(files, "window-reanchored", String.raw`
start = module.CLOCK.monotonic()
def outcome(n):
    elapsed = module.CLOCK.monotonic() - start
    if 0.01 <= elapsed < 0.09: raise footprint_timeout()
    if 0.30 <= elapsed < 0.38: raise footprint_timeout()
    return 1
`, { telemetryFaultWindow: TIMELINE_FAULT_WINDOW, maxRuntimeSeconds });
  assert.equal(result.status, 97);
  assert.equal(result.stopped.reason, `runtime_at_or_above_${maxRuntimeSeconds}s`,
    "the second fault burst inherited the first burst's window anchor");
  // Two bursts of exactly four ticks each, each burst re-numbered from one, each fault's elapsed
  // time measured from ITS OWN burst rather than from the first fault the guard ever saw.
  assert.deepEqual(result.faults.map((event) => event.consecutiveFaults), [1, 2, 3, 4, 1, 2, 3, 4],
    "the healthy stretch between the bursts did not close the first fault run");
  const burstElapsed = [0, 1, 2, 3].map(ticks);
  assert.deepEqual(result.faults.map((event) => event.faultElapsedSeconds),
    [...burstElapsed, ...burstElapsed],
    "the second burst was measured from its own first fault, not from the ancient one");
  assert.equal(result.events.filter((event) =>
    event.event === "sample" && event.phase === "runtime").length,
  runtimeSampleCount(maxRuntimeSeconds) - result.faults.length);
});

test("the pre-release observation takes the same tolerance as every other sampler path", posixProcessFixture, async () => {
  const files = await fixture();
  const tolerated = await runWithScriptedFootprint(files, "initial-fault-tolerated", String.raw`
def outcome(n):
    if n == 1: raise footprint_timeout()
    return 1
`, { maxRuntimeSeconds: "0.2" });
  assert.equal(tolerated.stopped.reason, "runtime_at_or_above_0.2s",
    "a single failed pre-release probe must not refuse the capture");
  assert.deepEqual(tolerated.faults.map((event) => event.phase), ["before_child_release"]);
  // The pre-release retry costs exactly one sample interval, and the fault run it opened is one
  // tick old when the good sample that follows closes it.
  assert.equal(tolerated.faults[0].faultElapsedSeconds, 0);

  const lost = await fixture();
  const stopped = await runWithScriptedFootprint(lost, "initial-fault-persistent", String.raw`
def outcome(n): raise footprint_timeout()
`, { telemetryFaultWindow: TIMELINE_FAULT_WINDOW });
  assert.equal(stopped.status, 97);
  assert.match(stopped.stopped.reason, /^initial_telemetry_lost:TimeoutExpired:/);
  // A capture is refused before it starts only after the window is FULL, tick by tick: exactly
  // one tolerated pre-release fault per sample interval, then the escalation on the tick that
  // fills the window.
  assert.deepEqual(stopped.faults.map((event) => event.faultElapsedSeconds),
    Array.from({ length: Math.round(TIMELINE_FAULT_WINDOW / SAMPLE_INTERVAL) }, (_, i) => ticks(i)));
  assert.ok(stopped.faults.every((event) => event.phase === "before_child_release"));
  assert.equal(stopped.stopped.telemetryFaultHistory.elapsedSeconds, TIMELINE_FAULT_WINDOW);
  assert.equal(stopped.stopped.telemetryFaultHistory.faults, stopped.faults.length + 1);
});

test("the virtual clock is a test seam the production path cannot reach", async () => {
  // The seam is OFF unless a caller asks for it by name, and the only caller that spawns this
  // guard in production is `watchdogGuard` — which builds neither a flag nor an environment entry
  // for it. A deterministic test clock that a measurement run could inherit would be a behaviour
  // change wearing a test's clothes.
  const { watchdogGuard } = await import("./measure-memory-catalog.mjs");
  const guard = watchdogGuard({
    hardware: { memoryBytes: 137_438_953_472, wiredLimitBytes: 87_044_670_532 },
    eventFile: "/tmp/events.jsonl",
    budgetMinutes: 60,
  });
  assert.ok(guard.every((argument) => !/clock/i.test(argument)),
    `the production guard argv names a clock: ${guard.join(" ")}`);
  const catalog = await readFile(path.join(ROOT, "scripts/measure-memory-catalog.mjs"), "utf8");
  assert.equal(catalog.includes(VIRTUAL_CLOCK), false,
    `${VIRTUAL_CLOCK} is reachable from the production capture path`);

  // With the variable unset the module holds the real clock; a value it does not understand is
  // refused outright rather than silently falling back to one.
  const inspect = String.raw`
import importlib.util, sys
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
print(type(module.CLOCK).__name__, module.CLOCK.virtual)
`;
  const bare = { ...process.env };
  delete bare[VIRTUAL_CLOCK];
  const production = await execFileAsync("python3", ["-c", inspect], { env: bare });
  assert.equal(production.stdout.trim(), "SystemClock False");
  const virtual = await execFileAsync("python3", ["-c", inspect], { env: withVirtualClock() });
  assert.equal(virtual.stdout.trim(), "QuantizedClock True");
  await assert.rejects(
    () => execFileAsync("python3", ["-c", inspect],
      { env: { ...bare, [VIRTUAL_CLOCK]: "fast-forward" } }),
    (error) => /is not a supported test clock/.test(error.stderr),
    "an unrecognised clock setting must be refused, not ignored",
  );

  // Real time never runs BEHIND the guard's reading: every quantized wait is a real wait, so a
  // virtual deadline can arrive late on a loaded host but never early.
  const paced = await execFileAsync("python3", ["-c", String.raw`
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
clock = module.QuantizedClock()
started = time.monotonic()
for _ in range(10):
    clock.sleep(0.02)
assert clock.monotonic() == 0.2, clock.monotonic()
assert time.monotonic() - started >= 0.2, time.monotonic() - started
print("quantized reading, real wait")
`], { env: bare });
  assert.match(paced.stdout, /quantized reading, real wait/);
});

test("the guard's production cadence and telemetry budgets are the documented ones", async () => {
  // sc-22738: the measured false positive ran `/usr/bin/footprint` over a 38 GB process ~2.5x a
  // second on a 1 s budget it did not even get to keep. These constants are the fix's other half.
  const probe = await execFileAsync("python3", ["-c", String.raw`
import importlib.util, sys
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
assert module.SAMPLE_INTERVAL_SECONDS == 2.0, module.SAMPLE_INTERVAL_SECONDS
assert module.TELEMETRY_TIMEOUT_SECONDS >= 10.0, module.TELEMETRY_TIMEOUT_SECONDS
assert module.TELEMETRY_FAULT_WINDOW_SECONDS == 60.0, module.TELEMETRY_FAULT_WINDOW_SECONDS
# The aggregate deadline is derived from the per-probe budget and is never shorter than one sample.
assert module.TELEMETRY_PROBE_BUDGETS >= 1, module.TELEMETRY_PROBE_BUDGETS
# A cold child must be allowed to import its framework, and its window must clear a whole tick.
assert module.CHILD_ATTESTATION_TIMEOUT_SECONDS > (
    module.TELEMETRY_TIMEOUT_SECONDS * module.TELEMETRY_PROBE_BUDGETS)
sys.argv = [${JSON.stringify(WATCHDOG)}, "--max-footprint-bytes", "1", "--", "true"]
args = module.parse_args()
assert args.sample_interval == module.SAMPLE_INTERVAL_SECONDS
assert args.telemetry_timeout == module.TELEMETRY_TIMEOUT_SECONDS
assert args.telemetry_fault_window == module.TELEMETRY_FAULT_WINDOW_SECONDS
assert args.child_attestation_timeout == module.CHILD_ATTESTATION_TIMEOUT_SECONDS
print("production cadence and budgets asserted")
`]);
  assert.match(probe.stdout, /production cadence and budgets asserted/);
});

test("losing the guarded root stops immediately, even inside a tolerated fault run", posixProcessFixture, async () => {
  const files = await fixture();
  const result = await runWithScriptedFootprint(files, "root-loss-mid-run", String.raw`
def outcome(n):
    if n == 2: raise footprint_timeout()
    if n == 3: raise module.RootTelemetryLost("footprint lost the guarded root PIDs: missing=[1]")
    return 1
`);
  assert.equal(result.status, 97);
  assert.equal(result.faults.length, 1, "root loss must not be absorbed by the open fault run");
  assert.match(result.stopped.reason, /^telemetry_lost:RootTelemetryLost:/);
  const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
  pids.forEach(assertGone);
});

/**
 * Drive the guard with a scripted `/bin/ps` process-group census. `censusOutcome` is the body of a
 * Python `def census_outcome(n, state)` called with the 1-based census number: it returns to let the
 * REAL census run, or raises. `footprintOutcome` is the same contract as `runWithScriptedFootprint`
 * plus the shared `state`, so a test can make the census fail only at a chosen point in the tick.
 * Everything else is production code — the real group, the real loop, the real escalation rule.
 */
async function runWithScriptedCensus(files, name, censusOutcome, options = {}) {
  const {
    mode = "hold", ceiling = 100, maxRuntimeSeconds = "0.3", timeoutMs = 20_000,
    footprintOutcome = "def footprint_outcome(n, state): return 1",
  } = options;
  const launcher = `${files.program}.${name}.py`;
  await writeFile(launcher, String.raw`import importlib.util, subprocess, sys, time
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
def census_timeout():
    return subprocess.TimeoutExpired(
        cmd=["/bin/ps", "-ww", "-axo", "pid=,pgid=,state=,lstart="], timeout=10.0)
def footprint_timeout():
    return subprocess.TimeoutExpired(cmd=["/usr/bin/footprint", "-p", "1"], timeout=10.0)
state = {"census": 0, "samples": 0, "censusFaults": 0, "inFault": False}
${censusOutcome}
${footprintOutcome}
real_group_identities = module.group_identities
real_process_identity = module.process_identity
# A slow or hung /bin/ps fails BOTH census probes: the whole-system group walk and the per-PID
# identity check that OwnedGroup.refresh runs over its anchors first.
def scripted_census(pgid, timeout=None):
    state["census"] += 1
    census_outcome(state["census"], state)
    return real_group_identities(pgid, timeout)
def scripted_identity(pid, timeout=None):
    state["census"] += 1
    census_outcome(state["census"], state)
    return real_process_identity(pid, timeout)
module.group_identities = scripted_census
module.process_identity = scripted_identity
class Footprint:
    def sample(self, pids, timeout, required=()):
        state["samples"] += 1
        return footprint_outcome(state["samples"], state)
module.DarwinFootprintSampler = Footprint
sys.argv = [${JSON.stringify(WATCHDOG)},
    "--max-footprint-bytes", ${JSON.stringify(String(ceiling))},
    "--max-runtime-seconds", ${JSON.stringify(String(maxRuntimeSeconds))},
    "--sample-interval", "0.02", "--telemetry-timeout", "0.2",
    "--term-grace", "0.1", "--event-file", ${JSON.stringify(files.events)},
    "--", "python3", ${JSON.stringify(files.program)}, ${JSON.stringify(mode)},
    ${JSON.stringify(files.pids)}, ${JSON.stringify(files.telemetry)},
    ${JSON.stringify(files.events)}]
raise SystemExit(module.guard(module.parse_args()))
`);
  let status = 0;
  try {
    await execFileAsync("python3", [launcher], { timeout: timeoutMs, env: withVirtualClock() });
  } catch (error) {
    status = error.code;
  }
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  return {
    status,
    events,
    faults: events.filter((event) => event.event === "telemetry_fault"),
    stopped: events.find((event) => event.event === "hard_stop") ?? null,
  };
}

test("a census timeout during the runtime tick is a tolerated telemetry fault", posixProcessFixture, async () => {
  // sc-22738, measured 2026-09-06: `bernini:q8:mlx` rendered 85 minutes at a steady 52 GB against a
  // 94.8 GB ceiling and was SIGKILLed by `monitor_failure:TimeoutExpired` from the whole-system
  // `/bin/ps` census on a hard-coded 1 s budget. `ps` is a telemetry SOURCE like `/usr/bin/
  // footprint`: a census that fails is an unknown view, never a monitor bug and never an empty
  // group.
  const files = await fixture();
  const result = await runWithScriptedCensus(files, "census-timeout-tolerated", String.raw`
def census_outcome(n, state):
    # Well inside the runtime loop: the pre-release observation takes only the first sample.
    if state["samples"] >= 3 and state["censusFaults"] < 3:
        state["censusFaults"] += 1
        raise census_timeout()
`);
  assert.equal(result.status, 97);
  // The guard rode the census outage out to its own wall-time ceiling — it neither failed as a
  // monitor bug nor read the unknown view as a finished render.
  assert.equal(result.stopped.reason, "runtime_at_or_above_0.3s");
  assert.equal(result.faults.length, 3);
  assert.ok(result.faults.every((event) => event.phase === "runtime"));
  assert.ok(result.faults.every((event) => event.reason.startsWith("TimeoutExpired:/bin/ps")
    || event.reason.startsWith("TimeoutExpired:Command '['/bin/ps'")),
  `census fault reason was ${result.faults[0].reason}`);
  assert.ok(result.faults.every((event) => event.lastGoodPhysicalFootprintBytes === 1),
    "a tolerated census must keep the previous good sample as the current reading");
  const samplesAfter = result.events.filter((event) =>
    event.event === "sample" && event.eventSequence > result.faults.at(-1).eventSequence);
  assert.ok(samplesAfter.length > 0, "the guard stopped sampling after the tolerated census fault");
  const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
  pids.forEach(assertGone);
});

test("a census timeout raised from the post-tick refresh paths is tolerated", posixProcessFixture, async () => {
  // The census inside `observe_group` was already covered by the tolerance; the `refresh()` calls
  // around it were not — and the one inside the sampler-fault handler raised THROUGH that handler
  // straight to `monitor_failure`. Fail the census only while a footprint fault is being handled,
  // which is exactly that call.
  const files = await fixture();
  const result = await runWithScriptedCensus(files, "census-timeout-post-tick", String.raw`
def census_outcome(n, state):
    if state["inFault"]:
        state["inFault"] = False
        state["censusFaults"] += 1
        raise census_timeout()
`, {
    footprintOutcome: String.raw`
def footprint_outcome(n, state):
    if n == 4:
        state["inFault"] = True
        raise footprint_timeout()
    return 1
`,
  });
  assert.equal(result.status, 97);
  assert.equal(result.stopped.reason, "runtime_at_or_above_0.3s");
  assert.equal(result.faults.length, 2, "one census fault and one footprint fault, both tolerated");
  // The census fault is recorded FIRST even though the footprint failed first: it can only have
  // come from the census the sampler-fault handler itself runs.
  assert.deepEqual(result.faults.map((event) => event.consecutiveFaults), [1, 2]);
  assert.match(result.faults[0].reason, /^TimeoutExpired:.*\/bin\/ps/);
  assert.match(result.faults[1].reason, /^TimeoutExpired:.*footprint/);
});

test("a census outage during termination still removes the whole owned group, anchor included", posixProcessFixture, async () => {
  // The hard stop runs under the same load that slows `/bin/ps`. `terminate` used to open with a
  // census, so one timed-out `ps` raised out of it before any SIGKILL: the guarded tree kept
  // running and the TERM-immune `--anchor`, which nothing else ever kills, was orphaned for good.
  const files = await fixture();
  const result = await runWithScriptedCensus(files, "census-outage-during-terminate", String.raw`
real_terminate = module.OwnedGroup.terminate
def terminate(self, grace):
    state["terminating"] = True
    return real_terminate(self, grace)
module.OwnedGroup.terminate = terminate
def census_outcome(n, state):
    if state.get("terminating") and state["censusFaults"] < 3:
        state["censusFaults"] += 1
        raise census_timeout()
`);
  assert.equal(result.status, 97);
  assert.equal(result.stopped.reason, "runtime_at_or_above_0.3s");
  assert.equal(result.events.at(-1).event, "terminated");
  const identities = result.stopped.processIdentities.map((item) => item.pid);
  assert.ok(identities.length >= 3, "the stop recorded the sentinel, the anchor and the tree");
  identities.forEach(assertGone);
  const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
  pids.forEach(assertGone);
});

test("a successful census that lacks the root stops at once, after tolerated census faults", posixProcessFixture, async () => {
  // Root-loss detection must survive the tolerance: a census that FAILS is unknown, but the first
  // SUCCESSFUL one that no longer enumerates the group ends the guard immediately with the child's
  // own status rather than riding the wall-time ceiling out.
  const files = await fixture();
  const result = await runWithScriptedCensus(files, "census-fault-then-root-gone", String.raw`
def census_outcome(n, state):
    if state["samples"] >= 2 and state["censusFaults"] < 2:
        state["censusFaults"] += 1
        raise census_timeout()
    if state["censusFaults"] == 2 and not state.get("released"):
        state["released"] = True
        open(${JSON.stringify(files.events + ".complete")}, "w").close()
`, { mode: "complete-on-release", maxRuntimeSeconds: "10" });
  assert.equal(result.status, 0, "the completed group was reported through the child's own status");
  assert.equal(result.stopped, null, "a completed group is not a hard stop");
  assert.equal(result.faults.length, 2, "the census faults were tolerated, not escalated");
});

test("a census outage across the sentinel's exit defers instead of declaring a live group", posixProcessFixture, async () => {
  // The other half of "a failed census is unknown": once the sentinel reports a status, the guard
  // re-censuses to tell normal cleanup from a failure. Reading a FAILED census there as the
  // previous view would call the group live and hard-stop a run that simply finished — so the
  // guard defers until a census succeeds. The outage here spans the sentinel's exit and then
  // clears.
  const files = await fixture();
  // The outage is anchored to the sentinel's ACTUAL exit rather than to a wall-clock window
  // guessed around it: it opens once the run is inside the runtime loop and closes only four
  // censuses after the owned group has genuinely emptied, so on any host at any speed the guard
  // meets a non-None `child.poll()` while its view of the group is still unknown — the one tick
  // this test exists for. A real-elapsed window either missed that tick or outlived the whole
  // run, depending on how loaded the host happened to be.
  const result = await runWithScriptedCensus(files, "census-outage-over-exit", String.raw`
import json
def owned_group_empty():
    try:
        events = [json.loads(line) for line in open(${JSON.stringify(files.events)}) if line.strip()]
        started = next(event for event in events if event["event"] == "started")
    except Exception:
        return False
    return not real_group_identities(started["pgid"])
def census_outcome(n, state):
    state.setdefault("afterExit", 0)
    if state["samples"] < 2 or state["afterExit"] >= 4:
        return
    if owned_group_empty():
        state["afterExit"] += 1
    state["censusFaults"] += 1
    raise census_timeout()
`, { mode: "complete", maxRuntimeSeconds: "10" });
  assert.equal(result.status, 0, "the completed group was reported through the child's own status");
  assert.equal(result.stopped, null,
    "an unknown census while the sentinel exits must not become launch_sentinel_failed_with_live_group");
  assert.ok(result.faults.length > 0, "the census outage was never recorded");
});

test("an exception that is not a telemetry source stays a monitor failure", posixProcessFixture, async () => {
  // The tolerance absorbs telemetry SOURCES, enumerated in TELEMETRY_SOURCE_ERRORS. A bug in the
  // monitor itself must still fail closed as `monitor_failure`, never be ridden out as a fault.
  const files = await fixture();
  const result = await runWithScriptedFootprint(files, "monitor-bug", String.raw`
def outcome(n):
    if n == 2: raise AttributeError("monitor bug")
    return 1
`, { maxRuntimeSeconds: "0.2" });
  assert.equal(result.status, 97);
  assert.equal(result.stopped.reason, "monitor_failure:AttributeError:monitor bug");
  assert.equal(result.faults.length, 0, "a monitor bug must not be recorded as a telemetry fault");
  const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
  pids.forEach(assertGone);
});

test("the process-group census carries the per-probe telemetry budget, not a hard-coded second", async () => {
  const probe = await execFileAsync("python3", ["-c", String.raw`
import importlib.util, subprocess, sys
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
# The census is a telemetry probe: it takes the telemetry budget, never the 1 s that SIGKILLed a
# healthy 85-minute render.
assert module.CENSUS_TIMEOUT_SECONDS == module.TELEMETRY_TIMEOUT_SECONDS, module.CENSUS_TIMEOUT_SECONDS
assert module.CENSUS_TIMEOUT_SECONDS >= 10.0, module.CENSUS_TIMEOUT_SECONDS
budgets = []
class Recorder:
    TimeoutExpired = subprocess.TimeoutExpired
    SubprocessError = subprocess.SubprocessError
    PIPE = subprocess.PIPE
    class Completed:
        returncode = 0
        stdout = ""
        stderr = ""
    @staticmethod
    def run(command, **kwargs):
        budgets.append(kwargs["timeout"])
        return Recorder.Completed()
    class Popen:
        pid = -1
        returncode = 0
        def __init__(self, command, **kwargs): pass
        def communicate(self, timeout=None):
            budgets.append(timeout)
            return ("", "")
module.subprocess = Recorder
def census_budgets():
    budgets.clear()
    module.process_identity(1)
    module.group_identities(1)
    module.parent_pids()
    return list(budgets)
assert census_budgets() == [10.0, 10.0, 10.0], budgets
# Every census reads the run's adopted budget, so --telemetry-timeout reaches identity_is_live,
# OwnedGroup.refresh and root_pids without a per-call argument.
module.set_census_timeout(0.75)
assert census_budgets() == [0.75, 0.75, 0.75], budgets
# The enumerated telemetry sources are the ones the probes actually raise.
for error in [subprocess.TimeoutExpired(cmd=["/bin/ps"], timeout=1.0), OSError("ps"),
              TimeoutError("aggregate"), RuntimeError("ps group census failed"),
              ValueError("malformed")]:
    assert isinstance(error, module.TELEMETRY_SOURCE_ERRORS), error
for error in [AttributeError("bug"), TypeError("bug"), NameError("bug"), KeyError("bug")]:
    assert not isinstance(error, module.TELEMETRY_SOURCE_ERRORS), error
print("census budget is the telemetry budget")
`]);
  assert.match(probe.stdout, /census budget is the telemetry budget/);
});

test("under the test clock a real census waits past a loaded host, while the policy budget is unchanged", async () => {
  // Scripted faults raise directly; a REAL `/bin/ps` that a busy runner slowed past a sub-second
  // `--telemetry-timeout` must not become an extra, unscripted telemetry fault.
  const probe = await execFileAsync("python3", ["-c", String.raw`
import importlib.util, sys
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
module.set_census_timeout(0.2)
assert module.CENSUS_TIMEOUT_SECONDS == 0.2, module.CENSUS_TIMEOUT_SECONDS
assert module.census_budget(None) >= 10.0, module.census_budget(None)
assert module.SystemClock().probe_wait(0.2) == 0.2
print("probe wait floored")
`], { env: withVirtualClock() });
  assert.match(probe.stdout, /probe wait floored/);
});

test("a guard run adopts its --telemetry-timeout as the census budget", posixProcessFixture, async () => {
  const files = await fixture();
  await writeFile(files.telemetry, "1\n");
  const probe = await execFileAsync("python3", ["-c", String.raw`
import importlib.util, sys
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
assert module.CENSUS_TIMEOUT_SECONDS == 10.0, module.CENSUS_TIMEOUT_SECONDS
sys.argv = [${JSON.stringify(WATCHDOG)},
    "--max-footprint-bytes", "100", "--max-runtime-seconds", "0.5",
    "--sample-interval", "0.02", "--telemetry-timeout", "0.37",
    "--term-grace", "0.1", "--event-file", ${JSON.stringify(files.events)},
    "--telemetry-file", ${JSON.stringify(files.telemetry)}, "--allow-synthetic-telemetry",
    "--", "python3", ${JSON.stringify(files.program)}, "hold",
    ${JSON.stringify(files.pids)}, ${JSON.stringify(files.telemetry)},
    ${JSON.stringify(files.events)}]
module.guard(module.parse_args())
assert module.CENSUS_TIMEOUT_SECONDS == 0.37, module.CENSUS_TIMEOUT_SECONDS
print("census budget adopted from the run")
`], { timeout: 20_000 });
  assert.match(probe.stdout, /census budget adopted from the run/);
});

test("the ceiling still stops on the first good sample that breaches it after tolerated faults", posixProcessFixture, async () => {
  const files = await fixture();
  const result = await runWithScriptedFootprint(files, "breach-after-faults", String.raw`
def outcome(n):
    if n in (2, 3): raise footprint_timeout()
    if n >= 4: return 150
    return 1
`);
  assert.equal(result.status, 97);
  assert.equal(result.faults.length, 2);
  assert.equal(result.stopped.reason,
    "physical_footprint_at_or_above_100:observed_150",
    "the stop must carry the good sample's value, never a tolerated fault");
  const pids = (await readFile(files.pids, "utf8")).trim().split("\n").map(Number);
  pids.forEach(assertGone);
});

// Real root/sentinel/socket lifecycle, scripted CPU telemetry. Probe outcomes are keyed to
// protocol events, not timer luck; the final sample cannot accidentally be an earlier tick.
async function completionRun(scenario, exitStatus = 0) {
  const files = await fixture();
  const client = `${files.program}.completion.py`;
  await writeFile(client, String.raw`import json, os, socket, subprocess, sys, time
scenario, marker, status = sys.argv[1:]
if scenario == "wrong_owner":
    subprocess.run([sys.executable, __file__, "good", marker, status])
    raise SystemExit(0)
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(os.environ["SCENEWORKS_MEMORY_WATCHDOG_SOCKET"])
f = sock.makefile("rb")
hello = json.loads(f.readline())
assert hello["protocol"] == "sceneworks-memory-watchdog-completion-v1"
assert hello["minInitialMemoryFreeBytes"] is None
nonce = hello["nonce"]
if scenario == "premature":
    sock.sendall(f"DONE {nonce} {'a'*64}\n".encode())
else:
    sock.sendall(f"ACK {nonce}\n".encode())
assert f.readline().decode().strip() == f"GO {nonce}"
if scenario == "no_done": raise SystemExit(0)
if scenario.startswith("pre_done"):
    open(marker, "w").write(str(os.getpid()))
    time.sleep(60)
if scenario.startswith("descendant"):
    child = subprocess.Popen([sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"])
    open(marker, "w").write(str(child.pid))
if scenario == "bad_nonce": nonce = "wrong"
sock.sendall((f"DONE {nonce} {'a'*64}\n" * (2 if scenario == "duplicate" else 1)).encode())
while True:
    line = f.readline().decode().strip()
    if line == f"BYE {nonce}": break
    assert line == f"PING {nonce}"
    if scenario == "final_fault_once": open(marker, "w").write("pinged after DONE")
if scenario == "ack_exit_race":
    while not os.path.exists(marker): time.sleep(0.001)
sock.close()
raise SystemExit(int(status))
`);
  const launcher = `${files.program}.completion-guard.py`;
  await writeFile(launcher, String.raw`import importlib.util, os, signal, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
scenario = ${JSON.stringify(scenario)}
marker = Path(${JSON.stringify(files.pids)})
state = {"requested": False, "completed": False}
original_emit = m.EventChain.emit
def emit(self, event):
    original_emit(self, event)
    if event["event"] == "child_completion_requested": state["requested"] = True
    if event["event"] == "child_completed": state["completed"] = True
m.EventChain.emit = emit
parse_processes = m.DarwinFootprintSampler.parse_processes
class Sampler:
    def sample(self, pids, timeout, required=()):
        if required: state["root"] = required[0]
        if state["completed"] and scenario == "ack_exit_race" and state["root"] in pids:
            assert not required, "acknowledged root must no longer be required"
            root = m.process_identity(state["root"])
            marker.touch()
            while root and m.identity_is_live(root): time.sleep(0.001)
            original_emit(events, {"event": "acknowledged_root_exit_during_probe"})
            return parse_processes(pids, {"processes": [{"pid": p, "phys_footprint": 1} for p in pids if p != state["root"]]}, required)
        if state["requested"] and not state["completed"]:
            if scenario == "final_fault": raise TimeoutError("scripted final probe failed")
            if scenario == "final_fault_once" and not state.get("faulted"):
                state["faulted"] = True
                raise TimeoutError("scripted transient final probe failure")
            if scenario == "final_high": return 100
            if scenario == "final_exit":
                root = m.process_identity(required[0])
                os.kill(required[0], signal.SIGKILL)
                while m.identity_is_live(root): time.sleep(0.001)
            if scenario == "final_omit_alive":
                return parse_processes(pids, {"processes": [{"pid": p, "phys_footprint": 1} for p in pids if p not in required]}, required)
        if scenario.startswith("pre_done") and marker.exists() and required:
            if scenario == "pre_done_exit_race":
                root = m.process_identity(required[0])
                os.kill(required[0], signal.SIGKILL)
                while m.identity_is_live(root): time.sleep(0.001)
            raise m.RootTelemetryLost("scripted missing root between census and footprint")
        if state["completed"] and scenario.startswith("descendant"):
            if int(marker.read_text()) in pids:
                original_emit(events, {"event": "descendant_sampled"})
                if scenario == "descendant_high": return 100
        return 1
class HostSampler:
    def __init__(self, size): pass
    def sample(self, timeout):
        if state["requested"] and scenario == "final_host_fault": raise TimeoutError("final host failed")
        if state["requested"] and scenario == "final_host_low": return m.HostPressure(1, 1, 20)
        return m.HostPressure(20, 20, 20)
m.DarwinFootprintSampler = Sampler
m.DarwinHostPressureSampler = HostSampler
# No 2x preallocation policy: the 20-byte free observation is below 2*100, above floor 10.
sys.argv = ["watchdog", "--require-completion-handshake", "--max-footprint-bytes", "100",
    "--host-memory-bytes", "1000", "--min-memory-free-bytes", "10",
    "--max-runtime-seconds", "10", "--sample-interval", "0.02", "--telemetry-timeout", "1",
    "--telemetry-fault-window", ${JSON.stringify(TEST_TELEMETRY_FAULT_WINDOW)},
    "--child-attestation-timeout", "5", "--term-grace", "0.1",
    "--event-file", ${JSON.stringify(files.events)}, "--", sys.executable,
    ${JSON.stringify(client)}, scenario, str(marker), ${JSON.stringify(String(exitStatus))}]
events = m.EventChain(None)
# Extra diagnostic events use the guard's chain so chain verification remains meaningful.
def capture_init(self, event_file):
    global events
    original_init(self, event_file)
    if event_file is not None: events = self
original_init = m.EventChain.__init__
m.EventChain.__init__ = capture_init
raise SystemExit(m.guard(m.parse_args()))
`);
  let status = 0;
  try { await execFileAsync("python3", [launcher], { timeout: 60_000, env: withVirtualClock() }); }
  catch (error) { status = error.code; }
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  const marker = await readFile(files.pids, "utf8").catch(() => "");
  return { status, events, marker };
}

for (const status of [0, 1, 7]) {
  test(`completion handshake preserves sentinel status ${status} after measured release`, posixProcessFixture, async () => {
    const result = await completionRun("good", status);
    assert.equal(result.status, status, JSON.stringify(result.events));
    const requested = result.events.findIndex((event) => event.event === "child_completion_requested");
    const sampled = result.events.findIndex((event) => event.phase === "completion_before_release");
    const measured = result.events.findIndex((event) => event.event === "child_completion_measured");
    const completed = result.events.findIndex((event) => event.event === "child_completed");
    assert.ok(requested >= 0 && requested < sampled && sampled < measured && measured < completed);
    assert.ok(!result.events.some((event) => event.event === "hard_stop"));
    validateWatchdogEventChain(result.events);
  });
}
for (const scenario of ["bad_nonce", "premature", "duplicate", "wrong_owner", "no_done", "final_fault", "final_host_fault", "final_omit_alive", "final_exit", "final_high", "final_host_low", "pre_done_exit_race", "pre_done_omit_alive"]) {
  test(`completion fails closed for ${scenario}`, posixProcessFixture, async () => {
    const { status, events } = await completionRun(scenario);
    assert.equal(status, 97, JSON.stringify(events));
    assert.ok(events.some((event) => event.event === "hard_stop"));
    assert.ok(!events.some((event) => event.event === "child_completed"));
    if (scenario.startsWith("final_") && !(["final_high", "final_host_low"].includes(scenario))) assert.match(events.find((e) => e.event === "hard_stop").reason, /completion_telemetry_lost/);
    if (scenario.startsWith("pre_done")) assert.match(events.find((e) => e.event === "hard_stop").reason, /RootTelemetryLost/);
  });
}
for (const scenario of ["descendant_clean", "descendant_high"]) {
  test(`completion continues descendant monitoring: ${scenario}`, posixProcessFixture, async () => {
    const { status, events } = await completionRun(scenario, 1);
    assert.equal(status, scenario === "descendant_high" ? 97 : 1, JSON.stringify(events));
    assert.ok(events.some((event) => event.event === "child_completed"));
    assert.ok(events.some((event) => event.event === "descendant_sampled"));
  });
}

test("a whole-number float in an event hashes the bytes the JavaScript chain validator re-derives", async () => {
  // sc-26257: the first tolerated fault carries faultElapsedSeconds 0.0; Python wrote and hashed
  // "0.0", JSON.stringify re-derives "0", and the chain read as mutated.
  const files = await fixture();
  await execFileAsync("python3", ["-c", String.raw`
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("watchdog", ${JSON.stringify(WATCHDOG)})
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
chain = module.EventChain(Path(${JSON.stringify(files.events)}))
chain.emit({"event": "telemetry_fault", "faultElapsedSeconds": 0.0, "nested": {"x": [1.0, 0.5]}})
chain.emit({"event": "sample", "physicalFootprintBytes": 1})
`]);
  const events = (await readFile(files.events, "utf8")).trim().split("\n").map(JSON.parse);
  validateWatchdogEventChain(events);
  assert.equal(events[0].nested.x[1], 0.5, "fractional values are untouched");
});

test("a transient final-sample fault is retried and the measured release keeps the root's status", posixProcessFixture, async () => {
  // sc-26257: one slow probe at the final pre-release sample used to be an immediate
  // completion_telemetry_lost stop. The root is still blocked on BYE, so the next tick retries it.
  const { status, events, marker } = await completionRun("final_fault_once", 7);
  assert.equal(status, 7, JSON.stringify(events));
  // The retried tick keeps the client's idle timeout fed rather than going silent until release.
  assert.equal(marker, "pinged after DONE");
  const fault = events.findIndex((event) => event.event === "telemetry_fault" && event.phase === "completion");
  const sampled = events.findIndex((event) => event.phase === "completion_before_release");
  const completed = events.findIndex((event) => event.event === "child_completed");
  assert.ok(fault >= 0 && fault < sampled && sampled < completed, JSON.stringify(events));
  assert.ok(!events.some((event) => event.event === "hard_stop"));
  validateWatchdogEventChain(events);
});

test("acknowledged root exit between census and footprint preserves actual status", posixProcessFixture, async () => {
  const { status, events } = await completionRun("ack_exit_race", 7);
  assert.equal(status, 7, JSON.stringify(events));
  assert.ok(events.some((e) => e.event === "acknowledged_root_exit_during_probe"));
});

test("POSIX fixture exclusions never exclude Linux or macOS", () => {
  for (const capability of ["posix-processes", "posix-process-identity", "posix-permissions"]) {
    for (const platform of ["linux", "darwin"]) assert.equal(platformFixtureSkip(capability, platform), false);
    assert.match(platformFixtureSkip(capability, "win32"), /Windows.*POSIX/);
  }
  assert.throws(() => platformFixtureSkip("typo", "win32"), /unknown fixture capability/);
});

test("optional external fixture is skipped only when unconfigured and absent", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "external-fixture-capability-"));
  try {
    assert.equal(externalFixtureSkip(undefined, root), false);
    assert.equal(externalFixtureSkip(root, "unused"), false);
    const missing = path.join(root, "absent");
    assert.match(externalFixtureSkip(undefined, missing), /integration not judged.*absent/);
    assert.throws(() => externalFixtureSkip(missing, root), /configured.*absent/);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test("fixture child status cannot masquerade as a missing receipt", () => {
  assert.doesNotThrow(() => assertFixtureChildSucceeded({ error: undefined, signal: null, status: 0, stderr: "" }));
  for (const result of [
    { error: new Error("spawn failed"), signal: null, status: null },
    { signal: "SIGTERM", status: null },
    { signal: null, status: 7, stderr: "record rejected" },
  ]) assert.throws(() => assertFixtureChildSucceeded(result), assert.AssertionError);
});
