import { INFERENCE_REVISION } from "./starvector-terminal-campaign.mjs";
import assert from "node:assert/strict";
import { execFile as execFileCallback } from "node:child_process";
import { createHash } from "node:crypto";
import { chmod, copyFile, link, lstat, mkdir, mkdtemp, readFile, rename, rm, stat, symlink, writeFile, realpath } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { promisify } from "node:util";
import { prepareCorpusInputs, downloadExact } from "./starvector-terminal-provision.mjs";
import { treeIdentity, validateCorpusAssets, validateTerminalServiceClosure } from "./starvector-terminal-readiness.mjs";
import { terminalTreeEntry, terminalTreeSha256 } from "./lib/terminal-tree-identity.mjs";
import { materializeLimitCases } from "./lib/starvector-terminal-limit-cases.mjs";
import { assertTerminalCudaWorkerGpuIdentity, assertTerminalProductWorkerReady, closureTreeHash, copyRegularTree, productServiceActiveStatePath, productServiceBackendEnv, productServiceBuildArgs, productServiceLogPaths, productServiceLogsIdentity, productServiceStateRoot, productServiceTaskkillArguments, relocateProductServiceLibrary, reloadOwnedWorker, runProductServiceGpuPreflight, stopProductService, unloadOwnedWorker, terminalProductWorkerContract, terminalProductWorkerId, validateTerminalProductWorkerReadiness, waitForTerminalProductWorker } from "./starvector-terminal-product-service.mjs";

const workflow = await readFile(".github/workflows/starvector-terminal.yml", "utf8");
const readiness = await readFile(".github/workflows/starvector-terminal-readiness.yml", "utf8");
const producer = await readFile("scripts/starvector-terminal-producer.mjs", "utf8");
const route = await readFile("scripts/starvector-terminal-route.mjs", "utf8");
const tupleLauncher = await readFile("scripts/starvector-terminal-owned-tuple.mjs", "utf8");
const hash = (value) => createHash("sha256").update(value).digest("hex");
const pin = INFERENCE_REVISION;
const execFile = promisify(execFileCallback);
const productServiceSupported = process.platform === "darwin" || process.platform === "win32";

async function availableLoopbackPort() {
  const reservation = createServer();
  await new Promise((resolve, reject) => { reservation.once("error", reject); reservation.listen(0, "127.0.0.1", resolve); });
  const port = reservation.address().port;
  await new Promise((resolve, reject) => reservation.close((error) => error ? reject(error) : resolve()));
  return port;
}

async function executableAlias(destination) {
  await mkdir(path.dirname(destination), { recursive: true });
  if (process.platform === "win32") {
    // Node 20/libuv cannot unlink another hardlink of its own live executable on Windows.
    // An independent equal-byte copy keeps fixture cleanup independent of the test runner.
    await copyFile(process.execPath, destination);
    const [source, target] = await Promise.all([stat(process.execPath), stat(destination)]);
    assert.notEqual(target.ino, source.ino, "Windows executable fixture must not hardlink the live test runner");
    assert.equal(target.nlink, 1, "Windows executable fixture must own its file identity");
    assert.equal(hash(await readFile(destination)), hash(await readFile(process.execPath)));
    return;
  }
  let copied = false;
  try { await link(process.execPath, destination); } catch (error) {
    if (!["EXDEV", "EPERM", "EACCES"].includes(error.code)) throw error;
    await copyFile(process.execPath, destination);
    copied = true;
  }
  if (copied && process.platform !== "win32") await chmod(destination, 0o755);
}

test("Windows executable fixture copies retain exact bytes with independent identity and clean up", { timeout: 15_000, skip: process.platform !== "win32" }, async () => {
  const sandbox = await mkdtemp(path.join(tmpdir(), "starvector-executable-copy-"));
  let verifiedCopy = false;
  try {
    const alias = path.join(sandbox, "fixture.exe");
    await executableAlias(alias);
    verifiedCopy = true;
    assert.notEqual((await stat(alias)).ino, (await stat(process.execPath)).ino);
    assert.equal((await stat(alias)).nlink, 1);
    assert.equal(hash(await readFile(alias)), hash(await readFile(process.execPath)));
  } finally {
    // Retain any failed identity fixture as evidence rather than trying to unlink a live-image
    // hardlink. Valid independent copies must clean up under the ordinary bounded test runtime.
    if (verifiedCopy) await rm(sandbox, { recursive: true, force: true });
  }
  await assert.rejects(stat(sandbox), { code: "ENOENT" });
});

async function productServiceFixture({ tamperRelocation = false, deferRegistrationUntilPoll = false, tuple = process.platform === "win32" ? "candle-cuda:1b" : "mlx:1b" } = {}) {
  const sandbox = await realpath(await mkdtemp(path.join(tmpdir(), "starvector-service-detach-")));
  const root = path.join(sandbox, "repo"), output = path.join(sandbox, "tuple"), weightsRoot = path.join(sandbox, "weights"), shimRoot = path.join(sandbox, "bin");
  await mkdir(root); await mkdir(shimRoot); await mkdir(path.join(weightsRoot, "app"), { recursive: true }); await mkdir(path.join(weightsRoot, "hf"), { recursive: true });
  await writeFile(path.join(root, ".gitignore"), "target/\n"); // dev-host: allow-path test fixture
  await writeFile(path.join(root, "Cargo.toml"), `[dependencies]\ncandle-core = { git = "https://github.com/SceneWorks/inference", rev = "${pin}" }\n`);
  // Opaque CPU-only Cargo/native fixtures exercise the real binder, never a backend build.
  const nativePin = "fe22998bf73e5e785d7659beb2f24d624b785bda";
  await writeFile(path.join(root, "Cargo.lock"), `[[package]]\nname = "pmetal-mlx-sys"\nversion = "0.2.4"\nsource = "git+https://github.com/michaeltrefry/mlx-rs?rev=${nativePin}#${nativePin}"\n`);
  await execFile("git", ["init", "-q", root]);
  await execFile("git", ["-C", root, "add", "."]);
  await execFile("git", ["-C", root, "-c", "user.name=SceneWorks Test", "-c", "user.email=test@sceneworks.invalid", "commit", "-qm", "fixture"]);

  const runtime = path.join(sandbox, "fake-service.cjs");
  await writeFile(runtime, `const http = require("node:http");
const path = require("node:path");
// Node parses --id before loading preloads, so aliasing node.exe to nvidia-smi.exe
// cannot serve as a Windows executable fixture. Intercept only the device probe.
const childProcess = require("node:child_process");
const originalExecFile = childProcess.execFile;
childProcess.execFile = function(file, ...args) {
  if (file !== "nvidia-smi") return originalExecFile.call(this, file, ...args);
  const callback = args.at(-1);
  process.nextTick(() => callback(null, "0, GPU-12345678-1234-1234-1234-123456789abc, NVIDIA Fixture GPU, 580.0, 32768, 30000, 2768\\n", ""));
};
childProcess.execFile[require("node:util").promisify.custom] = (...args) => new Promise((resolve, reject) => {
  childProcess.execFile(...args, (error, stdout, stderr) => error ? reject(error) : resolve({ stdout, stderr }));
});
require("node:module").syncBuiltinESMExports();
if (path.basename(process.argv[1] ?? "") === "build") {
  if (!process.argv.includes("--release")) process.exit(1);
  const fs = require("node:fs"), root = process.cwd();
  const out = path.join(root, "target", "release", "build", "pmetal-mlx-sys-cpu-fixture", "out"), lib = path.join(out, "lib"); // dev-host: allow-path test fixture
  fs.mkdirSync(lib, { recursive: true });
  for (const name of ["libmlx.a", "libmlxc.a", "mlx.metallib"]) fs.writeFileSync(path.join(lib, name), "opaque CPU fixture: never linked or executed");
  fs.writeFileSync(path.join(lib, "pmetal-mlx-prebuilt.txt"), "schema=1\\nbuild_type=Release\\ntarget=aarch64-apple-darwin\\nfeatures=accelerate,metal\\ndeployment_target=26.2\\nfingerprint=" + "a".repeat(64) + "\\n");
  fs.writeFileSync(path.join(path.dirname(out), "output"), "cargo:metallib=" + path.join(lib, "mlx.metallib") + "\\n");
  const messages = [
    { reason: "build-script-executed", package_id: "git+https://github.com/michaeltrefry/mlx-rs?rev=fe22998bf73e5e785d7659beb2f24d624b785bda#pmetal-mlx-sys@0.2.4", out_dir: out, linked_paths: ["native=" + lib] },
    { reason: "compiler-artifact", target: { name: "sceneworks-rust-api" }, executable: path.join(root, "target", "release", "sceneworks-rust-api"), profile: { debug_assertions: false, test: false } }, // dev-host: allow-path test fixture
    { reason: "build-finished", success: true },
  ];
  for (const message of messages) console.log(JSON.stringify(message));
  process.exit(0);
}
if (process.argv.length === 1 && process.env.SCENEWORKS_GPU_CHECK === "1") process.exit(0);
if (process.argv.length === 1) {
  const worker = process.env.SCENEWORKS_WORKER_ONLY === "1";
  const fs = require("node:fs");
  const registrationPath = path.join(process.env.SCENEWORKS_DATA_DIR, "fixture-worker.json");
  if (worker && process.env.STARVECTOR_TEST_FAIL_RELOAD === "1") process.exit(3);
  if (worker) {
    const register = () => {
      // Publish a complete record: the API fixture may read concurrently.
      const pending = registrationPath + "." + process.pid + ".tmp";
      fs.writeFileSync(pending, JSON.stringify({ id: process.env.SCENEWORKS_WORKER_ID, pid: process.pid }));
      fs.renameSync(pending, registrationPath);
    };
    if (process.env.STARVECTOR_TEST_DEFER_REGISTRATION === "1") {
      const poll = setInterval(() => { if (fs.existsSync(registrationPath + ".polled")) { clearInterval(poll); register(); } }, 5);
    } else register();
  }
  let relocatedLibrary;
  let server;
  const timer = setInterval(() => {
    process.stdout.write((worker ? "worker" : "api") + " stdout " + process.pid + "\\n");
    process.stderr.write((worker ? "worker" : "api") + " stderr " + process.pid + "\\n");
  }, 25);
  if (!worker) {
    server = http.createServer((request, response) => {
      if (request.method === "POST" && request.url === "/api/v1/model-library/relocate") {
        let bytes = "";
        request.setEncoding("utf8");
        request.on("data", (chunk) => { bytes += chunk; });
        request.on("end", () => {
          const body = JSON.parse(bytes);
          if (body.path !== process.env.HF_HOME) { response.writeHead(409, { "content-type": "application/json" }); response.end(JSON.stringify({ detail: "wrong library" })); return; }
          relocatedLibrary = path.join(body.path, "hub");
          response.writeHead(200, { "content-type": "application/json" });
          response.end(JSON.stringify({ adopted: true, hfHome: body.path, libraryRoot: process.env.STARVECTOR_TEST_TAMPER_RELOCATION === "1" ? path.join(path.dirname(body.path), "tampered", "hub") : relocatedLibrary }));
        });
        return;
      }
      if (request.method === "GET" && request.url === "/api/v1/model-library") {
        response.writeHead(200, { "content-type": "application/json" });
        response.end(JSON.stringify({ available: relocatedLibrary !== undefined, probeStatus: relocatedLibrary ? "available" : "identity_mismatch", configuredLibraryPath: path.join(process.env.HF_HOME, "hub"), expectedLibrary: relocatedLibrary ? { configuredPath: relocatedLibrary } : null }));
        return;
      }
      if (request.method === "GET" && request.url === "/api/v1/workers") {
        let registration;
        try { registration = JSON.parse(fs.readFileSync(registrationPath, "utf8")); }
        catch (error) {
          if (error.code !== "ENOENT") throw error;
          if (process.env.STARVECTOR_TEST_DEFER_REGISTRATION === "1") fs.writeFileSync(registrationPath + ".polled", "missing registration observed");
        }
        const mlx = process.env.SCENEWORKS_GPU_ID === "mlx";
        const capabilities = mlx ? ["gpu", "vector_image_to_svg"] : ["gpu", "nvidia", "candle", "vector_image_to_svg"];
        response.writeHead(200, { "content-type": "application/json" });
        response.end(JSON.stringify(registration ? [{ id: registration.id, gpuId: process.env.SCENEWORKS_GPU_ID, gpuName: mlx ? "Apple Silicon (MLX)" : "NVIDIA Fixture GPU (32768 MB)", status: "idle", currentJobId: null, capabilities }] : []));
        return;
      }
      if (request.method === "GET" && request.url === "/api/v1/models") {
        const tier = process.env.STARVECTOR_TEST_TUPLE.endsWith(":8b") ? "8b" : "1b";
        response.writeHead(200, { "content-type": "application/json" });
        response.end(JSON.stringify([{ id: "starvector_" + tier, installState: "installed", capabilities: ["image_to_svg"], vector: { providers: { mlx: { id: "mlx-starvector-" + tier, available: true }, candle: { id: "candle-starvector-" + tier, available: true } } } }]));
        return;
      }
      response.writeHead(200, { "content-type": "application/json" });
      response.end(JSON.stringify({ status: "ok", readiness: { status: "ready" } }));
    });
    server.listen(Number(process.env.SCENEWORKS_API_PORT), "127.0.0.1");
  }
  const stop = () => {
    clearInterval(timer);
    if (server) server.close(() => process.exit(0)); else process.exit(0);
  };
  process.on("SIGTERM", stop);
  process.on("SIGINT", stop);
}
`);
  await executableAlias(path.join(shimRoot, process.platform === "win32" ? "cargo.exe" : "cargo"));
  await executableAlias(path.join(root, "target", "release", process.platform === "win32" ? "sceneworks-rust-api.exe" : "sceneworks-rust-api")); // dev-host: allow-path test fixture
  await writeFile(path.join(weightsRoot, "app", "receipt.json"), "receipt");
  await writeFile(path.join(weightsRoot, "hf", "weights.bin"), "weights");
  const manifest = {
    terminal_service_closure: {
      app_data_relative_path: "app",
      app_data_sha256: await closureTreeHash(path.join(weightsRoot, "app")),
      hf_home_relative_path: "hf",
      hf_home_sha256: await closureTreeHash(path.join(weightsRoot, "hf")),
    },
    models: {
      "starvector-1b": { relative_path: "models/1b", revision: "1".repeat(40), inventory_sha256: "a".repeat(64) },
      "starvector-8b": { relative_path: "models/8b", revision: "2".repeat(40), inventory_sha256: "b".repeat(64) },
    },
  };
  const manifestPath = path.join(weightsRoot, "starvector-terminal-weights-v1.json");
  await writeFile(manifestPath, JSON.stringify(manifest));
  const contract = terminalProductWorkerContract(tuple);
  const cliEnv = { ...process.env, CARGO_TARGET_DIR: path.join(root, "target"), NODE_OPTIONS: `${process.env.NODE_OPTIONS ?? ""} --require="${runtime.replaceAll("\\", "/")}"`.trim(), PATH: `${shimRoot}${path.delimiter}${process.env.PATH ?? ""}`, STARVECTOR_TERMINAL_GPU_ID: contract.gpu_id, STARVECTOR_TEST_TUPLE: tuple, STARVECTOR_TEST_TAMPER_RELOCATION: tamperRelocation ? "1" : "0", STARVECTOR_TEST_DEFER_REGISTRATION: deferRegistrationUntilPoll ? "1" : "0" }; // dev-host: allow-path test fixture
  // Programmatic test-only lease injection; the actual production CLI/path remains fixed.
  // This wrapper calls the actual service implementations and preserves their real child PIDs.
  const actualService = path.resolve("scripts/starvector-terminal-product-service.mjs");
  const leaseModule = path.resolve("scripts/lib/apple-metal-lease.mjs");
  const actualBridge = path.resolve("scripts/ci/metal_execution_node_bridge.py");
  const privateLock = path.join(sandbox, "cpu-metal.lock"), privateBridge = path.join(sandbox, "cpu-metal-bridge.py");
  await writeFile(privateLock, "");
  await writeFile(privateBridge, `import importlib.util,sys\nfrom pathlib import Path\ns=importlib.util.spec_from_file_location('cpu_service_bridge',${JSON.stringify(actualBridge)});m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)\nm.protocol.CANONICAL_PATH=Path(${JSON.stringify(privateLock)})\ntry:raise SystemExit(m.main())\nexcept (ValueError,OSError,TimeoutError) as e:print(str(e),file=sys.stderr);raise SystemExit(1)\n`);
  const serviceScript = path.join(sandbox, "cpu-service-cli.mjs");
  await writeFile(serviceScript, `import { pathToFileURL } from "node:url";
const service = await import(pathToFileURL(${JSON.stringify(actualService)}));
const lease = await import(pathToFileURL(${JSON.stringify(leaseModule)}));
const acquire = lease.createMacMetalLeaseFactory({ canonicalPath: ${JSON.stringify(privateLock)}, bridge: ${JSON.stringify(privateBridge)} });
const [command, ...args] = process.argv.slice(2);
const invoke = async () => {
  if (command === "start") return service.startProductService({ root: args[0], output: args[1], permanentPin: args[2], url: args[3], weightsRoot: args[4], tuple: args[5] });
  if (command === "reload-worker") return service.reloadOwnedWorker(args[0], args[1]);
  if (command === "unload-worker") return service.unloadOwnedWorker(args[0]);
  if (command === "stop") return service.stopProductService(args[0]);
  throw new Error("unsupported CPU fixture command");
};
try {
  const result = command === "start" || command === "reload-worker"
    ? await lease.withMacMetalExecutionLeaseUsing(acquire, 30, invoke) : await invoke();
  console.log(JSON.stringify(result));
} catch (error) { console.error(error.message); process.exitCode = 1; }
`);
  cliEnv.RUNNER_TEMP = sandbox;
  delete cliEnv.PMETAL_METALLIB_PATH; delete cliEnv.PMETAL_MLX_PREBUILT_DIR;
  delete cliEnv.SCENEWORKS_METAL_EXECUTION_LOCK_FD;
  return { sandbox, root, output, weightsRoot, manifest, manifestPath, tuple, cliEnv, serviceScript, privateLock, privateBridge };
}

// Hang backstops only: nothing asserts on them. A real `start` hashes the fixture weights and boots
// two services, and under the full parallel `npm run check` it measured past the old 8 s backstop,
// which killed it before it could write the very failure report a test reads.
const PRODUCT_SERVICE_CLI_BACKSTOP_MS = 60_000;
const PRODUCT_SERVICE_TEST_BACKSTOP_MS = 180_000;

async function runProductServiceCli(fixture, command, port, timeout = PRODUCT_SERVICE_CLI_BACKSTOP_MS) {
  const args = command === "start"
    ? [fixture.serviceScript, "start", fixture.root, fixture.output, pin, `http://127.0.0.1:${port}`, fixture.weightsRoot, fixture.tuple]
    : command === "reload-worker" ? [fixture.serviceScript, command, fixture.root, fixture.output]
    : [fixture.serviceScript, command, fixture.output];
  return execFile(process.execPath, args, { env: fixture.cliEnv, timeout });
}

function privateLeaseProbe(fixture) {
  return execFile("python3.12", ["-I", "-c", "import fcntl,os,sys;fd=os.open(sys.argv[1],os.O_RDWR)\ntry:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError:raise SystemExit(17)\n", fixture.privateLock]);
}

function assertPidsRunning(record) {
  for (const pid of [record.api_pid, record.worker_pid]) assert.doesNotThrow(() => process.kill(pid, 0));
}

async function forceFixtureCleanup(fixture, record) {
  if (record) {
    await runProductServiceCli(fixture, "stop", 0).catch(() => {});
    for (const pid of [record.worker_pid, record.api_pid]) { try { process.kill(pid, "SIGKILL"); } catch { /* already stopped */ } }
  }
  await rm(fixture.sandbox, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
}

test("terminal workflow is dispatch-only, serial, and seals raw evidence", () => {
  assert.match(workflow, /^\s+workflow_dispatch:/m);
  assert.doesNotMatch(workflow, /^\s+(push|pull_request|schedule):/m);
  for (const edge of ["needs: mlx-1b", "needs: mlx-8b", "needs: cuda-1b"]) assert.match(workflow, new RegExp(edge));
  assert.match(workflow, /needs: \[mlx-1b, mlx-8b, cuda-1b, cuda-8b\]/);
  assert.equal((workflow.match(/starvector-terminal-owned-tuple\.mjs/g) ?? []).length, 4);
  assert.match(tupleLauncher, /starvector-terminal-producer\.mjs/);
  assert.match(tupleLauncher, /\["run", root, "release\/starvector-terminal-campaign-v1\.json"/);
  assert.match(workflow, /starvector-terminal-producer\.mjs seal/);
  assert.match(workflow, /STARVECTOR_TERMINAL_LEASE_ROOT: \/Users\/Shared\/SceneWorks\/terminal-leases/);
  assert.match(workflow, /STARVECTOR_TERMINAL_LEASE_ROOT: C:\\\\ProgramData\\\\SceneWorks\\\\terminal-leases/);
  assert.match(workflow, /scripts\/starvector-terminal-route\.mjs/);
  assert.match(tupleLauncher, /await start\(calls.start\)/);
  assert.equal((tupleLauncher.match(/await stop\(options.output\)/g) ?? []).length, 1);
  assert.equal((tupleLauncher.match(/starvector-terminal-case-bundle\.mjs/g) ?? []).length, 1);
  assert.equal((tupleLauncher.match(/starvector-terminal-assets\.mjs/g) ?? []).length, 1);
  assert.match(workflow, /starvector_terminal_lease/);
  assert.equal((workflow.match(/cargo build --release --locked -p sceneworks-worker --bin starvector_terminal_lease/g) ?? []).length, 5);
  assert.doesNotMatch(workflow, /RUNNER_TEMP[^\n]*\.lease/);
  assert.match(workflow, /Upload combined evidence even on failure/);
  assert.equal((workflow.match(/timeout-minutes: 300/g) ?? []).length, 1);
  assert.equal((workflow.match(/timeout-minutes: 960/g) ?? []).length, 3);
  assert.equal((workflow.match(/timeout-minutes: 1440/g) ?? []).length, 1);
  assert.equal((workflow.match(/STARVECTOR_TERMINAL_GPU_ID: mlx/g) ?? []).length, 2);
  assert.equal((workflow.match(/STARVECTOR_TERMINAL_GPU_ID: "0"/g) ?? []).length, 3);
  for (const tuple of ["mlx:1b", "mlx:8b", "candle-cuda:1b", "candle-cuda:8b"]) assert.match(workflow, new RegExp(`owned-tuple\\.mjs[^\\n]+ ${tuple.replace(":", "\\:")}`));
  assert.doesNotMatch(workflow, /STARVECTOR_TERMINAL_GPU_ID:\s*auto/);
});

function assertClosedTupleBeforeUpload(candidate, launcher) {
  const jobs = ["mlx-1b", "mlx-8b", "cuda-1b", "cuda-8b"];
  for (let index = 0; index < jobs.length; index += 1) {
    const start = candidate.indexOf(`  ${jobs[index]}:`), end = index + 1 < jobs.length ? candidate.indexOf(`  ${jobs[index + 1]}:`) : candidate.indexOf("  seal-receipt:");
    const item = candidate.slice(start, end), owned = item.indexOf("starvector-terminal-owned-tuple.mjs"), upload = item.indexOf("uses: actions/upload-artifact@");
    assert.ok(owned >= 0 && upload >= 0 && owned < upload, `${jobs[index]} closed transaction must finish before upload`);
    assert.match(item.slice(item.lastIndexOf("- name:", upload), upload), /if: \$\{\{ always\(\) \}\}/);
    assert.doesNotMatch(item, /product-service\.mjs stop/, "no second non-idempotent stop");
    if (jobs[index].startsWith("cuda")) assert.match(item, /--service-url "\$env:STARVECTOR_TERMINAL_API_URL" --physical-indices 0 -- node scripts\/starvector-terminal-owned-tuple/);
  }
  assert.equal((launcher.match(/await stop\(options.output\)/g) ?? []).length, 1);
  assert.ok(launcher.indexOf("await start(calls.start)") < launcher.indexOf("for (const [script, args] of calls.commands)"));
  assert.ok(launcher.indexOf("for (const [script, args] of calls.commands)") < launcher.indexOf("catch (error) { primary = error; }"));
  assert.ok(launcher.indexOf("catch (error) { primary = error; }") < launcher.indexOf("await stop(options.output)"));
  assert.ok(launcher.indexOf("await stop(options.output)") < launcher.indexOf("if (primary) throw primary"));
}
test("every tuple stops its service before uploading final logs and stop provenance", () => {
  assertClosedTupleBeforeUpload(workflow, tupleLauncher);
  assert.throws(() => assertClosedTupleBeforeUpload(workflow.replace("scripts/starvector-terminal-owned-tuple.mjs", "scripts/unguarded.mjs"), tupleLauncher));
  assert.throws(() => assertClosedTupleBeforeUpload(workflow, tupleLauncher.replace("await stop(options.output)", "await forgottenStop(options.output)")));
  assert.throws(() => assertClosedTupleBeforeUpload(workflow.replace('--service-url "$env:STARVECTOR_TERMINAL_API_URL" ', ""), tupleLauncher));
});

test("terminal workflow has no install or model download step", () => {
  assert.doesNotMatch(workflow, /(?:pip|npm|cargo)\s+install|huggingface-cli|curl .*models|wget .*models/i);
  assert.match(workflow, /STARVECTOR_TERMINAL_WEIGHTS_ROOT/);
  assert.match(workflow, /STARVECTOR_TERMINAL_METRICS_ROOT/);
  assert.match(workflow, /STARVECTOR_TERMINAL_METRICS_PYTHON/);
  assert.match(workflow, /STARVECTOR_TERMINAL_CASE_BUNDLE/);
  assert.match(tupleLauncher, /env\.STARVECTOR_TERMINAL_CORPUS_ASSETS_ROOT/);
  assert.match(tupleLauncher, /required.some\([\s\S]*exact existing terminal tuple inputs are required/);
  assert.match(workflow, /STARVECTOR_TERMINAL_NO_JOB_DOWNLOADS: "1"/);
  assert.match(workflow, /cross-repository lease/);
  assert.match(workflow, /starvector-terminal-metrics-environment-v1\.json/);
});

test("source-built product service enables the native backend for each campaign host", () => {
  assert.deepEqual(productServiceBuildArgs("darwin"), ["build", "--release", "--locked", "-p", "sceneworks-rust-api"]);
  assert.deepEqual(productServiceBackendEnv("darwin"), {
    SCENEWORKS_BACKEND_MLX_ENABLED: "true",
    SCENEWORKS_BACKEND_CANDLE_ENABLED: "false",
    SCENEWORKS_MLX_REQUIRED: "1",
    SCENEWORKS_MLX_UNSUPPORTED_MODE: "enforce",
    SCENEWORKS_CANDLE_REQUIRED: "0",
  });
  assert.deepEqual(productServiceBuildArgs("win32"), ["build", "--release", "--locked", "-p", "sceneworks-rust-api", "--features", "backend-candle"]);
  assert.deepEqual(productServiceBackendEnv("win32"), {
    SCENEWORKS_BACKEND_MLX_ENABLED: "false",
    SCENEWORKS_BACKEND_CANDLE_ENABLED: "true",
    SCENEWORKS_MLX_REQUIRED: "0",
    SCENEWORKS_CANDLE_REQUIRED: "1",
    SCENEWORKS_CANDLE_UNSUPPORTED_MODE: "enforce",
  });
  assert.equal(productServiceStateRoot(path.join("tmp", "tuple")), path.join("tmp", "tuple-product-service-state"));
  assert.notEqual(productServiceStateRoot(path.join("tmp", "tuple")), path.join("tmp", "tuple", "product-service-state"));
});

function workerReadinessFixture(tuple, platform) {
  const contract = terminalProductWorkerContract(tuple, platform), workerId = terminalProductWorkerId(tuple, "a".repeat(64));
  const worker = {
    id: workerId,
    gpuId: contract.gpu_id,
    gpuName: contract.backend === "mlx" ? contract.gpu_name : "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
    status: "idle",
    currentJobId: null,
    capabilities: [...contract.required_capabilities],
  };
  const model = {
    id: contract.model_id,
    installState: "installed",
    capabilities: ["image_to_svg"],
    vector: { providers: { [contract.backend]: { id: contract.provider_id, available: true } } },
  };
  return { contract, workerId, workers: [{ id: "utility", gpuId: "cpu", gpuName: "CPU utility worker", status: "idle", currentJobId: null, capabilities: ["cpu"] }, worker], models: [model] };
}

test("terminal product worker readiness binds each tuple to its native provider, device, and healthy worker", async () => {
  for (const [tuple, platform] of [["mlx:1b", "darwin"], ["mlx:8b", "darwin"], ["candle-cuda:1b", "win32"], ["candle-cuda:8b", "win32"]]) {
    const fixture = workerReadinessFixture(tuple, platform);
    const selected = validateTerminalProductWorkerReadiness(fixture.workers, fixture.models, fixture.contract, fixture.workerId);
    assert.deepEqual(selected, {
      worker_id: fixture.workerId,
      gpu_id: fixture.contract.gpu_id,
      gpu_name: fixture.workers[1].gpuName,
      status: "idle",
      capabilities: [...fixture.contract.required_capabilities].sort(),
      backend: fixture.contract.backend,
      tier: fixture.contract.tier,
      model_id: fixture.contract.model_id,
      provider_id: fixture.contract.provider_id,
    });
    const fetched = await assertTerminalProductWorkerReady("http://127.0.0.1:17821", tuple, fixture.workerId, {
      platform,
      fetchImpl: async (url) => ({ ok: true, status: 200, json: async () => url.pathname.endsWith("/workers") ? fixture.workers : fixture.models }),
    });
    assert.deepEqual(fetched, selected);
  }
  assert.throws(() => terminalProductWorkerContract("mlx:1b", "win32"), /requires darwin/);
  assert.throws(() => terminalProductWorkerId("mlx:1b", "short"), /exact tuple and instance token/);
});

test("terminal CUDA worker identity binds the same physical index, name, and memory", () => {
  const physical = {
    index: "0",
    uuid: "GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0",
    name: "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
    total_bytes: 97887 * 1024 * 1024,
  };
  const worker = { gpu_id: "0", gpu_name: `${physical.name} (97887 MB)` };
  assert.equal(assertTerminalCudaWorkerGpuIdentity(worker, physical), worker);
  for (const mutate of [
    (candidate) => { candidate.gpu_id = "1"; },
    (candidate) => { candidate.gpu_name = "NVIDIA GeForce RTX 4090 (24564 MB)"; },
    (candidate) => { candidate.gpu_name = `${physical.name} (97886 MB)`; },
  ]) {
    const candidate = structuredClone(worker);
    mutate(candidate);
    assert.throws(() => assertTerminalCudaWorkerGpuIdentity(candidate, physical), /selected physical GPU differ/);
  }
  assert.throws(() => assertTerminalCudaWorkerGpuIdentity(worker, { ...physical, total_bytes: physical.total_bytes + 1 }), /inputs are malformed/);
});

test("terminal product worker readiness rejects CPU-only, stale, wrong-backend, and unavailable-provider sets", () => {
  const mlx = workerReadinessFixture("mlx:1b", "darwin");
  assert.throws(() => validateTerminalProductWorkerReadiness(mlx.workers.slice(0, 1), mlx.models, mlx.contract, mlx.workerId), /is not registered/);
  for (const status of ["offline", "unhealthy", "busy"]) {
    const workers = structuredClone(mlx.workers); workers[1].status = status;
    assert.throws(() => validateTerminalProductWorkerReadiness(workers, mlx.models, mlx.contract, mlx.workerId), /not healthy and idle/);
  }
  {
    const workers = structuredClone(mlx.workers); workers[1].capabilities.push("candle", "nvidia");
    assert.throws(() => validateTerminalProductWorkerReadiness(workers, mlx.models, mlx.contract, mlx.workerId), /not the native MLX worker/);
  }
  {
    const workers = structuredClone(mlx.workers); workers[1].capabilities = ["cpu"];
    assert.throws(() => validateTerminalProductWorkerReadiness(workers, mlx.models, mlx.contract, mlx.workerId), /wrong device identity/);
  }
  const cuda = workerReadinessFixture("candle-cuda:1b", "win32");
  for (const mutate of [
    (fixture) => { fixture.workers[1].gpuName = "GPU 0"; },
    (fixture) => { fixture.workers[1].gpuId = "mlx"; },
    (fixture) => { fixture.workers[1].capabilities = fixture.workers[1].capabilities.filter((capability) => capability !== "candle"); },
    (fixture) => { fixture.models[0].vector.providers.candle.id = "mlx-starvector-1b"; },
    (fixture) => { fixture.models[0].vector.providers.candle.available = false; },
    (fixture) => { fixture.models[0].installState = "not_installed"; },
  ]) {
    const changed = structuredClone(cuda); mutate(changed);
    assert.throws(() => validateTerminalProductWorkerReadiness(changed.workers, changed.models, changed.contract, changed.workerId), /wrong device identity|lacks discovered NVIDIA|lacks candle|not installed and available/);
  }
});

test("terminal product worker readiness waits for registration before one model inventory", async () => {
  const fixture = workerReadinessFixture("mlx:1b", "darwin");
  let workerRequests = 0, modelRequests = 0, clock = 0;
  const selected = await waitForTerminalProductWorker("http://127.0.0.1:17821", "mlx:1b", fixture.workerId, () => {}, {
    platform: "darwin",
    timeoutMs: 1_000,
    retryIntervalMs: 1,
    now: () => clock,
    sleep: async (durationMs) => { clock += durationMs; },
    fetchImpl: async (url) => {
      if (url.pathname.endsWith("/workers")) {
        workerRequests += 1;
        return { ok: true, status: 200, json: async () => workerRequests === 1 ? fixture.workers.slice(0, 1) : fixture.workers };
      }
      modelRequests += 1;
      return { ok: true, status: 200, json: async () => fixture.models };
    },
  });
  assert.equal(selected.worker_id, fixture.workerId);
  assert.equal(workerRequests, 3, "registration polling plus final binding reads workers");
  assert.equal(modelRequests, 1, "verified model inventory is never retried");
});

test("terminal product GPU preflight is mandatory, bounded, and fail-closed", async () => {
  let options;
  await runProductServiceGpuPreflight("/fixture/sceneworks-rust-api", { SCENEWORKS_GPU_ID: "mlx" }, {
    timeoutMs: 12_345,
    execFileImpl: async (binary, args, received) => { assert.equal(binary, "/fixture/sceneworks-rust-api"); assert.deepEqual(args, []); options = received; },
  });
  assert.equal(options.timeout, 12_345);
  assert.equal(options.env.SCENEWORKS_GPU_ID, "mlx");
  assert.equal(options.env.SCENEWORKS_GPU_CHECK, "1");
  await assert.rejects(
    () => runProductServiceGpuPreflight("/fixture/sceneworks-rust-api", { SCENEWORKS_GPU_ID: "0" }, { execFileImpl: async () => { const error = new Error("exit 2"); error.stdout = "CUDA driver unavailable"; throw error; } }),
    /native GPU preflight failed: CUDA driver unavailable/,
  );
});

test("native worker readiness is checked before tuple marker acquisition and before route submission", () => {
  const verifyStart = producer.indexOf("const liveWorker = await assertTerminalProductWorkerReady");
  const preflightDefinition = producer.indexOf("export async function preflight");
  assert.ok(verifyStart >= 0 && verifyStart < preflightDefinition, "producer preflight must live-check the selected worker");
  const execute = producer.slice(producer.indexOf("export async function executeTuple"), producer.indexOf("function canonicalRun"));
  assert.ok(execute.indexOf("await preflight") < execute.indexOf("await claimTerminalAttempt"), "worker-bearing preflight must finish before the permanent marker");
  assert.ok(execute.indexOf("await preflight") < execute.indexOf("await claimTupleMarker"), "worker-bearing preflight must finish before the tuple marker");
  const routeMain = route.slice(route.indexOf("async function main()"));
  assert.ok(routeMain.indexOf("await assertTerminalProductWorkerReady") < routeMain.indexOf("image_quality: await runCases"), "route must re-check the worker before the first vector job submission");
});

test("product service streams copied closure identity and preserves portable ordering", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "starvector-service-copy-")), source = path.join(root, "source"), destination = path.join(root, "destination");
  await mkdir(path.join(source, "nested"), { recursive: true });
  await writeFile(path.join(source, "z.bin"), "z"); await writeFile(path.join(source, "nested", "a.bin"), "a");
  const copied = [];
  const digestFile = async (file) => { copied.push(path.relative(root, file).split(path.sep).join("/")); return hash(await readFile(file)); };
  await copyRegularTree(source, destination, digestFile);
  assert.equal(copied.length, 4);
  const hashed = [];
  const identity = await closureTreeHash(destination, async (file) => { hashed.push(file); return hash(await readFile(file)); });
  const rows = [terminalTreeEntry("nested/a.bin", 1, hash("a")), terminalTreeEntry("z.bin", 1, hash("z"))];
  assert.equal(identity, terminalTreeSha256(rows));
  assert.equal(hashed.length, 2);
  await symlink(path.join(source, "z.bin"), path.join(source, "link"));
  await assert.rejects(() => copyRegularTree(source, path.join(root, "rejected")), /weights closure rejects symlink/);
  await symlink(path.join(destination, "z.bin"), path.join(destination, "link"));
  await assert.rejects(() => closureTreeHash(destination), /weights closure copy contains symlink/);
});

test("product service start CLI exits while durable-log services remain alive and can later be stopped", { timeout: PRODUCT_SERVICE_TEST_BACKSTOP_MS, skip: !productServiceSupported }, async () => {
  const fixture = await productServiceFixture(), port = await availableLoopbackPort();
  let record;
  try {
    await runProductServiceCli(fixture, "start", port);
    record = JSON.parse(await readFile(path.join(fixture.output, "product-service-provenance.json"), "utf8"));
    assertPidsRunning(record);
    if (process.platform === "darwin") {
      await assert.rejects(privateLeaseProbe(fixture), { code: 17 },
        "actual worker retains the private kernel lease after start CLI exit");
    }
    const contract = terminalProductWorkerContract(fixture.tuple);
    assert.equal(record.tuple, fixture.tuple);
    assert.equal(record.worker.worker_id, terminalProductWorkerId(fixture.tuple, record.instance_token));
    assert.equal(record.worker.gpu_id, contract.gpu_id);
    assert.equal(record.worker.backend, contract.backend);
    assert.equal(record.worker.provider_id, contract.provider_id);
    assert.deepEqual(record.offline.library_relocation, {
      adopted: true,
      hf_home: path.relative(fixture.output, path.join(productServiceStateRoot(fixture.output), "hf")),
      library_root: path.relative(fixture.output, path.join(productServiceStateRoot(fixture.output), "hf", "hub")),
      probe_status: "available",
    });
    const logPaths = productServiceLogPaths(fixture.output);
    assert.deepEqual(record.logs, Object.fromEntries(Object.entries(logPaths).map(([name, file]) => [name, path.relative(fixture.output, file)])));
    const initialSizes = await Promise.all(Object.values(logPaths).map(async (file) => (await stat(file)).size));
    await new Promise((resolve) => setTimeout(resolve, 150));
    const laterSizes = await Promise.all(Object.values(logPaths).map(async (file) => (await stat(file)).size));
    for (let index = 0; index < initialSizes.length; index += 1) assert.ok(laterSizes[index] > initialSizes[index], "service log stopped after the start CLI exited");

    await runProductServiceCli(fixture, "stop", 0);
    const stopped = JSON.parse(await readFile(path.join(fixture.output, "product-service-stopped.json"), "utf8"));
    const logs = await productServiceLogsIdentity(fixture.output);
    assert.equal(stopped.status, "stopped");
    assert.deepEqual(stopped.logs, logs);
    assert.equal(logs.entries.length, 4);
    assert.equal(logs.sha256, terminalTreeSha256(logs.entries));
    for (const entry of logs.entries) {
      const file = path.join(fixture.output, entry.path);
      assert.deepEqual(Object.keys(entry), ["path", "byte_size", "sha256"]);
      assert.equal(entry.byte_size, (await stat(file)).size);
      assert.equal(entry.sha256, hash(await readFile(file)));
    }
    assert.deepEqual(JSON.parse(await readFile(path.join(fixture.output, "product-service-logs.json"), "utf8")), logs);
    assert.equal((await readFile(path.join(fixture.output, "product-service-logs.sha256"), "utf8")).trim(), logs.sha256);
    for (const pid of [record.api_pid, record.worker_pid]) assert.throws(() => process.kill(pid, 0), { code: "ESRCH" });
    assert.equal(await lstat(productServiceStateRoot(fixture.output)).catch((error) => error.code === "ENOENT" ? null : Promise.reject(error)), null);
    record = null;
  } finally {
    await forceFixtureCleanup(fixture, record);
  }
});

test("product service stop requires an exact active sentinel before signaling", { timeout: PRODUCT_SERVICE_TEST_BACKSTOP_MS, skip: !productServiceSupported }, async () => {
  const fixture = await productServiceFixture(), port = await availableLoopbackPort();
  let record;
  try {
    await runProductServiceCli(fixture, "start", port);
    record = JSON.parse(await readFile(path.join(fixture.output, "product-service-provenance.json"), "utf8"));
    const activePath = productServiceActiveStatePath(fixture.output), activeText = await readFile(activePath, "utf8"), active = JSON.parse(activeText);
    assert.equal(active.instance_token, record.instance_token);
    assert.match(record.instance_token, /^[a-f0-9]{64}$/);

    await rm(activePath);
    await assert.rejects(() => runProductServiceCli(fixture, "stop", 0), /product-service-active\.json|ENOENT/);
    assertPidsRunning(record);
    await writeFile(activePath, activeText, { flag: "wx", mode: 0o600 });

    await writeFile(activePath, JSON.stringify({ ...active, instance_token: "0".repeat(64) }));
    await assert.rejects(() => runProductServiceCli(fixture, "stop", 0), /mismatches provenance field instance_token/);
    assertPidsRunning(record);

    await writeFile(activePath, JSON.stringify({ ...active, api_pid: process.pid }));
    await assert.rejects(() => runProductServiceCli(fixture, "stop", 0), /mismatches provenance field api_pid/);
    assertPidsRunning(record);

    await writeFile(activePath, JSON.stringify({ ...active, status: "stopped" }));
    await assert.rejects(() => runProductServiceCli(fixture, "stop", 0), /active product service state shape is invalid/);
    assertPidsRunning(record);

    await writeFile(activePath, activeText);
    await runProductServiceCli(fixture, "stop", 0);
    await assert.rejects(
      () => stopProductService(fixture.output, { terminate: async () => assert.fail("double-stop must reject before termination") }),
      /already stopped/,
    );
    record = null;
  } finally {
    await forceFixtureCleanup(fixture, record);
  }
});

test("product service rejects a pre-existing healthy listener before provenance", { timeout: PRODUCT_SERVICE_TEST_BACKSTOP_MS, skip: !productServiceSupported }, async () => {
  const fixture = await productServiceFixture(), listener = createServer((_request, response) => response.end(JSON.stringify({ status: "ok", readiness: { status: "ready" } })));
  try {
    await new Promise((resolve, reject) => { listener.once("error", reject); listener.listen(0, "127.0.0.1", resolve); });
    const port = listener.address().port;
    await assert.rejects(() => runProductServiceCli(fixture, "start", port), /API port is already occupied/);
    assert.equal(listener.listening, true);
    assert.equal(await lstat(path.join(fixture.output, "product-service-provenance.json")).catch((error) => error.code === "ENOENT" ? null : Promise.reject(error)), null);
  } finally {
    await new Promise((resolve) => listener.close(resolve));
    await forceFixtureCleanup(fixture);
  }
});

test("product service relocation requires the exact adopted offline path", async () => {
  const expected = path.resolve(tmpdir(), "starvector-relocated-hf");
  const ok = await relocateProductServiceLibrary("http://127.0.0.1:1", expected, {
    fetchImpl: async (url, init) => {
      assert.ok(init.signal);
      if (url.pathname === "/api/v1/model-library/relocate") {
        assert.deepEqual(JSON.parse(init.body), { path: expected });
        assert.equal(init.method, "POST");
        return { ok: true, json: async () => ({ adopted: true, hfHome: expected, libraryRoot: path.join(expected, "hub") }) };
      }
      assert.equal(url.pathname, "/api/v1/model-library");
      return { ok: true, json: async () => ({ available: true, probeStatus: "available", configuredLibraryPath: path.join(expected, "hub"), expectedLibrary: { configuredPath: path.join(expected, "hub") } }) };
    },
  });
  assert.deepEqual(ok, { adopted: true, hf_home: expected, library_root: path.join(expected, "hub"), probe_status: "available" });
  for (const body of [
    { adopted: false, hfHome: expected, libraryRoot: path.join(expected, "hub") },
    { adopted: true, hfHome: path.dirname(expected), libraryRoot: path.join(expected, "hub") },
    { adopted: true, hfHome: expected, libraryRoot: path.join(path.dirname(expected), "other", "hub") },
  ]) {
    await assert.rejects(
      () => relocateProductServiceLibrary("http://127.0.0.1:1", expected, { fetchImpl: async () => ({ ok: true, json: async () => body }) }),
      /returned an inexact binding/,
    );
  }
  await assert.rejects(
    () => relocateProductServiceLibrary("http://127.0.0.1:1", expected, {
      fetchImpl: async (url) => ({ ok: true, json: async () => url.pathname.endsWith("/relocate")
        ? { adopted: true, hfHome: expected, libraryRoot: path.join(expected, "hub") }
        : { available: false, probeStatus: "identity_mismatch", configuredLibraryPath: path.join(expected, "hub"), expectedLibrary: { configuredPath: path.join(expected, "hub") } } }),
    }),
    /did not read back as the exact available binding/,
  );
});

test("a rejected product relocation terminates both services and records the failure", { timeout: PRODUCT_SERVICE_TEST_BACKSTOP_MS, skip: !productServiceSupported }, async () => {
  const fixture = await productServiceFixture({ tamperRelocation: true }), port = await availableLoopbackPort();
  try {
    await assert.rejects(() => runProductServiceCli(fixture, "start", port), /returned an inexact binding/);
    const failure = JSON.parse(await readFile(path.join(fixture.output, "product-service-start-failed.json"), "utf8"));
    assert.equal(failure.cleanup.status, "terminated");
    assert.equal(failure.cleanup.state_retained, false);
    assert.match(failure.error, /returned an inexact binding/);
    for (const pid of [failure.api_pid, failure.worker_pid]) assert.throws(() => process.kill(pid, 0), { code: "ESRCH" });
    assert.equal(await lstat(productServiceStateRoot(fixture.output)).catch((error) => error.code === "ENOENT" ? null : Promise.reject(error)), null);
    assert.equal(await lstat(path.join(fixture.output, "product-service-provenance.json")).catch((error) => error.code === "ENOENT" ? null : Promise.reject(error)), null);
  } finally {
    await forceFixtureCleanup(fixture);
  }
});

test("product service records setup and log-open failures before removing child-free state", { timeout: PRODUCT_SERVICE_TEST_BACKSTOP_MS, skip: !productServiceSupported }, async () => {
  for (const failure of ["setup", "hf-hash", "open"]) {
    const fixture = await productServiceFixture(), port = await availableLoopbackPort();
    try {
      if (failure === "setup") await writeFile(fixture.manifestPath, JSON.stringify({ ...fixture.manifest, terminal_service_closure: { ...fixture.manifest.terminal_service_closure, app_data_sha256: "0".repeat(64) } }));
      else if (failure === "hf-hash") await writeFile(path.join(fixture.weightsRoot, "hf", "weights.bin"), "tampered");
      else { await mkdir(fixture.output); await writeFile(productServiceLogPaths(fixture.output).api_stdout, "stale log"); }
      // Do not let an unrelated early CLI rejection masquerade as the injected failure; report
      // its stderr here instead of obscuring it with ENOENT while opening the expected receipt.
      await assert.rejects(() => runProductServiceCli(fixture, "start", port),
        failure === "open" ? /EEXIST/ : /materialized receipt\/HF closure hash mismatch/);
      const report = JSON.parse(await readFile(path.join(fixture.output, "product-service-start-failed.json"), "utf8"));
      assert.equal(report.status, "failed");
      assert.equal(report.cleanup.status, "not_needed");
      assert.equal(report.cleanup.state_retained, false);
      assert.match(report.logs.sha256, /^[a-f0-9]{64}$/);
      assert.equal((await readFile(path.join(fixture.output, "product-service-logs.sha256"), "utf8")).trim(), report.logs.sha256);
      assert.equal(await lstat(productServiceStateRoot(fixture.output)).catch((error) => error.code === "ENOENT" ? null : Promise.reject(error)), null);
    } finally {
      await forceFixtureCleanup(fixture);
    }
  }
});

test("failed termination records diagnostics and retains authenticated state for safe retry", { timeout: PRODUCT_SERVICE_TEST_BACKSTOP_MS, skip: !productServiceSupported }, async () => {
  const fixture = await productServiceFixture(), port = await availableLoopbackPort();
  let record;
  try {
    await runProductServiceCli(fixture, "start", port);
    record = JSON.parse(await readFile(path.join(fixture.output, "product-service-provenance.json"), "utf8"));
    await assert.rejects(() => stopProductService(fixture.output, { terminate: async () => { throw new Error("injected termination failure"); } }), /injected termination failure/);
    assertPidsRunning(record);
    assert.equal((await lstat(productServiceStateRoot(fixture.output))).isDirectory(), true);
    const report = JSON.parse(await readFile(path.join(fixture.output, "product-service-stop-failed.json"), "utf8"));
    assert.equal(report.status, "failed");
    assert.deepEqual(report.cleanup, { status: "failed", error: "injected termination failure", state_retained: true });
    assert.match(report.logs.sha256, /^[a-f0-9]{64}$/);
    assert.equal((await readFile(path.join(fixture.output, "product-service-logs.sha256"), "utf8")).trim(), report.logs.sha256);
    await runProductServiceCli(fixture, "stop", 0);
    record = null;
  } finally {
    await forceFixtureCleanup(fixture, record);
  }
});

test("product service Windows termination uses bounded process-tree taskkill", () => {
  assert.deepEqual(productServiceTaskkillArguments(4242), ["/PID", "4242", "/T", "/F"]);
  assert.throws(() => productServiceTaskkillArguments(0), /invalid product service PID/);
});

test("readiness workflow is an identity-only dispatch on both campaign hosts", () => {
  assert.match(readiness, /^\s+workflow_dispatch:/m);
  assert.doesNotMatch(readiness, /^\s+(push|pull_request|schedule):/m);
  assert.match(readiness, /runs-on: \[self-hosted, macOS, ARM64, rw-starvector\]/);
  assert.equal((workflow.match(/runs-on: \[self-hosted, macOS, ARM64, rw-starvector\]/g) ?? []).length, 3);
  assert.match(readiness, /runs-on: \[self-hosted, Windows, X64, cuda, real-weights\]/);
  assert.equal((readiness.match(/starvector-terminal-readiness\.mjs/g) ?? []).length, 2);
  assert.equal((readiness.match(/if: \$\{\{ always\(\) \}\}/g) ?? []).length, 2);
  assert.match(readiness, /permanent_pin:[\s\S]*required: true/);
  assert.equal((readiness.match(/starvector-terminal-pin-paths\.mjs/g) ?? []).length, 2);
  assert.equal((workflow.match(/starvector-terminal-pin-paths\.mjs/g) ?? []).length, 6);
  assert.equal((readiness.match(/\$\{\{ inputs\.permanent_pin \}\}/g) ?? []).length, 1);
  assert.equal((workflow.match(/\$\{\{ inputs\.permanent_pin \}\}/g) ?? []).length, 1);
  assert.match(workflow, /STARVECTOR_TERMINAL_PERMANENT_PIN: \$\{\{ inputs\.permanent_pin \}\}/);
  assert.match(workflow, /group: starvector-terminal-\$\{\{ github.run_id \}\}-\$\{\{ github.run_attempt \}\}/);
  assert.doesNotMatch(`${workflow}\n${readiness}`, /starvector-terminal[\\/]inference(?:[\\/]|\s|$)/);
  assert.doesNotMatch(`${workflow}\n${readiness}`, /starvector-terminal[\\/]inference-preflight(?:[\\/]|\s|$)/);
  assert.doesNotMatch(`${workflow}\n${readiness}`, /starvector-terminal[\\/]corpora[\\/]starvector-terminal-v1/);
  assert.doesNotMatch(`${workflow}\n${readiness}`, /\/opt\/sceneworks-terminal/);
  assert.match(readiness, /STARVECTOR_TERMINAL_WEIGHTS_ROOT: D:\\\\sceneworks-terminal\\\\weights/);
  assert.match(readiness, /STARVECTOR_TERMINAL_METRICS_ROOT: D:\\\\sceneworks-terminal\\\\metrics/);
  assert.doesNotMatch(readiness, /campaign_run_id|concurrency:/);
});

test("readiness workflow builds only its exact production sanitizer prerequisite and cannot execute models", () => {
  const sanitizerBuild = "cargo build --release --locked -p sceneworks-worker --bin starvector_terminal_sanitize";
  assert.equal((readiness.match(/cargo build/g) ?? []).length, 1);
  assert.ok(readiness.indexOf(sanitizerBuild) < readiness.indexOf("Validate Windows terminal host without executing models"));
  assert.doesNotMatch(readiness, /starvector-terminal-product-service|starvector-terminal-producer\.mjs|starvector_terminal_lease|STARVECTOR_TERMINAL_LEASE|vector_generate|cargo\s+run|(?:pip|npm|cargo)\s+install|huggingface-cli|\bcurl\b|\bwget\b/i);
  assert.match(readiness, /Upload macOS readiness report even on failure/);
  assert.match(readiness, /Upload Windows readiness report even on failure/);
});

test("readiness CLI writes a structured failure report before returning nonzero", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "starvector-readiness-report-"));
  for (const [platform, expectedError] of [["darwin", /ENOENT/], ["linux", /^terminal GPU: unsupported campaign platform linux$/]]) {
    const output = path.join(root, "nested", `${platform}.json`);
    // Set only this test child's platform before loading the CLI. Both failures precede GPU work.
    const bootstrap = `data:text/javascript,${encodeURIComponent(`Object.defineProperty(process, "platform", { value: ${JSON.stringify(platform)} })`)}`;
    await assert.rejects(() => execFile(process.execPath, ["--import", bootstrap, "scripts/starvector-terminal-readiness.mjs", root, path.join(root, "missing-plan.json"), root, root, root, process.execPath, root, "0".repeat(40), output]));
    const report = JSON.parse(await readFile(output, "utf8"));
    assert.equal(report.schema_version, 1); assert.equal(report.kind, "starvector_terminal_readiness"); assert.equal(report.status, "failed"); assert.equal(report.runner.os, platform); assert.match(report.error, expectedError);
  }
});

test("readiness validates the complete service tree closure without materializing it", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "starvector-readiness-weights-"));
  await mkdir(path.join(root, "app")); await mkdir(path.join(root, "hf"));
  await writeFile(path.join(root, "app", "receipts.json"), "receipts"); await writeFile(path.join(root, "hf", "weights.bin"), "weights");
  const tree = async (name) => {
    const file = path.join(root, name, name === "app" ? "receipts.json" : "weights.bin"), bytes = await readFile(file);
    return terminalTreeSha256([terminalTreeEntry(path.basename(file), bytes.length, hash(bytes))]);
  };
  const weights = { models: { "starvector-1b": {}, "starvector-8b": {} }, terminal_service_closure: { app_data_relative_path: "app", app_data_sha256: await tree("app"), hf_home_relative_path: "hf", hf_home_sha256: await tree("hf") } };
  const result = await validateTerminalServiceClosure(root, weights);
  assert.equal(result.app_data.file_count, 1); assert.equal(result.hf_home.file_count, 1);
  const streamed = [];
  assert.equal((await treeIdentity(root, "hf", "terminal HF closure", async (file) => { streamed.push(file); return hash(await readFile(file)); })).sha256, weights.terminal_service_closure.hf_home_sha256);
  assert.equal(streamed.length, 1);
  await writeFile(path.join(root, "hf", "weights.bin"), "drift");
  await assert.rejects(() => validateTerminalServiceClosure(root, weights), /service closure tree hash mismatch/);
});

test("readiness binds all 120 source assets and every suite identity to the pinned corpus", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "starvector-readiness-corpus-")), inference = path.join(root, "inference"), assets = path.join(root, "assets");
  await mkdir(path.join(inference, "release"), { recursive: true }); await mkdir(path.join(inference, "scripts", "release"), { recursive: true }); await mkdir(assets);
  for (const [name, bytes] of [["source.svg", "svg"], ["input.png", "input"], ["reference.png", "reference"]]) await writeFile(path.join(assets, name), bytes);
  const sources = Array.from({ length: 4 }, (_, index) => ({ dataset: `starvector/dataset-${index}`, revision: String(index + 1).repeat(40), row_identity_sha256: "", parquet_path: "data/test-00000-of-00001.parquet", parquet_sha256: hash("parquet") }));
  const detail_budgets = { "1b": { maxNewTokens: 7933, maxSvgBytes: 262144, maxWallTimeMs: 300000 }, "8b": { maxNewTokens: 15422, maxSvgBytes: 262144, maxWallTimeMs: 300000 } };
  const rows = Array.from({ length: 120 }, (_, case_index) => ({ case_index, dataset: sources[Math.floor(case_index / 30)].dataset, revision: sources[Math.floor(case_index / 30)].revision, row_index: case_index % 30, filename: `${case_index}.svg`, svg_path: "source.svg", svg_sha256: hash("svg"), input_png_path: "input.png", png_sha256: hash("input"), reference_png: "reference.png", reference_png_sha256: hash("reference"), detail_budgets: structuredClone(detail_budgets) }));
  const record = (row) => JSON.stringify({ dataset: row.dataset, revision: row.revision, row_index: row.row_index, filename: row.filename, svg_sha256: row.svg_sha256 });
  sources.forEach((source, index) => { source.row_identity_sha256 = hash(`${rows.slice(index * 30, index * 30 + 30).map(record).join("\n")}\n`); });
  const rowIdentity = hash(`${rows.map(record).join("\n")}\n`);
  const parityIdentity = hash(`${sources.flatMap((_, index) => rows.slice(index * 30, index * 30 + 5)).map(record).join("\n")}\n`);
  const prompts = Array.from({ length: 60 }, (_, case_index) => { const prompt = `prompt-${case_index}`; return { case_index, case_id: `prompt-v1-${case_index}`, prompt, prompt_sha256: hash(prompt), raster_model: "raster", vector_model: "starvector_8b", expected_raster_revision: "raster-revision", expected_vector_revision: "vector-revision", detail_budget: detail_budgets["8b"] }; });
  const corpus = { upstream_image_quality_cases: { row_identity_sha256: rowIdentity, sources }, deterministic_parity_cases: { row_identity_sha256: parityIdentity }, sceneworks_owned_suites: { prompt_composition: { content_identity_sha256: hash(prompts.map((entry) => entry.prompt_sha256).join("\n")) } } };
  await writeFile(path.join(inference, "release", "corpus.json"), JSON.stringify(corpus));
  await writeFile(path.join(inference, "scripts", "release", "starvector_terminal_evidence.mjs"), `import { createHash } from "node:crypto"; export function validatePlan(value) { return createHash("sha256").update(JSON.stringify(value)).digest("hex"); }\n`);
  const lifecycle = ["load", "unload", "reload", "memory_reported"], tuples = ["mlx:1b", "mlx:8b", "candle-cuda:1b", "candle-cuda:8b"];
  const index = { schema_version: 2, inference_revision: pin, row_identity_sha256: rowIdentity, rows, lifecycle_cases: Object.fromEntries(tuples.map((tuple) => [tuple, lifecycle.map((operation) => ({ case_id: `${tuple}-${operation}`, operation }))])), limit_cases: Object.fromEntries(tuples.map((tuple) => [tuple, materializeLimitCases(tuple)])), prompt_composition: prompts };
  await writeFile(path.join(assets, "starvector-terminal-row-index-v1.json"), JSON.stringify(index));
  const result = await validateCorpusAssets(inference, "release/corpus.json", assets, pin);
  assert.equal(result.asset_file_references, 360); assert.equal(result.prompt_sha256, corpus.sceneworks_owned_suites.prompt_composition.content_identity_sha256);
  index.limit_cases["mlx:1b"] = ["complete_root", "eos", "token_limit", "byte_limit", "wall_time_limit", "cancelled"].map((finish_reason, case_index) => ({ case_id: `legacy-${case_index}`, case_index, finish_reason }));
  await writeFile(path.join(assets, "starvector-terminal-row-index-v1.json"), JSON.stringify(index));
  await assert.rejects(() => validateCorpusAssets(inference, "release/corpus.json", assets, pin), /label-only legacy scenario/);
  index.limit_cases["mlx:1b"] = materializeLimitCases("mlx:1b");
  index.rows[0].detail_budgets["1b"].maxNewTokens = 4000; await writeFile(path.join(assets, "starvector-terminal-row-index-v1.json"), JSON.stringify(index));
  await assert.rejects(() => validateCorpusAssets(inference, "release/corpus.json", assets, pin), /1b shipping Detail budget/);
  index.rows[0].detail_budgets = structuredClone(detail_budgets); await writeFile(path.join(assets, "starvector-terminal-row-index-v1.json"), JSON.stringify(index));
  let requests = 0;
  const parquetRoot = path.join(root, "parquet");
  const options = { inferenceRoot: inference, corpusRelative: "release/corpus.json", assetsRoot: assets, permanentPin: pin, parquetRoot };
  const acquire = (url, destination, expected) => downloadExact(url, destination, expected, async () => { requests++; return new Response("parquet"); });
  assert.equal(await prepareCorpusInputs(options, acquire), "reuse");
  assert.equal(requests, 0, "valid120-row corpus must need no network requests");
  assert.equal(await lstat(parquetRoot).catch(() => null), null, "reuse must not create source input directories");
  await rename(assets, `${assets}-saved`);
  assert.equal(await prepareCorpusInputs(options, acquire), "materialize");
  assert.equal(requests, 4, "missing materialization acquires exactly the four pinned sources");
  assert.equal(await prepareCorpusInputs(options, acquire), "materialize");
  assert.equal(requests, 4, "verified Parquet inputs are reused too");
  await writeFile(path.join(parquetRoot, "source-0.parquet"), "tampered parquet");
  await assert.rejects(() => prepareCorpusInputs(options, acquire), /existing download differs/);
  assert.equal(requests, 4, "drifted source input must not be silently overwritten");
  await rename(`${assets}-saved`, assets);
  await rm(path.join(assets, "input.png"));
  await assert.rejects(() => prepareCorpusInputs(options, acquire), /ENOENT/);
  assert.equal(requests, 4, "incomplete existing materialization is rejected without network");
  await writeFile(path.join(assets, "input.png"), "drift");
  await assert.rejects(() => validateCorpusAssets(inference, "release/corpus.json", assets, pin), /input PNG hash mismatch/);
  await assert.rejects(() => prepareCorpusInputs(options, acquire), /input PNG hash mismatch/);
  assert.equal(requests, 4, "tampered existing materialization is rejected without network");
  assert.equal(await readFile(path.join(assets, "input.png"), "utf8"), "drift");
  await rm(root, { recursive: true, force: true });
});

test("owned headless worker unload/reload preserves API and projects, proves exit and fresh registration", { timeout: PRODUCT_SERVICE_TEST_BACKSTOP_MS, skip: !productServiceSupported }, async () => {
  const fixture = await productServiceFixture(), port = await availableLoopbackPort();
  let record;
  try {
    await runProductServiceCli(fixture, "start", port);
    const initialPath = path.join(fixture.output, "product-service-initial-provenance.json"), initialBytes = await readFile(initialPath, "utf8");
    const initial = JSON.parse(initialBytes); record = initial;
    const project = path.join(productServiceStateRoot(fixture.output), "data", "fixture-project.json");
    await writeFile(project, '{"asset":"retained imported raster"}\n');
    await runProductServiceCli(fixture, "unload-worker", 0);
    assert.throws(() => process.kill(initial.worker_pid, 0), { code: "ESRCH" });
    assert.doesNotThrow(() => process.kill(initial.api_pid, 0));
    record = JSON.parse(await readFile(path.join(fixture.output, "product-service-provenance.json"), "utf8"));
    assert.equal(record.worker_pid, null);
    if (process.platform === "darwin") {
      await privateLeaseProbe(fixture);
    } // API is still live, but its CPU-only descriptor cannot retain the unloaded worker lease.
    assert.equal((await fetch(`http://127.0.0.1:${port}/api/v1/health`)).status, 200);
    await assert.rejects(() => runProductServiceCli(fixture, "unload-worker", 0), /already unloaded/);
    await runProductServiceCli(fixture, "reload-worker", 0);
    record = JSON.parse(await readFile(path.join(fixture.output, "product-service-provenance.json"), "utf8"));
    assert.notEqual(record.worker_pid, initial.worker_pid);
    assert.notEqual(record.worker.worker_id, initial.worker.worker_id);
    assert.equal(record.api_pid, initial.api_pid);
    assert.equal(record.instance_token, initial.instance_token);
    assert.deepEqual(record.offline, initial.offline);
    assert.equal(record.api_binary_sha256, initial.api_binary_sha256);
    assertPidsRunning(record);
    assert.equal(await readFile(project, "utf8"), '{"asset":"retained imported raster"}\n');
    assert.equal(await readFile(initialPath, "utf8"), initialBytes);
    const history = JSON.parse(await readFile(path.join(fixture.output, "product-service-worker-lifecycle.json"), "utf8"));
    assert.deepEqual(history.events.map(({ operation, status }) => [operation, status]), [["unload", "succeeded"], ["reload", "starting"], ["reload", "succeeded"]]);
    assert.equal(history.events[0].exited, true);
    assert.equal(history.events[0].previous_worker_pid, initial.worker_pid);
    assert.equal(history.events[2].current.worker_pid, record.worker_pid);
    await runProductServiceCli(fixture, "stop", 0);
    for (const pid of [record.api_pid, record.worker_pid]) assert.throws(() => process.kill(pid, 0), { code: "ESRCH" });
    record = null;
  } finally { await forceFixtureCleanup(fixture, record); }
});

test("owned unload refuses fake termination and mutated lineage before signaling", { timeout: PRODUCT_SERVICE_TEST_BACKSTOP_MS, skip: !productServiceSupported }, async () => {
  const fixture = await productServiceFixture(), port = await availableLoopbackPort();
  let record;
  try {
    await runProductServiceCli(fixture, "start", port);
    record = JSON.parse(await readFile(path.join(fixture.output, "product-service-provenance.json"), "utf8"));
    await assert.rejects(() => unloadOwnedWorker(fixture.output, { terminate: async () => {} }), /did not exit after unload/);
    assertPidsRunning(record);
    const historyPath = path.join(fixture.output, "product-service-worker-lifecycle.json"), original = await readFile(historyPath, "utf8");
    const history = JSON.parse(original); history.instance_token = "0".repeat(64);
    await writeFile(historyPath, JSON.stringify(history));
    await assert.rejects(() => unloadOwnedWorker(fixture.output, { terminate: async () => assert.fail("invalid lineage must not signal") }), /lineage is invalid/);
    assertPidsRunning(record);
    await writeFile(historyPath, original);
    await runProductServiceCli(fixture, "stop", 0); record = null;
  } finally { await forceFixtureCleanup(fixture, record); }
});

test("owned reload rejects changed binary and preserves an unloaded API for final cleanup", { timeout: PRODUCT_SERVICE_TEST_BACKSTOP_MS, skip: !productServiceSupported }, async () => {
  const fixture = await productServiceFixture(), port = await availableLoopbackPort();
  let record;
  try {
    await runProductServiceCli(fixture, "start", port);
    record = JSON.parse(await readFile(path.join(fixture.output, "product-service-provenance.json"), "utf8"));
    await runProductServiceCli(fixture, "unload-worker", 0);
    const binary = path.resolve(fixture.root, record.worker_binary), original = `${binary}.original`;
    // Fixture binaries can be hard links to Node: replace the directory entry,
    // never write into that shared executable inode.
    await rename(binary, original);
    await writeFile(binary, "changed binary");
    // In-process call: give it the build folder the fixture's CLI runs use.
    const targetDir = process.env.CARGO_TARGET_DIR;
    process.env.CARGO_TARGET_DIR = path.join(fixture.root, "target"); // dev-host: allow-path test fixture
    try { await assert.rejects(() => reloadOwnedWorker(fixture.root, fixture.output), /binary differs from initial provenance/); }
    finally {
      if (targetDir === undefined) delete process.env.CARGO_TARGET_DIR; else process.env.CARGO_TARGET_DIR = targetDir; // dev-host: allow-path test fixture
      await rm(binary); await rename(original, binary);
    }
    assert.doesNotThrow(() => process.kill(record.api_pid, 0));
    await runProductServiceCli(fixture, "stop", 0); record = null;
  } finally { await forceFixtureCleanup(fixture, record); }
});

test("failed headless reload retains lifecycle evidence and final stop cleans current ownership", { timeout: PRODUCT_SERVICE_TEST_BACKSTOP_MS, skip: !productServiceSupported }, async () => {
  // Force the real readiness poll to observe an empty worker list before registration.
  const fixture = await productServiceFixture({ deferRegistrationUntilPoll: true }), port = await availableLoopbackPort();
  let record;
  try {
    await runProductServiceCli(fixture, "start", port);
    record = JSON.parse(await readFile(path.join(fixture.output, "product-service-provenance.json"), "utf8"));
    assert.equal(await readFile(path.join(fixture.output, record.state_root, "data", "fixture-worker.json.polled"), "utf8"), "missing registration observed");
    await runProductServiceCli(fixture, "unload-worker", 0);
    fixture.cliEnv.STARVECTOR_TEST_FAIL_RELOAD = "1";
    await assert.rejects(() => runProductServiceCli(fixture, "reload-worker", 0), /reloaded worker exited before fresh registration/);
    const current = JSON.parse(await readFile(path.join(fixture.output, "product-service-provenance.json"), "utf8"));
    assert.equal(current.worker_pid, null);
    const history = JSON.parse(await readFile(path.join(fixture.output, "product-service-worker-lifecycle.json"), "utf8"));
    const failedPid = history.events.find((event) => event.status === "starting").current.worker_pid;
    assert.throws(() => process.kill(failedPid, 0), { code: "ESRCH" });
    assert.equal(history.events.at(-1).status, "failed");
    assert.doesNotThrow(() => process.kill(record.api_pid, 0));
    await runProductServiceCli(fixture, "stop", 0);
    assert.throws(() => process.kill(record.api_pid, 0), { code: "ESRCH" });
    record = null;
  } finally { await forceFixtureCleanup(fixture, record); }
});
