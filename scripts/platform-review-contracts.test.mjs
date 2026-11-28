import { rustFacadeSource, rustSourceWithTests, rustFunctionSource, rustFunctionSlices } from "./lib/rust-facade-source.mjs";
import assert from "node:assert/strict";
import { readFile, readdir, mkdtemp, mkdir, realpath, rm, symlink, writeFile, utimes, stat } from "node:fs/promises";
import path from "node:path";
import { tmpdir } from "node:os";
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { rootTestGroups } from "./run-root-tests.mjs";
import { proofSelection, requireManualSelection, verifyProofResult, cudaDeviceEvidence, requireMetalHeadroom, observeMetalCase, streamProofBuild } from "./ci/h3-import-native-proof.mjs";
import { writeFileSync } from "node:fs";

import { stripJsoncComments } from "./lib/jsonc.mjs";
import { historyRequirements } from "./prepare-inference-history.mjs";
import { selectWindowsCargoCache, ensurePhysicalCargoCache, lockedInferenceRevision, cachedInferenceRevision, flashAttentionBuildDirectory } from "./select-windows-cargo-cache.mjs";
import { bindQwenPersistentCache } from "./ci/memory-catalog/bind-qwen-persistent-cache.mjs";

// sc-22514 deleted the SC-18946 plan GENERATOR. Its three outputs stay as retained historical
// capture plans, so the inventory below reads them directly.
const LTX_CAMPAIGN_PLANS = [
  "ltx-mlx-single-pass-sweep.json",
  "ltx-mlx-rung2-sweep.json",
  "ltx-mlx-host-risk-probes.json",
];

async function source(path) {
  const entry = new URL(`../${path}`, import.meta.url);
  return path.endsWith(".rs") ? rustFacadeSource(entry) : readFile(entry, "utf8");
}

const CANDLE_FACTS_UPLOAD_IF = "always() && (steps.verify_candle_capabilities.outcome == 'failure' || (github.event_name == 'workflow_dispatch' && inputs.capability_facts_only && steps.verify_candle_capabilities.outcome == 'success'))";
function workflowOperations(workflow) {
  const menu = workflow.match(/starvector_terminal_operation:[\s\S]*?options: \[([^\]]+)\]/)?.[1];
  assert.ok(menu, "the registered manual operation menu exists");
  return menu.split(",").map((choice) => choice.trim());
}
function workflowExpression(block, field = "if") {
  const expression = block.match(new RegExp(`^ +${field}: \\$\\{\\{ (.+) \\}\\}$`, "m"))?.[1];
  assert.ok(expression, `workflow must retain an evaluable ${field}`);
  return expression;
}
function evaluateWorkflow(expression, event, inputs = {}, steps = {}) {
  const github = { event_name: event, repository: "SceneWorks/SceneWorks", event: { pull_request: { head: { repo: { full_name: "SceneWorks/SceneWorks" } } } } };
  return Function("github", "inputs", "steps", "always", "success", `return (${expression});`)(github, inputs, steps, () => true, () => true);
}

function workflowJob(workflow, name) {
  const marker = `  ${name}:\n`;
  const at = workflow.indexOf(marker);
  assert.ok(at >= 0, `workflow must keep a ${name} job`);
  const remainder = workflow.slice(at + marker.length);
  const next = remainder.search(/^  [A-Za-z0-9_-]+:\s*$/m);
  return workflow.slice(at, next === -1 ? undefined : at + marker.length + next);
}

function workflowStep(job, name) {
  const marker = `      - name: ${name}\n`;
  const at = job.indexOf(marker);
  assert.ok(at >= 0, `job must keep a step named ${name}`);
  const next = job.indexOf("\n      - ", at + marker.length);
  return job.slice(at, next === -1 ? undefined : next);
}

function assertH3RootToolchainReader(job) {
  const reader = workflowStep(job, "Read checkout Rust toolchain");
  assert.match(reader, /id: h3_admission_toolchain/);
  assert.ok(reader.includes('channel = tomllib.loads(Path("rust-toolchain.toml").read_text())["toolchain"]["channel"]'));
  assert.ok(reader.includes('if not re.fullmatch(r"[0-9]+\\.[0-9]+\\.[0-9]+", channel):'));
  assert.match(reader, /open\(os\.environ\["GITHUB_OUTPUT"\], "a"\) as output:/);
  assert.match(reader, /print\(f"channel=\{channel\}", file=output\)/);
  assert.equal((reader.match(/^\s*channel\s*=/gm) ?? []).length, 1, "only the checkout TOML supplies the channel");
  assert.doesNotMatch(reader, /\$\{\{\s*inputs\./);
  assert.match(job, /toolchain: \$\{\{ steps\.h3_admission_toolchain\.outputs\.channel \}\}/);
  assert.ok(job.indexOf(reader) < job.indexOf("uses: dtolnay/rust-toolchain@"), "the checkout pin is read before installing Rust");
}

// The hosted macOS suite runs as two parallel jobs (macos-checks: worker tests;
// macos-workspace-tests: every other default member), gated by `macos-gate`, which carries the
// required check name (2026-11-18 split).
const MLX_WORKER_TESTS =
  "cargo test -p sceneworks-worker -p sceneworks-rust-worker --features sceneworks-worker/test-support -- --skip nax_16bit_sdpa_is_correct";
const MLX_REST_TESTS =
  "cargo test -p sceneworks-rust-api -p sceneworks-core -p sceneworks-image-quality -p sceneworks-mcp -p sceneworks-options";

test("ordinary hosted macOS CI never opts into ignored H3 model forwards", async () => {
  const hosted = workflowJob(await source(".github/workflows/macos-mlx.yml"), "macos-checks");
  const rest = workflowJob(await source(".github/workflows/macos-mlx.yml"), "macos-workspace-tests");
  for (const job of [hosted, rest]) {
    assert.doesNotMatch(job, /pruned_import_native_\w+_projection_smoke|\b\w*w4(?:a8)?\w*smoke\b/i,
      "pruned/W4 model forwards belong only in explicitly selected manual validation");
    assert.doesNotMatch(job, /--ignored\b/,
      "ordinary PR/main CI must not opt into ignored model execution, even with synthetic weights");
  }
  assert.ok(hosted.includes(`run: node scripts/unit-hf-sandbox.mjs -- ${MLX_WORKER_TESTS}\n`),
    "retain the ordinary worker unit/math checks");
  assert.ok(rest.includes(`run: node scripts/unit-hf-sandbox.mjs -- ${MLX_REST_TESTS}\n`),
    "retain the ordinary non-worker workspace unit checks");
  assert.match(hosted, /cargo clippy/,
    "retain ordinary compilation/lint coverage");
});

test("H3 model-level forwards stay out of ordinary CI and require positive manual selection", async () => {
  const server = await source(".github/workflows/server-candle-linux.yml");
  assert.match(server, /^on:\n  workflow_dispatch:/m);
  assert.doesNotMatch(server, /^  (push|pull_request|merge_group|schedule):/m);
  for (const file of ["macos-mlx.yml", "windows-candle.yml"]) {
    const ordinary = await source(`.github/workflows/${file}`);
    assert.doesNotMatch(ordinary, /(?:pruned|w4a8)_import_native_(?:mlx|cuda)_projection_smoke/);
  }
  assert.ok((await source(".github/workflows/macos-mlx.yml")).includes(`run: node scripts/unit-hf-sandbox.mjs -- ${MLX_WORKER_TESTS}\n`));
  for (const backend of ["mlx", "cuda"]) {
    const job = workflowJob(server, `h3-import-${backend}`);
    const expression = workflowExpression(job);
    for (const event of ["push", "pull_request", "merge_group", "workflow_dispatch"]) {
      for (const operation of [undefined, "", "unknown-selector", ...workflowOperations(server)]) {
        assert.equal(Boolean(evaluateWorkflow(expression, event, { starvector_terminal_operation: operation })),
          event === "workflow_dispatch" && [`h3-import-${backend}`, "h3-import-both"].includes(operation));
      }
    }
    assert.match(job, /cancel-in-progress: false/);
    assert.match(job, /if: \$\{\{ always\(\) \}\}/);
    assert.match(job, /if-no-files-found: error/);
    assert.match(job, new RegExp(`node scripts/ci/h3-import-native-proof\\.mjs ${backend}`));
  }
  assert.match(workflowJob(server, "h3-import-mlx"), /runs-on: \[self-hosted, macOS, ARM64, rw-llm\]/);
  assert.match(workflowJob(server, "h3-import-mlx"), /test "\$RUNNER_NAME" = nax-macos-2/);
  assert.match(workflowJob(server, "h3-import-cuda"), /runs-on: \[self-hosted, Windows, X64, cuda\]/);
  assert.match(workflowJob(server, "h3-import-cuda"), /group: windows-candle-gpu-real-weights/);
  assert.match(workflowJob(server, "h3-import-cuda"), /CUDA_VISIBLE_DEVICES: "1"/);
  assert.match(workflowJob(server, "h3-import-cuda"), /SCENEWORKS_GPU_ID: "1"/);
  const fixture = await source("crates/sceneworks-worker/src/minimax_h3_import_fixture.rs");
  for (const backend of ["mlx", "cuda"]) {
    for (const name of proofSelection(backend)) {
      const bare = name.split("::").at(-1);
      assert.match(fixture, new RegExp(`#\\[ignore[^\\n]*\\]\\nfn ${bare}\\(`), `${bare} remains ignored in ordinary cargo test`);
    }
  }
});

test("H3 admission proof is a positively selected hosted CPU job with real Cargo evidence", async () => {
  const server = await source(".github/workflows/server-candle-linux.yml");
  const operations = workflowOperations(server);
  for (const operation of ["h3-import-mlx", "h3-import-cuda", "h3-import-both", "h3-admission-proof"]) {
    assert.equal(operations.filter((choice) => choice === operation).length, 1, `${operation} remains explicitly selectable`);
  }
  const job = workflowJob(server, "h3-admission-proof");
  const expression = workflowExpression(job);
  for (const event of ["push", "pull_request", "merge_group", "schedule", "workflow_dispatch"]) {
    for (const operation of [undefined, "", "unknown-selector", ...operations]) {
      assert.equal(Boolean(evaluateWorkflow(expression, event, { starvector_terminal_operation: operation })),
        event === "workflow_dispatch" && operation === "h3-admission-proof");
    }
  }
  // The new CPU choice cannot accidentally enter any pre-existing GPU or StarVector job.
  const jobs = [...server.slice(server.indexOf("\njobs:")).matchAll(/^  ([A-Za-z0-9_-]+):\s*$/gm)].map((match) => match[1]);
  for (const name of jobs.filter((name) => name !== "h3-admission-proof")) {
    for (const operation of ["h3-admission-proof", "unknown-selector"]) {
      assert.equal(Boolean(evaluateWorkflow(workflowExpression(workflowJob(server, name)), "workflow_dispatch", { starvector_terminal_operation: operation })), false, `${name} refuses ${operation}`);
    }
  }
  assert.match(job, /runs-on: ubuntu-latest/);
  assert.match(job, /CARGO_NET_OFFLINE: "true"/);
  assert.match(job, /CARGO_BUILD_JOBS: "2"/);
  assert.match(job, /python-version: "3\.12"/);
  assertH3RootToolchainReader(job);
  assert.match(job, /Swatinem\/rust-cache@[a-f0-9]{40}/);
  assert.match(job, /persist-credentials: false/);
  const fetch = workflowStep(job, "Fetch the pinned inference source, never model weights");
  assert.match(fetch, /CARGO_NET_OFFLINE: "false"/);
  assert.match(fetch, /cargo fetch --locked/);
  const run = workflowStep(job, "Prove H3 admission baseline, assertion reds and restored greens on CPU");
  assert.match(run, /set -euo pipefail/);
  assert.match(run, /bwrap --unshare-net --unshare-pid --die-with-parent/);
  assert.match(run, /--tmpfs "\$HOME\/\.cache\/huggingface"/);
  assert.match(run, /--tmpfs "\$HOME\/SceneWorks\/data"/);
  assert.match(run, /--dev \/dev/);
  assert.match(run, /runuser --user "\$USER" --preserve-environment/);
  assert.match(run, /python3 scripts\/ci\/h3_admission_mutation_proof\.py/);
  assert.match(run, /--output-dir "\$H3_ADMISSION_EVIDENCE\/proof" --cfg default/);
  assert.doesNotMatch(run, /unit_fake|--fake|runner=|CARGO_NET_OFFLINE.*false/);
  assert.ok(job.indexOf(fetch) < job.indexOf(run));
  assert.doesNotMatch(job, /self-hosted|windows-candle-gpu-real-weights|rw-llm|CUDA_COMPUTE_CAP|cuda-toolkit|--features backend-candle|--ignored|h3-import-native-proof/);
  const upload = workflowStep(job, "Keep actual H3 CPU source, pin, assertions and restoration evidence");
  assert.match(upload, /if: \$\{\{ always\(\) \}\}/);
  assert.match(upload, /actions\/upload-artifact@[a-f0-9]{40}/);
  assert.match(upload, /h3-admission-cpu-\$\{\{ github\.sha \}\}-\$\{\{ github\.run_id \}\}-\$\{\{ github\.run_attempt \}\}/);
  assert.match(upload, /if-no-files-found: error/);
});

test("H3 derived Rust selection cannot float, use another file or run after setup", async () => {
  const job = workflowJob(await source(".github/workflows/server-candle-linux.yml"), "h3-admission-proof");
  const reader = workflowStep(job, "Read checkout Rust toolchain");
  assertH3RootToolchainReader(job);
  for (const mutated of [
    job.replace('Path("rust-toolchain.toml")', 'Path("other-toolchain.toml")'),
    job.replace('if not re.fullmatch', 'if re.fullmatch'),
    job.replace("${{ steps.h3_admission_toolchain.outputs.channel }}", '"stable"'),
    job.replace(reader, "") + "\n" + reader,
  ]) assert.throws(() => assertH3RootToolchainReader(mutated));
});

test("H3 native proof evidence refuses zero tests, ignored tests, wrong selection and failed commands", async () => {
  for (const backend of ["mlx", "cuda"]) {
    for (const name of proofSelection(backend)) {
      const good = `running 1 test\ntest ${name} ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out;`;
      verifyProofResult(good, name, 0);
      for (const bad of [good.replace("1 passed", "0 passed"), good.replace("0 ignored", "1 ignored"), good.replace("0 failed", "1 failed"), good.replace("running 1 test", "running 0 tests"), good.replace(name, "unrelated_test")]) {
        assert.throws(() => verifyProofResult(bad, name, 0));
      }
      assert.throws(() => verifyProofResult(good, name, 1));
    }
    requireManualSelection("workflow_dispatch", backend, backend);
    requireManualSelection("workflow_dispatch", "both", backend);
    for (const event of ["push", "pull_request", "merge_group", undefined]) assert.throws(() => requireManualSelection(event, backend, backend));
    for (const selection of [undefined, "standard", "", backend === "mlx" ? "cuda" : "mlx"]) assert.throws(() => requireManualSelection("workflow_dispatch", selection, backend));
  }
  assert.throws(() => proofSelection("cpu"));
  const runner = await source("scripts/ci/h3-import-native-proof.mjs");
  for (const token of ["sourceSha", "inferenceSha", "fixtureSha256", "configuration", "durationMs", "receipt.json", "--exact", "--ignored", "--test-threads=1", "--no-run", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HUGGINGFACE_HUB_CACHE", "SCENEWORKS_DATA_DIR", "tree_guard.py", '"8", "180"']) assert.ok(runner.includes(token), token);
});

test("H3 CUDA proof preserves PCI ordering and records the actual selected physical GPU", async () => {
  const job = workflowJob(await source(".github/workflows/server-candle-linux.yml"), "h3-import-cuda");
  assert.match(job, /^      CUDA_DEVICE_ORDER: PCI_BUS_ID$/m);
  const env = { CUDA_DEVICE_ORDER: "PCI_BUS_ID", CUDA_VISIBLE_DEVICES: "1", SCENEWORKS_GPU_ID: "1" };
  // NVML order deliberately disagrees with PCI order: PCI-ordered physical device 1 is GPU-high.
  const csv = "0, GPU-high, 00000000:41:00.0, card-high, 580.1\n1, GPU-low, 00000000:01:00.0, card-low, 580.1\n";
  const evidence = cudaDeviceEvidence(env, csv);
  assert.equal(evidence.cudaDeviceOrder, "PCI_BUS_ID");
  assert.deepEqual(evidence.selectedPhysicalDevice, { nvmlIndex: 0, uuid: "GPU-high", pciBusId: "00000000:41:00.0", name: "card-high", driverVersion: "580.1" });
  for (const order of [undefined, "", "FASTEST_FIRST"]) assert.throws(() => cudaDeviceEvidence({ ...env, CUDA_DEVICE_ORDER: order }, csv));
  assert.throws(() => cudaDeviceEvidence({ ...env, CUDA_VISIBLE_DEVICES: "0" }, csv), /physical device 1/);
  assert.throws(() => cudaDeviceEvidence({ ...env, SCENEWORKS_GPU_ID: "0" }, csv), /SCENEWORKS_GPU_ID/);
  assert.throws(() => cudaDeviceEvidence(env, "1, GPU-only, 00000000:01:00.0, card, 580.1"), /physical CUDA device 1/);
  for (const malformed of ["", "0, GPU-unknown, nope, card, 580", "0, missing-uuid, 0000:01:00.0, card, 580"]) assert.throws(() => cudaDeviceEvidence(env, malformed));
  assert.match(await source("scripts/ci/h3-import-native-proof.mjs"), /receipt\.cuda = cudaDeviceEvidence\(process\.env, inventory\)/);
});

test("H3 CUDA evidence accepts only the full observed UUID of PCI-ordered physical device 1", () => {
  const low = "GPU-00000000-0000-0000-0000-000000000000", high = "GPU-11111111-1111-1111-1111-111111111111";
  const rows = [`1, ${high}, 00000000:41:00.0, card-high, 580.1`, `0, ${low}, 00000000:01:00.0, card-low, 580.1`];
  const env = {CUDA_DEVICE_ORDER:"PCI_BUS_ID", CUDA_VISIBLE_DEVICES:high, SCENEWORKS_GPU_ID:"1"};
  for (const csv of [rows.join("\n"), [...rows].reverse().join("\n")]) {
    const selected = cudaDeviceEvidence(env,csv);
    assert.equal(selected.cudaVisibleDevices,high); assert.equal(selected.selectedPhysicalDevice.uuid,high);
    assert.equal(cudaDeviceEvidence({...env,CUDA_VISIBLE_DEVICES:"1"},csv).selectedPhysicalDevice.uuid,high);
    for (const visible of [low,"GPU-22222222-2222-2222-2222-222222222222",`${high},${low}`,"1,0","0","01","",undefined,high.slice(0,12),`${high}suffix`,`${high} `,high.replace("GPU-","gpu-"),high.replace(/1$/,"g")]) {
      assert.throws(()=>cudaDeviceEvidence({...env,CUDA_VISIBLE_DEVICES:visible},csv));
    }
    for (const change of [{CUDA_DEVICE_ORDER:"FASTEST_FIRST"},{SCENEWORKS_GPU_ID:"0"},{SCENEWORKS_GPU_ID:high}]) assert.throws(()=>cudaDeviceEvidence({...env,...change},csv));
  }
  // NVML-index1 is NOT enough: visibility must still match the second PCI-sorted card.
  const swapped = rows.map(row=>row.startsWith("1,")?row.replace(/^1,/,"0,"):row.replace(/^0,/,"1,")).join("\n");
  assert.equal(cudaDeviceEvidence(env,swapped).selectedPhysicalDevice.nvmlIndex,0);
  assert.throws(()=>cudaDeviceEvidence({...env,CUDA_VISIBLE_DEVICES:low},swapped));
  for (const csv of [rows[0], `${rows.join("\n")}\n${rows[0]}`, rows.join("\n").replace(low,high), rows.join("\n").replace("01:00.0","41:00.0"), rows.join("\n").replace("41:00.0","invalid")]) assert.throws(()=>cudaDeviceEvidence(env,csv));
});

test("H3 dispatch queues are unique per run and leave old StarVector and ordinary keys unchanged", async () => {
  const workflow = await source(".github/workflows/server-candle-linux.yml");
  const root = workflow.slice(workflow.indexOf("\nconcurrency:"), workflow.indexOf("\njobs:"));
  const expression = workflowExpression(root, "group");
  const original = "(inputs.starvector_terminal_operation == 'standard' || inputs.starvector_terminal_operation == '') && format('server-candle-linux-{0}', github.ref) || 'starvector-terminal-bridge'";
  assert.doesNotMatch(root, /fromJSON/);
  const evaluate = (event, operation, id, attempt = 1, selected = expression, plan = undefined) => Function("github", "inputs", "format", "startsWith", `return (${selected});`)(
    { event_name: event, ref: "refs/heads/feature", run_id: id, run_attempt: attempt }, { starvector_terminal_operation: operation, campaign_run_id: plan },
    (template, ...values) => template.replace(/\{(\d+)\}/g, (_, index) => values[Number(index)]), (value, prefix) => String(value ?? "").toLowerCase().startsWith(prefix.toLowerCase()));
  const sdxlPlan = JSON.stringify({proof: "sdxl-exact-replay", ownerGo: true});
  assert.equal(evaluate("workflow_dispatch", "standard", 10, 2, expression, sdxlPlan), "sdxl-exact-replay-bridge-10-2");
  assert.equal(evaluate("workflow_dispatch", "standard", 10, 2, workflowExpression(root, "cancel-in-progress"), sdxlPlan), false);
  assert.equal(evaluate("workflow_dispatch", "standard", 10, 2, workflowExpression(root, "cancel-in-progress")), true);
  for (const plan of ["starvector-campaign-2026-11", "{", '{"proof":"other"}']) {
    assert.equal(evaluate("workflow_dispatch", "standard", 10, 2, expression, plan), "server-candle-linux-refs/heads/feature");
    assert.equal(evaluate("workflow_dispatch", "standard", 10, 2, workflowExpression(root, "cancel-in-progress"), plan), true);
  }
  const malformedMarker = '{"proof":"sdxl-exact-replay",';
  assert.equal(evaluate("workflow_dispatch", "standard", 10, 2, expression, malformedMarker), "sdxl-exact-replay-bridge-10-2");
  assert.equal(evaluate("workflow_dispatch", "standard", 10, 2, workflowExpression(root, "cancel-in-progress"), malformedMarker), false);
  // Parentheses may change when a dispatch-only arm is removed. Preserve the actual legacy
  // keys for every event instead of freezing a byte substring of the expression's formatting.
  const legacy = ["standard", "", "source", "provision", "readiness", "campaign", "diagnostic-candle-1b", "unknown", undefined];
  for (const event of ["workflow_dispatch", "push", "pull_request", "merge_group", "schedule", undefined]) {
    for (const operation of legacy) for (const plan of [undefined, "starvector-campaign-2026-11"]) assert.equal(evaluate(event, operation, 10, 1, expression, plan), evaluate(event, operation, 10, 1, original, plan), `legacy queue changed: ${event}/${operation}`);
    if (event !== "workflow_dispatch") for (const operation of ["h3-import-mlx", "h3-import-cuda", "h3-import-both", "h3-admission-proof", "h3-ui-proof", "h3-terminal-mlx", "h3-terminal-cuda"]) assert.equal(evaluate(event, operation, 10), "starvector-terminal-bridge", "H3 queue isolation is positively manual");
  }
  for (const operation of ["h3-terminal-mlx", "h3-terminal-cuda"]) {
    assert.equal(evaluate("workflow_dispatch", operation, 10, 2), "h3-terminal-bridge-10-2");
    assert.notEqual(evaluate("workflow_dispatch", operation, 10, 2), evaluate("workflow_dispatch", operation, 10, 3));
  }
  assert.equal(evaluate("workflow_dispatch", "h3-ui-proof", 10, 2), "h3-ui-hosted-10-2");
  for (const operation of ["standard", "", "source", "provision", "readiness", "campaign", "diagnostic-candle-1b", undefined]) {
    assert.equal(evaluate("workflow_dispatch", operation, 10), ["standard", ""].includes(operation) ? "server-candle-linux-refs/heads/feature" : "starvector-terminal-bridge");
  }
  for (const operation of ["h3-import-mlx", "h3-import-cuda", "h3-import-both"]) {
    assert.equal(evaluate("workflow_dispatch", operation, 10), "h3-import-native-10");
    assert.equal(evaluate("workflow_dispatch", operation, 11), "h3-import-native-11");
  }
  assert.equal(evaluate("workflow_dispatch", "h3-admission-proof", 10), "h3-admission-cpu-10");
  assert.equal(evaluate("workflow_dispatch", "h3-admission-proof", 11), "h3-admission-cpu-11");
  assert.equal(evaluate("push", "h3-admission-proof", 10), "starvector-terminal-bridge", "CPU dispatch isolation is positively manual, not a recurring event route");
});

test("H3 Candle proof clears an installed wrapper immediately after Rust runner preparation", async () => {
  const job = workflowJob(await source(".github/workflows/server-candle-linux.yml"), "h3-import-cuda");
  const clear = workflowStep(job, "Disable sccache for the heavy Candle proof build");
  assert.match(clear, /\$env:RUSTC_WRAPPER = ''/);
  assert.match(clear, /'RUSTC_WRAPPER=' \| Out-File -FilePath \$env:GITHUB_ENV/);
  assert.match(job, /uses: \.\/\.github\/actions\/prepare-rust-runner\n      - name: Disable sccache/);
  assert.ok(job.indexOf(clear) < job.indexOf("Fetch source dependencies only"));
});

test("H3 Metal proof rechecks and records available memory immediately before every case", async () => {
  const GiB = 2 ** 30;
  requireMetalHeadroom({ totalBytes: 128 * GiB, freePercent: 50 });
  requireMetalHeadroom({ totalBytes: 100 * GiB, freePercent: 18 });
  for (const observation of [{ totalBytes: 100 * GiB, freePercent: 17 }, { totalBytes: 128 * GiB, freePercent: NaN }, { totalBytes: NaN, freePercent: 100 }]) assert.throws(() => requireMetalHeadroom(observation));
  const receipt = {};
  const saved = [];
  const save = () => saved.push(structuredClone(receipt));
  observeMetalCase("first", receipt, save, () => ({ totalBytes: 128 * GiB, freePercent: 50 }));
  assert.throws(() => observeMetalCase("second", receipt, save, () => ({ totalBytes: 128 * GiB, freePercent: 10 })));
  assert.equal(saved.length, 2);
  assert.equal(saved[1].memoryObservations[1].name, "second");
  assert.equal(saved[1].memoryObservations[1].freePercent, 10);
  const runner = await source("scripts/ci/h3-import-native-proof.mjs");
  const cases = runner.slice(runner.indexOf("for (const name of proofSelection(backend))"));
  assert.match(cases, /if \(backend === "mlx"\) observeMetalCase\(name, receipt, save\);\n      const result/);
});

async function waitForBuildLog(file, marker) {
  const until = Date.now() + 3000;
  while (Date.now() < until) {
    const text = await readFile(file, "utf8").catch(() => "");
    if (text.includes(marker)) return text;
    await new Promise(resolve => setTimeout(resolve, 15));
  }
  assert.fail(`live compiler log never contained ${marker}`);
}

function buildEvidence(evidence) {
  const receipt = { status: "running", cases: [] };
  const save = () => writeFileSync(path.join(evidence, "receipt.json"), JSON.stringify(receipt));
  return { evidence, receipt, save, env: process.env };
}

test("H3 build evidence exists before compiler completion and streams both output files live", async () => {
  const evidence = await mkdtemp(path.join(tmpdir(), "h3-fake-build-live-"));
  const options = buildEvidence(evidence);
  const pending = streamProofBuild(process.execPath, ["-e", 'console.log("live-out"); console.error("live-err"); setTimeout(() => process.exit(0), 700);'], options);
  try {
    const initial = JSON.parse(await readFile(path.join(evidence, "receipt.json"), "utf8"));
    assert.equal(initial.build.state, "running");
    assert.ok(initial.build.startedAt);
    assert.equal(initial.build.completedAt, undefined);
    await waitForBuildLog(path.join(evidence, "build.jsonl"), "live-out");
    await waitForBuildLog(path.join(evidence, "build.log"), "live-err");
    assert.equal(options.receipt.build.state, "running", "diagnostics must exist while the compiler is still running");
    assert.match(await pending, /live-out/);
    assert.equal(options.receipt.build.state, "passed");
    assert.ok(options.receipt.build.durationMs >= 0);
  } finally {
    await pending.catch(() => {});
    await rm(evidence, { recursive: true, force: true });
  }
});

test("H3 failed compiler preserves diagnostics and a failed build receipt", async () => {
  const evidence = await mkdtemp(path.join(tmpdir(), "h3-fake-build-fail-"));
  const options = buildEvidence(evidence);
  try {
    await assert.rejects(streamProofBuild(process.execPath, ["-e", 'console.log("partial-json"); console.error("compiler failed"); process.exit(7);'], options), /proof build failed/);
    assert.match(await readFile(path.join(evidence, "build.log"), "utf8"), /compiler failed/);
    const saved = JSON.parse(await readFile(path.join(evidence, "receipt.json"), "utf8"));
    assert.equal(saved.build.state, "failed");
    assert.equal(saved.build.status, 7);
    assert.ok(saved.build.completedAt);
    assert.notEqual(saved.status, "passed");
  } finally { await rm(evidence, { recursive: true, force: true }); }
});

test("H3 bounded build timeout and interruption retain partial logs without reporting success", async () => {
  for (const interrupt of [false, true]) {
    const evidence = await mkdtemp(path.join(tmpdir(), "h3-fake-build-stop-"));
    const options = { ...buildEvidence(evidence), timeoutMs: interrupt ? 5000 : 250, graceMs: 50 };
    const listeners = process.listenerCount("SIGTERM");
    const pending = streamProofBuild(process.execPath, ["-e", 'console.log("partial-before-stop"); setTimeout(() => process.exit(0), 2000);'], options);
    const rejected = assert.rejects(pending, /proof build failed/);
    try {
      if (interrupt) {
        await waitForBuildLog(path.join(evidence, "build.jsonl"), "partial-before-stop");
        process.emit("SIGTERM"); // only the fake compiler is terminated, never this test process
      }
      await rejected;
      const saved = JSON.parse(await readFile(path.join(evidence, "receipt.json"), "utf8"));
      assert.equal(saved.build.state, "interrupted");
      assert.equal(saved.build.termination, interrupt ? "SIGTERM" : "timeout");
      assert.ok(saved.build.terminationRequestedAt);
      assert.match(await readFile(path.join(evidence, "build.jsonl"), "utf8"), /partial-before-stop/);
      assert.notEqual(saved.status, "passed");
      assert.equal(process.listenerCount("SIGTERM"), listeners);
    } finally { await rejected; await rm(evidence, { recursive: true, force: true }); }
  }
});

test("RunPod validation provisions the same inference fixtures as PR scaffold checks", async () => {
  const publish = workflowJob(await source(".github/workflows/publish-runpod.yml"), "publish");
  const scaffold = workflowJob(await source(".github/workflows/check.yml"), "parity-history");
  const fetchName = "Fetch the pinned inference source for the anchor-closure suite";
  const fetch = workflowStep(publish, fetchName);
  const requirements = historyRequirements(process.cwd());
  assert.ok(fetch.includes('--anchor-revisions'));
  assert.ok(fetch.includes('checkout -q "$pin"'));
  assert.ok(scaffold.includes('node scripts/prepare-inference-history.mjs'));
  assert.ok(scaffold.includes('node scripts/scaffold-test-selection.mjs --history'));
  const validation = workflowStep(publish, "Validate scaffold and RunPod publication contracts");
  assert.ok(validation.includes("INFERENCE_REPO: ${{ runner.temp }}/inference"));
  assert.ok(validation.includes("npm run check"));
  assert.ok(publish.indexOf(fetch) < publish.indexOf(validation));
  const terminalFetchName = "Fetch the exact public inference terminal contract";
  const terminalFetch = workflowStep(publish, terminalFetchName);
  assert.ok(terminalFetch.includes(`fetch --depth=2 origin ${requirements.terminal}`));
  assert.ok(terminalFetch.includes(`rev-parse HEAD)" = ${requirements.terminal}`));
  assert.ok(terminalFetch.includes('echo "STARVECTOR_TERMINAL_INFERENCE_TEST_ROOT=$inference_root" >> "$GITHUB_ENV"'));
  assert.ok(publish.indexOf(terminalFetch) < publish.indexOf(validation));
  const dependencies = workflowStep(publish, "Install pinned scaffold dependencies");
  assert.ok(dependencies.includes("npm ci --ignore-scripts"));
  assert.ok(publish.indexOf(dependencies) < publish.indexOf(fetch));
  assert.match(publish.slice(0, publish.indexOf(validation)), /components: rustfmt/);
});

function pullRequestTrigger(workflow) {
  const onStart = workflow.indexOf("on:\n");
  const jobsStart = workflow.indexOf("\njobs:\n", onStart);
  assert.ok(onStart >= 0 && jobsStart > onStart, "workflow must keep top-level on and jobs blocks");
  const triggers = workflow.slice(onStart, jobsStart);
  const marker = "  pull_request:\n";
  const at = triggers.indexOf(marker);
  assert.ok(at >= 0, "workflow must run on pull_request");
  const remainder = triggers.slice(at + marker.length);
  const next = remainder.search(/^  [A-Za-z0-9_-]+:\s*$/m);
  return triggers.slice(at, next === -1 ? undefined : at + marker.length + next);
}

function assertAdvisoryGate(workflow) {
  const pullRequest = pullRequestTrigger(workflow);
  assert.deepEqual(
    pullRequest
      .split("\n")
      .slice(1)
      .filter((line) => /^ {4}\S/.test(line) && !/^\s*#/.test(line)),
    [],
    "pull_request must remain unfiltered so advisory checks cannot be path- or type-skipped",
  );

  const gate = workflowJob(workflow, "supply-chain");
  assert.doesNotMatch(gate, /^    (?:if|needs|continue-on-error):/m);
  assert.match(gate, /cargo install cargo-deny --locked --version 0\.19\.9/);

  const governance = workflowStep(gate, "Validate advisory exception governance");
  const audit = workflowStep(gate, "Audit Rust dependency advisories");
  assert.doesNotMatch(governance, /^        (?:if|continue-on-error):/m);
  assert.doesNotMatch(audit, /^        (?:if|continue-on-error):/m);
  assert.match(governance, /^        run: python3 scripts\/ci\/check_advisory_policy\.py$/m);
  assert.match(audit, /^        run: cargo deny --locked check advisories$/m);
  assert.equal((gate.match(/python3 scripts\/ci\/check_advisory_policy\.py/g) ?? []).length, 1);
  assert.equal((gate.match(/cargo deny --locked check advisories/g) ?? []).length, 1);
  assert.ok(
    gate.indexOf("python3 scripts/ci/check_advisory_policy.py") <
      gate.indexOf("cargo deny --locked check advisories"),
    "governance must be validated before cargo-deny consumes the ignore list",
  );

  const parity = workflowJob(workflow, "parity");
  assert.match(parity, /needs: \[[^\]]*supply-chain[^\]]*\]/);
  assert.match(parity, /run: node scripts\/check-job-relevance\.mjs --assert-results/);
  assert.match(parity, /needs: \[[^\]]*changes[^\]]*\]/);
}

test("required parity fails closed over an unconditional advisory gate", async () => {
  assertAdvisoryGate(await source(".github/workflows/check.yml"));
});

test("advisory gate contracts reject skip paths and parity detachment", async () => {
  const workflow = await source(".github/workflows/check.yml");
  for (const filter of ["branches", "branches-ignore", "paths", "paths-ignore", "types"]) {
    assert.throws(
      () =>
        assertAdvisoryGate(
          workflow.replace("  pull_request:\n", `  pull_request:\n    ${filter}:\n      - main\n`),
        ),
      undefined,
      `${filter} must not be able to narrow pull_request coverage`,
    );
  }

  for (const mutation of [
    workflow.replace("  supply-chain:\n", "  supply-chain:\n    if: github.actor != 'nobody'\n"),
    workflow.replace(
      "      - name: Validate advisory exception governance\n",
      "      - name: Validate advisory exception governance\n        if: success()\n",
    ),
    workflow.replace(
      "      - name: Audit Rust dependency advisories\n",
      "      - name: Audit Rust dependency advisories\n        continue-on-error: true\n",
    ),
    workflow.replace(", supply-chain]", "]"),
    workflow.replace(
      "      - name: Audit Rust dependency advisories\n        run: cargo deny --locked check advisories\n",
      "",
    ),
    workflow.replace(
      "        run: cargo deny --locked check advisories\n",
      "        run: cargo deny --locked check advisories || true\n",
    ),
  ]) {
    assert.throws(() => assertAdvisoryGate(mutation));
  }
});

// GitHub filter-pattern syntax: `*` matches any run of characters except `/`, `**` matches any
// run including `/`. `**/` is treated as "zero or more directories", matching the convention
// GitHub's own `**/README.md` example implies. That reading is also the SAFE one for every guard
// below: it makes `config/engine-capabilities/**/*` count as matching a file directly in that
// directory, so an ambiguous pattern is rejected rather than quietly permitted. Nobody needs to
// spell it that way.
function matches(glob, target) {
  let pattern = "";
  for (let i = 0; i < glob.length; i += 1) {
    const char = glob[i];
    if (char === "*") {
      if (glob[i + 1] === "*") {
        if (glob[i + 2] === "/") {
          pattern += "(?:.*/)?";
          i += 2;
        } else {
          pattern += ".*";
          i += 1;
        }
      } else {
        pattern += "[^/]*";
      }
    } else {
      pattern += "\\^$+?.()|[]{}".includes(char) ? `\\${char}` : char;
    }
  }
  return new RegExp(`^${pattern}$`).test(target);
}

test("Windows workflows watch the local Rust runner action", async () => {
  for (const workflow of [
    ".github/workflows/windows-candle.yml",
    ".github/workflows/desktop-windows.yml",
  ]) {
    assert.match(
      await source(workflow),
      /^\s+- "\.github\/actions\/prepare-rust-runner\/\*\*"/m,
      workflow,
    );
  }
});

test("Windows runner prep falls back when its optional rustc wrapper is missing", async () => {
  const action = await source(".github/actions/prepare-rust-runner/action.yml");
  assert.match(action, /\$rustcWrapper = \$env:RUSTC_WRAPPER/);
  assert.match(action, /Test-Path -LiteralPath \$rustcWrapper -PathType Leaf/);
  assert.match(action, /Get-Command \$rustcWrapper -CommandType Application/);
  assert.match(
    action,
    /Add-Content -Path \$env:GITHUB_ENV -Value 'RUSTC_WRAPPER='/,
  );
});

test("Windows runner prep reads the toolchain pin from its selected checkout", async () => {
  const action = await source(".github/actions/prepare-rust-runner/action.yml");
  assert.match(action, /inputs:\s+workspace-directory:\s+description:[^\n]+\s+required: false\s+default: \./);
  assert.match(action, /- name: Select & verify the real Rust toolchain bin[^\n]*\n\s+shell: powershell\n\s+working-directory: \$\{\{ inputs\.workspace-directory \}\}/);
  assert.match(action, /Select-String -Path 'rust-toolchain\.toml'/);
});

test("Windows runner prep resolves rustup outside the job's CARGO_HOME", async () => {
  const action = await source(".github/actions/prepare-rust-runner/action.yml");
  // rustup lives in the profile that installed it. The runner services pin CARGO_HOME
  // to a per-runner dependency cache (D:\cargo-home-N) that has no bin\ at all, and
  // windows-candle.yml repoints it again at $RUNNER_TEMP\cargo-home — so deriving
  // rustup.exe from CARGO_HOME alone finds nothing and skips the authoritative
  // `rustup which cargo` resolution on every run (sc-13166).
  assert.match(action, /\$userCargoBin = Join-Path \(Join-Path \$env:USERPROFILE '\.cargo'\) 'bin'/);
  assert.match(action, /Get-Command rustup\.exe -CommandType Application/);
  assert.match(action, /\$cargoPath = \(& \$rustupExe which cargo \| Out-String\)\.Trim\(\)/);
  assert.doesNotMatch(action, /\$rustupExe = Join-Path \$cargoHome/);
});

test("Windows runner prep only warns about a genuinely dangling .cargo\\bin", async () => {
  const action = await source(".github/actions/prepare-rust-runner/action.yml");
  // A 0-byte reparse point is rustup's NORMAL Windows proxy shape and dispatches fine;
  // the only state worth reporting is rustup.exe itself being gone. The old check
  // warned on both the healthy shape and on a bin-less CARGO_HOME ("rustup was
  // deleted"), so it fired on 100% of runs and became invisible (sc-13166).
  // Scoped to the emitted ::warning lines — the header comment still narrates the old
  // wording as history, and that prose must not trip this guard.
  assert.doesNotMatch(action, /::warning[^\n]*rustup was deleted/);
  assert.doesNotMatch(action, /::warning[^\n]*byte reparse point/);
  assert.match(action, /\$profileRustup = Join-Path \$userCargoBin 'rustup\.exe'/);
  assert.match(action, /if \(-not \$rustupIntact\)/);
  // Still non-fatal: the lane is immune via the PATH prepend.
  assert.match(action, /::warning title=Dangling \.cargo\\bin proxies on candle runner::/);
});

test("Windows runner prep emits only ASCII inside its PowerShell strings", async () => {
  const action = await source(".github/actions/prepare-rust-runner/action.yml");
  // The step body is handed to powershell.exe as a file. If it is ever decoded as
  // CP1252 rather than UTF-8, an em dash (E2 80 94) becomes "â€" + U+201D, and
  // PowerShell honors U+201D as a STRING DELIMITER — the whole step dies on a parse
  // error before it can resolve a toolchain. Comments tolerate the mangling (the rest
  // of the line is ignored); quoted strings do not. So: non-ASCII stays in comments.
  const offenders = [];
  for (const [i, line] of action.split("\n").entries()) {
    if (/^\s*#/.test(line)) continue; // YAML/PowerShell comment lines are safe
    if (!/^[\x09\x20-\x7e]*$/.test(line)) offenders.push(`${i + 1}: ${line.trim()}`);
  }
  assert.deepEqual(offenders, []);
});

test("Windows CUDA isolates Cargo dependency checkouts after toolchain discovery", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const prepare = workflow.indexOf("uses: ./.github/actions/prepare-rust-runner");
  const disableWrapper = workflow.indexOf(
    "name: Disable unstable sccache wrapper for the heavy Candle lane",
  );
  const isolate = workflow.indexOf("name: Isolate Cargo dependency checkout");
  const fetch = workflow.indexOf("name: Fetch the pinned inference release");
  assert.ok(
    prepare >= 0 && prepare < disableWrapper && disableWrapper < isolate && isolate < fetch,
  );
  assert.match(
    workflow,
    /Add-Content -Path \$env:GITHUB_ENV -Value 'RUSTC_WRAPPER='/,
  );
  assert.match(
    workflow,
    /Remove-Item Env:RUSTC_WRAPPER -ErrorAction SilentlyContinue/,
  );
  for (const [name, suffix] of [["candle-worker", ""], ["imported-nvfp4-worker-smoke", " for the imported NVFP4 smoke"]]) {
    const job = workflowJob(workflow, name);
    const setup = workflowStep(job, "Set up Node for Cargo cache selection");
    const select = workflowStep(job, `Isolate Cargo dependency checkout${suffix}`);
    const fetchStep = workflowStep(job, `Fetch the pinned inference release${name === "candle-worker" ? "" : " for the imported NVFP4 smoke"}`);
    assert.match(setup, /actions\/setup-node@949feb2413d6458794dcd2491c4babbbce0c15c1/);
    assert.match(setup, /node-version: 22/);
    assert.ok(job.indexOf(setup) < job.indexOf(select) && job.indexOf(select) < job.indexOf(fetchStep));
    assert.match(select, /node scripts\/prepare-windows-flash-prebuilt\.mjs/);
    assert.match(select, /if \(\$LASTEXITCODE -ne 0\) \{ throw/);
    assert.doesNotMatch(select.split("\n").filter(line => !/^\s*#/.test(line)).join("\n"), /RUNNER_TEMP|USERPROFILE|continue-on-error/);
    assert.match(fetchStep, /CARGO_NET_OFFLINE: "false"/);
    assert.match(fetchStep, /run: cargo fetch --locked/);
  }
});

test("Windows Cargo cache preserves only the matching service cache and remains stable across jobs", () => {
  const root = "C:\\tools";
  const caches = new Set();
  for (let i = 1; i <= 4; i++) {
    const runnerName = `cuda-windows${i === 1 ? "" : `-${i}`}`;
    const cargoHome = `D:\\cargo-home-${i}`;
    const selected = selectWindowsCargoCache({ runnerName, cargoHome, runnerToolCache: root });
    assert.equal(selected.mode, "service-cache"); assert.equal(selected.cache, cargoHome);
    caches.add(selected.cache);
    assert.deepEqual(selectWindowsCargoCache({ runnerName, cargoHome, runnerToolCache: root }), selected);
  }
  assert.equal(caches.size, 4);
});

test("Windows FlashAttention objects persist in the listener cache, outside the deleted checkout target", () => {
  // sc-28031: without this the vendored flash-attn kernels rebuilt from scratch in every job.
  const directories = new Set();
  for (let i = 1; i <= 4; i++) {
    const runnerName = `cuda-windows${i === 1 ? "" : `-${i}`}`;
    const selected = selectWindowsCargoCache({ runnerName, cargoHome: `D:\\cargo-home-${i}`, runnerToolCache: "C:\\tools" });
    const directory = flashAttentionBuildDirectory(selected.cache);
    assert.equal(directory, `${selected.cache}\\candle-flash-attn`);
    assert.doesNotMatch(directory, /\\_work\\|\\target(\\|$)/i);
    directories.add(directory);
  }
  assert.equal(directories.size, 4);
  const fallback = selectWindowsCargoCache({ runnerName: "cuda-windows-2", runnerToolCache: "C:\\tools" });
  assert.equal(flashAttentionBuildDirectory(fallback.cache), "C:\\tools\\SceneWorks\\cargo\\cuda-windows-2\\candle-flash-attn");
  for (const cache of [undefined, "", "relative", "C:\\tools\\..\\shared", "\\\\server\\share"]) {
    assert.throws(() => flashAttentionBuildDirectory(cache), /safe listener/);
  }
});

test("Windows Cargo cache rejects another listener's cache and shared or missing homes", () => {
  for (const cargoHome of [undefined, "", "C:\\Users\\runner\\.cargo", "D:\\cargo-home-1", "relative", "\\\\server\\share", "D:\\cargo-home-2\nINJECT=value"]) {
    const selected = selectWindowsCargoCache({ runnerName: "cuda-windows-2", cargoHome, runnerToolCache: "C:\\tools" });
    assert.equal(selected.mode, "listener-cache");
    assert.equal(selected.cache, "C:\\tools\\SceneWorks\\cargo\\cuda-windows-2");
  }
  const first = selectWindowsCargoCache({ runnerName: "cuda-windows", runnerToolCache: "C:\\tools" });
  const second = selectWindowsCargoCache({ runnerName: "cuda-windows-2", runnerToolCache: "C:\\tools" });
  assert.notEqual(first.cache, second.cache);
});

test("Windows Cargo cache fails closed on malformed listener or persistent root", () => {
  for (const runnerName of [undefined, "", "../cuda", "cuda/windows", "cuda\\windows", "cuda\nHOME=shared", "a".repeat(65)]) {
    assert.throws(() => selectWindowsCargoCache({ runnerName, runnerToolCache: "C:\\tools" }), /safe listener/);
  }
  for (const runnerToolCache of [undefined, "", "relative", "C:relative", "C:\\tools\\..\\shared", "C:\\tools.\\child", "C:\\tools\nOTHER=value", "\\\\server\\share"]) {
    assert.throws(() => selectWindowsCargoCache({ runnerName: "cuda-windows-2", runnerToolCache }), /safe listener/);
  }
});

test("Windows Cargo cache accepts repeated exact LF and CRLF lock sources, rejects ambiguous or malformed identity", () => {
  const sha = "a".repeat(40), other = "b".repeat(40);
  const line = `source = "git+https://github.com/SceneWorks/inference?rev=${sha}#${sha}"`;
  for (const newline of ["\n", "\r\n"]) assert.equal(lockedInferenceRevision(`${line}${newline}${line}${newline}`), sha);
  for (const lock of ["", line.replace(`#${sha}`, `#${other}`), `${line}\n${line.replaceAll(sha, other)}`, `${line}\nsource = "git+https://github.com/SceneWorks/inference?branch=main"`]) {
    assert.throws(() => lockedInferenceRevision(lock), /one exact inference/);
  }
});

test("Windows Cargo cache directory guard preserves content and rejects linked or non-directory paths", async () => {
  const root = await mkdtemp(path.join(await realpath(tmpdir()), "cargo-listener-guard-"));
  try {
    const cache = path.join(root, "listener", "cargo");
    await ensurePhysicalCargoCache(cache);
    await writeFile(path.join(cache, "preserve"), "existing cache");
    await ensurePhysicalCargoCache(cache);
    assert.equal(await readFile(path.join(cache, "preserve"), "utf8"), "existing cache");
    const file = path.join(root, "file"); await writeFile(file, "preserve");
    await assert.rejects(() => ensurePhysicalCargoCache(path.join(file, "child")), /physical persistent/);
    const link = path.join(root, "linked"); await symlink(cache, link, process.platform === "win32" ? "junction" : "dir");
    await assert.rejects(() => ensurePhysicalCargoCache(path.join(link, "child")), /physical persistent/);
    assert.equal(await readFile(file, "utf8"), "preserve");
  } finally { await rm(root, { recursive: true, force: true }); }
});

// Inference 354b41cc put candle-flash-attn (a ~20 min nvcc build) into every backend-candle graph.
// The selector (single mechanism, sc-28031) exports the persistent per-listener object cache; every
// heavy compile step must run after it, and the cold-time-sized 90 min ordinary budget is pinned below.
test("Windows candle lanes select the FlashAttention object cache before every heavy compile step", async () => {
  const select = await source("scripts/select-windows-cargo-cache.mjs");
  assert.equal(createHash("sha256").update(select).digest("hex"), "03ad5e8a246003bbca89db839f1788de92b8f1214d4ed9335d1db45cce2f9463",
    "the H3 matched-resident controller requires its frozen common selector bytes");
  assert.match(select, /CANDLE_FLASH_ATTN_BUILD_DIR=\$\{flashAttention\}/, "the selection step exports the cache to every later compile step");
  const job = workflowJob(await source(".github/workflows/windows-candle.yml"), "candle-worker");
  const selectStep = workflowStep(job, "Isolate Cargo dependency checkout");
  assert.match(selectStep, /node scripts\/prepare-windows-flash-prebuilt\.mjs/);
  for (const heavy of ["Test the candle GPU worker (backend-candle)", "Check the candle sidecar builds (rust-api, backend-candle)", "Check and test the candle memory adapter (lib + memory-candle-adapter)", "Clippy (candle worker)"]) {
    assert.ok(job.indexOf(selectStep) < job.indexOf(workflowStep(job, heavy)), `${heavy} runs after the cache is selected`);
  }
});

test("Windows Cargo cache diagnostic distinguishes an actual locked Git commit from empty or unrelated caches", async () => {
  const root = await mkdtemp(path.join(await realpath(tmpdir()), "cargo-listener-git-"));
  const git = promisify(execFile);
  try {
    assert.equal(await cachedInferenceRevision(root, "a".repeat(40)), false);
    const db = path.join(root, "git", "db", "inference-123abc");
    await mkdir(db, { recursive: true });
    await git("git", ["init", "--bare", db]);
    const empty = path.join(root, "empty"); await writeFile(empty, "");
    const tree = (await git("git", ["--git-dir", db, "hash-object", "-t", "tree", "-w", empty])).stdout.trim();
    assert.equal(await cachedInferenceRevision(root, tree), false);
    const commit = (await git("git", ["--git-dir", db, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgSign=false", "commit-tree", tree, "-m", "fixture"])).stdout.trim();
    assert.equal(await cachedInferenceRevision(root, commit), true);
    assert.equal(await cachedInferenceRevision(root, "a".repeat(40)), false);
  } finally { await rm(root, { recursive: true, force: true }); }
});

// sc-22738 (run 34490358777). The memory-catalog campaign's candle job builds the SAME dependency
// graph on the SAME shared box as the lane above -- candle-core, candle-transformers, the vendored
// inference tree, the CUDA kernels -- and it had simply never been given that lane's treatment. It
// died four minutes into "Build the candle memory adapter" with no rustc diagnostic at all:
//
//   sccache: caused by: An existing connection was forcibly closed by the remote host. (os error 10054)
//   error: could not compile `candle-transformers`
//
// The two lanes must read as ONE decision, so this pins the campaign's step to the sibling's
// spelling AND to the sibling's position: after the toolchain is resolved (the prep action is what
// clears a MISSING wrapper) and before the first cargo invocation, so both the `bash` fetch step and
// the `shell: cmd` vcvars build inherit the cleared variable.
const CAMPAIGN_WORKFLOW = ".github/workflows/memory-catalog-campaign.yml";
const CAMPAIGN_WRAPPER_STEP = [
  "      - name: Disable unstable sccache wrapper for the heavy Candle lane",
  "        shell: powershell",
  "        run: |",
  "          Add-Content -Path $env:GITHUB_ENV -Value 'RUSTC_WRAPPER='",
  "          Remove-Item Env:RUSTC_WRAPPER -ErrorAction SilentlyContinue",
  "",
].join("\n");

function assertCampaignCandleWrapperDisabled(workflow) {
  const candle = workflowJob(workflow, "candle");
  const mlx = workflowJob(workflow, "mlx");

  const prepare = candle.indexOf("uses: ./.github/actions/prepare-rust-runner");
  const disableWrapper = candle.indexOf(
    "name: Disable unstable sccache wrapper for the heavy Candle lane",
  );
  const fetch = candle.indexOf("run: cargo fetch --locked");
  const build = candle.indexOf("--features candle --bin memory-candle-adapter");
  assert.ok(prepare >= 0, "the campaign's candle job resolves the toolchain with the shared action");
  assert.ok(disableWrapper >= 0, "and disables the unstable sccache wrapper");
  assert.ok(fetch >= 0 && build >= 0, "and then fetches and builds the adapter");
  assert.ok(prepare < disableWrapper, "the wrapper is cleared AFTER the toolchain is resolved");
  assert.ok(disableWrapper < fetch && fetch < build, "and BEFORE any cargo invocation");

  // Both halves, individually: GITHUB_ENV clears it for every LATER step (including the
  // `shell: cmd` build), Remove-Item clears it for this step's own process.
  const step = workflowStep(candle, "Disable unstable sccache wrapper for the heavy Candle lane");
  assert.match(step, /^ {8}shell: powershell$/m);
  assert.match(step, /Add-Content -Path \$env:GITHUB_ENV -Value 'RUSTC_WRAPPER='/);
  assert.match(step, /Remove-Item Env:RUSTC_WRAPPER -ErrorAction SilentlyContinue/);

  // The mlx lane is deliberately NOT given this: os error 10054 is a Windows socket reset, and no
  // macOS runner service exports the wrapper -- docs/rust-mlx-build.md offers sccache to a
  // developer, and scripts/setup-nax-runner.sh only points at that note.
  assert.doesNotMatch(mlx, /RUSTC_WRAPPER/, "the mlx lane keeps whatever wrapper its Mac has");

  // And NO job-local CARGO_HOME, which is the other half of windows-candle.yml's block and the half
  // this lane deliberately does not take: each runner service already pins its own dependency cache
  // (D:\cargo-home-N, sc-17614) and runs one job at a time, while a $RUNNER_TEMP CARGO_HOME is
  // re-downloaded every run on the box whose slow link this campaign's whole fetch design exists to
  // work around. Delete this assertion only alongside the rationale in the workflow.
  assert.doesNotMatch(
    candle,
    /CARGO_HOME=/,
    "the campaign lane relies on the per-runner CARGO_HOME rather than a re-downloaded job-local one",
  );
}

test("the campaign's candle build gets the heavy-Candle-lane sccache treatment", async () => {
  const workflow = await source(CAMPAIGN_WORKFLOW);
  assertCampaignCandleWrapperDisabled(workflow);
  assert.ok(
    workflow.includes(CAMPAIGN_WRAPPER_STEP),
    "the campaign step is spelled exactly as windows-candle.yml's, so the two read as one decision",
  );
});

test("the campaign sccache contract rejects removal, reordering and half-measures", async () => {
  const workflow = await source(CAMPAIGN_WORKFLOW);
  for (const [why, mutation] of [
    ["the step is deleted outright", workflow.replace(CAMPAIGN_WRAPPER_STEP, "")],
    [
      "only the process-local half survives",
      workflow.replace(
        "          Add-Content -Path $env:GITHUB_ENV -Value 'RUSTC_WRAPPER='\n",
        "",
      ),
    ],
    [
      "only the GITHUB_ENV half survives",
      workflow.replace(
        "          Remove-Item Env:RUSTC_WRAPPER -ErrorAction SilentlyContinue\n",
        "",
      ),
    ],
    [
      "it slips after the first cargo invocation",
      workflow
        .replace(CAMPAIGN_WRAPPER_STEP, "")
        .replace(
          "      - name: Build the candle memory adapter\n",
          `${CAMPAIGN_WRAPPER_STEP}      - name: Build the candle memory adapter\n`,
        ),
    ],
    [
      "it lands before the toolchain is resolved",
      workflow
        .replace(CAMPAIGN_WRAPPER_STEP, "")
        .replace(
          "      - name: Prepare the Rust toolchain\n",
          `${CAMPAIGN_WRAPPER_STEP}      - name: Prepare the Rust toolchain\n`,
        ),
    ],
    [
      "the mlx lane picks it up too",
      workflow.replace(
        "      - name: Fetch prebuilt MLX (sc-21382)\n",
        `${CAMPAIGN_WRAPPER_STEP}      - name: Fetch prebuilt MLX (sc-21382)\n`,
      ),
    ],
    [
      "a redundant job-local CARGO_HOME is added back",
      workflow.replace(
        "      - name: Build the candle memory adapter\n",
        "      - name: Isolate Cargo dependency checkout\n        shell: powershell\n        run: |\n"
          + '          Add-Content -Path $env:GITHUB_ENV -Value "CARGO_HOME=$jobCargoHome"\n'
          + "      - name: Build the candle memory adapter\n",
      ),
    ],
  ]) {
    assert.notEqual(mutation, workflow, `${why} must modify the actual current workflow`);
    assert.throws(() => assertCampaignCandleWrapperDisabled(mutation), undefined, why);
  }
});

test("Windows Krea provisioning accepts supported newer Python 3 runtimes", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  assert.match(workflow, /Python 3\.12 or newer/);
  assert.match(workflow, /\[int\]\$Matches\.minor -lt 12/);
  assert.doesNotMatch(workflow, /\^Python 3\\\.12\\\./);
  assert.match(
    workflow,
    /token: \$\{\{ secrets\.SCENEWORKS_INFERENCE_READ_TOKEN \|\| github\.token \}\}/,
  );
});

// sc-18677 generalized windows-candle.yml's provisioning from "the Krea q4 snapshot" to "the
// snapshot named by the provision_* inputs", so epic 17137 can land MiniMax-H3 weights on the
// CUDA box for sc-17153/sc-17156's per-tier VRAM measurement. The story's acceptance criterion
// is that a Krea dispatch "still behaves identically -- proven, not assumed". These tests are
// that proof, and they are structural rather than prose-matching: they pin the input DEFAULTS
// and the path-construction EXPRESSIONS, which together determine the resolved snapshot path.
//
// The path the old hardcoded step produced, verbatim:
//   %USERPROFILE%\.cache\huggingface\hub\models--SceneWorks--krea-2-turbo-mlx\snapshots\<rev>\q4
// Every fragment below is a factor of that string. Change any one and a Krea five-rung capture
// silently reads another directory -- or, if it is lucky, throws.
// Assertions about a step must be scoped TO that step. A bare `assert.match(workflow, ...)` is
// satisfied by an identical string anywhere in the file, which is not hypothetical: dropping
// `inputs.provision_snapshot` from the Provision step's `if:` left the suite green because the
// neighbouring "Validate runner Python" step carries the byte-identical condition. Slice first.
function stepBody(workflow, name) {
  const at = workflow.indexOf(`      - name: ${name}\n`);
  assert.ok(at >= 0, `windows-candle.yml must keep a step named ${name}`);
  const next = workflow.indexOf("\n      - ", at + 1);
  return workflow.slice(at, next === -1 ? undefined : next);
}

function dispatchInputs(workflow) {
  const start = workflow.indexOf("  workflow_dispatch:\n    inputs:\n");
  assert.ok(start >= 0, "windows-candle.yml must keep a workflow_dispatch inputs block");
  const end = workflow.indexOf("\nconcurrency:", start);
  assert.ok(end > start, "could not find the end of the workflow_dispatch block");
  const names = [];
  const defaults = {};
  const types = {};
  let current = null;
  for (const line of workflow.slice(start, end).split("\n")) {
    // Deliberately permissive: GitHub allows digits, case and hyphens in an input name, and this
    // helper backs the input-cap check. A narrower pattern would silently skip an input and let a
    // workflow GitHub rejects sail through under the cap.
    const header = line.match(/^ {6}([A-Za-z0-9_-]+):$/);
    if (header) {
      current = header[1];
      names.push(current);
      defaults[current] = undefined;
      types[current] = undefined;
      continue;
    }
    const type = current && line.match(/^ {8}type: (.*)$/);
    if (type) types[current] = type[1].trim();
    const def = current && line.match(/^ {8}default: (.*)$/);
    if (def) defaults[current] = def[1].trim().replace(/^"|"$/g, "");
  }
  return { names, defaults, types };
}

test("Windows manual H3 opt-out defaults off and changes only that smoke condition", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const { names, defaults, types } = dispatchInputs(workflow);
  assert.equal(names.length, 23, "the single H3 opt-out keeps the dispatch surface below GitHub's 25-input cap");
  assert.equal(names.filter((name) => name === "skip_manual_h3_import_smoke").length, 1);
  assert.equal(types.skip_manual_h3_import_smoke, "boolean");
  assert.equal(defaults.skip_manual_h3_import_smoke, "false");
  assert.match(workflow, /description: "Skip only the implicit manual MiniMax-H3 ConvRot smoke; other explicit profiles and their existing admission rules are unchanged"/);
  assert.equal([...workflow.matchAll(/inputs\.skip_manual_h3_import_smoke\b/g)].length, 1,
    "the opt-out must have no job-routing, device, budget or other profile effect");
  const smoke = stepBody(workflow, "Run the synthetic MiniMax-H3 ConvRot CUDA import projection");
  const prior = "github.event_name == 'workflow_dispatch' && !inputs.capability_facts_only && !inputs.provision_snapshot && !inputs.run_five_rung_reference && !inputs.run_ltx_eros_acceptance && !inputs.run_epic_20738_terminal_cuda && !inputs.run_iris_worker_smoke && !inputs.run_supra2_worker_smoke";
  const condition = workflowExpression(smoke);
  assert.equal(condition, `${prior} && !inputs.skip_manual_h3_import_smoke`);
  for (const event of ["push", "pull_request", "workflow_dispatch"]) {
    for (const enabled of [undefined, false, true]) {
      assert.equal(Boolean(evaluateWorkflow(condition, event, { skip_manual_h3_import_smoke: enabled })),
        event === "workflow_dispatch" && enabled !== true);
    }
  }
  for (const name of names.filter((name) => types[name] === "boolean" && name !== "skip_manual_h3_import_smoke")) {
    const inputs = { [name]: true, skip_manual_h3_import_smoke: false };
    assert.equal(Boolean(evaluateWorkflow(condition, "workflow_dispatch", inputs)),
      Boolean(evaluateWorkflow(prior, "workflow_dispatch", inputs)), `${name} retains its original smoke policy`);
  }
  assert.match(smoke, /convrot_import_native_cuda_projection_smoke -- --exact --ignored --nocapture --test-threads=1/,
    "the existing selected smoke remains intact; only its explicit opt-out is added");
});

test("Windows H3 opt-out with every model selector false runs the existing ordinary contract lane", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const { names, defaults, types } = dispatchInputs(workflow);
  const inputs = Object.fromEntries(names.filter((name) => types[name] === "boolean")
    .map((name) => [name, name === "skip_manual_h3_import_smoke"]));
  for (const [name, enabled] of Object.entries(inputs)) {
    if (name === "skip_manual_h3_import_smoke") continue;
    assert.equal(defaults[name], "false", `${name}'s existing default is preserved`);
    assert.equal(enabled, false, `${name} must be explicitly false in the no-model invocation`);
  }
  const jobs = [...workflow.slice(workflow.indexOf("\njobs:\n")).matchAll(/^  ([A-Za-z0-9_-]+):$/gm)]
    .map((match) => match[1]);
  assert.ok(jobs.includes("candle-worker"));
  for (const name of jobs) {
    assert.equal(Boolean(evaluateWorkflow(workflowExpression(workflowJob(workflow, name)), "workflow_dispatch", inputs)),
      name === "candle-worker", `${name} follows the actual no-model invocation`);
  }
  const worker = workflowJob(workflow, "candle-worker");
  const outcomes = { verify_candle_capabilities: { outcome: "success" } };
  for (const name of COMPILE_CHAIN_STEPS) {
    assert.equal(Boolean(evaluateWorkflow(workflowExpression(stepBody(worker, name)), "workflow_dispatch", inputs, outcomes)), true,
      `${name} remains enabled rather than duplicating or narrowing the ordinary lane`);
  }
  assert.match(stepBody(worker, "Test the candle GPU worker (backend-candle)"),
    /^ +node scripts\/unit-hf-sandbox\.mjs -- cargo test -p sceneworks-worker --features backend-candle$/m);
  assert.match(stepBody(worker, "Check the candle sidecar builds (rust-api, backend-candle)"),
    /cargo check -p sceneworks-rust-api --features backend-candle --tests/);
  assert.match(stepBody(worker, "Clippy (candle worker)"),
    /cargo clippy -p sceneworks-worker --features backend-candle --all-targets -- -D warnings/);
  for (const step of jobSteps(worker)) {
    if (COMPILE_CHAIN_STEPS.includes(step.name)) continue;
    const expression = step.body.match(/^ +if: \$\{\{ (.+) \}\}$/m)?.[1];
    if (!expression || !/inputs\.(run_|provision_snapshot|yue2_|quant_kernel_only)/.test(expression)) continue;
    assert.equal(Boolean(evaluateWorkflow(expression, "workflow_dispatch", inputs, outcomes)), false,
      `${step.name} must not execute a model, capture or provisioning profile in this invocation`);
  }
  assert.equal(Boolean(evaluateWorkflow(workflowExpression(stepBody(worker,
    "Run the synthetic MiniMax-H3 ConvRot CUDA import projection")), "workflow_dispatch", inputs)), false);
});


test("windows-candle provisioning is model-parameterized, not Krea-hardcoded", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const { names, defaults } = dispatchInputs(workflow);

  // GitHub rejects a workflow_dispatch with more than 25 inputs (the cap was 10 when the Krea
  // inputs were RENAMED rather than shadowed; memory-catalog-campaign.yml now dispatches with 14,
  // e.g. run 34790766133). One provisioning path is enforced below, independently of the cap.
  assert.ok(names.length <= 25, `workflow_dispatch allows at most 25 inputs, found ${names.length}`);

  for (const gone of ["provision_krea_snapshot", "krea_repository", "krea_revision"]) {
    assert.ok(!names.includes(gone), `${gone} was renamed; two provisioning paths must not coexist`);
  }
  for (const required of [
    "provision_snapshot",
    "provision_repository",
    "provision_revision",
    "provision_patterns",
    "provision_subdir",
    "provision_cache_dir",
  ]) {
    assert.ok(names.includes(required), `missing generalized input ${required}`);
  }

  // The defaults ARE the Krea dispatch. With these values and no other input set, the
  // generalized steps must reconstruct the old hardcoded path exactly.
  assert.equal(defaults.provision_repository, "SceneWorks/krea-2-turbo-mlx");
  assert.equal(defaults.provision_patterns, "q4/**");
  assert.equal(defaults.provision_subdir, "q4");
  assert.equal(defaults.provision_cache_dir, undefined, "an empty cache dir must mean the historical location");
});

test("windows-candle rebuilds the exact Krea snapshot path from the generalized inputs", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");

  // cache dir: %USERPROFILE%\.cache\huggingface\hub when provision_cache_dir is empty. This box
  // sets HF_HOME=E:\huggingface, and honoring it here would relocate Krea's cache -- so the
  // default deliberately ignores HF_HOME. A caller that wants another cache passes it in.
  assert.match(workflow, /\$cache = Join-Path \$env:USERPROFILE '\.cache\\huggingface\\hub'/);
  assert.doesNotMatch(
    workflow,
    /^\s*\$cache = .*HF_HOME/m,
    "the default cache dir must not be derived from HF_HOME",
  );

  // models--<owner>--<name>\snapshots\<revision>[\<subdir>]
  assert.match(workflow, /\$folder = 'models--' \+ \$env:PROVISION_REPOSITORY\.Replace\('\/', '--'\)/);
  assert.match(workflow, /\$subdirTail = '\\' \+ \$env:PROVISION_SUBDIR\.Replace\('\/', '\\'\)/);
  assert.match(
    workflow,
    /\$suffix = '\\' \+ \$folder \+ '\\snapshots\\' \+ \$env:PROVISION_REVISION \+ \$subdirTail/,
  );

  // The resolve step still asserts existence AND that the canonical path ends with that exact
  // suffix, so a stale cache entry or a lookalike repo cannot satisfy it.
  assert.match(workflow, /Test-Path -LiteralPath \$root -PathType Container/);
  assert.match(
    workflow,
    /\$root\.EndsWith\(\$env:PROVISION_SNAPSHOT_SUFFIX, \[StringComparison\]::OrdinalIgnoreCase\)/,
  );

  // The PYTHON half of the cache binding, not just the PowerShell half. Centralizing the cache
  // path exists because it was previously spelled twice in two languages with nothing tying
  // them; pinning only the PowerShell side leaves a re-hardcoded `os.path.join(USERPROFILE...)`
  // green, which downloads the whole component set to C: before the resolve step throws.
  assert.match(workflow, /cache_dir=os\.environ\["PROVISION_CACHE_DIR"\],/);
  assert.doesNotMatch(
    workflow,
    /cache_dir=os\.path\.join\(os\.environ\["USERPROFILE"\]/,
    "the provisioning cache dir must come from the shared resolved value, not a second hardcoding",
  );

  // The memory-adapter binaries read these env names via required_env; renaming the dispatch
  // inputs must not rename the runtime contract (bin/candle.rs, bin/mlx.rs).
  assert.match(workflow, /"SCENEWORKS_KREA_ROOT=\$root" \| Out-File/);
  assert.match(workflow, /SCENEWORKS_KREA_REPOSITORY: \$\{\{ inputs\.provision_repository \}\}/);
  assert.match(workflow, /SCENEWORKS_KREA_REVISION: \$\{\{ inputs\.provision_revision \}\}/);
  // ...and SCENEWORKS_KREA_ROOT stays scoped to Krea, so an H3 dispatch cannot hand the
  // five-rung adapter a MiniMax root under a Krea-shaped name.
  assert.match(workflow, /\$isKrea = \$env:PROVISION_REPOSITORY -eq 'SceneWorks\/krea-2-turbo-mlx'/);
  assert.match(workflow, /if \(\$isKrea\) \{\n\s*"SCENEWORKS_KREA_ROOT=\$root"/);
  // The CONSUMPTION side too, not just the export side. `secrets.SCENEWORKS_KREA_ROOT` is a
  // Krea-specific override; dropping the `$isKrea -and` would let it redirect an H3 resolve.
  assert.match(workflow, /if \(\$isKrea -and \$env:KREA_ROOT_OVERRIDE\) \{/);
});

// sc-18677/sc-20974/sc-21707: every timeout arm is load-bearing. Pin the whole expression the way
// the macOS twin above pins its lane's -- otherwise either a revert to the ordinary 45m cap or the
// terminal campaign's observed 360m cutoff passes every other test here. The cold-build
// allowance was raised to 120m in sc-26850; five-rung-only dispatches share that default.
test("windows-candle keeps the ordinary, terminal, provisioning, and five-rung timeout budgets", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const runbook = await source("docs/epic-20738-terminal-cuda.md");
  const timeoutContract =
    /timeout-minutes: \$\{\{ github\.event_name == 'workflow_dispatch' && inputs\.run_ltx_eros_acceptance && 360 \|\| github\.event_name == 'workflow_dispatch' && inputs\.run_epic_20738_terminal_cuda && 720 \|\| github\.event_name == 'workflow_dispatch' && inputs\.provision_snapshot && 240 \|\| 120 \}\}/;
  const validateTimeout = (candidate) => {
    assert.match(candidate, timeoutContract);
    const job = workflowJob(candidate, "candle-worker");
    const declared = job.match(/^ {4}timeout-minutes: ([^\n]+)$/m)?.[1];
    const leaseBudget = job.match(/^ {6}SCENEWORKS_CUDA_EXECUTION_BUDGET_MINUTES: ([^\n]+)$/m)?.[1];
    assert.equal(leaseBudget, declared, "the physical lease reuses the exact existing job budget");
    const expression = workflowExpression(job, "timeout-minutes");
    for (const [event, inputs, expected] of [
      ["pull_request", {}, 120],
      ["push", {}, 120],
      ["workflow_dispatch", {}, 120],
      ["workflow_dispatch", { run_five_rung_reference: true }, 120],
      ["workflow_dispatch", { provision_snapshot: true, run_five_rung_reference: true }, 240],
      ["workflow_dispatch", { provision_snapshot: true }, 240],
      ["workflow_dispatch", { run_ltx_eros_acceptance: true }, 360],
      ["workflow_dispatch", { run_epic_20738_terminal_cuda: true, provision_snapshot: true }, 720],
      ["pull_request", { run_ltx_eros_acceptance: true, run_epic_20738_terminal_cuda: true }, 120],
    ]) {
      assert.equal(evaluateWorkflow(expression, event, inputs), expected, `${event}: ${JSON.stringify(inputs)}`);
      assert.equal(evaluateWorkflow(workflowExpression(job, "SCENEWORKS_CUDA_EXECUTION_BUDGET_MINUTES"), event, inputs), expected);
    }
  };
  validateTimeout(workflow);
  assert.match(
    runbook,
    /one strictly serial job a 720-minute hard timeout[\s\S]*no step is\s+assigned a timeout above 360 minutes/,
    "the runbook must bind the job-level 720-minute budget without widening a step",
  );

  const terminalArm =
    "github.event_name == 'workflow_dispatch' && inputs.run_epic_20738_terminal_cuda && 720";
  const ordinaryArm = "inputs.provision_snapshot && 240 || 120";
  for (const [name, mutated] of [
    ["terminal timeout regressed to 360", workflow.replace(terminalArm, terminalArm.replace("720", "360"))],
    ["terminal timeout arm removed", workflow.replace(` || ${terminalArm}`, "")],
    ["ordinary timeout regressed to 60", workflow.replace(ordinaryArm, ordinaryArm.replace("|| 120", "|| 60"))],
    ["ordinary timeout regressed to 45", workflow.replace(ordinaryArm, ordinaryArm.replace("|| 120", "|| 45"))],
  ]) {
    assert.notEqual(mutated, workflow, `${name} mutation must modify the workflow fixture`);
    assert.throws(
      () => validateTimeout(mutated),
      undefined,
      `${name} must fail the exact timeout contract`,
    );
  }
});

test("windows-candle keeps the five-rung guards while decoupling provisioning", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");

  // Provisioning is now a first-class outcome: sc-17153/sc-17156 need H3 weights resident and
  // there is no H3 five-rung fixture. The old coupling throw must be gone...
  assert.doesNotMatch(workflow, /requires run_five_rung_reference=true/);
  // Scoped to the Provision step itself: the identical `if:` string also appears on the
  // "Validate runner Python" step, so a file-wide match would stay green if this step's gate were
  // dropped -- and an ungated Provision step re-downloads the snapshot on every five-rung run.
  assert.match(
    stepBody(workflow, "Provision exact snapshot"),
    /if: \$\{\{ github\.event_name == 'workflow_dispatch' && inputs\.provision_snapshot \}\}/,
  );
  // ...but every five-rung guard it used to sit beside must survive, keyed on the new names.
  assert.match(workflow, /throw 'inference_revision must be an exact lowercase 40-hex commit'/);
  assert.match(
    workflow,
    /\$env:PROVISION_REVISION -notmatch '\^\[0-9a-f\]\{40\}\$'/,
  );
  assert.match(
    workflow,
    /\$env:PROVISION_REPOSITORY -ne 'SceneWorks\/krea-2-turbo-mlx'/,
    "a five-rung capture is still only valid against the fixed Krea reference artifact",
  );
  assert.match(workflow, /does not match the adapter's compiled INFERENCE_PIN/);

  // The resolve step must still run for a five-rung dispatch that does NOT provision, and the
  // params step that FEEDS it (PROVISION_CACHE_DIR / _SNAPSHOT_SUFFIX / _SUBDIR_TAIL) must run on
  // the same wider condition. Scoped per step for the reason at the top of this block: the two
  // `if:` strings are byte-identical, so one file-wide match is satisfied by EITHER step and three
  // mutations stayed green -- narrowing the resolve step to five-rung-only (a provision-only
  // dispatch then exports no snapshot root at all, skipping AC1's whole proof step), narrowing it
  // to provision-only (a five-rung-without-provisioning dispatch loses it), and narrowing the
  // params step (the resolve step then joins two empty env vars and throws, or worse, matches).
  const resolveGate =
    /if: \$\{\{ github\.event_name == 'workflow_dispatch' && \(inputs\.run_five_rung_reference \|\| inputs\.provision_snapshot\) \}\}/;
  assert.match(stepBody(workflow, "Resolve exact snapshot"), resolveGate);
  assert.match(stepBody(workflow, "Resolve snapshot provisioning parameters"), resolveGate);
});

test("macos-mlx fetches the Release prebuilt before its release-built calibration adapters", async () => {
  // sc-22667: the Debug prebuilt fetched for `cargo build` fails a `--release` adapter build
  // ("build_type: prebuilt=Debug this build=Release"), so both capture steps must be preceded by
  // a Release fetch on the same dispatch gate, and must still build the adapter in release.
  const workflow = await source(".github/workflows/macos-mlx.yml");
  const fetchName = "Fetch prebuilt MLX (Release) for the release-built calibration adapter";
  const fetch = stepBody(workflow, fetchName);
  assert.match(fetch, /scripts\/fetch-prebuilt-mlx\.sh --build-type Release --github-env/);
  assert.match(
    fetch,
    /if: \$\{\{ github\.event_name == 'workflow_dispatch' && \(inputs\.run_memory_calibration \|\| inputs\.run_five_rung_reference\) \}\}/,
  );
  // No Release asset falls back to the source build by CLEARING the Debug cell's variables, never
  // by leaving them pointing at the mismatched cell.
  assert.match(fetch, /echo "PMETAL_MLX_PREBUILT_DIR=" >> "\$GITHUB_ENV"/);
  assert.match(fetch, /echo "PMETAL_METALLIB_PATH=" >> "\$GITHUB_ENV"/);
  const fetchAt = workflow.indexOf(`- name: ${fetchName}`);
  assert.ok(fetchAt >= 0);
  for (const capture of [
    "Build and capture the authoritative Qwen MLX anchor",
    "Build and capture the authoritative Z-Image MLX anchor",
  ]) {
    const at = workflow.indexOf(`- name: ${capture}`);
    assert.ok(at > fetchAt, `${capture} must follow the Release fetch`);
    assert.match(
      stepBody(workflow, capture),
      /cargo build --release --locked -p sceneworks-memory-adapter/,
    );
  }
});

test("the mlx memory campaign fetches the Release prebuilt for its release-built adapter", async () => {
  // sc-24163: the same trap as above on the campaign lane -- run 34616773217 died in "Build the MLX
  // memory adapter" on nax-macos-2 because the fetch took the script's Debug default while the
  // adapter builds `--release`.
  const mlx = workflowJob(await source(CAMPAIGN_WORKFLOW), "mlx");
  const fetch = workflowStep(mlx, "Fetch prebuilt MLX (sc-21382)");
  assert.match(fetch, /scripts\/fetch-prebuilt-mlx\.sh --build-type Release --github-env/);
  assert.doesNotMatch(fetch, /scripts\/fetch-prebuilt-mlx\.sh --github-env/);
  // No Release asset falls back to the source build by CLEARING the variables.
  assert.match(fetch, /echo "PMETAL_MLX_PREBUILT_DIR=" >> "\$GITHUB_ENV"/);
  assert.match(fetch, /echo "PMETAL_METALLIB_PATH=" >> "\$GITHUB_ENV"/);
  const build = workflowStep(mlx, "Build the MLX memory adapter");
  assert.ok(mlx.indexOf(fetch) < mlx.indexOf(build), "the Release fetch must precede the build");
  assert.match(build, /cargo build --release --locked -p sceneworks-memory-adapter/);
});

const campaignBash = process.platform === "win32" ? "C:/Program Files/Git/bin/bash.exe" : "bash";

test("the mlx memory campaign clears stale prebuilt paths only for an absent Release asset", async () => {
  const fetch = workflowStep(workflowJob(await source(CAMPAIGN_WORKFLOW), "mlx"), "Fetch prebuilt MLX (sc-21382)");
  const body = fetch.split("        run: |\n")[1].split("\n").map((line) => line.replace(/^ {10}/, "")).join("\n");
  const root = await mkdtemp(path.join(await realpath(tmpdir()), "campaign-release-"));
  const bash = promisify(execFile);
  try {
    await writeFile(path.join(root, "fixture-fetch.sh"), 'if [ "$FIXTURE_FETCH_RC" = 0 ]; then\n  printf "%s\\n" PMETAL_MLX_PREBUILT_DIR=Release PMETAL_METALLIB_PATH=Release.metallib >> "$GITHUB_ENV"\nfi\nexit "$FIXTURE_FETCH_RC"\n');
    const script = `set -e\n${body.replace("scripts/fetch-prebuilt-mlx.sh --build-type Release --github-env", "bash ./fixture-fetch.sh --build-type Release --github-env")}`;
    for (const rc of [0, 1, 2]) {
      const output = path.join(root, `env-${rc}`);
      await writeFile(output, "PMETAL_MLX_PREBUILT_DIR=Debug\nPMETAL_METALLIB_PATH=Debug.metallib\n");
      const run = () => bash(campaignBash, ["-c", script], {
        cwd: root, env: { ...process.env, GITHUB_ENV: output.replaceAll("\\", "/"), FIXTURE_FETCH_RC: String(rc) },
      });
      if (rc === 2) await assert.rejects(run, (error) => error.code === 2);
      else await run();
      const lines = (await readFile(output, "utf8")).trim().split("\n");
      assert.deepEqual(lines.slice(-2), rc === 0
        ? ["PMETAL_MLX_PREBUILT_DIR=Release", "PMETAL_METALLIB_PATH=Release.metallib"]
        : rc === 1 ? ["PMETAL_MLX_PREBUILT_DIR=", "PMETAL_METALLIB_PATH="]
          : ["PMETAL_MLX_PREBUILT_DIR=Debug", "PMETAL_METALLIB_PATH=Debug.metallib"]);
    }
  } finally { await rm(root, { recursive: true, force: true }); }
});

test("persistent Qwen weights are an opt-in MLX step before both catalog passes", async () => {
  const workflow = await source(CAMPAIGN_WORKFLOW);
  const mlx = workflowJob(workflow, "mlx");
  const bind = workflowStep(mlx, "Bind the persistent Qwen weights");
  assert.match(bind, /if: \$\{\{ inputs\.qwen_persistent_weights \}\}/);
  assert.match(bind, /run: node scripts\/ci\/memory-catalog\/bind-qwen-persistent-cache\.mjs/);
  assert.ok(mlx.indexOf(bind) < mlx.indexOf("- name: Plan the walk"));
  assert.ok(mlx.indexOf(bind) < mlx.indexOf("- name: Walk the catalog"));
  assert.doesNotMatch(workflowJob(workflow, "candle"), /bind-qwen-persistent-cache|qwen_persistent_weights/);
  assert.match(workflow, /qwen_persistent_weights:\n[\s\S]*?type: boolean\n        default: false/);
});

test("persistent Qwen cache binding preserves existing snapshots and rejects unrelated scope", async () => {
  const home = await mkdtemp(path.join(await realpath(tmpdir()), "qwen-persistent-"));
  const githubEnv = path.join(home, "github-env");
  const env = { HOME: home, GITHUB_ENV: githubEnv, BACKEND: "mlx", MODELS_INPUT: "qwen_image_2_1" };
  try {
    const root = await bindQwenPersistentCache(env);
    assert.equal(root, path.join(home, "sceneworks-rw-weights", "hub"));
    const snapshot = path.join(root, "models--Qwen--Qwen-Image-2.1", "snapshots", "790c92633540aa0cb11d9abf19eb46d861714758");
    await mkdir(snapshot, { recursive: true });
    await writeFile(path.join(snapshot, "preserve"), "immutable fixture");
    await bindQwenPersistentCache({ ...env, ANCHORS_INPUT: "qwen_image_2_1:q4:mlx,qwen_image_2_1:bf16:mlx" });
    assert.equal(await readFile(path.join(snapshot, "preserve"), "utf8"), "immutable fixture");
    assert.equal(await readFile(githubEnv, "utf8"), `HF_CACHE_INPUT=${root}\nHF_CACHE_INPUT=${root}\n`);
    // sc-25907: the distilled Turbo id shares the hub, alone or beside base, with its own anchors.
    for (const accepted of [
      { MODELS_INPUT: "qwen_image_2_1_turbo", ANCHORS_INPUT: "qwen_image_2_1_turbo:q8:mlx" },
      { MODELS_INPUT: "qwen_image_2_1 qwen_image_2_1_turbo", ANCHORS_INPUT: "qwen_image_2_1:q4:mlx,qwen_image_2_1_turbo:bf16:mlx" },
    ]) assert.equal(await bindQwenPersistentCache({ ...env, ...accepted }), root);
    for (const invalid of [
      { BACKEND: "candle" }, { MODELS_INPUT: "" }, { MODELS_INPUT: "qwen_image_2_1 flux" },
      { HF_CACHE_INPUT: "/Volumes/Models/huggingface/hub" }, { ANCHORS_INPUT: "flux:q4:mlx" },
      { ANCHORS_INPUT: "qwen_image_2_1:q4:candle" }, { HOME: "relative" },
      // An anchor of a Qwen id the walk did not select is out of scope, in both directions.
      { ANCHORS_INPUT: "qwen_image_2_1_turbo:q4:mlx" },
      { MODELS_INPUT: "qwen_image_2_1_turbo", ANCHORS_INPUT: "qwen_image_2_1:q4:mlx" },
      { MODELS_INPUT: "qwen_image_2_1_turbo", ANCHORS_INPUT: "qwen_image_2_1_turbo:q4:candle" },
    ]) await assert.rejects(() => bindQwenPersistentCache({ ...env, ...invalid }));
    const linkedHome = path.join(home, "linked-home");
    await mkdir(linkedHome);
    await symlink(path.join(home, "sceneworks-rw-weights"), path.join(linkedHome, "sceneworks-rw-weights"), process.platform === "win32" ? "junction" : "dir");
    await assert.rejects(() => bindQwenPersistentCache({ ...env, HOME: linkedHome }), /physical directory/);
    assert.equal(await readFile(path.join(snapshot, "preserve"), "utf8"), "immutable fixture");
  } finally { await rm(home, { recursive: true, force: true }); }
});

test("Hugging Face roots retain a single unterminated path and the final separated entry", async () => {
  const bash = promisify(execFile);
  const script = 'source scripts/ci/memory-catalog/common.sh; hf_cache_roots';
  for (const [input, expected] of [
    ["/internal/hub", "/internal/hub\n"],
    [" /first hub ; /last hub ", "/first hub\n/last hub\n"],
    ["/first\n/last", "/first\n/last\n"],
    ["", "/default/hub\n"],
  ]) {
    const { stdout } = await bash(campaignBash, ["-c", script], {
      cwd: fileURLToPath(new URL("../", import.meta.url)),
      env: { ...process.env, HF_CACHE_INPUT: input, SCENEWORKS_MEMORY_CAMPAIGN_HF_CACHE: "", DEFAULT_HF_CACHE: "/default/hub" },
    });
    assert.equal(stdout.replaceAll("\r", ""), expected);
  }
});

test("windows-candle captures and schema-checks the SC-21714 Krea anchor record", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const capture = stepBody(
    workflow,
    "Build and run the Candle Krea anchor capture",
  );
  assert.match(capture, /CUDA_VISIBLE_DEVICES: "1"/);
  // sc-22514: ONE anchor, not a fixture ladder plus a batched reuse comparison.
  assert.match(capture, /--anchor krea_2_turbo:q4:candle/);
  assert.match(capture, /--output "%RUNNER_TEMP%\\sc-21714-candle-anchor\.json"/);
  assert.match(
    capture,
    /memory-calibration-harness\.mjs check --input "%RUNNER_TEMP%\\sc-21714-candle-anchor\.json"/,
  );
  const upload = stepBody(workflow, "Upload the raw schema-checked Candle Krea anchor");
  assert.match(upload, /name: sc-21714-krea-anchor-\$\{\{ github\.run_id \}\}/);
  assert.match(upload, /\$\{\{ runner\.temp \}\}\/sc-21714-candle-anchor\.json/);

  const adapter = await source("crates/sceneworks-memory-adapter/src/bin/candle.rs");
  assert.match(adapter, /StableIdleConfig::new\(2\.0, 5, 64, 200\)/);
  assertEveryVramProbeIsCertifying(adapter);
  // Every `vram` binding the adapter builds, keyed by the ARM (the enclosing `fn`) that builds it,
  // against an explicit allowlist (sc-22726 review, sc-22733 review): a set-of-distinct-spellings
  // claim let a probe be deleted, a raw `VramProbe::new()` be added alongside, and the one known
  // non-certifying probe hide, all green; a frozen per-spelling tally then let one arm lose its
  // probe while another gained a second, still green. Naming the owner closes both. The only probe
  // that does not certify an idle GPU BEFORE it samples is the LTX-2.5 capture's, which proves
  // idleness on its own rendered baseline instead because that arm renders first.
  const nameAt = enclosingFunctions(adapter);
  const owners = [...adapter.matchAll(/let mut vram\s*=\s*([^;]+);/g)]
    .map((match) => [nameAt(match.index), match[1].trim().replace(/\s+/g, " ")]);
  assert.deepEqual(
    owners.sort(([a], [b]) => a.localeCompare(b)),
    [
      // Krea five-rung reference (and the registry-loaded providers that ride it).
      ["load_five_rung_generator", 'if request.get("sdxlEndpoint").is_some() { endpoint_vram_probe()? } else { certifying_vram_probe() }'],
      // The Mage-Flow loader (sc-22733 — its own loader because a Mage load binds two artifact triples).
      ["load_mage_generator", "certifying_vram_probe()"],
      // The inline Krea arm.
      ["run", "certifying_vram_probe()"],
      // The InstantID bespoke arm (sc-22729).
      ["run_instantid_candle", "certifying_vram_probe()"],
      // LTX-2.5: renders first, then proves idle on the rendered baseline.
      ["run_ltx25_capture", "VramProbe::start_rendered().assert_idle(1.0)"],
      // PuLID-FLUX bespoke.
      ["run_pulid_flux_capture", "certifying_vram_probe()"],
      // The Qwen edit bespoke arm (sc-22728).
      ["run_qwen_edit", "certifying_vram_probe()"],
      // The sc-22737 video block: Bernini's video entry, LTX-2.3 and both MiniMax-H3 entries share
      // ONE capture, so one probe owner covers all four. It certifies an idle GPU BEFORE it samples
      // — unlike LTX-2.5 above, which cannot because that arm renders first.
      ["run_sc22737_video_capture", "certifying_vram_probe()"],
      // The SenseNova family arm (sc-22734).
      ["run_sensenova_capture", "certifying_vram_probe()"],
    ],
    "every Candle VRAM probe must be an allowlisted certifying spelling, built once by its named arm",
  );
});

/**
 * Every VRAM probe the Candle adapter constructs, mapped to the function that constructs it.
 *
 * sc-22729 review replaced a frozen occurrence count (`… === 3`) with this. The count did not
 * discriminate: it was equally satisfied by three certifying probes in the right arms and by two
 * plus one in a helper nothing captures through, and it had to be hand-renewed 2 → 3 for a new arm,
 * which is exactly the moment the guard should have been asking a question instead.
 */
const NON_CERTIFYING_PROBE_SITES = new Map([
  // The LTX-2.5 arm is the ONE documented exception. It asserts a plain 1.0 GB idle ceiling rather
  // than the WDDM stable-idle proof: `certifying_wddm_idle_config` is calibrated against GPU 1's
  // 1.6 GB idle graphics residency on the Windows capture host, and the LTX-2.5 capture runs the
  // ladder the harness pins itself. Widening it here would change what that anchor certifies, so
  // the exception is named rather than quietly folded in.
  ["run_ltx25_capture", /VramProbe::start_rendered\(\)\.assert_idle\(1\.0\)/],
]);

function enclosingFunctions(source) {
  const functions = rustFunctionSlices(source);
  return (index) => functions.find((item) => item.start <= index && index < item.end)?.name ?? "(top level)";
}

// CI_IMPACT: pure source-contract checks for one dispatch-only probe; no CUDA or model execution.
function assertSdxlEndpointProbeGuards(adapter) {
  const body = (name) => rustFunctionSource(adapter, name);
  const binding = body("validate_sdxl_endpoint_binding");
  assert.match(binding, /!matches!\(visible, "0" \| "1"\) \|\| visible != physical \|\| !valid_sdxl_gpu_uuid\(uuid\)/);
  const uuid = body("valid_sdxl_gpu_uuid");
  assert.match(uuid, /strip_prefix\("GPU-"\)/);
  assert.match(uuid, /uuid\.len\(\) == 36/);
  assert.match(uuid, /\[8, 13, 18, 23\]/);
  assert.match(uuid, /byte\.is_ascii_digit\(\) \|\| \(b'a'\.\.=b'f'\)\.contains/);
  const expected = body("sdxl_endpoint_expected_uuid");
  for (const variable of ["CUDA_VISIBLE_DEVICES", "SCENEWORKS_GPU_ID", "SCENEWORKS_SDXL_EXPECTED_GPU_UUID"]) {
    assert.match(expected, new RegExp(`protocol::required_env\\("${variable}"\\)\\?`));
  }
  assert.match(expected, /validate_sdxl_endpoint_binding\(&visible, &physical, &expected\)\?/);
  const probe = body("endpoint_vram_probe");
  assert.match(probe, /let expected = sdxl_endpoint_expected_uuid\(\)\?/);
  assert.match(probe, /query_bounded\("uuid", Duration::from_secs\(5\)\)\?/);
  assert.match(probe, /if physical_uuid != expected/);
  assert.match(probe, /Instant::now\(\)/);
  assert.match(probe, /wait_for_sdxl_idle\(/);
  assert.match(probe, /memory\.used,memory\.free,utilization\.gpu,utilization\.memory/);
  assert.match(probe, /\|\| started\.elapsed\(\)/);
  assert.match(probe, /sdxl_endpoint_context_uuid\(\)\?/);
  assert.match(probe, /if uuid != expected/);
  assert.doesNotMatch(probe, /pure_compute|assert_idle|assert_stable_idle/, "unused contexts remain part of the measured baseline");
  const idle = body("wait_for_sdxl_idle");
  // Owner rule: a shared card is admitted on free memory, stability and utilization <= 30 %, waited
  // for up to 10 min, never on an idle (0 %) card.
  assert.match(idle, /let timeout = SDXL_ADMISSION_WAIT;/);
  assert.match(adapter, /const SDXL_ADMISSION_WAIT: Duration = Duration::from_secs\(600\);/);
  assert.match(adapter, /const SDXL_MAX_UTILIZATION_PERCENT: u64 = 30;/);
  assert.match(idle, /while elapsed\(\) < timeout/);
  assert.match(idle, /saturating_sub\(elapsed\(\)\)[\s\S]*?\.min\(Duration::from_secs\(5\)\)/);
  assert.match(idle, /parse::<u64>\(\)/);
  assert.match(idle, /values\.len\(\) != 4[\s\S]*?values\[2\] > 100[\s\S]*?values\[3\] > 100/);
  assert.match(idle, /values\[1\] < 16 \* 1024 \|\| values\[2\] > SDXL_MAX_UTILIZATION_PERCENT/);
  assert.match(idle, /used\.iter\(\)\.max\(\)\.unwrap\(\) - used\.iter\(\)\.min\(\)\.unwrap\(\) > 64/);
  assert.match(idle, /used\.clear\(\)/);
  assert.match(idle, /used\.len\(\) == 5 && elapsed\(\) <= timeout/);
  assert.match(idle, /Duration::from_millis\(200\)\.min\(timeout\.saturating_sub\(elapsed\(\)\)\)/);
  assert.match(idle, /samples=\{samples:\?\}/);
  const context = body("sdxl_endpoint_context_uuid");
  assert.match(context, /candle_gen::default_device\(\)/);
  assert.match(context, /\.as_cuda_device\(\)/);
  assert.match(context, /\.cuda_stream\(\)[\s\S]*?\.context\(\)[\s\S]*?\.uuid\(\)/);
  for (const name of ["run_sdxl_endpoint", "probe_sdxl_endpoint"]) {
    const endpoint = body(name);
    assert.match(endpoint, /let expected = sdxl_endpoint_expected_uuid\(\)\?/);
    assert.match(endpoint, /query_bounded\("uuid", Duration::from_secs\(5\)\)\?/);
    assert.match(endpoint, /if uuid != expected/);
  }
  const endpoint = body("run_sdxl_endpoint");
  assert.match(endpoint, /if context_uuid != expected/);
  assert.match(endpoint, /planned_provider\(request\)\? != SDXL_ID/);
  assert.match(endpoint, /planned_tier\(request\)\? != "q4"/);
}

test("manual SDXL probe exception rejects missing activity, headroom, stability or actual-device guards", async () => {
  const adapter = await source("crates/sceneworks-memory-adapter/src/bin/candle.rs");
  assertSdxlEndpointProbeGuards(adapter);
  for (const [owner, from, to] of [
    ["wait_for_sdxl_idle", "let timeout = SDXL_ADMISSION_WAIT;", "let timeout = Duration::MAX;"],
    ["wait_for_sdxl_idle", "while elapsed() < timeout", "while true"],
    ["wait_for_sdxl_idle", "values[1] < 16 * 1024", "values[1] < 1"],
    ["wait_for_sdxl_idle", "values[2] > SDXL_MAX_UTILIZATION_PERCENT", "values[2] > 100"],
    ["wait_for_sdxl_idle", "used.len() == 5", "used.len() == 1"],
    ["wait_for_sdxl_idle", "elapsed() <= timeout", "true"],
    ["endpoint_vram_probe", 'sdxl_endpoint_context_uuid()?', 'String::from("unverified")'],
    ["endpoint_vram_probe", "if uuid != expected", "if false"],
    ["endpoint_vram_probe", 'query_bounded("uuid", Duration::from_secs(5))?', 'query_bounded("uuid", Duration::from_secs(30))?'],
    ["validate_sdxl_endpoint_binding", "visible != physical", "false"],
    ["sdxl_endpoint_expected_uuid", "SCENEWORKS_SDXL_EXPECTED_GPU_UUID", "UNVERIFIED_UUID"],
    ["run_sdxl_endpoint", "if context_uuid != expected", "if false"],
  ]) {
    const { start, end, source: original } = rustFunctionSlices(adapter).find((item) => item.name === owner);
    assert.ok(original.includes(from), `${owner} owns the mutated guard`);
    assert.throws(() => assertSdxlEndpointProbeGuards(adapter.slice(0, start) + original.replace(from, to) + adapter.slice(end)), `${owner}: ${from}`);
  }
});

function assertEveryVramProbeIsCertifying(adapter) {
  const nameAt = enclosingFunctions(adapter);
  // Every probe CONSTRUCTION in the file, whichever spelling it uses.
  const constructions = [...adapter.matchAll(/VramProbe::start_rendered\(\)[^;]*|certifying_vram_probe\(\)/g)]
    .map((match) => ({ text: match[0], fn: nameAt(match.index) }));
  assert.ok(constructions.length > 0, "the adapter constructs no VRAM probe at all");

  const certifying = new Set();
  for (const site of constructions) {
    // The certifying constructor's own definition is the one place `start_rendered` may appear
    // without being a capture arm's ad-hoc probe.
    if (site.fn === "certifying_vram_probe") continue;
    if (site.fn === "endpoint_vram_probe") {
      assert.equal(site.text, "VramProbe::start_rendered()", "manual endpoint probe construction changed");
      assertSdxlEndpointProbeGuards(adapter);
      continue;
    }
    if (site.text.startsWith("certifying_vram_probe")) {
      certifying.add(site.fn);
      continue;
    }
    const allowed = NON_CERTIFYING_PROBE_SITES.get(site.fn);
    assert.ok(
      allowed,
      `${site.fn} constructs a VRAM probe directly (${site.text.trim()}) instead of calling ` +
        "certifying_vram_probe(); a capture arm must not mint its own idle policy",
    );
    assert.match(site.text, allowed, `${site.fn}'s documented non-certifying probe changed shape`);
  }

  // …and every function that SAMPLES a phase either OWNS a probe or is HANDED one it did not mint,
  // so a new capture arm cannot appear sampling a probe with no policy behind it.
  const samplers = new Set(
    [...adapter.matchAll(/vram\.phase\(\)/g)].map((match) => nameAt(match.index)),
  );
  const owners = new Set([...certifying, ...NON_CERTIFYING_PROBE_SITES.keys()]);
  for (const sampler of samplers) {
    if (owners.has(sampler)) continue;
    const signature = new RegExp(`fn ${sampler}\\(([\\s\\S]*?)\\) -> `).exec(adapter)?.[1] ?? "";
    assert.match(
      signature,
      /vram: &mut VramProbe/,
      `${sampler} samples vram.phase() without constructing a probe or being handed one`,
    );
  }
  // No owner may be a function that never samples: a probe minted and dropped certifies nothing.
  assert.deepEqual(
    [...owners].filter((owner) => !samplers.has(owner)),
    [],
    "a function constructing a VRAM probe must sample a phase with it",
  );
  // The certifying arms are exactly the capture sites: the InstantID arm (sc-22729), the Mage-Flow
  // loader (sc-22733), the SenseNova arm (sc-22734) and the sc-22737 video block are all among them.
  assert.deepEqual(
    [...certifying].sort(),
    [
      "load_five_rung_generator",
      "load_mage_generator",
      "run",
      "run_instantid_candle",
      "run_pulid_flux_capture",
      "run_qwen_edit",
      "run_sc22737_video_capture",
      "run_sensenova_capture",
    ],
  );
  // The exception list is not allowed to quietly grow: exactly one site, and it is the LTX-2.5 arm.
  assert.deepEqual([...NON_CERTIFYING_PROBE_SITES.keys()], ["run_ltx25_capture"]);
}

test("windows-candle routes weights dispatches to a real-weights runner, like the MLX lane", async () => {
  const candle = await source(".github/workflows/windows-candle.yml");
  const mlx = await source(".github/workflows/macos-mlx.yml");
  const candleWorker = candle.slice(
    candle.indexOf("  candle-worker:"),
    candle.indexOf("  imported-nvfp4-worker-smoke:"),
  );

  // The MLX lane is the template: base labels for ordinary runs, plus a weights label for a
  // dispatch that needs real weights on disk. Assert the template still looks like that, so this
  // guard cannot outlive the convention it mirrors.
  assert.match(mlx, /runs-on: \$\{\{ \(github\.event_name == 'workflow_dispatch' && \(inputs\.run_memory_calibration \|\| inputs\.run_five_rung_reference\)\) && fromJSON\('\["self-hosted","macOS","ARM64","nax","weights"\]'\)/);

  // The `cuda` pool spans two registration levels and only the org-level half carries
  // `real-weights`; a provisioning job on the other half finds no snapshot.
  assert.match(
    candle,
    /runs-on: \$\{\{ \(github\.event_name == 'workflow_dispatch' && \(inputs\.provision_snapshot \|\| inputs\.run_five_rung_reference\)\) && fromJSON\('\["self-hosted","Windows","X64","cuda","real-weights"\]'\) \|\| fromJSON\('\["self-hosted","Windows","X64","cuda"\]'\) \}\}/,
  );
  // Ordinary PR/push runs must NOT be narrowed to the real-weights half: that would cut the
  // available pool for this ~24m lane in half for no coverage.
  assert.doesNotMatch(
    candleWorker,
    /^\s*runs-on: \[self-hosted, Windows, X64, cuda, real-weights\]/m,
  );
  const group = workflowExpression(candleWorker, "group");
  const prior = "github.event_name == 'workflow_dispatch' && inputs.provision_snapshot && !inputs.run_five_rung_reference && 'windows-candle-gpu-real-weights' || format('windows-candle-gpu-{0}-{1}', github.run_id, github.run_attempt)";
  assert.ok(group.endsWith(` || ${prior}`), "non-pure selections retain the exact previous routing");
  const evaluateGroup = (expression, event, inputs) => Function("github", "inputs", "format", `return (${expression});`)(
    {event_name:event,run_id:123,run_attempt:2}, inputs,
    (pattern,...values)=>pattern.replace(/\{(\d+)\}/g,(_,index)=>values[Number(index)]),
  );
  const pure = {provision_snapshot:true};
  assert.equal(evaluateGroup(group,"workflow_dispatch",pure),"windows-candle-cpu-provision");
  // Runtime/model selectors leave the pure-provision group. The H3 skip-only flag changes
  // no routing: the dedicated opt-out contract above pins its only use to that smoke step.
  // New flags still fail this exhaustive contract until explicitly classified.
  const dispatch = candle.slice(candle.indexOf("  workflow_dispatch:"),candle.indexOf("\njobs:"));
  const flags = [...dispatch.matchAll(/^      ([a-z_0-9]+):\n((?:        .*\n|\n)*)/gm)]
    .filter(match=>match[2].includes("type: boolean")
      && !["provision_snapshot", "skip_manual_h3_import_smoke"].includes(match[1]))
    .map(match=>match[1]);
  assert.equal(flags.length,12);
  assert.equal(evaluateGroup(group,"workflow_dispatch",{...pure,skip_manual_h3_import_smoke:true}),
    evaluateGroup(group,"workflow_dispatch",pure),"the smoke opt-out cannot turn pure provisioning into runtime work");
  for(const flag of flags) {
    assert.equal(evaluateGroup(group,"workflow_dispatch",{...pure,[flag]:true}),
      evaluateGroup(prior,"workflow_dispatch",{...pure,[flag]:true}),`mixed ${flag} retains GPU routing`);
  }
  for(const event of ["pull_request","push","workflow_dispatch"]) {
    for(const inputs of [{},{run_five_rung_reference:true},{run_iris_worker_smoke:true},
      {provision_snapshot:true,run_five_rung_reference:true},{quant_kernel_only:true}]) {
      assert.equal(evaluateGroup(group,event,inputs),evaluateGroup(prior,event,inputs));
    }
  }
  assert.match(candleWorker, /^ {6}cancel-in-progress: false$/m);
});

test("hosted-only metadata dispatch excludes every NAX runner before assignment and rejects all conflicting model flags", async () => {
  const workflow = await source(".github/workflows/macos-mlx.yml");
  assert.match(workflow, /hosted_only:\n +description: [^\n]+\n +required: false\n +type: boolean\n +default: false/);
  const hosted = workflowJob(workflow, "macos-checks");
  const nax = workflowJob(workflow, "nax-worker");
  const condition = workflowExpression(nax);
  const route = workflowExpression(nax, "runs-on");
  const validation = workflowStep(hosted, "Validate hosted-only dispatch intent");
  const validationCondition = workflowExpression(validation);
  const flags = ["run_memory_calibration", "run_five_rung_reference", "provision_qwen_snapshot", "provision_z_image_snapshot"];
  const events = [
    { event_name: "workflow_dispatch" },
    { event_name: "push" },
    { event_name: "merge_group" },
    { event_name: "pull_request", base: "main", sameRepo: true },
    { event_name: "pull_request", base: "feature/sc-26233-flux3-image-klein", sameRepo: true },
    { event_name: "pull_request", base: "main", sameRepo: false },
  ];
  const evaluateCondition = (candidate, event, inputs, gate = { result: "success", relevant: "true", canceled: false }) =>
    Function("github", "inputs", "needs", "cancelled", `return (${candidate});`)(
      { event_name: event.event_name, repository: "SceneWorks/SceneWorks", event: {
        pull_request: { base: { ref: event.base }, head: { repo: { full_name: event.sameRepo === false ? "external/fork" : "SceneWorks/SceneWorks" } }, title: "[Mac2] metadata" },
        head_commit: { message: "[Mac2] metadata" },
      } }, { verification_profile: "legacy", run_moss_native_validation: false, ...inputs }, { changes: { result: gate.result, outputs: { relevant: gate.relevant } } }, () => gate.canceled,
    );
  const validateCondition = (candidate) => {
    for (let mask = 0; mask < 16; mask++) {
      const modelFlags = Object.fromEntries(flags.map((flag, i) => [flag, Boolean(mask & (1 << i))]));
      for (const event of events) for (const hostedOnly of [undefined, false, true]) {
        const inputs = { ...modelFlags, ...(hostedOnly === undefined ? {} : { hosted_only: hostedOnly }) };
        const normal = event.event_name !== "merge_group" && (event.event_name !== "pull_request" || (event.base === "main" && event.sameRepo));
        const excluded = event.event_name === "workflow_dispatch" && hostedOnly === true;
        const selected = Boolean(evaluateCondition(candidate, event, inputs));
        assert.equal(selected, Boolean(normal && !excluded), `${event.event_name} flags=${mask} hosted=${hostedOnly}`);
        // GitHub evaluates a job's if before assigning runs-on. Evaluate the ACTUAL
        // routing expression only for a selected job; excluded requests assign no runner.
        let assignments = 0;
        if (selected) {
          assignments++;
          const labels = Function("github", "inputs", "fromJSON", "startsWith", `return (${route});`)(
            { event_name: event.event_name, event: { pull_request: { title: "[Mac2] metadata" }, head_commit: { message: "[Mac2] metadata" } } },
            inputs, JSON.parse, (value, prefix) => String(value).startsWith(prefix),
          );
          assert(labels.includes("self-hosted"));
        }
        if (excluded) assert.equal(assignments, 0, "hosted-only may assign neither primary nor secondary self-hosted runner");
      }
    }
    // The exclusion must dominate the existing fail-open relevance path, too.
    for (const gate of [
      { result: "failure", relevant: "false", canceled: false },
      { result: "success", relevant: "false", canceled: false },
      { result: "success", relevant: "true", canceled: true },
    ]) assert.equal(Boolean(evaluateCondition(candidate, events[0], { hosted_only: true }, gate)), false);
  };
  validateCondition(condition);
  for (const mutant of [
    condition.replace(" && !(github.event_name == 'workflow_dispatch' && inputs.hosted_only)", ""),
    condition.replace("github.event_name == 'workflow_dispatch' && inputs.hosted_only", "inputs.hosted_only"),
    condition.replace("inputs.hosted_only", "!inputs.hosted_only"),
  ]) assert.throws(() => validateCondition(mutant), undefined, "runner exclusion mutation must be rejected");
  for (const event of events) for (const hostedOnly of [undefined, false, true])
    assert.equal(Boolean(evaluateWorkflow(validationCondition, event.event_name, { hosted_only: hostedOnly })), event.event_name === "workflow_dispatch" && hostedOnly === true);

  const bindings = [...validation.matchAll(/^ {10}([A-Z_]+): \$\{\{ inputs\.([a-z_]+) \}\}$/gm)];
  assert.equal(bindings.length, 4);
  assert.deepEqual(new Set(bindings.map(([, , input]) => input)), new Set(flags));
  const body = validation.split("        run: |\n")[1].split("\n").map((line) => line.startsWith("          ") ? line.slice(10) : line).join("\n");
  const runGuard = async (script, values) => {
    const env = Object.fromEntries(["PATH", "SystemRoot", "TEMP", "TMP"].filter((key) => process.env[key] !== undefined).map((key) => [key, process.env[key]]));
    for (const [, name, input] of bindings) env[name] = String(values[input]);
    try { return { code: 0, ...(await promisify(execFile)("bash", ["--noprofile", "--norc", "-e", "-o", "pipefail", "-c", script], { env, timeout: 10000 })) }; }
    catch (error) { return { code: error.code, stdout: error.stdout, stderr: error.stderr }; }
  };
  for (let mask = 0; mask < 16; mask++) {
    const values = Object.fromEntries(flags.map((flag, i) => [flag, Boolean(mask & (1 << i))]));
    const result = await runGuard(body, values);
    assert.equal(result.code, mask === 0 ? 0 : 1, `actual Bash input guard flags=${mask}: ${result.stderr}`);
    if (mask) assert.match(result.stdout, /::error::hosted_only requires/);
  }
  for (const flag of flags) for (const invalid of ["", "TRUE", "not-a-boolean"]) {
    const result = await runGuard(body, { ...Object.fromEntries(flags.map((key) => [key, false])), [flag]: invalid });
    assert.equal(result.code, 1, `${flag} must fail closed on unexpected serialization`);
  }
  // Removing any one model/provision flag from the ACTUAL guard must be detected.
  for (const [, name, input] of bindings) {
    const mutant = body.replace(` ${name}`, "");
    const result = await runGuard(mutant, { ...Object.fromEntries(flags.map((key) => [key, false])), [input]: true });
    assert.equal(result.code, 0, `mutation ${name} demonstrates why every flag is required`);
  }
  assert(hosted.indexOf(validation) < hosted.indexOf("dtolnay/rust-toolchain"), "intent validation must precede the hosted build setup");
});

test("macos-mlx routes an explicit Mac2 final PR and merge push without changing manual routing", async () => {
  const workflow = await source(".github/workflows/macos-mlx.yml");
  const naxWorker = workflow.slice(workflow.indexOf("  nax-worker:"));
  const expression = naxWorker.match(/^ {4}runs-on: \$\{\{ (.+) \}\}$/m)?.[1];
  assert.ok(expression, "nax-worker must expose one evaluable runs-on expression");

  const evaluate = (candidate, github, inputs = {}) =>
    Function(
      "github",
      "inputs",
      "fromJSON",
      "startsWith",
      `return (${candidate});`,
    )(
      github,
      inputs,
      JSON.parse,
      (value, prefix) => String(value).toLowerCase().startsWith(String(prefix).toLowerCase()),
    );
  const event = (eventName, payload = {}) => ({
    event_name: eventName,
    event: {
      pull_request: { title: "", ...payload.pull_request },
      head_commit: { message: "", ...payload.head_commit },
    },
  });
  const generic = ["self-hosted", "macOS", "ARM64", "nax"];
  const mac2 = ["self-hosted", "macOS", "ARM64", "rw-mage"];
  const weights = ["self-hosted", "macOS", "ARM64", "nax", "weights"];

  const validate = (candidate) => {
    assert.deepEqual(
      evaluate(candidate, event("pull_request", { pull_request: { title: "[Mac2] sc-24107" } })),
      mac2,
    );
    assert.deepEqual(
      evaluate(candidate, event("push", { head_commit: { message: "[Mac2] sc-24107: merge" } })),
      mac2,
    );
    assert.deepEqual(
      evaluate(candidate, event("pull_request", { pull_request: { title: "sc-24107" } })),
      generic,
    );
    assert.deepEqual(
      evaluate(candidate, event("push", { head_commit: { message: "Merge pull request" } })),
      generic,
    );
    assert.deepEqual(
      evaluate(candidate, event("workflow_dispatch"), { run_memory_calibration: true }),
      weights,
    );
    assert.deepEqual(
      evaluate(candidate, event("workflow_dispatch"), { run_five_rung_reference: true }),
      weights,
    );
    assert.deepEqual(evaluate(candidate, event("workflow_dispatch")), generic);
  };
  assert.doesNotThrow(() => validate(expression));

  for (const [name, mutant] of [
    [
      "PR title opt-in removed",
      expression.replace("startsWith(github.event.pull_request.title, '[Mac2]')", "false"),
    ],
    [
      "merge subject opt-in removed",
      expression.replace("startsWith(github.event.head_commit.message, '[Mac2]')", "false"),
    ],
    [
      "Mac2 target weakened to generic nax",
      expression.replace(
        '["self-hosted","macOS","ARM64","rw-mage"]',
        '["self-hosted","macOS","ARM64","nax"]',
      ),
    ],
    [
      "manual calibration rerouted to Mac2",
      expression.replace(
        '["self-hosted","macOS","ARM64","nax","weights"]',
        '["self-hosted","macOS","ARM64","rw-mage"]',
      ),
    ],
  ]) {
    assert.throws(() => validate(mutant), undefined, `${name} must be killed by the routing cases`);
  }
});

test("macos-mlx browser fixture artifact is hosted, exclusive, and non-gating", async () => {
  const workflow = await source(".github/workflows/macos-mlx.yml");
  const job = workflowJob(workflow, "browser-fixture-artifact");
  const expression = workflowExpression(job);
  const disabled = {
    run_memory_calibration: false,
    run_five_rung_reference: false,
    provision_qwen_snapshot: false,
    provision_z_image_snapshot: false,
    run_moss_native_validation: false,
  };
  const validate = (candidate, candidateJob = job) => {
    const guard = workflowStep(candidateJob, "Reject conflicting browser fixture selectors before setup");
    assert.ok(guard, "mixed selectors must not be a skipped-green dispatch");
    assert.ok(candidateJob.indexOf("Reject conflicting browser fixture selectors") < candidateJob.indexOf("actions/checkout"));
    assert.ok(candidateJob.indexOf("Reject conflicting browser fixture selectors") < candidateJob.indexOf("dtolnay/rust-toolchain"));
    assert.match(guard, /\$\{!selector\}/);
    assert.match(guard, /echo "::error::browser-fixture-artifact cannot be combined with \$selector"\n\s+exit 1/);
    const run = (event, inputs = {}) => Boolean(evaluateWorkflow(candidate, event, inputs));
    for (const event of ["push", "pull_request", "merge_group"]) {
      assert.equal(run(event, { verification_profile: "browser-fixture-artifact", ...disabled }), false, event);
    }
    for (const profile of [undefined, "legacy", "facts-and-projections", "consumer-assertions", "unknown"]) {
      assert.equal(run("workflow_dispatch", { verification_profile: profile, ...disabled }), false, String(profile));
    }
    assert.equal(run("workflow_dispatch", { verification_profile: "browser-fixture-artifact", ...disabled }), true);
    for (const selector of Object.keys(disabled)) {
      assert.equal(
        run("workflow_dispatch", { verification_profile: "browser-fixture-artifact", ...disabled, [selector]: true }),
        true,
        `${selector} must reach the hosted early rejection instead of skipping green`,
      );
    }
  };
  validate(expression);
  for (const mutant of [
    expression.replace("inputs.verification_profile == 'browser-fixture-artifact'", "inputs.verification_profile != 'legacy'"),
    `${expression} && !inputs.run_memory_calibration`,
  ]) {
    assert.throws(() => validate(mutant));
  }
  const rejectStep = workflowStep(job, "Reject conflicting browser fixture selectors before setup");
  assert.throws(() => validate(expression, job.replace(rejectStep, "")));

  assert.match(job, /^    runs-on: macos-26$/m);
  assert.match(job, /github\.repository == 'SceneWorks\/SceneWorks'/);
  assert.doesNotMatch(job, /^    needs:/m);
  assert.doesNotMatch(job, /^    continue-on-error:/m);
  assert.match(job, /ref: \$\{\{ github\.sha \}\}/);
  assert.match(job, /Initialize private browser fixture paths/);
  assert.match(job, /actions\/setup-node@[0-9a-f]{40}/);
  assert.match(job, /node-version: "20"/);
  assert.match(job, /Validate browser fixture producer selection contracts/);
  assert.match(job, /node --test --test-reporter=spec scripts\/platform-review-contracts\.test\.mjs scripts\/remote-macos-verification\.test\.mjs/);
  assert.match(job, /CARGO_TARGET_DIR=\$root\/target/);
  assert.match(job, /BROWSER_FIXTURE_OUTPUT=\$root\/output/);
  for (const entry of [
    'CARGO_PROFILE_DEV_DEBUG: "0"',
    'CARGO_PROFILE_TEST_DEBUG: "0"',
    'CARGO_PROFILE_DEV_STRIP: "false"',
    'CARGO_PROFILE_TEST_STRIP: "false"',
    'CARGO_PROFILE_DEV_BUILD_OVERRIDE_DEBUG: "0"',
    'CARGO_PROFILE_TEST_BUILD_OVERRIDE_DEBUG: "0"',
    'CARGO_PROFILE_DEV_BUILD_OVERRIDE_STRIP: "none"',
    'CARGO_PROFILE_TEST_BUILD_OVERRIDE_STRIP: "none"',
  ]) assert.ok(job.includes(entry), entry);
  for (const key of [
    "cargoProfileDevDebug",
    "cargoProfileTestDebug",
    "cargoProfileDevStrip",
    "cargoProfileTestStrip",
    "cargoProfileDevBuildOverrideDebug",
    "cargoProfileTestBuildOverrideDebug",
    "cargoProfileDevBuildOverrideStrip",
    "cargoProfileTestBuildOverrideStrip",
  ]) assert.match(job, new RegExp(`"${key}": os\\.environ`));
  assert.match(job, /cargo test --locked -p sceneworks-rust-api --lib --no-run --message-format=json/);
  assert.match(job, /expected one sceneworks_rust_api libtest executable/);
  assert.match(job, /tests::browser_fixture::serve_owned_manual_browser_fixture/);
  assert.match(job, /artifact source must be the exact clean workflow SHA/);
  assert.match(job, /cargo-artifacts\.jsonl/);
  assert.match(job, /producer-contract-node-version\.txt/);
  assert.match(job, /producer-contract-tests\.txt/);
  assert.match(job, /producerContractCommand/);
  assert.match(job, /producerContractNodeVersion/);
  assert.match(job, /PMETAL_METALLIB_PATH/);
  assert.match(job, /Exact prebuilt unavailable; compiling the pinned MLX source/);
  assert.match(job, /pmetal-mlx-sys-\*\/out\/build\/lib\/mlx\.metallib/);
  assert.match(job, /build-companion\.json/);
  assert.match(job, /runtimeRequirementValidated/);
  assert.doesNotMatch(job, /metallibLaunchEnv/);
  const upload = workflowStep(job, "Upload complete browser fixture artifact");
  assert.match(upload, /uses: actions\/upload-artifact@[0-9a-f]{40}\b/);
  assert.match(upload, /name: rust-api-browser-libtest-\$\{\{ github\.sha \}\}-\$\{\{ github\.run_id \}\}-\$\{\{ github\.run_attempt \}\}/);
  assert.match(upload, /path: \$\{\{ env\.BROWSER_FIXTURE_OUTPUT \}\}/);
  assert.match(upload, /if-no-files-found: error/);

  assert.match(
    workflow,
    /options: \[legacy, facts-and-projections, consumer-assertions, browser-fixture-artifact, nax-kernel-guard\]/,
  );
});

test("imported NVFP4 model proof is explicitly manual at both reachable endpoints", async () => {
  const ordinary = await source(".github/workflows/windows-candle.yml");
  const standalone = await source(".github/workflows/imported-nvfp4-validation.yml");
  const { names, defaults } = dispatchInputs(ordinary);
  assert.ok(names.includes("run_imported_nvfp4_proof") && names.length <= 25);
  assert.equal(defaults.run_imported_nvfp4_proof, "false");
  const events = standalone.slice(standalone.indexOf("\non:\n") + 1, standalone.indexOf("\npermissions:"));
  assert.deepEqual([...events.matchAll(/^ {2}([\w-]+):/gm)].map((match) => match[1]), ["workflow_dispatch"]);
  assert.deepEqual([...events.matchAll(/^ {6}([\w-]+):$/gm)].map((match) => match[1]), ["format", "cache_backend", "mac_runner"]);
  assert.match(events, /^ {8}default: nvfp4$/m);
  assert.match(events, /options: \[nvfp4, fp8, convrot, all, sdxl-fp8-reference, quantization-cache\]/);
  assert.doesNotMatch(events, /pull_request|push|schedule|workflow_call/);
  const bridge = workflowJob(ordinary, "imported-nvfp4-worker-smoke");
  const validateBridge = (job) => {
    assert.match(job, /^ {4}if: \$\{\{ github\.event_name == 'workflow_dispatch' && !inputs\.capability_facts_only && inputs\.run_imported_nvfp4_proof && !\(github\.event_name == 'workflow_dispatch' && inputs\.quant_kernel_only\) && !inputs\.run_moss_native_validation \}\}$/m);
    assert.doesNotMatch(job, /github\.event_name == 'push'|github\.event\.pull_request/);
  };
  validateBridge(bridge);
  assert.throws(() => validateBridge(bridge.replace("github.event_name == 'workflow_dispatch'", "github.event_name == 'push'")));
  const standaloneJob = workflowJob(standalone, "imported-checkpoint-worker-smoke");
  for (const job of [bridge, standaloneJob]) {
    assert.doesNotMatch(job, /^ {4}needs:/m);
    assert.match(job, /^ {6}group: imported-nvfp4-proof-\$\{\{ github\.run_id \}\}-\$\{\{ github\.run_attempt \}\}$/m);
    assert.match(job, /^ {6}cancel-in-progress: false$/m);
    assert.match(job, /^ {4}runs-on: \[self-hosted, Windows, X64, cuda, real-weights\]$/m);
    assert.match(job, /^ {6}HF_HUB_CACHE: 'E:\\huggingface\\hub'$/m);
    assert.match(job, /SCENEWORKS_(?:IMPORTED_)?NVFP4_CHECKPOINT: 'E:\\huggingface\\hub\\models--Comfy-Org--Krea-2\\snapshots\\952f49d49653cb42e7d6cf7cbfad74738073ec7d\\diffusion_models\\krea2_turbo_nvfp4\.safetensors'/);
    // CI_IMPACT: source-only scope checks; runner context is valid in steps, not job env.
    assert.doesNotMatch(job.slice(0, job.indexOf("    steps:")), /\$\{\{ runner\./);
    assert.doesNotMatch(job, /cargo (?:test|run).*imported_nvfp4_worker_gpu_smoke|continue-on-error:/);
  }
  assert.match(bridge, /python -I scripts\/ci\/imported-nvfp4-cuda-guard\.py/);
  const execute = workflowStep(bridge, "Run the imported NVFP4 worker smoke");
  for (const [name, directory] of [["OUTPUT", "proof"], ["RESOURCE", "resource"]]) {
    assert.ok(execute.includes(`MODEL_PROOF_${name}_DIR: '\${{ runner.temp }}\\imported-nvfp4-${directory}-\${{ github.run_id }}-\${{ github.run_attempt }}'`));
  }
  const upload = workflowStep(bridge, "Upload only bounded owned model-validation evidence");
  assert.ok(upload.includes("path: ${{ runner.temp }}\\imported-nvfp4-proof-${{ github.run_id }}-${{ github.run_attempt }}/artifact"));
  for (const actor of ["imported-shared-format", "imported-shared-format-h3"]) {
    assert.match(standaloneJob, new RegExp(`python -I scripts/ci/windows_cuda_execution\\.py --actor ${actor} --budget-minutes (?:120|150) --physical-indices 0 --require-physical-index 0 --min-free-mib 49152 -- node scripts/ci/${actor}-proof\\.mjs`));
  }
  const nativeUpload = workflowStep(standaloneJob, "Retain bounded generated outputs, receipts and physical resource evidence");
  assert.ok(nativeUpload.includes("${{ env.MODEL_PROOF_OUTPUT_DIR }}"));
  assert.ok(nativeUpload.includes("${{ env.MODEL_PROOF_OUTPUT_DIR }}-h3/cuda.reduced.real-independent-fl2va"));
  assert.doesNotMatch(nativeUpload, /-h3\/(?:inputs|services)|target\/|huggingface\/hub/);
  const reject = workflowStep(bridge, "Refuse combined imported NVFP4 proof profiles");
  assert.match(reject, /if \(\$otherProfiles -contains 'true'\) \{ throw/);
  assert.ok(bridge.indexOf(reject) < bridge.indexOf("python -I scripts/ci/imported-nvfp4-cuda-guard.py"));
  for (const name of ["candle-worker", "yue2-terminal-cuda", "iris-worker-smoke"]) {
    assert.match(workflowJob(ordinary, name), /^ {4}if: .*!(?:\(github\.event_name == 'workflow_dispatch' && )?inputs\.run_imported_nvfp4_proof/m);
  }
});

test("ordinary scaffold CI explicitly runs the CPU-only imported NVFP4 proof policy suite", async () => {
  const scripts = JSON.parse(await source("package.json")).scripts;
  assert.equal(rootTestGroups().flat().filter((arg) => arg === "scripts/ci/imported-nvfp4-proof.test.mjs").length, 1);
  assert.doesNotMatch(scripts.check, /node scripts\/ci\/imported-nvfp4-proof\.mjs|imported-nvfp4-cuda-guard\.py/);
  assert.match(await source(".github/workflows/check.yml"), /npm run check/);
});

test("merged Supra2 manual cases retain physical CUDA ownership and facts-only exclusion", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const job = workflowJob(workflow, "supra2-worker-smoke");
  assert.equal(evaluateWorkflow(workflowExpression(job), "workflow_dispatch",
    { run_supra2_worker_smoke: true, capability_facts_only: true }), false);
  assert.match(job, /CUDA_VISIBLE_DEVICES: "1"/);
  assert.match(job, /group: windows-candle-gpu-\$\{\{ github\.run_id \}\}-\$\{\{ github\.run_attempt \}\}-supra2-worker-smoke/);
  for (const actor of ["convert", "smoke", "lifecycle", "matrix"]) {
    assert.ok(job.includes(`python -I scripts/ci/windows_cuda_execution.py --actor supra2-${actor} --budget-minutes 120 --cuda-ordinals 0 -- cmd /c scripts\\ci\\supra2-candle-real-weights\\run-one.cmd`));
  }
  assert.doesNotMatch(job, /\n\s*call scripts\\ci\\supra2-candle-real-weights\\run-one.cmd/);
});

test("fixed physical CUDA ownership guard has CPU-only mock coverage in ordinary scaffold CI", async () => {
  const python = process.platform === "win32" ? "python" : "python3";
  for (const name of ["test_imported_nvfp4_cuda_guard.py", "test_windows_cuda_execution.py"]) {
    const suite = fileURLToPath(new URL(`./ci/${name}`, import.meta.url));
    const { stdout, stderr } = await promisify(execFile)(python, ["-I", suite], { maxBuffer: 1024 * 1024 });
    assert.match(stdout + stderr, /Ran [1-9][0-9]* tests/);
    assert.match(stdout + stderr, /\bOK\b/);
    assert.doesNotMatch(stdout + stderr, /skipped=/);
  }
});

test("ordinary CUDA tests retain the full suite while the unchanged kernel is dispatch-only", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const step = workflowStep(workflowJob(workflow, "candle-worker"), "Test the candle GPU worker (backend-candle)");
  assert.match(step, /cargo test -p sceneworks-worker --features backend-candle --no-run/);
  assert.match(step, /^\s+node scripts\/unit-hf-sandbox\.mjs -- cargo test -p sceneworks-worker --features backend-candle\s*$/m);
  assert.doesNotMatch(step, /SCENEWORKS_CUDA_KERNEL_REQUIRED|windows_cuda_execution|--skip|--lib|--test /);
  const kernel = await source("crates/sceneworks-worker/tests/cuda_quant_smoke.rs");
  assert.match(kernel, /#\[test\]\n#\[ignore = "inference kernel; run the windows-candle quant_kernel_only dispatch"\]\nfn cuda_qmatmul_matches_cpu/);
  assert.match(kernel, /SCENEWORKS_CUDA_KERNEL_REQUIRED/);
  assert.ok(kernel.indexOf("required CUDA kernel validation") < kernel.indexOf("SKIP cuda_qmatmul_matches_cpu"));
  assert.doesNotMatch(kernel, /MODEL_INFERENCE_BODY_COMPLETED|MODEL_INFERENCE_DEVICE/);
  const manual = workflowJob(workflow, "quant-kernel");
  assert.match(manual, /if: \$\{\{ github\.event_name == 'workflow_dispatch' && inputs\.quant_kernel_only && !inputs\.run_moss_native_validation \}\}/);
  assert.match(manual, /runs-on: \[self-hosted, Windows, X64, cuda\]/);
  assert.match(manual, /cancel-in-progress: false/);
  assert.match(manual, /cargo test --locked -p sceneworks-worker --features backend-candle --test cuda_quant_smoke --no-run/);
  assert.match(manual, /python -I scripts\/ci\/cuda_quant_kernel_validation\.py --physical-index %KERNEL_PHYSICAL_INDEX%/);
  assert.ok(manual.indexOf("--check-dispatch") < manual.indexOf("uses: ./.github/actions/prepare-rust-runner"));
  const kernelStep = workflowStep(manual, "Compile then run exactly the ignored quant kernel");
  assert.match(kernelStep, /shell: cmd/);
  assert.match(kernelStep, /call "C:\\Program Files \(x86\)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64\.bat"/);
  assert.match(kernelStep, /set NVCC_CCBIN=%VCToolsInstallDir%bin\\Hostx64\\x64/);
  assert.ok(kernelStep.indexOf("--no-run") < kernelStep.indexOf("python -I scripts/ci/cuda_quant_kernel_validation.py"));
  for (const name of ["candle-worker", "imported-nvfp4-worker-smoke", "yue2-terminal-cuda", "iris-worker-smoke", "supra2-worker-smoke"]) {
    const route = workflowExpression(workflowJob(workflow, name));
    assert.equal(evaluateWorkflow(route, "workflow_dispatch", { quant_kernel_only: true,
      run_yue2_terminal_cuda: true, run_imported_nvfp4_proof: true, run_iris_worker_smoke: true,
      run_supra2_worker_smoke: true }), false, name);
  }
  const helper = await source("scripts/ci/cuda_quant_kernel_validation.py");
  assert.doesNotMatch(helper, /claim_uuids|prepared_components|sample_baseline|guard\.idle|PUBLIC/);
});

// One job's text: from its header to the next top-level job header (or the end of the file), so a
// job added after it is never read as part of it.
function jobBlock(workflow, at) {
  const rest = workflow.slice(at + 1);
  const next = rest.search(/\n  [A-Za-z0-9_-]+:\n/);
  return workflow.slice(at, next === -1 ? undefined : at + 1 + next + 1);
}

test("Windows Candle and manual NVFP4 jobs keep their physical GPU choices explicit", async () => {
  const candle = await source(".github/workflows/windows-candle.yml");
  const worker = jobBlock(candle, candle.indexOf("  candle-worker:\n"));
  const imported = jobBlock(candle, candle.indexOf("  imported-nvfp4-worker-smoke:\n"));
  assert.match(worker, /^ {6}CUDA_DEVICE_ORDER: PCI_BUS_ID$/m);
  const route = workflowExpression(worker, "CUDA_VISIBLE_DEVICES");
  for (const [event, expected] of [["pull_request", "1"], ["push", "1"], ["workflow_dispatch", "0"]]) {
    assert.equal(evaluateWorkflow(route, event), expected, event);
    assert.equal(evaluateWorkflow(route, event, { capability_facts_only: false }), expected, event);
  }
  assert.equal(evaluateWorkflow(route, "workflow_dispatch", { run_imported_nvfp4_proof: true }), "1");
  assert.match(imported, /^ {6}CUDA_DEVICE_ORDER: PCI_BUS_ID$/m);
  assert.match(imported, /^ {6}CUDA_VISIBLE_DEVICES: "1"$/m);

  const desktop = await source(".github/workflows/desktop-windows.yml");
  const pack = jobBlock(desktop, desktop.indexOf("  package-windows:\n"));
  const select = stepBody(pack, "Select physical GPU 1 for main-push packaging");
  const selectEvent = select.match(/if: \$\{\{ github\.event_name == '([^']+)' \}\}/)?.[1];
  assert.equal(selectEvent, "push");
  assert.match(select, /Add-Content -Path \$env:GITHUB_ENV -Value 'CUDA_DEVICE_ORDER=PCI_BUS_ID'/);
  assert.match(select, /Add-Content -Path \$env:GITHUB_ENV -Value 'CUDA_VISIBLE_DEVICES=1'/);
  assert.ok(pack.indexOf("Select physical GPU 1 for main-push packaging") <
            pack.indexOf("uses: ./.github/actions/prepare-rust-runner"));
  assert.equal("push" === selectEvent, true, "main push runs the selection step");
  assert.equal("workflow_dispatch" === selectEvent, false, "manual packaging retains its prior environment");
  for (const [name, job] of [["candle-worker", worker], ["imported", imported], ["package", pack]]) {
    assert.doesNotMatch(job, /^\s+CUDA_VISIBLE_DEVICES:\s*["']?0["']?\s*$/m, name);
    assert.doesNotMatch(job, /--gpu-id[= ]0\b/, name);
  }
});

// SC-23002: the YuE2 terminal CUDA evidence job. Dispatch-only, one real-weights card shared with the
// other GPU-measuring jobs, the release app built with backend-candle, the acceptance driver and the
// profile campaign by default, receipts uploaded before the verdict -- and never the CC BY-NC audio.
test("windows-candle runs the YuE2 terminal acceptance and profile only on dispatch, on the real-weights card", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const { names, defaults } = dispatchInputs(workflow);
  assert.ok(names.includes("run_yue2_terminal_cuda") && names.includes("inference_revision") && names.includes("yue2_acceptance_only") && names.includes("yue2_fp8_profile_only"));
  assert.equal(defaults.run_yue2_terminal_cuda, "false");
  assert.equal(defaults.yue2_acceptance_only, "false");
  assert.equal(defaults.yue2_fp8_profile_only, "false");
  const at = workflow.indexOf("  yue2-terminal-cuda:\n");
  assert.ok(at >= 0, "windows-candle.yml must keep the YuE2 terminal job");
  const job = jobBlock(workflow, at);
  assert.match(job, /^ {4}if: \$\{\{ github\.event_name == 'workflow_dispatch' && inputs\.run_yue2_terminal_cuda && !inputs\.capability_facts_only && !inputs\.run_imported_nvfp4_proof && !\(github\.event_name == 'workflow_dispatch' && inputs\.quant_kernel_only\) && !inputs\.run_moss_native_validation \}\}$/m);
  assert.match(job, /^ {6}group: windows-candle-gpu-\$\{\{ github\.run_id \}\}-\$\{\{ github\.run_attempt \}\}-yue2-terminal-cuda$/m);
  assert.match(job, /^ {6}cancel-in-progress: false$/m);
  assert.match(job, /^ {4}runs-on: \[self-hosted, Windows, X64, cuda, real-weights\]$/m);
  // A fresh per-run Hugging Face home: the shared runner hub is never cold-install evidence, so no
  // line of code in this job names it or pins HF_HUB_CACHE.
  const jobCode = job.split("\n").filter((line) => !/^\s*#/.test(line)).join("\n");
  assert.doesNotMatch(jobCode, /huggingface\\hub/);
  assert.doesNotMatch(jobCode, /HF_HUB_CACHE: /);
  // The ordinary lane stands down for this dispatch: it would share the measured GPU.
  const candleWorker = jobBlock(workflow, workflow.indexOf("  candle-worker:\n"));
  assert.match(candleWorker, /^ {4}if: .*!\(github\.event_name == 'workflow_dispatch' && inputs\.run_yue2_terminal_cuda && !inputs\.capability_facts_only\)/m);
  const ordinaryDispatchGuard = stepBody(candleWorker, "Refuse combined manual measurement profiles");
  assert.match(ordinaryDispatchGuard, /YUE2_ACCEPTANCE_ONLY: \$\{\{ inputs\.yue2_acceptance_only \}\}/);
  assert.match(ordinaryDispatchGuard, /RUN_YUE2_TERMINAL_CUDA: \$\{\{ inputs\.run_yue2_terminal_cuda \}\}/);
  assert.match(ordinaryDispatchGuard, /if \(\$env:YUE2_ACCEPTANCE_ONLY -eq 'true' -and \$env:RUN_YUE2_TERMINAL_CUDA -ne 'true'\) \{/);
  assert.match(ordinaryDispatchGuard, /throw 'yue2_acceptance_only requires run_yue2_terminal_cuda=true'/);
  assert.match(ordinaryDispatchGuard, /throw 'yue2_fp8_profile_only requires run_yue2_terminal_cuda=true'/);
  assert.match(ordinaryDispatchGuard, /yue2_fp8_profile_only and yue2_acceptance_only are mutually exclusive/);

  const step = (name) => {
    const start = job.indexOf(`      - name: ${name}\n`);
    assert.ok(start >= 0, `the YuE2 terminal job must keep a step named ${name}`);
    const next = job.indexOf("\n      - ", start + 1);
    return job.slice(start, next === -1 ? undefined : next);
  };
  const validate = step("Validate the YuE2 terminal dispatch");
  assert.match(validate, /throw 'the YuE2 terminal profile cannot share a dispatch with another measurement flag'/);
  assert.match(validate, /inference_revision must equal the Cargo\.toml inference pin/);
  assert.match(validate, /YuE2 acceptance-only and FP8-profile-only cannot share a dispatch/);
  assert.match(step("Disable unstable sccache wrapper for the YuE2 terminal build"), /Add-Content -Path \$env:GITHUB_ENV -Value 'RUSTC_WRAPPER='/);
  const inference = step("Check out the exact YuE2 terminal inference source");
  assert.match(inference, /if: \$\{\{ !inputs\.yue2_acceptance_only \}\}/);
  assert.match(inference, /repository: SceneWorks\/inference/);
  assert.match(inference, /ref: \$\{\{ inputs\.inference_revision \}\}/);
  assert.match(inference, /persist-credentials: false/);
  const vcvars = /call "C:\\Program Files \(x86\)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64\.bat"\n {10}set NVCC_CCBIN=%VCToolsInstallDir%bin\\Hostx64\\x64/;
  const build = step("Build the release API with backend-candle");
  assert.match(build, vcvars);
  assert.match(build, /cargo build --release --locked -p sceneworks-rust-api --features backend-candle/);
  const acceptance = step("Run the YuE2 terminal acceptance matrix (CUDA)");
  assert.match(acceptance, /if: \$\{\{ !inputs\.yue2_fp8_profile_only \}\}/);
  assert.match(acceptance, vcvars);
  assert.match(acceptance, /node scripts\\yue2-acceptance\.mjs --platform cuda .*--data-dir "%YUE2_TERMINAL_STATE%\\app-data" --hf-home "%YUE2_TERMINAL_STATE%\\hf-home" --api-bin target\\release\\sceneworks-rust-api\.exe/);
  const profile = step("Run the YuE2 memory profile campaign (CUDA)");
  assert.match(profile, /if: \$\{\{ !inputs\.yue2_acceptance_only && !inputs\.yue2_fp8_profile_only \}\}/);
  assert.match(profile, vcvars);
  // The profile resolves the acceptance run's installed weights from the same per-run HF home.
  assert.match(profile, /set HF_HUB_CACHE=\n {10}set HUGGINGFACE_HUB_CACHE=\n {10}set HF_HOME=%YUE2_TERMINAL_STATE%\\hf-home\n/);
  assert.match(profile, /node scripts\\yue2-memory-profile\.mjs run --backend cuda .*--inference-repo "%GITHUB_WORKSPACE%\\\.terminal\\inference" --data-dir "%YUE2_TERMINAL_STATE%\\app-data"/);
  const fp8Install = step("Install YuE2 for the single FP8 profile case (not acceptance)");
  assert.match(fp8Install, /if: \$\{\{ inputs\.yue2_fp8_profile_only \}\}/);
  assert.match(fp8Install, /--profile-install-only .*--data-dir "%YUE2_TERMINAL_STATE%\\app-data"/);
  const fp8Profile = step("Capture only the experimental FP8 CUDA profile case");
  assert.match(fp8Profile, /steps\.yue2_fp8_install\.outcome == 'success'/);
  assert.match(fp8Profile, /node scripts\\yue2-memory-profile\.mjs capture --case yue2:bf16:cuda:experimental-fp8-ar/);
  const fp8Verify = step("Verify the single FP8 profile record");
  assert.match(fp8Verify, /outcome\.status -ne 'completed'/);
  assert.match(fp8Verify, /request\.arMode -ne 'experimentalFp8'/);
  assert.match(fp8Verify, /outcome\.engineQuantization -ne 'fp8'/);
  assert.match(fp8Verify, /weights\.hostBytes -lt 2147483648/);
  assert.match(fp8Verify, /node scripts\\yue2-memory-profile\.mjs check \$recordPath/);
  assert.match(job, /^ {6}YUE2_TERMINAL_STATE: 'E:\\/m);
  // Receipts only: the app state (which holds the audio) is never an upload path, and audio is excluded.
  const upload = step("Upload the YuE2 terminal records and receipts (no audio)");
  assert.match(upload, /if: \$\{\{ always\(\) \}\}/);
  assert.match(upload, /name: sc-23002-yue2-cuda\$\{\{ inputs\.yue2_acceptance_only && '-acceptance-only' \|\| inputs\.yue2_fp8_profile_only && '-fp8-profile-only' \|\| '' \}\}/);
  assert.match(upload, /!\*\*\/\*\.wav/);
  assert.doesNotMatch(upload, /YUE2_TERMINAL_STATE|app-data|E:\\/);
  // The verdict follows receipt upload. The standard run requires both harnesses; an
  // acceptance-only rerun explicitly reports that it has no new profile verdict.
  const verdict = step("Enforce the YuE2 terminal verdict after receipt upload");
  assert.ok(job.indexOf("Upload the YuE2 terminal records") < job.indexOf("Enforce the YuE2 terminal verdict"));
  assert.match(verdict, /steps\.yue2_acceptance\.outcome/);
  assert.match(verdict, /steps\.yue2_profile\.outcome/);
  assert.match(verdict, /YUE2_ACCEPTANCE_ONLY: \$\{\{ inputs\.yue2_acceptance_only \}\}/);
  assert.match(verdict, /YUE2_FP8_PROFILE_ONLY: \$\{\{ inputs\.yue2_fp8_profile_only \}\}/);
  assert.match(verdict, /FP8_INSTALL_OUTCOME: \$\{\{ steps\.yue2_fp8_install\.outcome \}\}/);
  assert.match(verdict, /FP8_PROFILE_OUTCOME: \$\{\{ steps\.yue2_fp8_profile\.outcome \}\}/);
  assert.match(verdict, /FP8_VERIFY_OUTCOME: \$\{\{ steps\.yue2_fp8_verify\.outcome \}\}/);
  assert.match(verdict, /Installation preparation is explicitly incomplete as acceptance/);
  assert.match(verdict, /memory profile was intentionally skipped; use separately retained profile evidence/);
  assert.match(verdict, /if \(\$env:ACCEPTANCE_OUTCOME -ne 'success' -or \(\$env:YUE2_ACCEPTANCE_ONLY -ne 'true' -and \$env:PROFILE_OUTCOME -ne 'success'\)\) \{/);
  assert.match(verdict, /throw "YuE2 terminal evidence failed after upload/);
});

test("windows-candle provisioning can never degrade into a whole-repo fetch", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  // MiniMaxAI/MiniMax-H3 is ~498 GB because FL2VA/ and Ref2VA/ re-package the same components;
  // the set sc-18677 provisions is 144.051 GB. snapshot_download treats allow_patterns=[] as
  // "everything", so an empty list is a 354.424 GB accident on a box that shares its disk with
  // CI -- FL2VA/ and Ref2VA/ alone are 288.102 GB of it. Both the
  // validation step and the Python body must refuse it.
  assert.match(
    workflow,
    /throw 'provision_patterns must name at least one allow-pattern; an empty list would fetch the whole repository'/,
  );
  assert.match(workflow, /raise SystemExit\("provision_patterns resolved to an empty allow-list"\)/);
  assert.match(workflow, /allow_patterns=patterns,/);

  // A non-zero pip/python exit must fail the step: `@'...'@ | python -` does not propagate.
  assert.match(workflow, /if \(\$LASTEXITCODE -ne 0\) \{ throw "snapshot provisioning failed with exit code \$LASTEXITCODE" \}/);

  assert.match(
    workflow,
    /if \(\$LASTEXITCODE -ne 0\) \{ throw "installing huggingface_hub failed with exit code \$LASTEXITCODE" \}/,
  );

  // With provision_subdir empty the snapshot directory exists as soon as ANY file lands, so
  // existence alone is not proof. Every declared component's literal prefix must be present.
  //
  // Pin the LOOP BODY, not just the throw string: replacing the `if (-not $head) { continue }`
  // guard with an unconditional `continue` makes the assertion vacuous while leaving the error
  // message -- and every other assertion in this file -- untouched.
  const resolve = stepBody(workflow, "Resolve exact snapshot");
  // Pin the THROW, not the message. Every other assertion here survives `throw` ->
  // `Write-Warning`: the head computation, the guard, the Join-Path, the Test-Path and the string
  // all still match, while "fails loudly if absent" quietly becomes a log line.
  //
  // All THREE of the resolve step's assertions need that treatment, not just the component one.
  // The existence check and the canonical-suffix check are pinned elsewhere in this file as
  // EXPRESSIONS (`Test-Path -LiteralPath $root -PathType Container`, `$root.EndsWith(...)`), which
  // a `throw` -> `Write-Warning` downgrade leaves untouched. The suffix one is the dangerous case:
  // downgraded, a snapshot whose canonical path does not match the requested repo+revision is
  // accepted and exported as SCENEWORKS_PROVISIONED_ROOT / SCENEWORKS_KREA_ROOT, so a five-rung
  // capture or a per-tier VRAM measurement silently runs against the WRONG weights.
  assert.match(resolve, /throw "the exact snapshot is not available on this runner/);
  assert.match(resolve, /throw "the resolved root does not match the requested repository/);
  assert.match(resolve, /throw "provisioned snapshot is missing declared components under/);
  assert.match(resolve, /\$head = \(\$pattern -split '\[\\\*\\\?\\\[\]'\)\[0\]/);
  assert.match(resolve, /if \(-not \$head\) \{ continue \}/);
  assert.match(resolve, /foreach \(\$pattern in \(\$env:PROVISION_PATTERNS -split/);
  assert.match(resolve, /\$component = Join-Path \$snapshotRoot \$head\.Replace\('\/', '\\'\)/);
  assert.match(resolve, /if \(-not \(Test-Path -LiteralPath \$component\)\) \{ \$missing \+= \$head \}/);
  // Without Resolve-Path the EndsWith below compares the raw Join-Path output against the suffix
  // it was just built from -- a tautology -- and nothing normalizes a traversal before it.
  assert.match(resolve, /\$root = \(Resolve-Path -LiteralPath \$root\)\.Path/);
});

// sc-18677: provisioning must stay anonymous. This box sets HF_HOME=E:\huggingface, which can hold
// a credential; with an implicit token a gated repo turns a "not entitled" failure into a silent
// success on whoever's token the runner happens to carry. macos-mlx.yml pins both of these for its
// own provisioning block and this lane pinned neither.
test("windows-candle provisioning stays anonymous", async () => {
  const provision = stepBody(await source(".github/workflows/windows-candle.yml"), "Provision exact snapshot");
  assert.match(provision, /HF_HUB_DISABLE_IMPLICIT_TOKEN: "1"/);
  assert.match(provision, /^\s+token=False,$/m);
});

// sc-18677 section 8.1, generalized. GitHub substitutes an input's `default` for any empty dispatch
// value, so a non-empty default makes "the absence of this thing" INEXPRESSIBLE unless the step
// body understands a sentinel. That cost run 31509409586. Any future provision_* input with a
// non-empty default has to make the same decision consciously.
test("every OPTIONAL provision_* input with a non-empty default has a sentinel", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const { names, defaults } = dispatchInputs(workflow);
  const validate = stepBody(workflow, "Validate dispatch inputs");
  const params = stepBody(workflow, "Resolve snapshot provisioning parameters");

  let checked = 0;
  for (const name of names.filter((n) => n.startsWith("provision_"))) {
    const def = defaults[name];
    if (def === undefined || def === "" || def === "false") continue;
    // "Optional" is derived, not listed: the validation step wraps an optional input's checks in
    // `if ($env:NAME)`. A required input (provision_repository, provision_patterns) is checked
    // unconditionally, and "unset" is not a state it can meaningfully have.
    const env = name.toUpperCase();
    const optional = new RegExp(`if \\(\\$env:${env}(_INPUT)?\\) \\{`).test(validate);
    if (!optional) continue;
    checked += 1;
    assert.match(
      params,
      new RegExp(`\\$env:${env}(_INPUT)? -ne '\\.'`),
      `${name} is optional and defaults to ${JSON.stringify(def)}, so an empty dispatch value ` +
        "cannot unset it; the params step must honor a '.' sentinel or the default must be empty",
    );
  }
  assert.ok(checked > 0, "this guard must actually examine an input, or it is vacuous");
});

// sc-18677: the containment checks around the two operator inputs that reach the filesystem.
// `provision_subdir` is joined onto the cache path; each `provision_patterns` entry's literal
// head is joined onto the snapshot root by the component-presence assertion above. Both are
// validated on the SAME condition as the steps that consume them, not on provision_snapshot
// alone -- a five-rung-only dispatch consumes both just the same.
test("windows-candle validates every provisioning input that reaches a path", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  assert.match(
    workflow,
    /if \(\$env:PROVISION_SNAPSHOT -eq 'true' -or \$env:RUN_FIVE_RUNG_REFERENCE -eq 'true'\) \{/,
    "provisioning-input validation must cover the five-rung-only path that also consumes them",
  );
  assert.match(workflow, /throw 'provision_subdir must not traverse out of the snapshot'/);
  // The root sentinel. GitHub substitutes an input's `default` for any empty dispatch value, so
  // `-f provision_subdir=` resolves to `q4`, not to "no subdir" (proved by run 31509409586).
  // The default must stay `q4` to keep a Krea dispatch identical, so without '.' a
  // root-resolved model like MiniMax-H3 cannot be expressed at all.
  assert.match(
    workflow,
    /if \(\$env:PROVISION_SUBDIR -and \$env:PROVISION_SUBDIR -ne '\.'\) \{/,
    "'.' must mean the snapshot root; an empty input cannot override a non-empty default",
  );
  assert.match(
    workflow,
    /description: "Tier\/subdirectory under the snapshot the resolve step must prove\. Use '\.' for a model whose components sit at the snapshot ROOT/,
    "the sentinel must be documented on the input the operator actually reads",
  );
  assert.match(
    workflow,
    /throw "provision_patterns entries must not traverse out of the snapshot: \$pattern"/,
  );
  assert.match(
    workflow,
    /throw "provision_patterns entries must be relative to the snapshot root: \$pattern"/,
  );
  // Containment is decided by CANONICALIZING, not by matching path segments against '..'.
  // Segment-equality was bypassable two ways: `..*` yields head `..` while the pattern contains
  // no `..` segment, and `.. ` survives -contains yet Win32 strips the trailing space. The
  // GetFullPath probe kills the first class; the TrimEnd(' ', '.') segment check kills the
  // second, which GetFullPath does NOT normalize.
  const validate = stepBody(workflow, "Validate dispatch inputs");
  assert.match(validate, /\$head = \(\(\$pattern -split '\[\\\*\\\?\\\[\]'\)\[0\]\)\.TrimEnd\('\/'\)/);
  assert.match(validate, /if \(-not \$segment\.TrimEnd\(' ', '\.'\)\) \{/);
  // The validate step has its own loop and its own head guard, distinct from the resolve step's.
  // Pin BOTH, scoped: `foreach ($pattern in @($patterns[0]))` checks only the first of thirteen
  // H3 patterns, and `if ($true) { continue }` skips every one, while every other assertion in
  // this file keeps matching because the resolve step still spells them correctly.
  assert.match(validate, /foreach \(\$pattern in \$patterns\) \{/);
  assert.match(validate, /if \(-not \$head\) \{ continue \}/);
  // Both containment guards must stay FATAL. There are two throws with this message -- the
  // segment check and the canonical probe -- and turning either into a Write-Host leaves the
  // string present, so presence alone is not the property worth asserting.
  assert.equal(
    (validate.match(/throw "provision_patterns entries must not traverse out of the snapshot: \$pattern"/g) || []).length,
    2,
    "both the segment check and the canonical-containment probe must throw",
  );
  assert.match(
    validate,
    /\$full\.StartsWith\(\$probe \+ '\\', \[StringComparison\]::OrdinalIgnoreCase\)/,
  );
  // ...and the resolve step canonicalizes independently, so the proof does not rest on
  // validation having run.
  assert.match(
    stepBody(workflow, "Resolve exact snapshot"),
    /throw "declared component escapes the snapshot root: \$pattern"/,
  );
  // provision_cache_dir is written verbatim into $GITHUB_ENV.
  assert.match(workflow, /throw 'provision_cache_dir must be a single line'/);
  assert.match(workflow, /throw 'provision_cache_dir must be an absolute path with a drive letter'/);
  // IsPathRooted accepts `\foo` and `C:foo` -- rooted, but not absolute -- so the check would not
  // mean what its message says. PowerShell 5.1's .NET has no IsPathFullyQualified.
  assert.match(workflow, /\$env:PROVISION_CACHE_DIR_INPUT -notmatch '\^\[A-Za-z\]:\\\\'/);
});

// sc-18691: provisioning must be INDEPENDENT of the compile chain. It used to sit BELOW
// `cargo test -p sceneworks-worker --features backend-candle` with no guard, so an unrelated build
// break made landing weights on the CUDA box impossible rather than merely slow -- the fetch was
// never reached. Epic 17137 hits that concretely at sc-17149, which must land `transformer_ref`
// (+66.28 GB) onto a box whose resident set is already 144.051 GB.
//
// TWO properties, pinned by two separate tests because either alone is insufficient. ORDER without
// SKIP still drags a weights-only run red on an unrelated break and still burns the lane's ~24m of
// box time; SKIP without ORDER leaves a five-rung dispatch's provisioning downstream of the compile
// chain. Both are DERIVED from the workflow's own cargo invocations rather than from a hand-written
// step order, so a NEW compile step added above provisioning, or added unguarded, goes red.

const PROVISIONING_STEPS = [
  "Validate dispatch inputs",
  "Resolve snapshot provisioning parameters",
  "Validate runner Python for snapshot provisioning",
  "Provision exact snapshot",
  "Resolve exact snapshot",
];

const COMPILE_CHAIN_STEPS = [
  "Fetch the pinned inference release",
  "Test the candle GPU worker (backend-candle)",
  "Check the candle sidecar builds (rust-api, backend-candle)",
  "Check and test the candle memory adapter (lib + memory-candle-adapter)",
  "Clippy (candle worker)",
  "Verify capabilities.candle.json content against a fresh dump",
];

// The ORDERED view of the job's steps. `stepBody()` above finds one step by name; this keeps
// position, and keeps the `uses:`-only steps (checkout, prepare-rust-runner) that have no name at
// all and so are invisible to `stepBody`.
function unwrapCudaCargoCommands(text) {
  // Preserve the underlying compiled/tested graph behind the one known resource
  // boundary. Never treat an echo, arbitrary wrapper, or quoted prose as Cargo.
  return text.replace(/^(\s*(?:run: )?)python -I scripts\/ci\/windows_cuda_execution\.py [^\n]*? -- (?=cargo\s)/gm, "$1");
}

test("CUDA execution boundaries cannot hide Cargo test coverage or widen quoted prose", () => {
  const command = "          python -I scripts/ci/windows_cuda_execution.py --actor worker-tests --budget-minutes 60 --cuda-ordinals 0 -- cargo test -p sceneworks-worker --features backend-candle";
  assert.equal(unwrapCudaCargoCommands(command).trim(), "cargo test -p sceneworks-worker --features backend-candle");
  const prose = `          echo '${command.trim()}'`;
  assert.equal(unwrapCudaCargoCommands(prose), prose);
});

function jobSteps(workflow) {
  const start = workflow.indexOf("\n    steps:\n");
  assert.ok(start >= 0, "windows-candle.yml must keep a steps: block");
  const body = workflow.slice(start);
  const steps = [];
  const marker = "\n      - ";
  for (let at = body.indexOf(marker); at !== -1; ) {
    const next = body.indexOf(marker, at + 1);
    const chunk = body.slice(at, next === -1 ? undefined : next);
    const named = chunk.match(/^\n      - name: (.*)$/m);
    const used = chunk.match(/^\n      - uses: (.*)$/m);
    steps.push({
      name: named ? named[1] : `uses:${used ? used[1].trim() : "?"}`,
      body: chunk,
      // A cargo COMMAND, line-initial, so an `echo`ed fix-it message that merely QUOTES
      // `cargo run -p sceneworks-worker` (the restamp step has one) counts as the prose it is.
      cargo: unwrapCudaCargoCommands(chunk).split("\n").some((line) => /^\s+(run: )?(?:node scripts\/unit-hf-sandbox\.mjs -- )?cargo\s/.test(line)),
    });
    at = next;
  }
  return steps;
}

// A step's body with comment lines removed. Both YAML and PowerShell comment with a leading `#`,
// and the counts below must not be movable by editing prose -- in either direction. This file's own
// header comments narrate `throw` and `continue-on-error` as history.
function stepCode(workflow, name) {
  return stepBody(workflow, name)
    .split("\n")
    .filter((line) => !/^\s*#/.test(line))
    .join("\n");
}

test("windows-candle provisions before it compiles anything", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const steps = jobSteps(workflow);
  const indexOf = (name) => {
    const at = steps.findIndex((step) => step.name === name);
    assert.ok(at >= 0, `windows-candle.yml must keep a step named ${name}`);
    return at;
  };

  const compiling = steps.map((step, at) => (step.cargo ? at : -1)).filter((at) => at >= 0);
  // Anti-vacuity. If the derivation stops recognising cargo steps, "provisioning comes first" is
  // trivially true and this whole test means nothing -- which is precisely how the sibling audit at
  // the bottom of this file silently emptied itself when sc-18691 changed a guard's polarity.
  assert.ok(
    compiling.length >= COMPILE_CHAIN_STEPS.length,
    `expected at least ${COMPILE_CHAIN_STEPS.length} cargo steps, derived ${compiling.length}`,
  );
  for (const name of COMPILE_CHAIN_STEPS) {
    assert.ok(steps[indexOf(name)].cargo, `${name} must still be a cargo invocation`);
  }

  const firstCompile = Math.min(...compiling);
  for (const name of PROVISIONING_STEPS) {
    assert.ok(
      indexOf(name) < firstCompile,
      `${name} must run before the first cargo step (${steps[firstCompile].name}); a build ` +
        "break must not be able to starve a weights dispatch",
    );
  }
  // Stronger than "ahead of the compile chain": ahead of the Rust setup too. prepare-rust-runner
  // fails loudly on a broken rustup, and a weights fetch has no business depending on toolchain
  // discovery -- it needs the checkout and the box's Python, nothing else.
  for (const name of PROVISIONING_STEPS) {
    assert.ok(
      indexOf(name) < indexOf("uses:./.github/actions/prepare-rust-runner"),
      `${name} must not depend on toolchain discovery either`,
    );
  }
  // ...but still after the checkout, which every one of them reads (INFERENCE_PIN lives in the
  // worktree, and an unchecked-out repo has no workflow to run).
  assert.ok(
    steps[0].name.startsWith("uses:actions/checkout@"),
    "the checkout must remain the job's first step",
  );
});

test("a weights-only dispatch skips the entire compile chain, pinned per step", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const candleWorker = workflow.slice(
    workflow.indexOf("  candle-worker:"),
    workflow.indexOf("  imported-nvfp4-worker-smoke:"),
  );

  // The WHOLE expression. A weights-only dispatch is `provision_snapshot` true AND
  // `run_five_rung_reference` false; every other shape must still compile. Half of this is not a
  // weaker version of it -- dropping `&& !inputs.run_five_rung_reference` would strip the compile
  // chain off Krea's five-rung capture too, which this story's scope guard forbids, and dropping
  // `github.event_name == 'workflow_dispatch'` would strip it off every PR and push.
  const skip =
    /^        if: \$\{\{ !\(github\.event_name == 'workflow_dispatch' && inputs\.provision_snapshot && !inputs\.run_five_rung_reference\) \}\}$/m;

  const selector = stepBody(workflow, "Isolate Cargo dependency checkout");
  const cacheOnly = workflowExpression(selector, "FLASH_ATTN_CACHE_ONLY");
  for (const [event, inputs, expected] of [
    ["pull_request", {}, false], ["workflow_dispatch", {}, false],
    ["workflow_dispatch", { provision_snapshot: true }, true],
    ["workflow_dispatch", { provision_snapshot: true, run_five_rung_reference: true }, false],
  ]) {
    assert.equal(Boolean(evaluateWorkflow(cacheOnly, event, inputs)), expected,
      `FlashAttention cache-only selection for ${event}: ${JSON.stringify(inputs)}`);
  }
  assert.match(selector, /if \(\$env:FLASH_ATTN_CACHE_ONLY -eq 'true'\) \{\s+node scripts\/prepare-windows-flash-prebuilt\.mjs --cache-only/);
  assert.match(selector, /\} else \{\s+node scripts\/prepare-windows-flash-prebuilt\.mjs\s+\}/);

  // SCOPED PER STEP. The expression is byte-identical on all six steps, so one file-wide
  // `assert.match` is satisfied by any single survivor and a narrowing mutation on the other five
  // stays green. That is not hypothetical -- it is trap 1 from sc-18677's third review round, which
  // found three such mutations green against this same file.
  for (const name of COMPILE_CHAIN_STEPS) {
    assert.match(stepBody(workflow, name), skip, `${name} must carry the weights-only skip guard`);
  }

  // Derived backstop, so a NEW compile step cannot appear without a decision: every cargo step is
  // either skipped for a weights-only dispatch, or gated on the five-rung capture or the LTX Eros
  // acceptance capture (SC-18902) -- neither of which is a weights-only dispatch, so both
  // legitimately compile what they run.
  for (const step of jobSteps(candleWorker).filter((candidate) => candidate.cargo)) {
    assert.ok(
      skip.test(step.body) ||
        /if: \$\{\{[^\n]*inputs\.(run_five_rung_reference|run_ltx_eros_acceptance)/.test(step.body),
      `${step.name} would compile on a weights-only dispatch; guard it or gate it`,
    );
  }
});

// sc-18691 AC2. Decoupling must not turn a genuine provisioning failure into a silent skip. With
// the compile chain skipped, these five steps ARE the entire verdict of a weights-only dispatch, so
// every failure mode they carry has to stay fatal.
//
// PIN THE THROW, NOT THE MESSAGE -- trap 2 from sc-18677's third review round, and it is live in
// this file right now: "Windows Krea provisioning accepts supported newer Python 3 runtimes" above
// asserts the string `Python 3.12 or newer`, which survives a `throw` -> `Write-Warning` downgrade
// completely intact. Counting `throw`s is what makes a downgrade red, and the count is taken PER
// STEP because a file-wide count is satisfied by adding a throw anywhere else.
test("every failure mode a weights-only dispatch can hit is still fatal", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");

  const throwCounts = {
    // repo-id shape, revision shape, empty allow-list, rooted pattern, the two containment guards
    // (segment shape + canonical probe), subdir shape, subdir traversal, cache-dir newline,
    // cache-dir absoluteness, and the three five-rung guards (inference_revision shape, the fixed
    // Krea repository, INFERENCE_PIN agreement).
    "Validate dispatch inputs": 13,
    // Pure derivation: it writes GITHUB_ENV and throws nothing.
    "Resolve snapshot provisioning parameters": 0,
    // A non-zero `python --version`, and a minor version below 12.
    "Validate runner Python for snapshot provisioning": 2,
    // pip install, and the heredoc'd snapshot_download -- `@'...'@ | python -` does not propagate
    // its exit code, so the explicit $LASTEXITCODE check is the only thing that fails the step.
    "Provision exact snapshot": 2,
    // Absent snapshot, canonical-suffix mismatch, escaping component, missing components. The
    // suffix one is the dangerous downgrade: warned rather than thrown, a snapshot that does NOT
    // match the requested repo+revision is exported as SCENEWORKS_PROVISIONED_ROOT and a per-tier
    // VRAM measurement silently runs against the wrong weights.
    "Resolve exact snapshot": 4,
  };
  for (const [name, expected] of Object.entries(throwCounts)) {
    assert.equal(
      (stepCode(workflow, name).match(/\bthrow /g) || []).length,
      expected,
      `${name} must keep exactly ${expected} fatal throw(s); a throw -> Write-Warning downgrade ` +
        "leaves every message assertion in this file green",
    );
  }
  // The Python body guards itself with a `raise`, which the count above cannot see.
  assert.match(
    stepCode(workflow, "Provision exact snapshot"),
    /raise SystemExit\("provision_patterns resolved to an empty allow-list"\)/,
  );

  // Decoupling by SKIPPING is safe; decoupling by SWALLOWING is not. `continue-on-error` on any of
  // these would let a weights-only dispatch report success with no weights on the box -- strictly
  // worse than the coupling this story removed, because the coupling at least failed visibly.
  for (const name of [...PROVISIONING_STEPS, ...COMPILE_CHAIN_STEPS]) {
    assert.doesNotMatch(
      stepCode(workflow, name),
      /continue-on-error|always\(\)/,
      `${name} must not degrade a failure into a warning`,
    );
  }
});

test("Windows CUDA runs the Candle adapter's platform-only unit tests", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  // NO `--bin` selector (sc-18808 review): it excludes the crate's LIB test target, and the crate
  // is outside `default-members`, so a plain `cargo test` never reaches it either. Under the old
  // selector the shared protocol guards in src/lib.rs executed in ZERO lanes on either platform.
  assert.match(workflow, /^ +node scripts\/unit-hf-sandbox\.mjs -- cargo test -p sceneworks-memory-adapter --features candle %capability_facts_test_args%$/m);
  assert.doesNotMatch(
    workflow,
    /cargo test -p sceneworks-memory-adapter --features candle --bin/,
    "a --bin selector on the TEST step drops the lib target, where the shared protocol guards live",
  );
});

test("hosted macOS bounds the complete cold native pipeline at two hours", async (t) => {
  const workflow = await source(".github/workflows/macos-mlx.yml");
  const hosted = workflowJob(workflow, "macos-checks");
  const budget = "    timeout-minutes: 120\n";
  const validate = (candidate) => {
    const job = workflowJob(candidate, "macos-checks");
    assert.match(job, /^    timeout-minutes: 120$/m, "the hosted cold-build budget stays finite and sufficient");
    assert.match(job, /^    runs-on: macos-26$/m);
    for (const command of [
      "cargo build -p sceneworks-worker",
      "cargo clippy --all-targets -- -D warnings",
      "cargo clippy -p sceneworks-memory-adapter --features mlx --all-targets -- -D warnings",
      "node scripts/unit-hf-sandbox.mjs -- cargo test -p sceneworks-memory-adapter --features mlx",
      `node scripts/unit-hf-sandbox.mjs -- ${MLX_WORKER_TESTS}`,
    ]) assert.ok(job.includes(`run: ${command}\n`), command);
    const rest = workflowJob(candidate, "macos-workspace-tests");
    assert.match(rest, /^    timeout-minutes: 120$/m, "both hosted halves keep the same finite cold-build budget");
    assert.match(rest, /^    runs-on: macos-26$/m);
    assert.ok(rest.includes(`run: node scripts/unit-hf-sandbox.mjs -- ${MLX_REST_TESTS}\n`), MLX_REST_TESTS);
  };
  validate(workflow);
  assert.equal(hosted.split(budget).length - 1, 1);
  for (const [name, replacement] of [
    ["MAC-cold-budget-90", "    timeout-minutes: 90\n"],
    ["MAC-cold-budget-missing", ""],
    ["MAC-cold-budget-platform-maximum", "    timeout-minutes: 360\n"],
  ]) await t.test(name, () => {
    const mutant = workflow.replace(hosted, hosted.replace(budget, replacement));
    assert.notEqual(mutant, workflow);
    assert.throws(() => validate(mutant));
    validate(workflow); // Restored source is GREEN; no workflow file is mutated by this test.
  });
});

// The MLX twin of the pin above (sc-18250). The adapter crate sits outside the workspace
// default-members, so the macOS lane's bare `cargo test` never compiles it; without this exact
// invocation the memory-mlx-adapter unit tests — including the sc-18104 dispatch-refusal guards —
// run in NO CI lane, and reverting those fixes merges green.
test("macOS MLX runs the MLX adapter's platform-only unit tests", async () => {
  const workflow = await source(".github/workflows/macos-mlx.yml");
  const hostedStart = workflow.indexOf("  macos-checks:");
  const hostedEnd = workflow.indexOf("  nax-worker:");
  assert.ok(hostedStart >= 0, "macos-checks job not found");
  assert.ok(hostedEnd > hostedStart, "nax-worker must follow macos-checks");
  const hosted = workflow.slice(hostedStart, hostedEnd);
  // Same no-`--bin` rule as the Candle twin above (sc-18808 review). `--bin memory-mlx-adapter`
  // silently drops the crate's lib test target; `memory-candle-adapter` still stays out on its own
  // `required-features = ["candle"]`, so omitting the selector widens coverage without widening the
  // lane's platform surface.
  assert.match(
    hosted,
    /^ {6}- name: Test the MLX memory adapter \(lib \+ memory-mlx-adapter\)\n {8}run: node scripts\/unit-hf-sandbox\.mjs -- cargo test -p sceneworks-memory-adapter --features mlx$/m,
  );
  assert.doesNotMatch(
    hosted,
    /cargo test -p sceneworks-memory-adapter --features mlx --bin/,
    "a --bin selector drops the lib target, where the shared protocol guards live",
  );
});

test("prebuilt MLX publishes the exact metallib path to GitHub env", async () => {
  const script = await source("scripts/fetch-prebuilt-mlx.sh");
  assert.match(script, /metallib_path="\$dest\/mlx\.metallib"/);
  assert.match(script, /^  echo "PMETAL_METALLIB_PATH=\$metallib_path"$/m);
  assert.match(script, /echo "PMETAL_METALLIB_PATH=\$metallib_path" >> "\$GITHUB_ENV"/);
  assert.match(
    script,
    /\[ -f "\$metallib_path" \] \|\| \{ echo "fetch-prebuilt-mlx: \$asset did not contain mlx\.metallib at \$metallib_path"/,
  );
});

// The third `--bin` guard (sc-18808 review), and the one that actually runs on a feature-targeted
// PR. The two above pin CI workflows that do NOT: windows-candle.yml has no `pull_request` trigger
// for these branches, so `check.yml`'s hosted `candle` job — which is just
// `scripts/check-candle-build.mjs` — is the ONLY candle-configured compiler a PR here reaches.
// `cargo check --bin` does not compile `#[cfg(test)]`, so under the narrow selector the crate's
// candle test module was not typechecked in any PR-reachable lane at all: a test that failed to
// compile merged green and first broke on the self-hosted `cuda` pool ~24m later.
test("the PR-reachable candle lane typechecks the memory adapter's TESTS, not just its bin", async () => {
  const script = await source("scripts/check-candle-build.mjs");
  assert.match(
    script,
    /\["check", "-p", "sceneworks-memory-adapter", "--features", "candle", "--all-targets"\]/,
  );
  assert.doesNotMatch(
    script,
    /"--bin",\s*\n?\s*"memory-candle-adapter"/,
    "`cargo check --bin` skips #[cfg(test)] — the candle test module would go untypechecked on PRs",
  );
  // And this script is genuinely the lane that runs: check.yml must still call it.
  assert.match(await source(".github/workflows/check.yml"), /run: npm run rust:check:candle$/m);
  assert.match(await source("package.json"), /"rust:check:candle": "node scripts\/check-candle-build\.mjs"/);
});

test("Docker relevance step consumes the exhaustive shared diff and fails safe on missing selection", async () => {
  const workflow = await source(".github/workflows/check.yml");
  const gate = workflowStep(workflowJob(workflow, "parity-docker"), "Decide whether to run the Docker runtime smoke");
  assert.match(gate, /SELECTED: \$\{\{ needs.changes.outputs.docker \}\}/);
  assert.match(gate, /if \[ "\$SELECTED" = "false" \]; then/);
  assert.match(gate, /else\n            echo "run=true"/);
  const selector = await source("scripts/check-job-relevance.mjs");
  assert.match(selector, /"--name-only", "--no-renames", "-z"/);
  assert.match(selector, /dockerSmokeDecision\(files.length, files\)/);
});

test("every release job is confined to refs/tags/v", async () => {
  const workflow = await source(".github/workflows/release.yml");
  const jobConditions = [...workflow.matchAll(/^\s{4}if:\s*(.+)$/gm)].map((match) => match[1]);
  assert.equal(jobConditions.length, 4);
  for (const condition of jobConditions) {
    assert.match(condition, /startsWith\(github\.ref, 'refs\/tags\/v'\)/);
  }
  assert.ok(
    workflow.includes('if [[ "${TAG#v}" == *-* ]]; then'),
    "prerelease classification must use the validated v-tag",
  );
});

test("desktop builds run independently and publish signed assets after all succeed", async () => {
  const workflow = await source(".github/workflows/release.yml");
  for (const platform of ["macos", "windows", "linux"]) {
    const job = workflowJob(workflow, platform);
    assert.doesNotMatch(job, /^    needs:/m, `${platform} must start without waiting for another build`);
    if (platform !== "macos") {
      assert.doesNotMatch(job, /gh release (upload|download)/, `${platform} must defer shared manifest writes`);
      const guard = job.indexOf("- name: Guard against NC model weights");
      const pack = job.indexOf(`tar -cf release-${platform}.tar`);
      assert.ok(guard >= 0 && pack > guard, `${platform} packages pass the weight guard before transfer`);
      assert.match(job, /if-no-files-found: error/);
    }
  }
  const publisher = workflowJob(workflow, "publish-desktop");
  assert.match(publisher, /^    needs: \[macos, windows, linux\]$/m);
  assert.doesNotMatch(publisher, /always\(\)|secrets\.(TAURI_SIGNING|APPLE_|AZURE_)/);
  assert.match(publisher, /tar -xf release-artifacts\/windows\/release-windows.tar -C target\/release\/bundle/);
  assert.match(publisher, /tar -xf release-artifacts\/linux\/release-linux.tar -C target\/release\/bundle/);
  assert.ok(publisher.indexOf("--target windows-x86_64") < publisher.indexOf("--target linux-x86_64"));
  assert.equal((publisher.match(/gh release download "\$TAG" -p latest.json --clobber/g) ?? []).length, 2);
  assert.equal((publisher.match(/gh release upload "\$TAG" --clobber latest.json/g) ?? []).length, 2);
});

test("Linux release scan bounds the measured CUDA sidecar without changing other archive guards", async () => {
  const guard = "Guard against NC model weights in the desktop bundle (sc-10526, sc-10551)";
  const release = await source(".github/workflows/release.yml");
  const job = workflowJob(release, "linux");
  const step = workflowStep(job, guard);
  assert.match(step, /check-no-nc-weights\.mjs --dir target\/release\/bundle --scan-archives --skip-uninspectable --max-entry-bytes 1610612736/);
  assert.doesNotMatch(step, /--max-(?:archive-bytes|uncompressed|entries|depth)|continue-on-error/);
  assert.ok(job.indexOf(`- name: ${guard}`) > job.indexOf("- name: Reject host NVIDIA drivers"));
  for (const platform of ["macos", "windows"]) {
    assert.doesNotMatch(workflowStep(workflowJob(release, platform), guard), /--max-entry-bytes/);
  }
});

test("Lens smoke only terminates processes it started", async () => {
  const script = await source("scripts/smoke-lens.ps1");
  assert.doesNotMatch(script, /Get-Process/);
  assert.match(script, /taskkill \/F \/T \/PID \$\(\$p\.Id\)/);
});

test("health check defaults to the compose API port", async () => {
  assert.match(
    await source("scripts/check-health.mjs"),
    /http:\/\/localhost:8010/,
  );
});

test("Docker cleanup relies on the configured host uid instead of a root container", async () => {
  const script = await source("scripts/check-docker-api-runtime.mjs");
  assert.doesNotMatch(script, /--entrypoint", "rm"/);
  assert.match(script, /SCENEWORKS_UID/);
});

test("standard server and web development images default to nonroot users", async () => {
  const [rustDockerfile, webDockerfile] = await Promise.all([
    source("docker/rust.Dockerfile"),
    source("docker/web.Dockerfile"),
  ]);
  const stage = (dockerfile, name) => {
    const heading = new RegExp(`^FROM [^\\r\\n]+ AS ${name}\\r?$`, "m").exec(dockerfile);
    assert.ok(heading, `${name} Docker stage must exist`);
    const start = heading.index + heading[0].length;
    const end = dockerfile.indexOf("\nFROM ", start);
    return dockerfile.slice(start, end === -1 ? undefined : end);
  };

  for (const name of ["rust-api", "rust-worker", "rust-worker-candle"]) {
    const body = stage(rustDockerfile, name);
    assert.match(body, /^ENV HOME=\/home\/sceneworks$/m, `${name} must set a writable home`);
    const identity = name === "rust-worker-candle" ? /^USER 1000:1000$/m : /^USER sceneworks$/m;
    assert.match(body, identity, `${name} must default to its nonroot service identity`);
  }
  assert.match(webDockerfile, /^ENV HOME=\/home\/node$/m);
  assert.match(webDockerfile, /^USER node$/m);

  for (const dockerfile of [rustDockerfile, webDockerfile]) {
    assert.doesNotMatch(
      dockerfile,
      /\bchmod\s+(?:-R\s+)?(?:777|a\+w|o\+w)\b/,
      "container hardening must not introduce broad writable permissions",
    );
  }
});

test("Rust Docker dependency layers include every memory-strategy adapter target", async () => {
  const dockerfile = await source("docker/rust.Dockerfile");
  assert.equal(
    (
      dockerfile.match(
        /COPY crates\/sceneworks-memory-adapter\/Cargo\.toml/g,
      ) ?? []
    ).length,
    2,
  );
  for (const target of ["src/lib.rs", "src/bin/candle.rs", "src/bin/mlx.rs"]) {
    assert.equal(
      (
        dockerfile.match(
          new RegExp(
            `crates/sceneworks-memory-adapter/${target.replace(".", "\\.")}`,
            "g",
          ),
        ) ?? []
      ).length,
      2,
      target,
    );
  }
});

test("Rust Docker builders copy every production generated embed from sceneworks-core", async () => {
  const coreSources = await Promise.all(
    ["memory_calibration.rs", "video_memory_curves.rs", "memory_anchor.rs"].map(
      (file) => source(`crates/sceneworks-core/src/${file}`),
    ),
  );
  const generatedEmbeds = new Set(
    [
      ...coreSources
        .join("\n")
        // sc-22738: `\s*` around the literal, because rustfmt wraps the argument onto its own line
        // once the path pushes the call past `max_width`. Anchored to `("` this test went blind to
        // exactly the long-named campaign corpora, and stopped requiring their Docker COPY lines.
        .matchAll(
          /include_str!\(\s*"\.\.\/\.\.\/\.\.\/(docs\/(?:generated|calibration)\/[^"\n]+)"\s*\)/g,
        ),
    ].map((match) => match[1]),
  );
  assert(generatedEmbeds.has("docs/generated/memory-calibration-evidence.json"));
  assert(generatedEmbeds.has("docs/generated/video-memory-curves.json"));
  assert(
    [...generatedEmbeds].some((path) => path.startsWith("docs/generated/ltx-mlx-")),
    "the promoted video-memory curve must compile at least one immutable LTX evidence source",
  );
  assert(
    generatedEmbeds.has("docs/calibration/sc-18791/ltx25-mlx-evidence.seed.json"),
    "the memory-anchor store must compile its retained LTX-2.5 evidence source (sc-22507)",
  );
  assert(
    generatedEmbeds.has(
      "docs/calibration/sc-22738/flux2-dev-bf16-mlx-exceeded-evidence.json",
    ),
    "an embed whose argument rustfmt wrapped onto its own line must still be seen (sc-22738)",
  );

  const dockerfile = await source("docker/rust.Dockerfile");
  for (const path of generatedEmbeds) {
    const directory = path.slice(0, path.lastIndexOf("/") + 1);
    // sc-22738: a calibration campaign is carried as ONE directory COPY per stage, not one line per
    // corpus. The per-corpus form grew a layer per ingested anchor and took the `builder` stage to
    // 141 instructions — past Docker's overlay limit, so `parity-docker` died with `max depth
    // exceeded` while preparing the build. `docs/generated/` stays per-file: that directory also
    // holds the churning `memory-matrix.json`, which would invalidate the layer on unrelated edits.
    const copy = path.startsWith("docs/generated/ltx-mlx-")
      ? "COPY docs/generated/ltx-mlx-*.json ./docs/generated/"
      : path.startsWith("docs/calibration/")
        ? `COPY ${directory} ./${directory}`
        : `COPY ${path} ./${directory}`;
    assert.equal(
      dockerfile.split(copy).length - 1,
      2,
      `${path} must be present in both the ordinary and Candle Rust builder contexts`,
    );
  }
});

test("both Rust Docker builders carry typed registry inputs", async () => {
  const dockerfile = await source("docker/rust.Dockerfile");
  const stage = (name) => {
    const heading = new RegExp(`^FROM [^\\r\\n]+ AS ${name}\\r?$`, "m").exec(
      dockerfile,
    );
    assert.ok(heading, `${name} Docker stage must exist`);
    const start = heading.index + heading[0].length;
    const end = dockerfile.indexOf("\nFROM ", start);
    return dockerfile.slice(start, end === -1 ? undefined : end);
  };
  for (const name of ["builder", "candle-builder"]) {
    assert.match(
      stage(name),
      /^COPY config \.\/config$/m,
      `${name} must copy the product manifest, evidence, and typed runtime exports`,
    );
  }
});

test("both Rust Docker builders carry the compiled memory-calibration evidence", async () => {
  const dockerfile = await source("docker/rust.Dockerfile");
  assert.equal(
    (
      dockerfile.match(
        /^COPY docs\/generated\/memory-calibration-evidence\.json \.\/docs\/generated\/$/gm,
      ) ?? []
    ).length,
    2,
  );
});

test("all three manifest scripts import the shared JSONC parser", async () => {
  for (const scriptPath of [
    "scripts/check-scaffold.mjs",
    "scripts/check-download-patterns.mjs",
    "scripts/check-no-nc-weights.mjs",
  ]) {
    const script = await source(scriptPath);
    assert.match(script, /import \{ stripJsoncComments \} from "\.\/lib\/jsonc\.mjs";/);
    assert.doesNotMatch(script, /function stripJsoncComments/);
  }
});

// sc-18854. The download-pattern gate is split into a networked RECORDER (`--write`, writes
// config/download-pattern-evidence.json) and a hermetic GATE (`--check`, grades the committed
// listings offline). The offline gate remains available by name after the sc-19758 gate teardown;
// wiring the live/recording mode into any workflow would put huggingface.co on a required context,
// which is exactly what the split exists to prevent. Two GitHub-runner TLS flakes on outbound
// downloads were observed the day this landed.
//
// The negative assertion is the load-bearing half: nothing stops a future change from
// "simplifying" the offline gate back into the live one.
test("the offline download-pattern gate remains callable and its networked modes stay out of every workflow", async () => {
  const pkg = JSON.parse(await source("package.json"));
  assert.match(pkg.scripts["check:download-patterns:offline"], /check-download-patterns\.mjs --self-test/);
  assert.match(pkg.scripts["check:download-patterns:offline"], /check-download-patterns\.mjs --check/);
  // The gate is only as good as its evidence, so the recorder must stay reachable by name.
  assert.match(pkg.scripts["record:download-patterns"], /check-download-patterns\.mjs --write/);

  const dir = new URL("../.github/workflows/", import.meta.url);
  const workflows = (await readdir(dir)).filter((name) => /\.ya?ml$/.test(name));
  assert.ok(workflows.length >= 10, `expected the workflow dir to be populated, got ${workflows.length}`);
  for (const name of workflows) {
    const text = await source(`.github/workflows/${name}`);
    // A bare script invocation not immediately followed by --check/--self-test would be the
    // live (networked) mode.
    assert.doesNotMatch(
      text,
      /check-download-patterns\.mjs(?!\s+--(?:check|self-test))/,
      `${name} must not invoke the live download-pattern check`,
    );
    // ...and the same via the npm aliases. `check:download-patterns:offline` is permitted.
    assert.doesNotMatch(
      text,
      /check:download-patterns(?!:offline)/,
      `${name} must not run the live check:download-patterns alias`,
    );
    assert.doesNotMatch(
      text,
      /record:download-patterns/,
      `${name} must not run the download-pattern recorder`,
    );
  }
});

test("macOS memory-strategy calibration dispatch is opt-in and secret-scoped", async () => {
  const workflow = await source(".github/workflows/macos-mlx.yml");
  assert.match(workflow, /run_memory_calibration:/);
  assert.match(
    workflow,
    /provision_qwen_snapshot:\s+description:[^\n]+\s+required: false\s+type: boolean\s+default: false/,
  );
  assert.match(
    workflow,
    /qwen_tier:\s+description:[^\n]+\s+required: false\s+type: choice\s+options:\s+- bf16\s+- q4\s+- q8\s+default: bf16/,
  );
  assert.match(
    workflow,
    /timeout-minutes: \$\{\{ github\.event_name == 'workflow_dispatch' && \(\(inputs\.run_memory_calibration && inputs\.provision_qwen_snapshot\) \|\| \(inputs\.run_five_rung_reference && inputs\.provision_z_image_snapshot\)\) && 240 \|\| github\.event_name == 'workflow_dispatch' && inputs\.run_five_rung_reference && 120 \|\| 45 \}\}/,
  );
  assert.match(
    workflow,
    /provision_qwen_snapshot requires run_memory_calibration=true/,
  );
  assert.match(
    workflow,
    /QWEN_ROOT_OVERRIDE: \$\{\{ secrets\.SCENEWORKS_QWEN_IMAGE_ROOT \}\}/,
  );
  assert.doesNotMatch(workflow, /^\s+qwen_root:/m);
  assert.match(
    workflow,
    /models--SceneWorks--qwen-image-mlx\/snapshots\/\$QWEN_REVISION\/\$QWEN_TIER/,
  );
  const huggingFaceRoot =
    "$HOME/.cache/huggingface/hub/models--SceneWorks--qwen-image-mlx/snapshots/$QWEN_REVISION/$QWEN_TIER";
  const sceneWorksRoot =
    "$HOME/Library/Application Support/SceneWorks/data/cache/huggingface/hub/models--SceneWorks--qwen-image-mlx/snapshots/$QWEN_REVISION/$QWEN_TIER";
  assert.equal(workflow.split(huggingFaceRoot).length - 1, 1);
  assert.equal(workflow.split(sceneWorksRoot).length - 1, 1);
  assert.ok(workflow.indexOf(huggingFaceRoot) < workflow.indexOf(sceneWorksRoot));
  assert.match(workflow, /if \[\[ -d "\$QWEN_HF_ROOT" \]\]; then/);
  assert.match(workflow, /elif \[\[ -d "\$QWEN_APP_ROOT" \]\]; then/);
  assert.doesNotMatch(workflow, /\bfind\b.*qwen|\bls\b.*qwen/i);
  assert.match(workflow, /command -v python3\.12 >\/dev\/null/);
  assert.match(workflow, /python3\.12 --version \| grep -E '\^Python 3\\\.12\\\.'/);
  assert.match(
    workflow,
    /python3\.12 -m venv "\$RUNNER_TEMP\/qwen-provision-venv"/,
  );
  assert.match(
    workflow,
    /"\$RUNNER_TEMP\/qwen-provision-venv\/bin\/python" -m pip install/,
  );
  assert.match(await source(".github/requirements-hf.txt"), /^huggingface_hub==0\.36\.0$/m);
  assert.equal((workflow.match(/-r \.github\/requirements-hf\.txt/g) ?? []).length, 2);
  const windows = await source(".github/workflows/windows-candle.yml");
  assert.equal((windows.match(/-r \.github\/requirements-hf\.txt/g) ?? []).length, 3);
  assert.match(workflow, /from huggingface_hub import snapshot_download/);
  assert.match(workflow, /repo_id="SceneWorks\/qwen-image-mlx"/);
  assert.match(workflow, /revision=os\.environ\["QWEN_REVISION"\]/);
  assert.match(workflow, /allow_patterns=\[f"\{os\.environ\['QWEN_TIER'\]\}\/\*\*"\]/);
  assert.match(workflow, /token=False/);
  assert.match(workflow, /HF_HUB_DISABLE_IMPLICIT_TOKEN: "1"/);
  assert.match(workflow, /HF_HUB_DISABLE_PROGRESS_BARS: "1"/);
  assert.match(workflow, /repository_cache = os\.path\.join\(/);
  assert.match(
    workflow,
    /huggingface_cache\s+if os\.path\.isdir\(repository_cache\)\s+else application_cache/,
  );
  assert.doesNotMatch(workflow, /raise SystemExit\(0\)/);
  assert.match(
    workflow,
    /"Library",\s+"Application Support",\s+"SceneWorks",\s+"data",\s+"cache",\s+"huggingface",\s+"hub"/,
  );
  const provisioning = workflow.slice(
    workflow.indexOf("- name: Set up runner Python 3.12 for Qwen provisioning"),
    workflow.indexOf("- name: Resolve exact Qwen calibration snapshot"),
  );
  assert.doesNotMatch(
    provisioning,
    /secrets\.|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|QWEN_REPOSITORY|local_dir/,
  );
  assert.doesNotMatch(provisioning, /actions\/setup-python/);
  assert.equal(
    provisioning.split('repo_id="SceneWorks/qwen-image-mlx"').length - 1,
    1,
  );
  assert.equal(
    provisioning.split('allow_patterns=[f"{os.environ[\'QWEN_TIER\']}/**"]').length - 1,
    1,
  );
  assert.match(
    workflow,
    /QWEN_REPOSITORY" != "SceneWorks\/qwen-image-mlx"/,
  );
  assert.match(workflow, /QWEN_ROOT="\$\(cd "\$QWEN_ROOT" && pwd -P\)"/);
  assert.match(
    workflow,
    /QWEN_OVERRIDE_ROOT="\$\(cd "\$QWEN_ROOT_OVERRIDE" && pwd -P\)"[\s\S]*if \[\[ "\$QWEN_OVERRIDE_ROOT" == \*"\$EXPECTED_SUFFIX" \]\]; then[\s\S]*QWEN_ROOT="\$QWEN_OVERRIDE_ROOT"/,
  );
  assert.match(workflow, /if \[\[ -z "\$QWEN_ROOT" \]\]; then[\s\S]*QWEN_HF_ROOT=/);
  assert.match(
    workflow,
    /EXPECTED_SUFFIX="\/models--SceneWorks--qwen-image-mlx\/snapshots\/\$QWEN_REVISION\/\$QWEN_TIER"/,
  );
  assert.match(workflow, /QWEN_ROOT" != \*"\$EXPECTED_SUFFIX"/);
  assert.match(
    workflow,
    /cargo build --release --locked -p sceneworks-memory-adapter/,
  );
  const inferenceCheckout = workflow.slice(
    workflow.indexOf("- name: Check out the exact inference calibration source"),
    workflow.indexOf("- name: Build and run the authoritative MLX calibration adapter"),
  );
  assert.match(inferenceCheckout, /repository: SceneWorks\/inference/);
  assert.match(inferenceCheckout, /ref: \$\{\{ inputs\.inference_revision \}\}/);
  assert.match(
    inferenceCheckout,
    /token: \$\{\{ secrets\.SCENEWORKS_INFERENCE_READ_TOKEN \|\| github\.token \}\}/,
  );
  // The Cargo fetch itself carries NO credential (sc-17879). `SceneWorks/inference` is public, so
  // the `url.…insteadOf` rewrite this lane used to inject bought nothing, and on a fork -- where
  // `secrets.*` expands to empty -- it emitted `https://x-access-token:@github.com/...` and broke
  // the fetch outright. The dispatch-only calibration checkout above is a separate mechanism and
  // keeps its `|| github.token` fallback.
  assert.doesNotMatch(workflow, /x-access-token:/);
  assert.doesNotMatch(workflow, /GIT_CONFIG_(?:COUNT|KEY_0|VALUE_0)/);
  // sc-22514: the anchor key carries the backend and the tier; there is no fixture or seed to
  // template, and no per-case scheduling flag, because a capture is one anchor.
  assert.match(workflow, /--anchor "qwen_image:\$\{QWEN_TIER\}:mlx"/);
  assert.match(workflow, /hash-artifact-inventory\.mjs/);
  assert.match(workflow, /--raw-log-dir "\$SCENEWORKS_MEMORY_CAPTURE_DIR"/);
  assert.match(workflow, /--source-path-prefix "\$SCENEWORKS_MEMORY_SOURCE_PATH_PREFIX"/);
  assert.match(workflow, /--source-root "\$SCENEWORKS_MEMORY_CAPTURE_DIR"/);
  assert.match(workflow, /\$\{\{ runner\.temp \}\}\/memory-mlx-raw/);
  assert.match(
    workflow,
    /qwen_source_path_prefix:\s+description:[^\n]+\s+required: false\s+type: string\s+default: "docs\/calibration\/sc-18353"/,
  );
  assert.match(
    workflow,
    /memory-calibration-harness\.mjs check/,
  );
  // Pinned to the SHAPE, not to a review-time SHA. scripts/lib/action-pins.mjs is the authority on
  // this and says so outright: the control is that the reference resolves to an immutable 40-hex
  // commit, and Dependabot rewrites the SHA in place, so freezing the value here only means every
  // automated bump reddens a test that has nothing to do with what it is checking.
  assert.match(workflow, /actions\/upload-artifact@[0-9a-f]{40}\b/);
  assert.match(
    workflow,
    /if: \$\{\{ success\(\) && github\.event_name == 'workflow_dispatch' && inputs\.run_memory_calibration \}\}/,
  );
});

test("MLX calibration probe derives the production wired ceiling without guessing", async () => {
  const adapter = await source(
    "crates/sceneworks-memory-adapter/src/bin/mlx.rs",
  );
  assert.match(adapter, /sysctl\("iogpu\.wired_limit_mb"\)/);
  assert.match(adapter, /sysctl\("kern\.memorystatus_wired_mem_limit"\)/);
  assert.match(adapter, /\.checked_mul\(1024 \* 1024\)/);
  assert.match(
    adapter,
    /u64::try_from\(mlx_default_memory_limit\)[\s\S]*?\/ 3[\s\S]*?\* 2/,
  );
  assert.match(adapter, /source: "mlx_default_memory_limit\/1\.5"/);
  // Bind the window to the production `fn probe()` body: from its signature to the FIRST
  // `#[cfg(test)]` that FOLLOWS it. Anchoring the end at the file's first `#[cfg(test)]` was wrong
  // — sc-22735 put a test-only const above `probe`, which made the end index precede the start and
  // silently produced an EMPTY window (an empty window fails this count, it does not pass it).
  const probeStart = adapter.indexOf("fn probe()");
  assert.notEqual(probeStart, -1, "mlx.rs must still declare `fn probe()`");
  const probeEnd = adapter.indexOf("#[cfg(test)]", probeStart);
  assert.notEqual(probeEnd, -1);
  const probe = adapter.slice(probeStart, probeEnd);
  assert.equal(probe.match(/get_memory_limit\(\)/g)?.length, 1);
  assert.match(
    probe,
    /let mlx_default_memory_limit = get_memory_limit\(\);/,
  );
  assert.match(
    probe,
    /"mlxMemoryLimitBytes": mlx_default_memory_limit/,
  );
  assert.match(
    adapter,
    /SCENEWORKS_MLX_WIRED_LIMIT_BYTES must be greater than zero/,
  );
  assert.match(adapter, /"wiredLimitBytes": wired_limit\.bytes/);
});

test("memory adapters bind every emitted overlay verdict to the requested target", async () => {
  const mlx = await source("crates/sceneworks-memory-adapter/src/bin/mlx.rs");
  const candle = await source("crates/sceneworks-memory-adapter/src/bin/candle.rs");
  const krea = rustFunctionSource(mlx, "run_krea_control");
  const qwen = ["run_qwen_vae_probe", "run_qwen_provider"].map((name) => rustFunctionSource(mlx, name)).join("\n");
  const candleReference = ["run_five_rung_reference", "run_five_rung_batch"].map((name) => rustFunctionSource(candle, name)).join("\n");
  const candleLtx25 = rustFunctionSource(candle, "run_ltx25_capture");

  assert.match(
    krea,
    /validate_exact_overlay_target\(request, "control:1", KREA_CONTROL_EXECUTION_PATH\)\?/,
  );
  assert.ok(
    krea.indexOf("validate_exact_overlay_target") < krea.indexOf("let parameters"),
    "Krea must reject a mismatched target before provider work",
  );
  assert.equal(qwen.match(/protocol::plain_gated_fragment\(/g)?.length, 2);
  assert.doesNotMatch(qwen, /protocol::gated_fragment\(/);
  assert.match(
    qwen,
    /validate_plain_overlay_target\(request, QWEN_PLAIN_EXECUTION_PATH\)\?/,
  );
  assert.match(
    qwen,
    /validate_plain_overlay_target\(request, QWEN_PROVIDER_EXECUTION_PATH\)\?/,
  );
  assert.match(
    candleReference,
    /let execution_path = plain_execution_path\(request\)\?;[\s\S]*validate_plain_overlay_target\(request, execution_path\)\?/,
  );
  assert.ok(
    candleReference.indexOf("validate_plain_overlay_target") < candleReference.indexOf("load_five_rung_generator"),
    "the Candle five-rung reference must reject a mismatched overlay before provider work",
  );
  assert.ok(
    candleReference.indexOf("for item in planned") <
      candleReference.lastIndexOf("load_five_rung_generator(&first_request)?"),
    "the Candle batch must validate every target before its one model load",
  );
  // Every gated fragment the Candle adapter emits must come from a protocol builder that settles the
  // overlay scenario against the DECLARED target — `plain_gated_fragment` for an overlay-free path,
  // `overlay_gated_fragment` for one that actually loaded an overlay (sc-22728's Qwen edit Lightning
  // distill). A whole-file COUNT is the wrong claim in both directions: a frozen `3` breaks on every
  // new arm, and a `>= 1` per builder stops noticing one specific arm's builder call being dropped.
  // So the claim is PER ARM: each function that assembles a `PlainGatedFragment` must reach a
  // builder in its OWN body.
  const candleFunctions = new Map(rustFunctionSlices(candle).map((item) => [item.name, item.source]));
  const gatedEmitters = [...candleFunctions].filter(([, body]) =>
    body.includes("protocol::PlainGatedFragment {"),
  );
  assert.ok(
    gatedEmitters.length >= 4,
    `expected every gated-fragment arm to be discovered, found ${gatedEmitters.length}`,
  );
  for (const [name, body] of gatedEmitters) {
    assert.ok(
      /protocol::(plain|overlay)_gated_fragment\(/.test(body),
      `${name} assembles a gated fragment but never reaches an overlay-settling builder`,
    );
  }
  // sc-22728's Qwen edit arm is the only one that emits BOTH shapes — the plain member and the
  // Lightning member — so each of its two builder calls is named rather than counted.
  const qwenEdit = candleFunctions.get("run_qwen_edit");
  assert.ok(qwenEdit, "run_qwen_edit must exist on the Candle adapter");
  assert.match(qwenEdit, /protocol::overlay_gated_fragment\(/);
  assert.match(qwenEdit, /protocol::plain_gated_fragment\(/);
  // And the Lightning branch is selected from the stack the LOAD carried, never from the arm flag,
  // so a record can never claim an overlay the load did not fold in.
  assert.match(qwenEdit, /let loaded_adapters = adapters\.len\(\);/);
  assert.match(
    qwenEdit,
    /let mut fragment = if loaded_adapters > 0 \{\s*protocol::overlay_gated_fragment\(/,
  );
  assert.match(qwenEdit, /\("builtInAdapters", "count", loaded_adapters as u64\)/);
  assert.match(qwenEdit, /overlay: \(loaded_adapters > 0\)\.then\(\|\| "lora"\.to_owned\(\)\)/);
  // The MLX twin publishes the same claims off its own loaded stack.
  const mlxQwenEdit = rustFunctionSource(mlx, "run_qwen_edit_provider");
  assert.match(mlxQwenEdit, /let loaded_adapters = spec\.adapters\.len\(\);/);
  assert.match(mlxQwenEdit, /let overlay_scenario = if loaded_adapters > 0 \{/);
  assert.match(mlxQwenEdit, /\("builtInAdapters", "count", loaded_adapters as u64\)/);
  assert.match(mlxQwenEdit, /if loaded_adapters == 0 \{\s*protocol::settle_plain_overlay_scenario\(/);
  // A hand-rolled `"status": "gated"` object is what must not silently ship with `overlay` left at
  // `not_run`. Bespoke arms build their fragment by hand for a real reason — InstantID's measured
  // identity ladder, sc-22726's bespoke PuLID
  // capture, whose route opens no memory-strategy request scope, and sc-22734's SenseNova resident
  // anchor, which is not a five-rung record at all — so the claim is named rather than blanket:
  // those arms and no others, and each must still SETTLE its own overlay verdict. Settling is what
  // is checked, not the spelling: PuLID writes the verdict into the object it builds, SenseNova
  // hands the finished fragment to `settle_plain_overlay_scenario`. An arm that does neither leaves
  // `overlay` at `not_run`, which is the failure this gate exists for.
  const handRolled = [...candleFunctions]
    .filter(([, body]) => /"status":\s*"gated"/.test(body))
    .map(([name]) => name);
  assert.deepEqual(
    handRolled.sort(),
    ["instantid_measured_fragment", "run_pulid_flux_capture", "run_sensenova_capture"],
    "a hand-rolled gated fragment bypasses the overlay-settling builders",
  );
  for (const name of handRolled) {
    const body = candleFunctions.get(name);
    assert.ok(
      /\{ "name": "overlay", "result": "(passed|failed)"/.test(body) ||
        /protocol::settle_plain_overlay_scenario\(/.test(body),
      `${name} hand-rolls a gated fragment and leaves its overlay verdict unsettled`,
    );
  }
  assert.match(candleFunctions.get("validate_instantid_candle_target"),
    /validate_exact_overlay_target\(request, "identity", INSTANTID_EXECUTION_PATH\)/);
  const instantid = candleFunctions.get("run_instantid_candle");
  assert.ok(instantid.indexOf("validate_instantid_candle_target(request)?") <
    instantid.indexOf("instantid_candle_binding(tier)?"));
  assert.match(
    candle,
    /settle_plain_overlay_scenario\(request, &mut fragment, KREA_PLAIN_EXECUTION_PATH\)\?/,
  );
  assert.match(
    candleLtx25,
    /validate_plain_overlay_target\(request, LTX25_EXECUTION_PATH\)\?/,
  );
  assert.ok(
    candleLtx25.indexOf("validate_plain_overlay_target") <
      candleLtx25.indexOf("runtime_cuda::catalog()"),
    "LTX-2.5 must reject a mismatched overlay before provider work",
  );
  assert.doesNotMatch(candle, /protocol::gated_fragment\(/);
});

test("MLX parity control preserves the real comparison and applies only a planned output bias", async () => {
  const adapter = await source(
    "crates/sceneworks-memory-adapter/src/bin/mlx.rs",
  );
  assert.match(
    adapter,
    /let \(actual_maximum, actual_mean\) = decoded_max_mean_abs\(&baseline, &tiled, None\)\?/,
  );
  assert.match(
    adapter,
    /decoded_max_mean_abs\(&baseline, &tiled, comparison_output_bias\)\?/,
  );
  assert.match(adapter, /"result": "passed",\s*"maximumError": actual_maximum,\s*"meanError": actual_mean/);
  assert.match(adapter, /"maximumError": mutated_maximum,\s*"meanError": mutated_mean/);
  assert.doesNotMatch(adapter, /MAX_THRESHOLD\s*=\s*[^;]*5e-2/);
  assert.doesNotMatch(adapter, /MEAN_THRESHOLD\s*=\s*[^;]*5e-2/);
  const comparison = adapter.slice(
    adapter.indexOf("fn decoded_max_mean_abs("),
    adapter.indexOf("fn sweep("),
  );
  const shapeGuard = comparison.indexOf(
    "protocol::validate_comparison_shapes(left.shape(), right.shape())?",
  );
  const flatten = comparison.indexOf(".reshape(&[-1])");
  assert.ok(shapeGuard >= 0, "MLX comparison must guard exact output shapes");
  assert.ok(flatten > shapeGuard, "shape equality must be checked before either output is flattened");
});

test("Krea lifecycle cleanup uses the established warm follow-up peak contract", async () => {
  const adapter = await source(
    "crates/sceneworks-memory-adapter/src/bin/mlx.rs",
  );
  assert.match(
    adapter,
    /lifecycle_control_peak\.saturating_add\(lifecycle_control_peak \/ 50\)/,
  );
  assert.match(adapter, /recovery_peak > lifecycle_recovery_limit/);
  assert.match(
    adapter,
    /"lifecycleWarmControlPeak", "bytes", lifecycle_control_peak/,
  );
  assert.match(
    adapter,
    /"lifecycleMaximumRecoveryPeak", "bytes", lifecycle_max_recovery_peak/,
  );
});

test("Z-Image cleanup attestation bounds retained bytes and recovery peaks against a clean warm control", async () => {
  const adapter = await source(
    "crates/sceneworks-memory-adapter/src/bin/mlx.rs",
  );
  assert.match(
    adapter,
    /LifecycleMemoryBounds::from_clean_warm\(\s*lifecycle_clean_warm_peak,\s*lifecycle_clean_post_cleanup/,
  );
  assert.match(adapter, /lifecycle_bounds\.allows_retained\(cancel_post_cleanup\)/);
  assert.match(adapter, /lifecycle_bounds\.allows_retained\(error_post_cleanup\)/);
  assert.match(adapter, /lifecycle_bounds\.allows_warm_peak\(cancel_recovery_peak\)/);
  assert.match(adapter, /lifecycle_bounds\.allows_warm_peak\(error_recovery_peak\)/);
  for (const measurement of [
    "lifecycleCleanWarmPeak",
    "lifecycleCleanPostCleanupActive",
    "lifecycleCleanPostCleanupCache",
    "lifecycleMaximumFaultPostCleanupActive",
    "lifecycleMaximumFaultPostCleanupCache",
    "lifecycleMaximumRecoveryPeak",
  ]) {
    assert.match(adapter, new RegExp(`"${measurement}", "bytes"`), measurement);
  }
});

test("the Rust gate verifies tier integrity without gating the epic-end memory matrix", async () => {
  // `check:memory-matrix` remains an explicit command for epic-end measurement reconciliation. It
  // must not ride `rust:check`: an inference pin bump otherwise invalidates historical provenance
  // and fails every ordinary PR until somebody performs a provenance-only artifact restamp.
  const scripts = JSON.parse(await source("package.json")).scripts;
  assert.equal(scripts["check:rust-derived-docs"], "npm run check:tier-integrity");
  assert.doesNotMatch(scripts["check:rust-derived-docs"], /check:memory-matrix/);
  assert.match(scripts["rust:check"], /\bcheck:rust-derived-docs\b/);
});

test("pushes have no preflight hook while Rust checks remain available manually", async () => {
  await assert.rejects(source("scripts/git-hooks/pre-push"), { code: "ENOENT" });
  const scripts = JSON.parse(await source("package.json")).scripts;
  assert.equal(scripts["rust:check:neither"], "node scripts/check-neither-build.mjs");
  assert.equal(scripts["rust:check:candle"], "node scripts/check-candle-build.mjs");
  assert.match(await source("scripts/git-hooks/pre-commit"), /npm run rust:fmt/);
});

test("macOS lanes lint every crate they ship, in the configuration they ship it", async () => {
  // sc-17026. `d26d818b` added a Candle-only helper with no `cfg`; on macOS every call
  // site compiled out and `-D warnings` promoted the dead code to a hard error, so
  // `origin/main` would not build on Apple Silicon.
  //
  // The Linux `parity` lane CANNOT catch that class of bug: image_jobs.rs gates
  // `include!("image_jobs/memory.rs")` on `any(macos, all(not(macos), backend-candle))`,
  // so on Linux without candle the file is not compiled at all. Verified by reverting
  // the sc-17007 `cfg` and running each lane's own command — macOS exits 101, the
  // Linux target exits 0. macOS+default is the ONLY configuration in the fleet that
  // compiles it bare, which makes these lanes the sole coverage for it.
  //
  // macos-mlx.yml did catch it. But it was scoped to `-p sceneworks-worker`, so the
  // other crates a Mac ships were dark. Both halves are pinned here.
  const mlx = await source(".github/workflows/macos-mlx.yml");
  assert.match(mlx, /^\s+run: cargo clippy --all-targets -- -D warnings$/m);
  // The lane is now split by HARDWARE, not by cost: `macos-checks` (hosted macos-26)
  // carries the build, both clippy steps and the workspace suite, while `nax-worker`
  // (self-hosted, M5) carries only the matrix-unit guard. Pin BOTH halves against each
  // other — a skip on one side is only safe while the other side actually runs the
  // skipped test, and nothing else in the fleet would notice if it stopped.
  //
  // `npm run rust:check` runs a bare `cargo test` (the whole default-member set), so the
  // hosted half must stay workspace-wide. Narrowing it back to `-p sceneworks-worker`
  // would re-dark macOS-conditional code in sceneworks-core / rust-api / image-quality,
  // which is precisely what sc-17026 fixed.
  const NAX_TEST = "nax_16bit_sdpa_is_correct";
  // Still workspace-wide after the 2026-11-18 split: the two hosted halves together test every
  // default member exactly once (asserted against Cargo.toml below); the worker half keeps the
  // NAX skip.
  assert.ok(mlx.includes(`run: node scripts/unit-hf-sandbox.mjs -- ${MLX_WORKER_TESTS}\n`));
  assert.ok(MLX_WORKER_TESTS.endsWith(`-- --skip ${NAX_TEST}`));
  assert.ok(mlx.includes(`run: node scripts/unit-hf-sandbox.mjs -- ${MLX_REST_TESTS}\n`));
  // The one exemption is the targeted guard invocation below; a bare narrowing of the
  // suite to the single crate is still forbidden.
  assert.doesNotMatch(mlx, /run: cargo test -p sceneworks-worker\s*$/m);
  // ...and the skipped test must demonstrably run somewhere. Without this, deleting the
  // self-hosted half would drop the entire NAX verdict while every lane stayed green —
  // the same declared-but-unreachable trap as sc-17026, one job over.
  assert.match(mlx, /^\s+run: cargo test -p sceneworks-worker --test nax_guard --no-run$/m);
  assert.doesNotMatch(mlx, /unit-hf-sandbox\.mjs -- cargo test -p sceneworks-worker --test nax_guard/);
  const manualNax = await source(".github/workflows/nax-kernel-validation.yml");
  assert.match(manualNax, /python3\.12 -I scripts\/ci\/metal_execution_lock\.py --wait-seconds 2700 --/);
  assert.match(manualNax, /node scripts\/unit-hf-sandbox\.mjs -- cargo test -p sceneworks-worker --test nax_guard/);
  assert.doesNotMatch(manualNax, /--test nax_guard --no-run/);
  assert.match(mlx, /inputs\.verification_profile == 'nax-kernel-guard'/);
  assert.match(mlx, /uses: \.\/\.github\/workflows\/nax-kernel-validation\.yml/);
  // Running the command is only half of it — the lane must actually TRIGGER for the
  // crates it now lints. apps/rust-api carries the largest macOS-conditional surface
  // outside the worker and is not covered by the crate paths, so without this path entry the
  // widened lint is declared but unreachable for rust-api-only PRs. That is the same
  // declaration-without-reachability trap as the bug this story came from.
  // Lint must come BEFORE test. A failed step aborts the job, so with the tests first
  // any unrelated red test skips the lint entirely — observed on PR #2078's first run,
  // where an inherited mlx_fit_gate failure (sc-17037) meant the widened clippy never
  // executed. Lint coverage gated behind a fully green test suite is not coverage.
  const clippyAt = mlx.indexOf("run: cargo clippy --all-targets -- -D warnings");
  const testAt = mlx.indexOf(`run: node scripts/unit-hf-sandbox.mjs -- ${MLX_WORKER_TESTS}`);
  assert.ok(clippyAt > 0, "macos-mlx.yml must lint every default member");
  assert.ok(testAt > 0, "macos-mlx.yml must run the workspace tests");
  assert.ok(clippyAt < testAt, "macos-mlx.yml must run clippy BEFORE cargo test");

  const mlxPaths = mlx.slice(mlx.indexOf("paths: &mlx_paths"), mlx.indexOf("pull_request:"));
  assert.ok(mlxPaths.length > 0, "macos-mlx.yml must declare an &mlx_paths anchor");
  const manifest = await source("Cargo.toml");
  const defaultMembers = manifest.match(/^default-members = \[([\s\S]*?)^\]/m)?.[1];
  assert.ok(defaultMembers, "workspace must declare default members");
  // Every default member is tested by exactly one hosted half, so the split cannot drop a crate.
  const memberDirs = [...defaultMembers.matchAll(/^\s+"([^"]+)"/gm)].map(([, dir]) => dir);
  const testedPackages = [...`${MLX_WORKER_TESTS} ${MLX_REST_TESTS}`.matchAll(/-p (\S+)/g)].map(([, name]) => name);
  for (const dir of memberDirs) {
    const pkg = (await source(`${dir}/Cargo.toml`)).match(/^name = "([^"]+)"/m)[1];
    assert.equal(testedPackages.filter((name) => name === pkg).length, 1,
      `${pkg} must be tested by exactly one hosted macOS half`);
  }
  assert.equal(testedPackages.length, memberDirs.length, "the hosted halves test only default members");
  const lintedCrates = [...defaultMembers.matchAll(/^\s+"(crates\/[^"]+)"/gm)].map(([, dir]) => `- "${dir}/**"`);
  for (const watched of [...lintedCrates, '- "apps/rust-api/**"', '- "apps/rust-worker/**"']) {
    assert.ok(mlxPaths.includes(watched), `&mlx_paths must watch ${watched}`);
  }
  // The narrow spelling this replaced. `--all-targets` on one crate is not coverage of
  // the default-member set, and re-scoping it would silently re-dark the other crates.
  assert.doesNotMatch(mlx, /cargo clippy -p sceneworks-worker/);

  // apps/desktop is excluded from default-members, so the step above cannot reach it.
  const desktop = await source(".github/workflows/desktop-macos-check.yml");
  assert.match(desktop, /^\s+run: npm run desktop:check$/m);
  assert.match(desktop, /^\s+run: node apps\/desktop\/scripts\/stage-test-sidecars\.mjs$/m);
  assert.match(desktop, /^\s+runs-on: macos-/m);
  // A `pull_request:` trigger, or this lane is decoration. Match the key wherever it
  // sits under `on:` — pinning it to the FIRST key would fail on a harmless reorder.
  assert.match(desktop, /^ {2}pull_request:$/m);
});

test("the macOS desktop typecheck lane overrides the MLX deployment-target pin", async () => {
  // sc-17026. /.cargo/config.toml pins MACOSX_DEPLOYMENT_TARGET=26.2 for MLX's NAX
  // Metal kernels. apps/desktop links neither, and a hosted macOS image tops out below
  // 26.2 — without the documented 15.0 override this lane cannot build at all. Cargo
  // only applies its `[env]` value when the variable is unset, so the override must be
  // an actual export, and the lane must watch the file carrying the pin.
  const desktop = await source(".github/workflows/desktop-macos-check.yml");
  assert.match(desktop, /^\s+MACOSX_DEPLOYMENT_TARGET: "15\.0"$/m);
  assert.match(desktop, /^\s+- "\.cargo\/config\.toml"$/m);
  assert.match(await source(".cargo/config.toml"), /MACOSX_DEPLOYMENT_TARGET = "26\.2"/);
});

test("the MLX memory adapter is guarded on a PR lane, like its Candle twin", async () => {
  // sc-17026. sceneworks-memory-adapter is excluded from `default-members`, so the
  // workspace clippy step cannot reach it. Its Candle bin is compile-guarded on a real
  // PR lane (windows-candle.yml); the MLX bin was built ONLY inside macos-mlx.yml's
  // `workflow_dispatch` calibration path, so a break in the authoritative MLX
  // calibration adapter was invisible until someone dispatched a run.
  //
  // `clippy ... -D warnings`, not `cargo check`: the defect class here is a WARNING
  // (a symbol whose cfg'd call sites compiled out), which `check` cannot fail on. This
  // is the only place -D warnings reaches this crate on any platform/feature set, so
  // a downgrade back to `check` would silently reopen the hole.
  const mlx = await source(".github/workflows/macos-mlx.yml");
  assert.match(
    mlx,
    /run: cargo clippy -p sceneworks-memory-adapter --features mlx --all-targets -- -D warnings/,
  );
  // windows-candle.yml is the Candle twin's PR guard. server-candle-linux.yml also
  // checks that bin but is `workflow_dispatch`-only, so it is deliberately NOT cited
  // as PR coverage — asserting that keeps a future reader from repeating the mistake.
  assert.match(
    await source(".github/workflows/windows-candle.yml"),
    /cargo check -p sceneworks-memory-adapter --features candle --bin memory-candle-adapter/,
  );
  assert.match(await source(".github/workflows/server-candle-linux.yml"), /^on:\n {2}workflow_dispatch:/m);
  // The guard must sit on the unconditional PR path, not behind the dispatch-only
  // calibration steps — that placement is exactly the hole this closes.
  const guard = mlx.indexOf("cargo clippy -p sceneworks-memory-adapter");
  // Hosted-only input validation is an early dispatch guard, not an optional model run.
  // The unconditional lint must precede the actual calibration/provisioning job steps.
  const firstDispatchOnly = mlx.indexOf("if: ${{ github.event_name == 'workflow_dispatch'", mlx.indexOf("  nax-worker:"));
  assert.ok(guard > 0, "macos-mlx.yml must clippy the MLX memory adapter");
  assert.ok(firstDispatchOnly > 0, "macos-mlx.yml must still have dispatch-only calibration steps");
  assert.ok(guard < firstDispatchOnly, "MLX adapter guard must precede the dispatch-only steps");
});

test("both stage-1 lanes verify native capability content last among coverage, reachably, and publish only its evidence", async () => {
  // sc-17119 (mlx) + sc-17592 (candle). config/engine-capabilities/capabilities.<backend>.json is
  // read as a SOURCE by every other guard: bump-inference.mjs checks only its existence, declared
  // backend and `inferenceRevision`, and the vitest drift guard re-derives the catalog from its
  // contents. All of that is satisfied by a RESTAMP — rewriting the revision line over a stale
  // engine list — which is how both files were actually produced through two consecutive pin bumps.
  // Only a lane that LINKS the engine can tell the difference, and there is exactly one such PR lane
  // per backend.
  const lanes = [
    [".github/workflows/macos-mlx.yml", "capabilities.mlx.json"],
    [".github/workflows/windows-candle.yml", "capabilities.candle.json"],
  ];
  for (const [path, file] of lanes) {
    const lane = await source(path);
    const verifyAt = lane.indexOf(`- name: Verify ${file} content against a fresh dump`);
    assert.ok(verifyAt > 0, `${path} must verify ${file} against a fresh dump`);
    if (path.endsWith("macos-mlx.yml")) {
      const hostedAt = lane.indexOf("\n  macos-checks:");
      const naxAt = lane.indexOf("\n  nax-worker:");
      assert.ok(
        hostedAt < verifyAt && verifyAt < naxAt,
        "the weights-free MLX facts producer belongs on the hosted Mac job, not the M5/NAX pool",
      );
      assert.doesNotMatch(
        lane.slice(naxAt),
        /Verify capabilities\.mlx\.json|Upload fresh MLX capability facts/,
        "the NAX-only job must not duplicate the hosted MLX facts producer",
      );
    }
    // Re-dump to a SCRATCH dir and compare all capability content while deliberately allowing the
    // two valid inference revision labels to differ. Pin-only label drift is not capability drift
    // (e14171984); every other field remains part of the native comparison.
    assert.match(lane, /bin dump-engine-capabilities/, path);
    assert.match(lane, /node scripts[\\/]compare-engine-capability-facts\.mjs/, path);

    // LAST on the PR path. A step failure aborts the job, so a real native capability mismatch placed
    // earlier would cancel the coverage each lane uniquely carries (macOS: the hosted full workspace
    // suite; Windows: the only PR run of `cargo test -p sceneworks-worker --features backend-candle`).
    // A missing dump must not suppress unrelated verdicts.
    //
    // "Last" means last among steps that RUN in the same job on a pull request. The Mac workflow has
    // a later, separate NAX job; bounding this scan at the next job key keeps its M5-only steps out.
    // Asserting the ordering rather than mere presence is
    // the point — nothing else would notice an unconditional step being appended later.
    const afterVerify = lane.slice(verifyAt);
    const nextJobAt = afterVerify.search(/\n {2}[A-Za-z0-9_-]+:\n/);
    const verifyJobTail = nextJobAt < 0 ? afterVerify : afterVerify.slice(0, nextJobAt);
    for (const block of verifyJobTail.split(/\n {6}- (?=name: |uses: )/).slice(1)) {
      // Ordinary runs publish a failed comparison's diagnostics. The explicit CPU facts-only
      // dispatch also retains a successful dump; neither case adds runtime work after verification.
      const candleFailureArtifact =
        path === ".github/workflows/windows-candle.yml" &&
        block.startsWith(
          "name: Upload fresh Candle capability facts after a verification failure",
        ) &&
        block.includes(`if: \u0024{{ ${CANDLE_FACTS_UPLOAD_IF} }}`);
      if (candleFailureArtifact) continue;
      if (/^name: Upload fresh MLX capability facts/m.test(block)) {
        assert.match(block, /if: \$\{\{ always\(\) \}\}/);
        assert.match(block, /uses: actions\/upload-artifact@[0-9a-f]{40}/);
        assert.match(block, /path: \$\{\{ runner\.temp \}\}\/engine-capability-facts-verify/);
        continue;
      }
      assert.match(
        block,
        /if: \$\{\{[^\n]*github\.event_name == 'workflow_dispatch'/,
        `${path}: "${block.split("\n")[0]}" runs after the dump-verification step on the PR path. ` +
          "That step must stay last for everything a PR executes, so its failure cannot cancel " +
          "coverage this lane is the only place to have. Move it above the verification step.",
      );
    }

    // The rich runtime descriptor artifact is part of the same native evidence contract. It must
    // be generated by the one matching-platform producer and content-compared beside the legacy
    // preview projection; hashing a narrow supportsPreview file is not descriptor drift protection.
    assert.match(lane, /runtime[\\/]capabilities\.(?:mlx|candle)\.json/);
    assert.match(lane, /backend-capability-facts-(?:mlx|candle)/);

    // Reachability. A facts edit can touch ONLY the facts file, so without this path entry the lane
    // does not run at all on the PR the step exists to catch — declared but unreachable, the same
    // trap sc-17026 was about.
    //
    // Pinned to THIS lane's own file, not `config/engine-capabilities/**` (sc-17665). The directory
    // glob satisfied reachability too, but it also woke each lane for the OTHER backend's dump — a
    // whole self-hosted job, on the fleet's most constrained resource, for a file the woken lane
    // never opens.
    //
    // Asserted by MATCHING the declared globs against both filenames, not by forbidding particular
    // spellings. A spelling blocklist only catches a straight revert: keeping the narrow entry and
    // *adding* `config/engine-capabilities/*.json`, `config/engine-capabilities/**/*` or `config/**`
    // restores the cross-wake in full, and every one of those passes a `**`/`*` blocklist. Matching
    // is spelling-independent and closes all of them at once.
    const anchorAt = lane.indexOf("paths: &");
    assert.ok(anchorAt > 0, `${path} must declare a paths anchor`);
    const declared = [
      ...lane
        .slice(anchorAt, lane.indexOf("pull_request:"))
        .matchAll(/^ {6}- "([^"]+)"$/gm),
    ].map((match) => match[1]);
    // Every file this lane's verify step actually DIFFS must be watched. Read out of the step body
    // rather than listed here, because the failure this closes was a step growing a new file while
    // the filter stayed as it was — a hardcoded list would have been updated by the same edit that
    // grew the step, or not at all, so it could not have caught it.
    //
    // sc-17593 added an audio diff to BOTH lanes' steps; sc-17665 had just narrowed both filters
    // from `config/engine-capabilities/**` to a single filename. Each is right on its own. Together
    // they left the audio verification declared but unreachable, which `97a7655a9` — an audio-only
    // re-dump — demonstrated by waking neither stage-1 lane.
    const diffed = new Set(
      [
        ...lane
          .slice(verifyAt)
          .split("\n      - name:")[0]
          .matchAll(/config[/\\]engine-capabilities[/\\][\w./\\-]*\.json/g),
      ].map((match) => match[0].replaceAll("\\", "/")),
    );
    assert.ok(
      diffed.size >= 2,
      `${path}: expected the verify step to diff at least ${file} and the audio dump, found ` +
        `${JSON.stringify([...diffed])}`,
    );
    for (const target of diffed) {
      assert.ok(
        declared.some((glob) => matches(glob, target)),
        `${path}'s verify step diffs ${target}, but no declared path matches it — so an edit to ` +
          "that file alone never triggers the lane, and the check is declared but unreachable. " +
          "Add it to the paths anchor.",
      );
    }

    const own = `config/engine-capabilities/${file}`;
    assert.ok(
      declared.some((glob) => matches(glob, own)),
      `${path} must watch ${own}, or a content edit to it — which touches nothing else — never ` +
        "triggers the lane and the verification step is declared but unreachable.",
    );
    for (const [, otherFile] of lanes) {
      if (otherFile === file) continue;
      const foreign = `config/engine-capabilities/${otherFile}`;
      const culprits = declared.filter((glob) => matches(glob, foreign));
      assert.deepEqual(
        culprits,
        [],
        `${path} triggers on ${foreign} via ${JSON.stringify(culprits)}, but has no step that ` +
          "reads it. That wakes an entire self-hosted job — the fleet's most constrained " +
          "resource — for a file this lane cannot check. Narrow the pattern to this lane's own dump.",
      );
    }
  }
});

// Kept as its own test rather than folded into the `candleFailureArtifact` carve-out above, which was
// raised as possible duplication. It is not: that carve-out is a `continue` GUARD, so it can only ever
// weaken the ordering rule, never assert anything. Three claims below have nowhere else to live —
//
//   * the upload step EXISTS. Delete it and the guard simply stops matching, the ordering loop finds no
//     such block, and every assertion up there still passes. The failure-only upload would be gone with
//     nothing red.
//   * the VERIFY step declares `id: verify_candle_capabilities`. Without the id,
//     `steps.verify_candle_capabilities.outcome` resolves to nothing, the condition is false on every
//     run, and the upload never fires — while the guard's literal text match keeps passing.
//   * the artifact CONTENT: name, whole-directory path, if-no-files-found. See the note below on the
//     enumerated two-file spelling that silently produced an unusable artifact.
//
// The exact condition is shared with the carve-out; the facts-only truth table below additionally
// proves that ordinary successful PR/push runs do not publish anything.
test("Windows preserves fresh capability facts when content verification fails", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const verifyAt = workflow.indexOf(
    "- name: Verify capabilities.candle.json content against a fresh dump",
  );
  const uploadAt = workflow.indexOf(
    "- name: Upload fresh Candle capability facts after a verification failure",
  );
  assert.ok(verifyAt > 0 && uploadAt > verifyAt);
  const tail = workflow.slice(verifyAt, uploadAt + 1000);
  assert.match(tail, /id: verify_candle_capabilities/);
  assert.ok(tail.includes(`if: \u0024{{ ${CANDLE_FACTS_UPLOAD_IF} }}`));
  // The shape, not a review-time SHA — see the note in the calibration-artifact test above.
  assert.match(tail, /actions\/upload-artifact@[0-9a-f]{40}\b/);
  // The whole scratch DIRECTORY, not an enumerated file list, and that distinction has already
  // been load-bearing once. The dumper writes three files — `capabilities.candle.json`,
  // `audio/capabilities.candle.json`, and the rich `runtime/capabilities.candle.json` — and the
  // runtime descriptor is an input to the typed model registry. The enumerated two-file spelling
  // this used to assert predates that third file, so an artifact produced under it looks complete
  // and silently cannot repair the registry input. Pin the directory and
  // the artifact name the repair instructions actually tell you to download.
  assert.match(tail, /name: backend-capability-facts-candle/);
  assert.match(tail, /path: \$\{\{ runner\.temp \}\}\/engine-capability-facts-verify\s/);
  const missing = workflowExpression(tail, "if-no-files-found");
  assert.equal(evaluateWorkflow(missing, "pull_request"), "warn");
  assert.equal(evaluateWorkflow(missing, "workflow_dispatch", { capability_facts_only: true }), "error");
});

test("Windows facts-only capture hides CUDA and compiles both runtime test suites without execution", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  assert.equal(dispatchInputs(workflow).defaults.capability_facts_only, "false");
  assert.match(workflow, /capability_facts_only:\n[\s\S]*?type: boolean\n        default: false/);
  const worker = workflowJob(workflow, "candle-worker");
  const visible = workflowExpression(worker, "CUDA_VISIBLE_DEVICES");
  assert.equal(evaluateWorkflow(visible, "workflow_dispatch", { capability_facts_only: true }), "-1");
  for (const event of ["push", "pull_request"]) assert.equal(evaluateWorkflow(visible, event, { capability_facts_only: true }), "1");
  const profile = workflowExpression(worker, "CAPABILITY_FACTS_ONLY");
  assert.equal(evaluateWorkflow(profile, "workflow_dispatch", { capability_facts_only: true }), true);
  for (const event of ["push", "pull_request", "workflow_dispatch"]) assert.equal(Boolean(evaluateWorkflow(profile, event)), false);
  for (const event of ["push", "pull_request"]) assert.equal(evaluateWorkflow(profile, event, { capability_facts_only: true }), false);
  for (const [name, command] of [
    ["Test the candle GPU worker (backend-candle)", "cargo test -p sceneworks-worker --features backend-candle"],
    ["Check and test the candle memory adapter (lib + memory-candle-adapter)", "cargo test -p sceneworks-memory-adapter --features candle"],
  ]) {
    const step = workflowStep(worker, name);
    if (name === "Test the candle GPU worker (backend-candle)") {
      const compile = step.indexOf(`${command} --no-run`);
      const exit = step.indexOf('if "%CAPABILITY_FACTS_ONLY%"=="true" exit /b 0');
      const execute = step.indexOf(`\n          node scripts/unit-hf-sandbox.mjs -- ${command}\n`);
      assert.ok(compile >= 0 && exit > compile && execute > exit,
        "facts-only compiles, then exits before the full ordinary test execution");
      continue;
    }
    assert.ok(step.includes('set "capability_facts_test_args="'));
    assert.ok(step.includes(`set "capability_facts_test_args="\n          if "%CAPABILITY_FACTS_ONLY%"=="true" set "capability_facts_test_args=--no-run"\n          node scripts/unit-hf-sandbox.mjs -- ${command} %capability_facts_test_args%`));
    assert.deepEqual(step.split("\n").filter(line => line.trim().startsWith("node scripts/unit-hf-sandbox.mjs -- cargo test ")).map(line => line.trim()), [`node scripts/unit-hf-sandbox.mjs -- ${command} %capability_facts_test_args%`]);
  }
  assert.match(workflowStep(worker, "Check the candle sidecar builds (rust-api, backend-candle)"), /cargo check -p sceneworks-rust-api --features backend-candle/);
  assert.match(workflowStep(worker, "Clippy (candle worker)"), /cargo clippy -p sceneworks-worker --features backend-candle --all-targets -- -D warnings/);
  for (const name of ["Fetch the pinned inference release", "Test the candle GPU worker (backend-candle)", "Check the candle sidecar builds (rust-api, backend-candle)", "Check and test the candle memory adapter (lib + memory-candle-adapter)", "Clippy (candle worker)", "Verify capabilities.candle.json content against a fresh dump"]) {
    assert.equal(evaluateWorkflow(workflowExpression(workflowStep(worker, name)), "workflow_dispatch", { capability_facts_only: true }), true, name);
  }
});

test("Windows facts-only capture rejects mixed profiles and cannot escape through terminal always steps or other GPU jobs", async () => {
  const workflow = await source(".github/workflows/windows-candle.yml");
  const worker = workflowJob(workflow, "candle-worker");
  const flags = ["run_five_rung_reference", "provision_snapshot", "run_ltx_eros_acceptance", "run_epic_20738_terminal_cuda", "run_yue2_terminal_cuda", "yue2_acceptance_only", "yue2_fp8_profile_only", "run_iris_worker_smoke", "run_supra2_worker_smoke", "run_imported_nvfp4_proof"];
  const validation = workflowStep(worker, "Refuse combined manual measurement profiles");
  const refusal = validation.slice(validation.indexOf("if ($env:CAPABILITY_FACTS_ONLY"), validation.indexOf("if ($env:YUE2_ACCEPTANCE_ONLY"));
  assert.match(refusal, /-contains 'true'/);
  assert.match(refusal, /throw 'capability_facts_only cannot share a dispatch/);
  for (const flag of flags) {
    assert.ok(validation.includes(`${flag.toUpperCase()}: \u0024{{ inputs.${flag} }}`), flag);
    assert.ok(refusal.includes(`$env:${flag.toUpperCase()}`), flag);
  }
  const mixed = { capability_facts_only: true, ...Object.fromEntries(flags.map(flag => [flag, true])) };
  // Even a conflicting YuE2 flag reaches the fatal validator, while its separate GPU job cannot run.
  assert.equal(evaluateWorkflow(workflowExpression(worker), "workflow_dispatch", mixed), true);
  for (const name of ["yue2-terminal-cuda", "iris-worker-smoke", "supra2-worker-smoke", "imported-nvfp4-worker-smoke"]) {
    assert.equal(evaluateWorkflow(workflowExpression(workflowJob(workflow, name)), "workflow_dispatch", mixed), false, name);
  }
  const terminal = worker.split(/\n {6}- /).filter(block => /if: .*always\(\).*inputs\.run_epic_20738_terminal_cuda/.test(block));
  assert.equal(terminal.length, 10, "every existing terminal always step must remain covered");
  const successfulPrerequisites = Object.fromEntries(["node", "npm", "tests", "validation", "prefix", "python", "inference"].map(name => [`terminal_${name}`, { outcome: "success" }]));
  for (const block of terminal) {
    const expression = workflowExpression(block);
    assert.equal(evaluateWorkflow(expression, "workflow_dispatch", mixed, successfulPrerequisites), false, block.split("\n")[0]);
    assert.equal(evaluateWorkflow(expression, "workflow_dispatch", { ...mixed, capability_facts_only: false }, successfulPrerequisites), true);
  }
});

test("Windows facts-only capture publishes real native dumps on success or mismatch without swallowing strict comparisons", async () => {
  const worker = workflowJob(await source(".github/workflows/windows-candle.yml"), "candle-worker");
  const verify = workflowStep(worker, "Verify capabilities.candle.json content against a fresh dump");
  assert.match(verify, /cargo run -p sceneworks-worker --bin dump-engine-capabilities --no-default-features --features backend-candle -- "%scratch%" \|\| exit \/b 1/);
  assert.doesNotMatch(verify, /continue-on-error/);
  assert.equal((verify.match(/node scripts\\compare-engine-capability-facts\.mjs/g) ?? []).length, 3);
  assert.match(verify, /:capabilities_mismatch[\s\S]*?exit \/b 1/);
  assert.match(verify, /:audio_mismatch[\s\S]*?exit \/b 1/);
  assert.match(verify, /:runtime_mismatch[\s\S]*?exit \/b 1/);
  const upload = workflowStep(worker, "Upload fresh Candle capability facts after a verification failure");
  const condition = workflowExpression(upload);
  assert.equal(condition, CANDLE_FACTS_UPLOAD_IF);
  for (const event of ["push", "pull_request", "workflow_dispatch"]) {
    for (const facts of [false, true]) {
      for (const outcome of ["success", "failure", "skipped", "cancelled"]) {
        const expected = outcome === "failure" || (event === "workflow_dispatch" && facts && outcome === "success");
        assert.equal(evaluateWorkflow(condition, event, { capability_facts_only: facts }, { verify_candle_capabilities: { outcome } }), expected);
      }
    }
  }
  assert.match(upload, /name: backend-capability-facts-candle/);
  assert.match(upload, /path: \$\{\{ runner\.temp \}\}\/engine-capability-facts-verify/);
});

test("every workspace path a self-hosted lane watches maps to a package that lane builds", async () => {
  // sc-17703, generalising sc-17665's lesson to the whole trigger surface. `apps/rust-worker/**`
  // sat in windows-candle.yml's paths while no cargo invocation in that job built the package
  // living there (`sceneworks-rust-worker` — a 4-line binary wrapper nothing depends on), so a
  // wrapper edit woke a ~24m run on the `cuda` pool for zero coverage. Pin the PROPERTY, not the
  // spelling (epic 17702 rule 6): every `crates/`- or `apps/`-shaped `paths:` entry on a
  // self-hosted lane may only wake the lane for workspace members that lane's own cargo
  // invocations build, directly or through the local dependency graph; every other entry must be
  // declared in the reasons-required allow-list below.
  //
  // Derived from the artifacts, not restated: the built set is parsed from each workflow's
  // `cargo ... -p <pkg>` lines (a package-less `cargo test`/`clippy`/`check`/`build` acts on the
  // whole default-member set, which is what macos-mlx.yml's hosted macos-checks job runs), and
  // the closure comes from the `path = "..."` edges in the members' Cargo.toml files. So
  // re-adding the rust-worker entry to the candle lane, watching a member no invocation reaches,
  // or narrowing a lane's build out from under an entry it still watches all go red with no test
  // edit.
  const rootManifest = await source("Cargo.toml");
  const listOf = (key) => {
    // Anchored to line start: a bare indexOf("members = [") would land inside
    // "default-members = [" if the root manifest's blocks were ever reordered.
    const start = rootManifest.search(new RegExp(`^${key} = \\[`, "m"));
    assert.ok(start >= 0, `root Cargo.toml must declare ${key}`);
    const block = rootManifest.slice(start, rootManifest.indexOf("]", start));
    return [...block.matchAll(/"([^"]+)"/g)].map((entry) => entry[1]);
  };
  const memberDirs = listOf("members");
  const defaultMemberDirs = listOf("default-members");

  const normalize = (base, rel) => {
    const parts = base.split("/");
    for (const seg of rel.split("/")) {
      if (seg === "..") parts.pop();
      else if (seg !== "." && seg !== "") parts.push(seg);
    }
    return parts.join("/");
  };
  const dirOf = new Map();
  const manifests = new Map();
  for (const dir of memberDirs) {
    const manifest = await source(`${dir}/Cargo.toml`);
    const name = manifest.match(/^name = "([^"]+)"$/m);
    assert.ok(name, `${dir}/Cargo.toml must name its package`);
    dirOf.set(name[1], dir);
    manifests.set(dir, manifest);
  }
  const dependsOn = new Map();
  for (const [dir, manifest] of manifests) {
    // `path = "..."` also appears under [[bin]] targets (e.g. sceneworks-memory-adapter's
    // src/bin/mlx.rs); resolving against the member set filters those out — only an edge that
    // lands on another workspace member is a dependency.
    const edges = [...manifest.matchAll(/path\s*=\s*"([^"]+)"/g)]
      .map((edge) => normalize(dir, edge[1]))
      .filter((target) => manifests.has(target));
    dependsOn.set(dir, edges);
  }
  const closure = (seedDirs) => {
    const reached = new Set();
    const queue = [...seedDirs];
    while (queue.length > 0) {
      const dir = queue.pop();
      if (reached.has(dir)) continue;
      reached.add(dir);
      queue.push(...dependsOn.get(dir));
    }
    return reached;
  };

  const lanes = [
    {
      path: ".github/workflows/windows-candle.yml",
      // Every non-cargo entry needs its reason recorded HERE, or the test fails. Watching a path
      // no step reads costs a whole self-hosted job (epic 17702 rule 1), and "symmetry with the
      // sibling lane" is never the reason (rule 2; sc-17592 is the scar).
      allowed: [
        "config/manifests/**", // include_str!'d into the worker; the manifest drift guard reads it
        "config/engine-capabilities/capabilities.candle.json", // the native verification step compares it
        "config/engine-capabilities/runtime/capabilities.candle.json", // same step compares rich descriptor + worker facts
        // The audio dump the SAME step also diffs (sc-17593). On BOTH lanes, unlike the media
        // files: AUDIO_BACKEND is candle everywhere, so either box produces this one file and
        // both verify steps open it. That is the test sc-17703 applies — a step here reads it —
        // and not symmetry for its own sake.
        "config/engine-capabilities/audio/capabilities.candle.json",
        "scripts/compare-engine-capability-facts.mjs", // invoked directly by the native verification step
        "scripts/moss-native-api-validation*.mjs", // normal pre-compiler Node probe executes this test/reader family
        "scripts/moss-training-acceptance*.mjs", // that same probe imports the native supervisor and exact-PID reader
        "Cargo.toml", // workspace graph + lints: changes what every invocation here resolves
        "Cargo.lock", // dependency pins, incl. the inference revision the whole lane compiles
        "rust-toolchain.toml", // no toolchain action on this lane; cargo auto-selects this pin
        ".cargo/config.toml", // git-fetch-with-cli, without which the token-injected inference fetch breaks
        ".github/actions/prepare-rust-runner/**", // the job's own first step
        ".github/actions/cleanup-runner-storage/**", // registered post action; Windows guard tests exercise its Cargo locks and path checks
        ".github/workflows/windows-candle.yml", // the lane itself
      ],
    },
    {
      path: ".github/workflows/macos-mlx.yml",
      allowed: [
        "config/manifests/**", // include_str!'d into the worker; the manifest drift guard reads it
        "config/engine-capabilities/capabilities.mlx.json", // the native verification step compares it
        "config/engine-capabilities/runtime/capabilities.mlx.json", // same step compares rich descriptor + worker facts
        // The audio dump the SAME step also diffs (sc-17593). On BOTH lanes, unlike the media
        // files: AUDIO_BACKEND is candle everywhere, so either box produces this one file and
        // both verify steps open it. That is the test sc-17703 applies — a step here reads it —
        // and not symmetry for its own sake.
        "config/engine-capabilities/audio/capabilities.candle.json",
        "scripts/compare-engine-capability-facts.mjs", // invoked directly by the native verification step
        "scripts/fetch-prebuilt-mlx.sh", // both jobs run it to fetch the prebuilt libmlx (sc-21382)
        "Cargo.toml", // workspace graph + lints: changes what every invocation here resolves
        "Cargo.lock", // dependency pins, incl. the MLX revision the whole lane compiles
        "rust-toolchain.toml", // governs the toolchain cargo resolves under the dtolnay install
        ".cargo/config.toml", // the MACOSX_DEPLOYMENT_TARGET=26.2 pin every build here compiles under
        ".github/workflows/macos-mlx.yml", // the lane itself
      ],
    },
  ];
  for (const { path, allowed } of lanes) {
    const lane = await source(path);
    // Only steps a pull_request actually executes may justify a PR path entry. A
    // dispatch-only calibration build that reaches a member is not PR coverage of it, so
    // drop every step block gated on workflow_dispatch before scanning (same step-splitting
    // idiom as the capability-dump ordering check above).
    //
    // POLARITY MATTERS, and it did not used to (sc-18691). This filter was a bare substring test
    // for `github.event_name == 'workflow_dispatch'` inside the step's `if:`. sc-18691 added the
    // opposite polarity to windows-candle.yml -- `!(github.event_name == 'workflow_dispatch' &&
    // inputs.provision_snapshot && !inputs.run_five_rung_reference)`, which skips the compile chain
    // for a weights-only dispatch and therefore RUNS on every PR and push. The substring test read
    // those two forms as identical, dropped all six compile steps, and left this audit with zero
    // cargo invocations to reason about -- it survived only because of the `invocations.length > 0`
    // assertion below, which is exactly the vacuity backstop that case is for. Strip negated groups
    // before looking for the positive requirement, so "requires a dispatch" means what it says.
    const requiresDispatch = (block) => {
      const gate = block.match(/^\s*if: ([^\n]*)$/m);
      if (!gate) return false;
      return /github\.event_name == 'workflow_dispatch'/.test(gate[1].replace(/!\([^)]*\)/g, ""));
    };
    const blocks = lane.split(/\n {6}- (?=name: |uses: )/);
    const prSteps = blocks.filter((block) => !requiresDispatch(block)).join("\n");
    // Strip comment lines, then re-join backslash line continuations so a `-p <pkg>` split
    // across lines cannot degrade into a "package-less" invocation (which the rule below
    // would over-widen into the whole default-member set).
    const executable = unwrapCudaCargoCommands(prSteps
      .split("\n")
      .filter((line) => !/^\s*#/.test(line))
      .join("\n")
      .replace(/\\\n\s*/g, " "));
    // LINE-INITIAL commands only. An `echo`ed fix-it message that merely QUOTES a
    // package-less `cargo test` must not count as a workspace-wide build — counting it
    // would quietly widen `covered` to every default member and defuse this whole guard.
    const invocations = [
      ...executable.matchAll(/^\s*(?:run: )?cargo +(?:test|check|clippy|build|run)\b[^\n]*/gm),
    ];
    assert.ok(invocations.length > 0, `${path} must contain cargo invocations to audit against`);
    const built = new Set();
    for (const [invocation] of invocations) {
      const packages = [...invocation.matchAll(/(?:-p|--package)[ =]([A-Za-z0-9_-]+)/g)];
      if (packages.length === 0) {
        // A package-less build/test/lint acts on the whole default-member set — that is
        // exactly macos-mlx.yml's hosted workspace-wide `cargo test` / `cargo clippy`.
        for (const dir of defaultMemberDirs) built.add(dir);
      } else {
        for (const [, pkg] of packages) {
          const dir = dirOf.get(pkg);
          assert.ok(dir, `${path} invokes cargo on ${pkg}, which is not a workspace member`);
          built.add(dir);
        }
      }
    }
    const covered = closure(built);

    const anchorAt = lane.indexOf("paths: &");
    assert.ok(anchorAt > 0, `${path} must declare a paths anchor`);
    const anchorBlock = lane.slice(anchorAt, lane.indexOf("pull_request:"));
    const declared = [...anchorBlock.matchAll(/^ {6}- "([^"]+)"$/gm)].map((entry) => entry[1]);
    assert.ok(declared.length > 0, `${path} must declare path filters`);
    // Completeness: an unquoted entry (`- apps/x/**`) or a trailing inline comment would
    // fail the parse above and slip past this audit entirely. Every list item must be a
    // bare quoted string, or the "EVERY paths entry" contract is fiction.
    const entryLines = anchorBlock.split("\n").filter((line) => /^ {6}- /.test(line));
    assert.equal(
      declared.length,
      entryLines.length,
      `${path}: every paths entry must be a bare double-quoted string so this audit can ` +
        "parse it; rewrite the unmatched entries.",
    );

    for (const glob of declared) {
      if (!/^(?:crates|apps)\//.test(glob)) {
        assert.ok(
          allowed.includes(glob),
          `${path} watches ${JSON.stringify(glob)}, which is neither a workspace path this job ` +
            "builds nor a declared non-cargo entry. If a step really reads it, add it to this " +
            "test's allow-list WITH the reason; symmetry with the sibling lane is not one (sc-17592).",
        );
        continue;
      }
      // Judge the entry by every member it can wake the lane for: a glob wakes a member if
      // it can match the member's own manifest (`<dir>/Cargo.toml` — every member has one)
      // or if it names a path INSIDE the member (a legitimate narrowing like
      // "crates/x/tests/**", which cannot match the manifest but still wakes only that member).
      const woken = memberDirs.filter(
        (dir) => matches(glob, `${dir}/Cargo.toml`) || glob.startsWith(`${dir}/`),
      );
      assert.ok(
        woken.length > 0,
        `${path} watches ${JSON.stringify(glob)}, which matches no workspace member — dead ` +
          "weight or a typo.",
      );
      for (const dir of woken) {
        assert.ok(
          covered.has(dir),
          `${path} triggers on ${dir} via ${JSON.stringify(glob)}, but no cargo invocation in ` +
            "that workflow builds it, directly or through a path dependency. That wakes a whole " +
            "self-hosted job for an edit it cannot cover — exactly how apps/rust-worker/** sat " +
            "on the candle lane (sc-17703). Narrow the entry, or make the job build the member.",
        );
      }
    }
  }
});

test("the Rust toolchain is pinned to one concrete version, everywhere", async () => {
  // sc-17717. `channel = "stable"` let the effective toolchain move with NO file changing:
  // hosted lanes' dtolnay steps installed whatever stable was current at run time while the
  // self-hosted boxes used whatever was on disk — so lanes could compile the same commit
  // with DIFFERENT rustcs, and a new stable's clippy lints could red `-D warnings` lanes on
  // unrelated PRs. Three properties pinned here:
  //
  //   1. rust-toolchain.toml's channel is a concrete x.y.z, never a floating channel.
  //   2. Every workflow's dtolnay `toolchain:` input equals that exact version — a
  //      straggler left at `stable` double-installs on every hosted job and re-floats the
  //      persistent Macs. Deriving the expectation from rust-toolchain.toml means a bump
  //      only has to edit files, never this test.
  //   3. Every dtolnay step HAS a `toolchain:` input. Omitting it makes the action fall
  //      back to its tag (the pinned SHA tracks dtolnay's `stable` branch), which
  //      reintroduces the float without the word "stable" appearing anywhere.
  //
  // The rustfmt/clippy components ride along: the self-hosted boxes pre-install the pin
  // with both (see the bump recipe in rust-toolchain.toml), and clippy lanes assume them.
  const toolchainFile = await source("rust-toolchain.toml");
  const channelMatch = toolchainFile.match(/^channel = "([^"]+)"$/m);
  assert.ok(channelMatch, "rust-toolchain.toml must declare a channel");
  const pin = channelMatch[1];
  assert.match(
    pin,
    /^\d+\.\d+\.\d+$/,
    "rust-toolchain.toml must pin a concrete x.y.z version. 'stable' floats: the effective " +
      "toolchain then changes with no file changing, which no CI trigger can catch (sc-17717).",
  );
  assert.match(
    toolchainFile,
    /^components = \["rustfmt", "clippy"\]$/m,
    "the pin must carry rustfmt and clippy — the fmt gate and every -D warnings lane assume them",
  );

  const workflowFiles = (await readdir(new URL("../.github/workflows/", import.meta.url)))
    .filter((file) => file.endsWith(".yml") || file.endsWith(".yaml"))
    .sort();
  assert.ok(workflowFiles.length > 0, "no workflows found — the audit would be vacuous");
  let inputsSeen = 0;
  for (const file of workflowFiles) {
    const workflow = await source(`.github/workflows/${file}`);
    const dtolnaySteps = [...workflow.matchAll(/uses: dtolnay\/rust-toolchain@/g)].length;
    const inputs = [...workflow.matchAll(/^\s+toolchain: (.+)$/gm)].map((entry) => entry[1]);
    assert.equal(
      inputs.length,
      dtolnaySteps,
      `${file}: every dtolnay/rust-toolchain step needs an explicit toolchain: input — ` +
        "omitting it falls back to the action tag's floating stable.",
    );
    for (const value of inputs) {
      inputsSeen += 1;
      if (file === "server-candle-linux.yml" && value === "${{ steps.h3_admission_toolchain.outputs.channel }}") {
        // This one manual CPU route reads the checkout pin directly, so a main toolchain sync
        // cannot leave a stale literal. Other expressions/floating channels remain forbidden.
        assertH3RootToolchainReader(workflowJob(workflow, "h3-admission-proof"));
        continue;
      }
      assert.equal(
        value,
        `"${pin}"`,
        `${file}: toolchain input ${value} must be "${pin}" (quoted), the version ` +
          "rust-toolchain.toml pins — one version everywhere, bumped together.",
      );
    }
  }
  assert.ok(inputsSeen > 0, "no toolchain inputs found anywhere — the lockstep audit is vacuous");
});

// ---------------------------------------------------------------------------------------------
// REQUIRED CHECKS AND THE MERGE QUEUE (sc-17014)
//
// A check can only be REQUIRED if it reports on every gated event. GitHub distinguishes the two
// ways a check can go missing, and only one of them is safe:
//   * job skipped by `if:`            -> Success, satisfies a required check;
//   * workflow skipped by `paths:`    -> Pending forever, blocks the PR.
// The merge queue adds a second, louder failure mode: it evaluates the same required set against
// `gh-readonly-queue/main/**`, so a lane with no `merge_group:` trigger strands the group until
// `check_response_timeout_minutes` evicts its entries — silently re-ordering the queue.
//
// So every required lane must (a) trigger on merge_group, (b) NOT path-filter its pull_request
// trigger, and (c) gate its expensive jobs on the shared `changes` relevance job instead.
// ---------------------------------------------------------------------------------------------

/** Lanes whose jobs are (or are intended to be) required status checks. */
const REQUIRED_LANES = [
  { path: ".github/workflows/macos-mlx.yml", anchor: "mlx_paths" },
  { path: ".github/workflows/desktop-windows.yml", anchor: "desktop_paths" },
  { path: ".github/workflows/desktop-linux-check.yml", anchor: "desktop_linux_check_paths" },
  { path: ".github/workflows/desktop-macos-check.yml", anchor: "desktop_macos_check_paths" },
];

const REQUIRED_WORKFLOWS = [
  ".github/workflows/check.yml",
  ...REQUIRED_LANES.map(({ path }) => path),
];

function stripYamlComment(line) {
  let quote;
  for (let i = 0; i < line.length; i += 1) {
    const char = line[i];
    if (quote === '"' && char === "\\") {
      i += 1;
    } else if (quote === "'" && char === "'" && line[i + 1] === "'") {
      i += 1;
    } else if (quote && char === quote) {
      quote = undefined;
    } else if (!quote && (char === '"' || char === "'")) {
      quote = char;
    } else if (!quote && char === "#" && (i === 0 || /\s/.test(line[i - 1]))) {
      return line.slice(0, i).trimEnd();
    }
  }
  return line;
}

function yamlScalar(value, context) {
  const scalar = value.trim();
  assert.ok(scalar.length > 0, `${context}: empty branch pattern`);
  if (scalar.startsWith('"')) {
    assert.ok(scalar.endsWith('"'), `${context}: unterminated double-quoted branch pattern`);
    return JSON.parse(scalar);
  }
  if (scalar.startsWith("'")) {
    assert.ok(scalar.endsWith("'"), `${context}: unterminated single-quoted branch pattern`);
    return scalar.slice(1, -1).replaceAll("''", "'");
  }
  assert.doesNotMatch(
    scalar,
    /[\[\]{},]/,
    `${context}: unsupported branch-pattern syntax; refusing to assume feature PR coverage`,
  );
  return scalar;
}

function splitFlowItems(value, context) {
  const items = [];
  let quote;
  let squareDepth = 0;
  let curlyDepth = 0;
  let start = 0;
  for (let i = 0; i < value.length; i += 1) {
    const char = value[i];
    if (quote === '"' && char === "\\") {
      i += 1;
    } else if (quote === "'" && char === "'" && value[i + 1] === "'") {
      i += 1;
    } else if (quote && char === quote) {
      quote = undefined;
    } else if (!quote && (char === '"' || char === "'")) {
      quote = char;
    } else if (!quote && char === "[") {
      squareDepth += 1;
    } else if (!quote && char === "]") {
      squareDepth -= 1;
    } else if (!quote && char === "{") {
      curlyDepth += 1;
    } else if (!quote && char === "}") {
      curlyDepth -= 1;
    } else if (!quote && char === "," && squareDepth === 0 && curlyDepth === 0) {
      items.push(value.slice(start, i).trim());
      start = i + 1;
    }
    assert.ok(squareDepth >= 0 && curlyDepth >= 0, `${context}: unbalanced flow collection`);
  }
  assert.ok(!quote && squareDepth === 0 && curlyDepth === 0, `${context}: unclosed flow collection`);
  items.push(value.slice(start).trim());
  return items.filter(Boolean);
}

function branchSequence(value, context) {
  const sequence = value.trim();
  assert.match(
    sequence,
    /^\[.*\]$/,
    `${context}: branch filters must use an explicit sequence; refusing to guess`,
  );
  return splitFlowItems(sequence.slice(1, -1), context).map((item) => yamlScalar(item, context));
}

function flowPullRequestFilters(value, context) {
  assert.match(
    value,
    /^\{.*\}$/,
    `${context}: unsupported pull_request value; refusing to assume feature PR coverage`,
  );
  let branches;
  let hasBranchesIgnore = false;
  for (const item of splitFlowItems(value.slice(1, -1), context)) {
    const separator = item.indexOf(":");
    assert.ok(separator > 0, `${context}: malformed pull_request flow mapping`);
    const key = yamlScalar(item.slice(0, separator), context);
    const rawValue = item.slice(separator + 1);
    if (key === "<<") {
      assert.fail(`${context}: inherited pull_request filters cannot prove feature PR coverage`);
    } else if (key === "branches") {
      assert.equal(branches, undefined, `${context}: duplicate branches filter`);
      branches = branchSequence(rawValue, `${context} branches`);
    } else if (key === "branches-ignore") {
      hasBranchesIgnore = true;
    }
  }
  return { branches, hasBranchesIgnore };
}

// This is deliberately a narrow reader, not a general YAML parser. It accepts the block and
// single-line flow forms used by Actions, strips real comments without stripping quoted `#`, and
// throws on aliases or syntax it cannot prove safe. A required check must fail closed here: treating
// an unknown shape as unfiltered could leave every feature-target PR permanently Pending.
function pullRequestBranchFilters(workflow, context) {
  const lines = workflow.split(/\r?\n/).map(stripYamlComment);
  const onDeclarations = lines
    .map((line, index) => (/^on\s*:/.test(line) ? index : -1))
    .filter((index) => index >= 0);
  assert.equal(
    onDeclarations.length,
    1,
    `${context}: required workflow must declare one top-level on mapping`,
  );
  const [onAt] = onDeclarations;
  const onDeclaration = /^on\s*:\s*(.*)$/.exec(lines[onAt]);
  assert.equal(
    onDeclaration[1].trim(),
    "",
    `${context}: flow-style top-level on mappings are unsupported; refusing to guess`,
  );

  let onEnd = lines.length;
  for (let i = onAt + 1; i < lines.length; i += 1) {
    if (lines[i].trim() && /^\S/.test(lines[i])) {
      onEnd = i;
      break;
    }
  }
  const eventLines = lines.slice(onAt + 1, onEnd).filter((line) => line.trim());
  assert.ok(eventLines.length > 0, `${context}: top-level on mapping is empty`);
  const eventIndent = Math.min(...eventLines.map((line) => /^ */.exec(line)[0].length));
  assert.ok(eventIndent > 0, `${context}: malformed top-level on mapping`);

  const pullRequestDeclarations = [];
  for (let i = onAt + 1; i < onEnd; i += 1) {
    const line = lines[i];
    if (!line.trim()) continue;
    const indent = /^ */.exec(line)[0].length;
    assert.ok(indent >= eventIndent, `${context}: inconsistent event indentation`);
    if (indent !== eventIndent) continue;
    const declaration = /^\s*((?:"[^"]*"|'[^']*'|[A-Za-z0-9_-]+))\s*:\s*(.*)$/.exec(line);
    assert.ok(declaration, `${context}: unrecognized event declaration: ${line.trim()}`);
    if (yamlScalar(declaration[1], context) === "pull_request") {
      pullRequestDeclarations.push({ index: i, inline: declaration[2].trim() });
    }
  }
  assert.equal(
    pullRequestDeclarations.length,
    1,
    `${context}: top-level on mapping must declare pull_request exactly once`,
  );
  const [{ index: pullRequestAt, inline }] = pullRequestDeclarations;
  if (inline) return flowPullRequestFilters(inline, context);

  let pullRequestEnd = onEnd;
  for (let i = pullRequestAt + 1; i < onEnd; i += 1) {
    if (!lines[i].trim()) continue;
    const indent = /^ */.exec(lines[i])[0].length;
    if (indent === eventIndent) {
      pullRequestEnd = i;
      break;
    }
    assert.ok(indent > eventIndent, `${context}: inconsistent pull_request indentation`);
  }
  const childLines = lines.slice(pullRequestAt + 1, pullRequestEnd).filter((line) => line.trim());
  if (childLines.length === 0) return { branches: undefined, hasBranchesIgnore: false };
  const childIndent = Math.min(...childLines.map((line) => /^ */.exec(line)[0].length));
  assert.ok(childIndent > eventIndent, `${context}: malformed pull_request mapping`);

  let branches;
  let hasBranchesIgnore = false;
  for (let i = pullRequestAt + 1; i < pullRequestEnd; i += 1) {
    const line = lines[i];
    if (!line.trim()) continue;
    const indent = /^ */.exec(line)[0].length;
    assert.equal(
      indent,
      childIndent,
      `${context}: unrecognized pull_request child line: ${line.trim()}`,
    );
    const keyMatch = /^((?:"[^"]*"|'[^']*'|[A-Za-z0-9_-]+|<<))\s*:\s*(.*)$/.exec(
      line.slice(childIndent),
    );
    assert.ok(keyMatch, `${context}: unrecognized pull_request child line: ${line.trim()}`);
    const key = yamlScalar(keyMatch[1], context);
    if (key === "<<") {
      assert.fail(`${context}: inherited pull_request filters cannot prove feature PR coverage`);
    }

    const values = [];
    if (keyMatch[2].trim()) {
      if (key === "branches" || key === "branches-ignore") {
        values.push(...branchSequence(keyMatch[2], `${context} ${key}`));
      }
    } else {
      let nestedIndent;
      for (let j = i + 1; j < pullRequestEnd; j += 1) {
        if (!lines[j].trim()) continue;
        const indent = /^ */.exec(lines[j])[0].length;
        if (indent <= childIndent) break;
        nestedIndent ??= indent;
        assert.equal(
          indent,
          nestedIndent,
          `${context}: inconsistent indentation under pull_request ${key}`,
        );
        const item = /^-\s+(.+)$/.exec(lines[j].slice(nestedIndent));
        assert.ok(item, `${context}: unrecognized value under pull_request ${key}`);
        if (key === "branches" || key === "branches-ignore") {
          values.push(yamlScalar(item[1], `${context} ${key}`));
        }
        i = j;
      }
    }

    if (key === "branches") {
      assert.equal(branches, undefined, `${context}: duplicate branches filter`);
      branches = values;
    } else if (key === "branches-ignore") {
      hasBranchesIgnore = true;
    }
  }
  return { branches, hasBranchesIgnore };
}

function assertFeaturePullRequestCoverage(workflow, context) {
  const { branches, hasBranchesIgnore } = pullRequestBranchFilters(workflow, context);
  assert.equal(
    hasBranchesIgnore,
    false,
    `${context}: branches-ignore is not allowed on a required workflow because it can exclude ` +
      "feature integration PRs",
  );
  if (!branches) return;
  assert.ok(branches.includes("main"), `${context}: its PR base filter must retain main`);
  assert.ok(
    branches.includes("feature/*"),
    `${context}: its PR base filter must include feature/* so the required check reports on ` +
      "story PRs into a feature integration branch",
  );
  assert.equal(
    branches.some((pattern) => pattern.startsWith("!")),
    false,
    `${context}: negative branch filters cannot prove coverage of every feature integration PR`,
  );
}

function assertWindowsResolvedCacheRuntimeCoverage(workflow, context) {
  const lines = workflow.split("\n");
  const buildStart = lines.findIndex((line) => line === "  build-windows:");
  assert.ok(buildStart >= 0, `${context}: build-windows job must be present`);
  const nextJob = lines
    .slice(buildStart + 1)
    .findIndex((line) => /^  [A-Za-z0-9_-]+:\s*$/.test(line));
  assert.ok(nextJob >= 0, `${context}: build-windows job must have a following job boundary`);
  const requiredBuild = lines
    .slice(buildStart, buildStart + 1 + nextJob)
    .filter((line) => !/^\s*#/.test(line))
    .join("\n");
  assert.match(
    requiredBuild,
    /^ {8}run: "cargo test -p sceneworks-core model_artifacts::resolved_cache:: -- --test-threads=1"$/m,
    `${context}: required build-windows must execute both the durable-store and native ` +
      "materialization safety suites, not only compile or select one half",
  );
}

test("every required workflow reports on feature-target pull requests", async () => {
  for (const path of REQUIRED_WORKFLOWS) {
    assertFeaturePullRequestCoverage(await source(path), path);
  }
});

test("feature-target coverage rejects inline and multiline branches-ignore filters", () => {
  for (const workflow of [
    'on:\n  pull_request:\n    branches-ignore: ["feature/*"]\n',
    'on:\n  pull_request:\n    branches-ignore:\n      - "feature/*"\n',
    'on:\n  pull_request: { branches-ignore: ["feature/*"] }\n',
  ]) {
    assert.throws(
      () => assertFeaturePullRequestCoverage(workflow, "mutated workflow"),
      /branches-ignore/,
    );
  }
});

test("feature-target coverage ignores comments and rejects negative or main-only filters", () => {
  for (const [workflow, error] of [
    ['on:\n  pull_request:\n    branches: [main] # "feature/*"\n', /must include feature\/\*/],
    [
      'on:\n  pull_request:\n    # branches: [main, "feature/*"]\n    branches: [main]\n',
      /must include feature\/\*/,
    ],
    [
      'on:\n  pull_request:\n    branches: [main, "feature/*", "!feature/*"]\n',
      /negative branch filters/,
    ],
    ['on:\n  pull_request: { branches: [main] } # "feature/*"\n', /must include feature\/\*/],
  ]) {
    assert.throws(() => assertFeaturePullRequestCoverage(workflow, "mutated workflow"), error);
  }
});

test("feature-target coverage cannot be supplied by a job named pull_request", () => {
  const workflow = [
    "on:",
    "  push:",
    "jobs:",
    "  pull_request:",
    '    branches: [main, "feature/*"]',
  ].join("\n");
  assert.throws(
    () => assertFeaturePullRequestCoverage(workflow, "mutated workflow"),
    /top-level on mapping must declare pull_request exactly once/,
  );
});

test("feature-target coverage parses arbitrary child indentation and rejects malformed children", () => {
  assert.throws(
    () =>
      assertFeaturePullRequestCoverage(
        "on:\n  pull_request:\n   branches: [main]\n",
        "three-space mutation",
      ),
    /must include feature\/\*/,
  );
  assert.doesNotThrow(() =>
    assertFeaturePullRequestCoverage(
      'on:\n  pull_request:\n   branches: [main, "feature/*"]\n',
      "three-space workflow",
    ),
  );
  assert.throws(
    () =>
      assertFeaturePullRequestCoverage(
        'on:\n  pull_request:\n   branches [main, "feature/*"]\n',
        "malformed workflow",
      ),
    /unrecognized pull_request child line/,
  );
});

test("feature-target coverage accepts unfiltered, block, and flow branch declarations", () => {
  for (const workflow of [
    "on:\n  pull_request:\n  push:\n    branches: [main]\n",
    'on:\n  pull_request:\n    branches:\n      - main\n      - "feature/*"\n',
    'on:\n  pull_request:\n    branches: [main, "feature/*"]\n    types: [opened, synchronize]\n',
    'on:\n  pull_request: { branches: [main, "feature/*"], types: [opened] }\n',
  ]) {
    assert.doesNotThrow(() => assertFeaturePullRequestCoverage(workflow, "valid workflow"));
  }
});

test("every required lane reports on the merge queue and drops its PR path filter", async () => {
  for (const { path } of REQUIRED_LANES) {
    const lane = await source(path);
    assert.match(
      lane,
      /^ {2}merge_group:$/m,
      `${path}: a required check with no merge_group: trigger strands every queued entry until ` +
        "check_response_timeout_minutes evicts it.",
    );
    // The pull_request trigger must carry no `paths:` — anchor definition or alias. A filtered
    // workflow's check sits Pending forever, which is the deadlock this whole restructure exists
    // to avoid. Scoped to the pull_request block so `push:` keeping its filter stays legal.
    const prAt = lane.indexOf("\n  pull_request:");
    assert.ok(prAt > 0, `${path} must declare a pull_request trigger`);
    const prBlock = lane.slice(prAt + 1).split(/\n {2}(?=[a-z_]+:)/)[0];
    assert.doesNotMatch(
      prBlock,
      /^\s+paths:/m,
      `${path}: the pull_request trigger must NOT be path-filtered — its check would stay ` +
        "Pending instead of passing. Filter in the `changes` job instead.",
    );
  }
});

test("every required lane delegates its path filter to the shared gate, with a real anchor", async () => {
  const { parseWorkflowPaths } = await import("./merge-group-relevance.mjs");
  for (const { path, anchor } of REQUIRED_LANES) {
    const lane = await source(path);
    assert.match(
      lane,
      /uses: \.\/\.github\/workflows\/changed-paths\.yml/,
      `${path} must call the shared changed-paths gate rather than re-implementing it`,
    );
    // The gate reads the lane's own anchor at runtime, so a typo in either input silently turns
    // the filter into a permanent "run everything" — safe, but dead. Pin both against the file.
    const declared = /lane: (\S+)\s+anchor: (\S+)/.exec(lane);
    assert.ok(declared, `${path} must pass both lane: and anchor: to the gate`);
    assert.equal(declared[1], path, `${path}: the gate must be pointed at its own lane file`);
    assert.equal(declared[2], anchor, `${path}: gate anchor input must be ${anchor}`);
    assert.ok(
      parseWorkflowPaths(lane, declared[2]).length > 0,
      `${path} has no \`paths: &${declared[2]}\` anchor for the gate to read`,
    );
    // A gate nothing consumes is decoration.
    assert.match(
      lane,
      /needs\.changes\.outputs\.relevant == 'true'/,
      `${path}: at least one job must be conditioned on the gate's verdict`,
    );
  }
});

test("dropping the PR path filter did not expose the self-hosted pools", async () => {
  // This is the hazard the restructure creates. The pull_request `paths:` filter used to be what
  // kept docs-only PRs off the two-Mac `nax` pool and the `cuda` pool; with it gone, ONLY the
  // `changes` gate does. A self-hosted job that forgot `needs: changes` would run on every PR.
  const mlx = await source(".github/workflows/macos-mlx.yml");
  // Pin the two PROPERTIES, not the spelling: nax-worker must be excluded from merge groups AND
  // consult the gate. A spelling-exact assertion broke the moment the fail-open clause was added,
  // which is the wrong kind of brittleness for a guard protecting a developer's daily driver.
  const naxCondition = [...mlx.matchAll(/^ {4}if: (\$\{\{[^\n]*\}\})$/gm)]
    .map((match) => match[1])
    .find((condition) => condition.includes("github.event_name != 'merge_group'"));
  assert.ok(
    naxCondition,
    "nax-worker must stay excluded from merge groups — the two-Mac nax pool is not queue capacity.",
  );
  assert.match(
    naxCondition,
    /needs\.changes/,
    "nax-worker must consult the `changes` gate — without it, every docs-only PR now wakes the " +
      "two-Mac nax pool, because the pull_request path filter that used to do this is gone.",
  );
  assert.match(
    naxCondition,
    /github\.event\.pull_request\.base\.ref == 'main'/,
    "nax-worker must not auto-run for story PRs targeting feature/*; capture NAX evidence with " +
      "an explicit dispatch at the frozen feature head, then run it again on the final PR to main.",
  );

  const desktop = await source(".github/workflows/desktop-windows.yml");
  // package-windows is main + dispatch only. Before merge_group existed, `!= 'pull_request'`
  // expressed that; it no longer does, and this job is the heavy candle/CUDA package on the
  // `cuda` pool. It must exclude merge_group explicitly.
  assert.match(
    desktop,
    /if: \$\{\{ github\.event_name != 'pull_request' && github\.event_name != 'merge_group' \}\}/,
    "package-windows must exclude merge_group explicitly, or every queued entry wakes the " +
      "candle/CUDA packaging job on the self-hosted cuda pool.",
  );
  // …and its cheap sibling must NOT skip on merge groups, or the required check passes vacuously.
  assert.match(
    desktop,
    /github\.event_name == 'pull_request' \|\| github\.event_name == 'merge_group'/,
    "build-windows is the required check; it must actually run on the speculative merge rather " +
      "than skip into a free Success.",
  );
  assertWindowsResolvedCacheRuntimeCoverage(desktop, ".github/workflows/desktop-windows.yml");
});

test("Windows resolved-cache coverage rejects either narrowed test module", async () => {
  const workflow = await source(".github/workflows/desktop-windows.yml");
  for (const narrowed of [
    "model_artifacts::resolved_cache::tests::",
    "model_artifacts::resolved_cache::materialization::tests::",
  ]) {
    const mutated = workflow.replace("model_artifacts::resolved_cache:: --", `${narrowed} --`);
    assert.notEqual(mutated, workflow, "the workflow mutation must replace the widened filter");
    assert.throws(
      () => assertWindowsResolvedCacheRuntimeCoverage(mutated, `${narrowed} mutation`),
      /execute both the durable-store and native materialization safety suites/,
    );
  }

  const decoy = workflow
    .replace(
      '        run: "cargo test -p sceneworks-core model_artifacts::resolved_cache:: -- --test-threads=1"',
      '        run: "cargo test -p sceneworks-core model_artifacts::resolved_cache::tests:: -- --test-threads=1"\n' +
        '        # run: "cargo test -p sceneworks-core model_artifacts::resolved_cache:: -- --test-threads=1"',
    )
    .replace(
      "\n  package-windows:",
      '\n  decoy-resolved-cache:\n    steps:\n      - run: "cargo test -p sceneworks-core model_artifacts::resolved_cache:: -- --test-threads=1"\n\n  package-windows:',
    );
  assert.throws(
    () => assertWindowsResolvedCacheRuntimeCoverage(decoy, "comment and sibling decoy mutation"),
    /execute both the durable-store and native materialization safety suites/,
  );
});

test("windows-candle stays out of the queue and out of the required set", async () => {
  // ~24m median, p90 32m (measured 2026-08-05 over 85 runs) against a 60m check-response timeout,
  // on the self-hosted `cuda` pool. Its merge-time stand-in is check.yml's hosted `candle`
  // typecheck. Making candle-worker required would force a merge_group: trigger here, and p90
  // queue wait (18m) + p90 run already reaches ~50m of the 60m budget.
  const candle = await source(".github/workflows/windows-candle.yml");
  assert.doesNotMatch(
    candle,
    /^ {2}merge_group:$/m,
    "windows-candle.yml must stay out of the merge queue; check.yml's `candle` job is its " +
      "merge-time stand-in. See sc-17014 for the (A)/(B)/(C) decision if this changes.",
  );
  const prAt = candle.indexOf("\n  pull_request:");
  assert.ok(prAt > 0, "windows-candle.yml must retain its pull_request trigger for final main PRs");
  const prBlock = candle.slice(prAt + 1).split(/\n {2}(?=[a-z_]+:)/)[0];
  assert.match(prBlock, /^ {4}branches: \[main\]$/m);
  assert.doesNotMatch(
    prBlock,
    /feature\/\*/,
    "windows-candle must not auto-run on feature story PRs; dispatch it at the frozen feature head.",
  );
  assert.match(
    candle.slice(0, candle.indexOf("\njobs:")),
    /^ {2}workflow_dispatch:$/m,
    "windows-candle must remain dispatchable for authoritative final-head evidence.",
  );
});

test("the always-on lanes stay unfiltered so they can be required", async () => {
  const check = await source(".github/workflows/check.yml");
  assert.match(check, /^ {2}merge_group:$/m, "check.yml carries web + parity + candle");
  // check.yml has never had path filters, and must not grow one: all three of its jobs are
  // required, and a filter would strand them Pending.
  assert.doesNotMatch(
    check.slice(check.indexOf("on:"), check.indexOf("jobs:")),
    /paths:/,
    "check.yml must stay unfiltered — web, parity and candle are all required checks",
  );
});

test("a broken relevance gate runs the lane instead of silently passing its required check", async () => {
  // The false-green one level up. In GitHub Actions a job whose `needs:` FAILED is skipped, and a
  // skipped job reports Success — which SATISFIES a required status check. So a gate that dies
  // (checkout failure, dead runner, a syntax error in the reusable workflow) would skip the lane
  // and turn its required check green without running anything.
  //
  // Every gated job must therefore fail OPEN: `!cancelled()` to survive a failed dependency at all,
  // plus a `result != 'success'` clause so a non-green gate means RUN rather than skip. This
  // mirrors merge-group-relevance.mjs's own internal fallback, where an unparseable anchor or a
  // failed diff also runs the lane.
  for (const { path } of REQUIRED_LANES) {
    const lane = await source(path);
    const conditions = [...lane.matchAll(/^ {4}if: (\$\{\{ [^\n]*needs\.changes[^\n]*\}\})$/gm)].map(
      (match) => match[1],
    );
    assert.ok(
      conditions.length > 0,
      `${path}: expected at least one job conditioned on the changes gate`,
    );
    for (const condition of conditions) {
      assert.match(
        condition,
        /!cancelled\(\)/,
        `${path}: gated job must use !cancelled(), or a FAILED gate skips it — and a skipped job ` +
          "satisfies a required check, so the lane silently never runs.",
      );
      assert.match(
        condition,
        /needs\.changes\.result != 'success'/,
        `${path}: gated job must run when the gate did not succeed. A bare ` +
          "`relevant == 'true'` treats a broken gate as 'not relevant' — a false green.",
      );
    }
  }
});

test("hosted required checks do not skip fork PRs into a vacuous green", async () => {
  // A same-repo guard on a REQUIRED check is a false green: the fork PR matches it, the job is
  // SKIPPED, and a skipped job reports Success. `macos-checks` carried one justified by
  // "SceneWorks/inference is private, a fork cannot read it" — which is not true. The repo is
  // public and was never intended to be private; the pinned rev fetches with no token at all, and
  // also with the EMPTY token a fork PR supplies.
  //
  // Self-hosted jobs are the exception and MUST keep their guards: untrusted code on a persistent
  // box is a real concern that has nothing to do with repo visibility.
  const mlx = await source(".github/workflows/macos-mlx.yml");
  const macosChecks = mlx.slice(mlx.indexOf("  macos-checks:"), mlx.indexOf("  nax-worker:"));
  assert.ok(macosChecks.length > 0, "macos-checks job not found");
  assert.doesNotMatch(
    macosChecks,
    /head\.repo\.full_name/,
    "macos-checks is a HOSTED required check — a same-repo guard makes a fork PR skip it, and a " +
      "skipped job satisfies the required check, so the macOS verdict goes green having run nothing.",
  );
  // Positive half, so this never reads as "guards are bad".
  const nax = mlx.slice(mlx.indexOf("  nax-worker:"));
  assert.match(
    nax,
    /head\.repo\.full_name/,
    "nax-worker MUST keep its same-repo guard — fork code must not execute on the nax pool.",
  );
  assert.match(
    await source(".github/workflows/windows-candle.yml"),
    /head\.repo\.full_name/,
    "candle-worker MUST keep its same-repo guard — fork code must not execute on the cuda pool.",
  );
});

test("the FLUX.2 composition audit still runs, and is still wired into a lane", async () => {
  // sc-17607's composition check answers "which provider is registered under `flux2_dev`" — a
  // question no code digest can answer in either direction, which is why it is a pointer-identity
  // test rather than part of the calibration closure. It is NOT an invalidation mechanism and
  // survived sc-17774's removal of the per-model ones.
  //
  // Its liveness guard did not, at first: it lived in `scripts/inference-artifact-audit.test.mjs`,
  // which sc-17774 deleted along with the flux2-only audit tooling that file existed to grade. The
  // guard itself was never about that tooling, so it is restored here — in a file every lane runs.
  //
  // Why it has to live OUTSIDE the module: `flux2_composition_audit` is
  // `cfg(all(test, not(macos), backend-candle))`, so no macOS or non-candle lane executes anything
  // in it. Deleting its tests, or mistyping its cfg, would fail nothing anywhere.
  //
  // Named `#[test]` functions rather than keywords, because every keyword also appears in that
  // module's own prose — a substring check would pass with all three tests deleted.
  const composition = await source("crates/sceneworks-worker/src/flux2_composition_audit.rs");
  for (const name of [
    "the_bundle_routes_flux2_dev_to_the_provider_the_calibration_measured",
    "the_bundle_keeps_flux2_devs_memory_strategy_route_intact",
    "the_audited_composition_is_the_full_cuda_bundle",
  ]) {
    assert.match(
      composition,
      new RegExp(`#\\[test\\]\\s*\\n\\s*fn ${name}\\(`),
      `the composition audit must still RUN ${name}, not merely mention it`,
    );
  }
  const workerLib = await source("crates/sceneworks-worker/src/lib.rs");
  assert.match(
    workerLib,
    /#\[cfg\(all\(test, not\(target_os = "macos"\), feature = "backend-candle"\)\)\]\s*\nmod flux2_composition_audit;/,
    "an undeclared module is compiled by no lane, so the composition check would vanish in silence",
  );
});

// sc-18808 review. The MLX LTX arm hand-copies four `limits.*` values out of
// config/manifests/builtin.models.jsonc — LTX_RESOLUTIONS, LTX_DURATIONS_SECONDS, LTX_FPS and
// LTX_DIMENSION_MULTIPLE — and DERIVES its accepted frame envelope `[97, 449]` from the durations x
// fps cross product. The derivation was the point: the envelope is not written down. But nothing
// bound the four inputs, so a limits edit in the manifest would leave the derived envelope stale and
// silently change what a real-weight video capture admits, with no test anywhere going red.
//
// The adapter crate deliberately carries two dependencies (serde_json + sha2) and cannot take
// sceneworks-core's bundled SQLite / image codecs just to reach `strip_jsonc_comments`, so the
// binding lives here, where the manifest reader already exists and `npm run check` runs it on every
// PR. Every extraction below asserts it MATCHED before it compares — a renamed constant must red,
// not silently pass with nothing to check.
// sc-22727 review: the Candle FLUX.2 arm decides PER MEMBER whether the planned tier reaches the
// loader as `LoadSpec::quantize`. The worker takes that decision from the manifest —
// `is_dense_te_tier` is `mlx.denseTextEncoderTier: true`, and `candle_quant_for_resolved_tier`
// then returns `(None, resolved_bits)` — so the flag must be that declaration's negation for every
// member. The Rust binding of the arm table to the manifest lives in a `#[test]` inside
// `candle.rs`, which cannot RUN on a Mac (the binary is `compile_error!` on macOS and
// `rust:check:candle` only typechecks), so the same binding is parsed out of the source text here,
// where it runs and can be mutation-killed on the host that writes the arm.
test("the Candle FLUX.2 arm table's tier-quant flags negate the manifest's denseTextEncoderTier", async () => {
  const manifest = JSON.parse(
    stripJsoncComments(await source("config/manifests/builtin.models.jsonc")),
  );
  const adapter = await source("crates/sceneworks-memory-adapter/src/bin/candle.rs");
  const arms = [...adapter.matchAll(/const FLUX2_[A-Z_]+_ARM: Flux2Arm = Flux2Arm \{([\s\S]*?)\n\};/g)]
    .map(([, body]) => ({
      modelId: /\bmodel_id: "([^"]+)"/.exec(body)?.[1],
      quantReachesLoader: /\btier_quant_reaches_the_loader: (true|false)/.exec(body)?.[1],
    }));
  assert.deepEqual(
    arms.map((arm) => arm.modelId),
    ["flux2_dev", "flux2_klein_9b", "flux2_klein_9b_kv"],
    "the three FLUX.2 members, in table order",
  );
  for (const arm of arms) {
    assert.ok(arm.quantReachesLoader, `${arm.modelId} must declare tier_quant_reaches_the_loader`);
    const entry = manifest.models.find((model) => model.id === arm.modelId);
    assert.ok(entry, `${arm.modelId} must be a shipped model`);
    const denseTe = entry.mlx?.denseTextEncoderTier === true;
    assert.equal(
      arm.quantReachesLoader === "true",
      !denseTe,
      `${arm.modelId}: the worker loads a dense-TE tier with Quant::None, so the fold must be off`,
    );
  }
  // Stated as data too, so the loop cannot pass by every member answering the same way.
  assert.deepEqual(arms.map((arm) => arm.quantReachesLoader), ["true", "false", "false"]);
});

// sc-22732: the Candle turnkey still family decides PER MEMBER whether the planned tier reaches the
// loader as `LoadSpec::quantize` (`TURNKEY_CANDLE_MEMBERS`). Three members mirror the worker's
// `candle_quant_for_resolved_tier` — they are not carved out and declare no
// `mlx.denseTextEncoderTier`, so the worker forwards `Some(Q4)`/`Some(Q8)`; the two Ideogram routes
// are the exception for an ENGINE reason, not a manifest one: `candle-gen-ideogram`'s exact directory
// route refuses `quantize: Some(_)` and proves the tier off the packed safetensors headers. The Rust
// binding lives in a `#[test]` inside `candle.rs`, which cannot RUN on a Mac, so the same table is
// parsed out of the source text here, where it runs and can be mutation-killed on the host that
// writes the arm.
//
// sc-22732 review item 6: the two sides DISAGREED. The adapter table said the Ideogram quant must
// not reach the loader, while `candle_quant_for_resolved_tier` did not carve the two routes out —
// their descriptor advertises `supported_quants: [Q4, Q8]`, so production sent `Some(Q4)` into
// `validate_load_shape` and every candle Ideogram q4/q8 load failed at the loader. The worker now
// carves them out beside the Chroma/SD3.5/FLUX.1 turnkeys, and the two copies are read against each
// other below, because that is the seam that let them drift.
test("the Candle turnkey member table folds the tier quant per member, and never for Ideogram", async () => {
  const manifest = JSON.parse(
    stripJsoncComments(await source("config/manifests/builtin.models.jsonc")),
  );
  const adapter = await source("crates/sceneworks-memory-adapter/src/bin/candle.rs");
  const table = /const TURNKEY_CANDLE_MEMBERS: \[TurnkeyCandleMember; 7\] = \[([\s\S]*?)\n\];/.exec(adapter);
  assert.ok(table, "candle.rs must still declare TURNKEY_CANDLE_MEMBERS");
  const consts = new Map(
    [...adapter.matchAll(/\bconst ([A-Z0-9_]+_ID): &str = "([^"]+)";/g)].map(([, name, value]) => [name, value]),
  );
  const members = [...table[1].matchAll(/provider_id: ([A-Z0-9_]+),\s*tier_quant_reaches_the_loader: (true|false)/g)]
    .map(([, name, flag]) => ({ providerId: consts.get(name), flag }));
  assert.deepEqual(
    members.map((member) => member.providerId),
    ["kolors", "ideogram_4", "ideogram_4_turbo", "lens", "lens_turbo", "qwen_image_2_1", "qwen_image_2_1_turbo"],
    "the seven turnkey members, in table order",
  );
  for (const member of members) {
    const entry = manifest.models.find((model) => model.id === member.providerId);
    assert.ok(entry, `${member.providerId} must be a shipped model`);
    assert.notEqual(
      entry.mlx?.denseTextEncoderTier,
      true,
      `${member.providerId}: a dense-TE declaration would change the worker's fold; none is declared`,
    );
    const ideogram = member.providerId.startsWith("ideogram_4");
    assert.equal(
      member.flag === "true",
      !ideogram,
      `${member.providerId}: only the Ideogram routes keep the quant off the loader`,
    );
  }
  // Stated as data too, so the loop cannot pass by every member answering the same way.
  assert.deepEqual(members.map((member) => member.flag), ["true", "false", "false", "true", "true", "true", "true"]);

  // The table is only a declaration; this is the FOLD that consumes it. sc-22732 review: nothing
  // bound the flag to the produced `LoadSpec`, so an unconditional `spec.with_quant(quant)` left
  // every assertion above green while each Ideogram capture died inside the engine's
  // `validate_load_shape`. `candle.rs#the_turnkey_candle_spec_binds_the_tier_quant_per_member` now
  // builds the spec and reads `quantize` back, but that binary is `compile_error!` on macOS and its
  // tests first RUN on the windows-candle lane — so the fold is ALSO read as source text here,
  // where it runs on the host that writes the arm and the mutation is killable before a push.
  const foldArm =
    /\(\s*KOLORS_ID\s*\|\s*IDEOGRAM_ID\s*\|\s*IDEOGRAM_TURBO_ID\s*\|\s*LENS_ID\s*\|\s*LENS_TURBO_ID\s*\|\s*QWEN_IMAGE_2_1_ID\s*\|\s*QWEN_IMAGE_2_1_TURBO_ID,\s*Some\(quant\),\s*\) => \{([\s\S]*?)\n        \}/
      .exec(adapter);
  assert.ok(foldArm, "candle.rs must still fold the turnkey tier quant in five_rung_load_spec");
  assert.match(
    foldArm[1],
    /turnkey_candle_member\(provider_id\)[\s\S]*\.tier_quant_reaches_the_loader[\s\S]*spec\.with_quant\(quant\)[\s\S]*else[\s\S]*spec/,
    "the turnkey fold must be GATED on the member's tier_quant_reaches_the_loader, not unconditional",
  );
  // bf16 carries no quant on any member: the `None` arm hands the spec through untouched.
  assert.match(
    adapter,
    /\(\s*KOLORS_ID\s*\|\s*IDEOGRAM_ID\s*\|\s*IDEOGRAM_TURBO_ID\s*\|\s*LENS_ID\s*\|\s*LENS_TURBO_ID\s*\|\s*QWEN_IMAGE_2_1_ID\s*\|\s*QWEN_IMAGE_2_1_TURBO_ID,\s*None,\s*\) => spec,/,
    "the dense turnkey tier must bind no quant",
  );
  // The spec builder must be the pure function the Rust test can call — if the fold moves back
  // inside the loader, that test stops covering the shipped path and this says so.
  assert.match(
    adapter,
    /fn five_rung_load_spec\(\n\s+request: &Value,\n\s+provider_id: &str,\n\s+tier: &str,\n\s+root: PathBuf,\n\) -> Result<LoadSpec, String> \{/,
    "the five-rung LoadSpec must stay a pure function so its shape is directly assertable",
  );
  assert.match(
    adapter,
    /let spec = five_rung_load_spec\(request, provider_id, tier, root\)\?;/,
    "load_five_rung_generator must hand the loader exactly that spec",
  );

  // sc-22732 review item 6. The adapter's per-member flag claims what PRODUCTION does; the worker is
  // where production actually decides. Read the worker's carve-out and require it to answer the same
  // way for every one of the five members, so neither copy can be edited alone. The Rust guard
  // (`packed_turnkeys_keep_load_quantization_none_for_every_public_route`) is cfg'd to a non-macOS
  // candle build and cannot run on the host that writes either file.
  const worker = await source("crates/sceneworks-worker/src/image_jobs/memory.rs");
  const carveOut =
    /\/\/ Keep the load instruction empty while retaining the resolved artifact bits for the recipe\n[\s\S]*?if matches!\(\n\s+request\.model\.as_str\(\),\n([\s\S]*?)\n\s+\) \{\n\s+return \(None, resolved_bits\);/
      .exec(worker);
  assert.ok(carveOut, "image_jobs/memory.rs must still carve packed turnkeys out of the quant fold");
  const carved = new Set([...carveOut[1].matchAll(/"([a-z0-9_]+)"/g)].map(([, id]) => id));
  assert.ok(carved.has("chroma1_hd"), "the parsed carve-out is the packed-turnkey list");
  for (const member of members) {
    assert.equal(
      carved.has(member.providerId),
      member.flag === "false",
      `${member.providerId}: the worker carve-out and TURNKEY_CANDLE_MEMBERS.tier_quant_reaches_the_loader disagree about whether LoadSpec::quantize reaches the loader`,
    );
  }
});

// sc-22732 review item 5: both identity tables bind `tier` as a FREE VARIABLE inside their
// per-member arms, so before these guards `("kolors", "q2")` minted
// `kolors-candle-kolors-q2-staged-chatglm-unet-f32-vae-v1` — a well-formed identity no engine
// publishes — and the plan check then compared a row against it instead of refusing the coordinate.
// The Rust tests that exercise the functions cannot run here (`candle.rs` is `compile_error!` on
// macOS; `mlx.rs` needs the Metal runtime), so the guard is read as source text on the host that
// writes both arms.
test("the turnkey identity tables refuse a tier the family does not ship", async () => {
  for (const [file, signature] of [
    [
      "crates/sceneworks-memory-adapter/src/bin/candle.rs",
      /fn turnkey_calibration_fingerprint\(provider_id: &str, tier: &str\) -> Option<String> \{\n(\s+if !matches!\(tier, "bf16" \| "q4" \| "q8"\) \{\n\s+return None;\n\s+\}\n)/,
    ],
    [
      "crates/sceneworks-memory-adapter/src/bin/mlx.rs",
      /fn turnkey_calibration_fingerprint\(arm: TurnkeyArm, tier: &str\) -> Option<String> \{\n(\s+if !matches!\(tier, "bf16" \| "q4" \| "q8"\) \{\n\s+return None;\n\s+\}\n)/,
    ],
  ]) {
    const text = await source(file);
    assert.match(
      text,
      signature,
      `${file}: turnkey_calibration_fingerprint must return Option and refuse an unshipped tier BEFORE the per-member arms`,
    );
    // No arm may fall through to a synthesized identity for an unknown provider either.
    assert.ok(
      !/no turnkey member \{provider\} at tier \{tier\}"\)/.test(text)
        || /_ => return None,/.test(text),
      `${file}: an unknown turnkey provider must refuse rather than panic past the table`,
    );
  }
  // The MLX caller must consume the Option as a refusal, not unwrap it into the old String.
  const mlx = await source("crates/sceneworks-memory-adapter/src/bin/mlx.rs");
  assert.match(
    mlx,
    /let expected_fingerprint = turnkey_calibration_fingerprint\(arm, tier\)\.ok_or_else\(\|\| \{/,
    "the MLX plan check must turn a refused coordinate into an error before any weight work",
  );
});

test("the MLX LTX arm's manifest constants match the shipped ltx_2_3 limits", async () => {
  const manifest = JSON.parse(
    stripJsoncComments(await source("config/manifests/builtin.models.jsonc")),
  );
  const adapter = await source("crates/sceneworks-memory-adapter/src/bin/mlx.rs");

  const rustConst = (name) => {
    const start = adapter.indexOf(`const ${name}`);
    assert.ok(start >= 0, `${name} must still exist in the MLX adapter`);
    const equals = adapter.indexOf("=", start);
    const end = adapter.indexOf(";", equals);
    assert.ok(equals > start && end > equals, `${name} must be a simple const initializer`);
    return adapter.slice(equals + 1, end).trim();
  };
  // `[(768, 512), ...]` is a Rust tuple array; `(`/`)` -> `[`/`]` makes it JSON.
  const rustTuples = (name) => JSON.parse(rustConst(name).replaceAll("(", "[").replaceAll(")", "]"));

  const providerId = JSON.parse(rustConst("LTX_PROVIDER"));
  assert.equal(providerId, "ltx_2_3");
  const model = manifest.models.find((entry) => entry.id === providerId);
  assert.ok(model, `builtin.models.jsonc must still declare ${providerId}`);
  const limits = model.limits;
  assert.ok(limits, `${providerId} must still declare a limits block`);

  assert.deepEqual(
    rustTuples("LTX_RESOLUTIONS"),
    limits.resolutions.map((size) => size.split("x").map(Number)),
    "LTX_RESOLUTIONS is a verbatim copy of limits.resolutions",
  );
  assert.deepEqual(
    JSON.parse(rustConst("LTX_DURATIONS_SECONDS")),
    limits.durations,
    "LTX_DURATIONS_SECONDS is a verbatim copy of limits.durations",
  );
  assert.deepEqual(
    JSON.parse(rustConst("LTX_FPS")),
    limits.fps,
    "LTX_FPS is a verbatim copy of limits.fps",
  );
  assert.equal(
    Number(rustConst("LTX_DIMENSION_MULTIPLE")),
    limits.requiresDimensionsMultipleOf,
    "LTX_DIMENSION_MULTIPLE is limits.requiresDimensionsMultipleOf",
  );

  // ... and the envelope those four inputs feed. Recomputed here from the MANIFEST through the same
  // nearest-8k+1 ladder `sceneworks_core::video_request::ltx_frame_count` implements, so a limits
  // edit is caught as a changed ENVELOPE — what the arm actually admits — and not merely as a
  // changed constant.
  const snap = (raw) => {
    const frames = Math.max(raw, 9);
    const lower = frames - ((frames - 1) % 8);
    const upper = lower + 8;
    if (lower < 9) return upper;
    return frames - lower <= upper - frames ? lower : upper;
  };
  const reachable = limits.durations.flatMap((duration) =>
    limits.fps.map((fps) => snap(duration * fps)),
  );
  const productWidth = Number(rustConst("LTX_PRODUCT_CANARY_WIDTH"));
  const productHeight = Number(rustConst("LTX_PRODUCT_CANARY_HEIGHT"));
  const productFrames = Number(rustConst("LTX_PRODUCT_CANARY_FRAMES"));
  const productFps = Number(rustConst("LTX_PRODUCT_CANARY_FPS"));
  const productResolution = `${productWidth}x${productHeight}`;
  assert.equal(
    model.defaults.resolution,
    productResolution,
    "the product-envelope canary must use the shipped default resolution",
  );
  assert.ok(
    limits.resolutions.includes(productResolution),
    "the product-envelope resolution must remain inside the shipped envelope",
  );
  // The MLX arm's view: the rows macOS installs (SW-7285 adds a windows/linux Candle twin default).
  const defaultDownloads = model.downloads.filter((download) => download.default === true
    && (!Array.isArray(download.platforms) || download.platforms.includes("macos")));
  assert.equal(defaultDownloads.length, 1, "LTX must retain exactly one default artifact variant");
  assert.equal(
    defaultDownloads[0].variant,
    "q4",
    "the product-envelope canary must measure the default product artifact variant",
  );
  const productDuration = (productFrames - 1) / productFps;
  assert.ok(Number.isInteger(productDuration), "the product tuple must span an exact duration");
  assert.ok(limits.durations.includes(productDuration), "the product duration must remain shipped");
  assert.ok(limits.fps.includes(productFps), "the product FPS must remain shipped");
  assert.equal(
    snap(productDuration * productFps),
    productFrames,
    "the shipped duration/FPS snap must resolve to the exact product frame count",
  );
  assert.match(
    adapter,
    /const LTX_FRAME_ENVELOPE: \(u32, u32\) = ltx_frame_envelope\(\);/,
    "the frame envelope must stay DERIVED from the declared arrays, not written down",
  );
  const adapterWithTests = await rustSourceWithTests(new URL(
    "../crates/sceneworks-memory-adapter/src/bin/mlx.rs", import.meta.url,
  ));
  assert.match(
    rustFunctionSource(adapterWithTests, "ltx_frame_envelope_is_derived_from_the_declared_durations_and_fps"),
    new RegExp(
      `assert_eq!\\(LTX_FRAME_ENVELOPE, \\(${Math.min(...reachable)}, ${Math.max(...reachable)}\\)\\)`,
    ),
    "the pinned envelope must equal the one the shipped limits actually reach",
  );
});

test("the LTX real-weight safety canary cannot relax or masquerade as campaign evidence", async () => {
  const [adapter, runner] = await Promise.all([
    source("crates/sceneworks-memory-adapter/src/bin/mlx.rs"),
    source("scripts/run-ltx-safety-canary.mjs"),
  ]);
  const historical = JSON.parse(await source("docs/generated/ltx-mlx-video-sc-18808.json"));
  const costaged = historical.records[0].diagnostics.measurements.find(
    (entry) => entry.name === "costagedGiantsBytes",
  )?.value;
  assert.equal(costaged, 53_347_146_863, "SC-18808 historical co-staged bound changed");
  assert.match(
    adapter,
    /const LTX_CANARY_MAX_FOOTPRINT_BYTES: u64 = 53_347_146_863;/,
    "the conservative canary stop must remain byte-bound to SC-18808 co-staged arithmetic",
  );

  const campaign = rustFunctionSource(adapter, "run_ltx_with_admission");
  const ordinary = rustFunctionSource(adapter, "run_ltx");
  assert.match(
    ordinary,
    /run_ltx_with_admission\(request, LtxRunAdmission::Ordinary, &mut phases\)/,
  );
  // sc-22738: the ordinary path no longer carries an arm-local refusal (SC-19642's unconditional
  // `refuse_unsafe_ltx_capture` had no success path). What stands before the load now is the
  // PRODUCTION admission — the worker's projection against the probed host budget, decided by
  // gen-core's shared predicate — and the frozen canary profiles keep their own validators.
  assert.equal(adapter.includes(["fn", "refuse_unsafe_ltx_capture("].join(" ")), false);
  assert.ok(
    campaign.indexOf("ltx_ordinary_admission(") >= 0
      && campaign.indexOf("ltx_ordinary_admission(") < campaign.indexOf(".load(LTX_PROVIDER, &spec)"),
    "the production admission must decide before provider/weights load",
  );
  assert.match(campaign, /LtxRunAdmission::Ordinary => \{\}/, "the ordinary admission arm is empty");
  assert.ok(
    campaign.indexOf("validate_ltx_campaign_entry(") < campaign.indexOf("ltx_load_spec("),
    "the supervised entries must still validate before model-path/provider/weights access",
  );
  const campaignRows = (await Promise.all(LTX_CAMPAIGN_PLANS.map(async (name) =>
    JSON.parse(await source(`docs/calibration/sc-18946/${name}`)).providers))).flat();
  assert.equal(campaignRows.length, 73, "SC-20430 must explicitly inventory 73 rows");
  const ratified = campaignRows.filter((row) => row._role === "bounded_carrier_entry");
  assert.equal(ratified.length, 3, "exactly one matched bounded carrier per tier may be ratified");
  assert.deepEqual(ratified.map((row) => row.target.tier), ["q4", "q8", "bf16"]);
  const crossLayer = {
    q8: {
      logicalCaseId: "implan-d47640caa0c469f2ee13",
      identity: "sc-20430-q8-768x512-f121-fps30-bounded-192-64-authoritative-v1",
      inventorySha256: "bb0bb7577157a158ca39494837d64cb36ded0380ca7ee0c930fea7311f22a247",
    },
    bf16: {
      logicalCaseId: "implan-b3926164bf6bfbee98e1",
      identity: "sc-20430-bf16-768x512-f121-fps30-bounded-192-64-authoritative-v1",
      inventorySha256: "006caeaa9a8638b337cdf5a8622ce8535380b18ebaf90b36c3e2d5d15354f2a8",
    },
  };
  for (const row of ratified.filter(({ target }) => target.tier !== "q4")) {
    const exact = crossLayer[row.target.tier];
    for (const [label, value] of [
      ["provider", row.name], ["fixture", row.fixture],
      ["logical case", exact.logicalCaseId], ["private identity", exact.identity],
      ["inventory SHA", exact.inventorySha256],
    ]) {
      assert.ok(runner.includes(value), `${row.target.tier} runner ${label} changed`);
      if (label !== "provider") {
        assert.ok(adapter.includes(value), `${row.target.tier} adapter ${label} changed`);
      }
    }
  }
  assert.match(runner,
    /process\.argv\[2\] === "--bounded-selector-report"[\s\S]*boundedSelectorReportController/,
    "SC-20430 matched phase anchors must remain executable as a CPU-only report path");
  const originalRows = campaignRows.filter((row) => row._role !== "bounded_carrier_entry");
  assert.equal(originalRows.length, 70, "all original campaign rows must remain present");
  for (const row of originalRows) {
    assert.ok(
      ["incident_forbidden", "arithmetic_unmeasurable", "safety_refused_open"]
        .includes(row._measurementSafety.disposition),
      `${row.name} must retain an explicit refusal disposition`,
    );
  }
  assert.doesNotMatch(
    ordinary,
    /LTX_(?:CANARY|PRODUCT_CANARY)_FIXTURE|diagnostic_(?:product_envelope_)?canary_complete/,
  );
  const campaignEntry = rustFunctionSource(adapter, "run_ltx_campaign_entry");
  for (const required of [
    "prevalidate_ltx_campaign_entry(request)?",
    "consume_ltx_canary_watchdog_attestation(request)?",
    "LtxCanaryLimits::install()?",
    "LtxRunAdmission::CampaignEntry",
    "validate_ltx_campaign_entry_fragment(&fragment)?",
    "validate_ltx_canary_cleanup(",
    '"_campaignEntry"',
    "watchdog_lease.complete()?",
    'watchdog_lease.mark("common_load")?',
    'watchdog_lease.mark("cleanup")?',
  ]) assert.ok(campaignEntry.includes(required), `campaign entry must retain ${required}`);
  for (const phase of [
    "primary_conditioning", "primary_denoise", "primary_decode",
  ]) assert.ok(campaign.includes(`phase_sink.mark("${phase}")`),
    `campaign execution must report ${phase}`);
  for (const phase of [
    "lifecycle_warm_repeat", "lifecycle_cancel", "lifecycle_cancel_recovery",
    "lifecycle_error", "lifecycle_error_recovery",
  ]) assert.ok(adapter.includes(`phase_sink.mark("${phase}")`),
    `campaign lifecycle must report ${phase}`);
  assert.ok(
    campaignEntry.indexOf("prevalidate_ltx_campaign_entry(request)?")
      < campaignEntry.indexOf("consume_ltx_canary_watchdog_attestation(request)?"),
    "the exact campaign row must be validated before the watchdog releases model allocation",
  );
  const boundedCarrier = rustFunctionSource(adapter, "run_ltx_bounded_carrier_proof");
  for (const required of [
    "prevalidate_ltx_bounded_carrier_proof(request)?",
    "start_lease_for(&LTX_BOUNDED_CARRIER_PHASE_NAMES)?",
    'watchdog_lease.mark("common_load")?',
    'watchdog_lease.mark("primary_conditioning")?',
    'watchdog_lease.mark("primary_denoise")',
    'watchdog_lease.mark("primary_decode")',
    'watchdog_lease.mark("cleanup")?',
    "validate_ltx_bounded_carrier_generation_request(&generation_request)?",
    "scoped_generate(",
    "spatial_decode_tile_count != 24",
    "validate_ltx_canary_cleanup(",
    '"diagnosticOnly": true',
    '"promotable": false',
    '"ingestible": false',
    '"seed": LTX_SEED',
  ]) assert.ok(boundedCarrier.includes(required), `bounded carrier must retain ${required}`);
  assert.doesNotMatch(boundedCarrier, /verify_ltx_lifecycle|LtxRunAdmission::CampaignEntry/,
    "SC-20254 must execute one provider request scope, not the multi-render campaign lifecycle");
  assert.equal((boundedCarrier.match(/scoped_generate\(/g) ?? []).length, 1,
    "SC-20254 must contain exactly one full-A/V render call");
  assert.match(adapter, /LTX_BOUNDED_CARRIER_ACTION => run_ltx_bounded_carrier_proof\(&request\)/);
  const boundedCampaign = rustFunctionSource(adapter, "run_ltx_bounded_campaign_entry");
  for (const required of [
    "prevalidate_ltx_bounded_campaign_entry(request)?",
    "consume_ltx_canary_watchdog_attestation(request)?",
    "start_lease_for(&LTX_BOUNDED_CARRIER_PHASE_NAMES)?",
    "LtxRunAdmission::BoundedCampaignEntry",
    "validate_ltx_bounded_campaign_fragment(&fragment)?",
    "validate_ltx_canary_cleanup(",
    '"_boundedCampaignEntry"',
    'watchdog_lease.mark("common_load")?',
    'watchdog_lease.mark("cleanup")?',
  ]) assert.ok(boundedCampaign.includes(required), `bounded campaign must retain ${required}`);
  assert.match(adapter,
    /LTX_BOUNDED_CAMPAIGN_ACTION => run_ltx_bounded_campaign_entry\(&request\)/);
  const attestationIndex = boundedCampaign.indexOf(
    "consume_ltx_canary_watchdog_attestation(request)?",
  );
  const limitsIndex = boundedCampaign.indexOf("LtxCanaryLimits::install()?");
  const modelResolutionIndex = boundedCampaign.indexOf("run_ltx_with_admission(");
  assert.ok(attestationIndex >= 0 && limitsIndex >= 0 && modelResolutionIndex >= 0,
    "SC-20318 safety ordering anchors must all remain present");
  assert.ok(
    attestationIndex < limitsIndex,
    "SC-20318 must reject a mismatched watchdog phase profile before allocator/model work",
  );
  assert.ok(
    attestationIndex < modelResolutionIndex,
    "SC-20318 must reject a mismatched watchdog phase profile before model resolution",
  );

  const canary = ["validate_ltx_canary_plan_for", "run_ltx_canary_for"].map((name) => rustFunctionSource(adapter, name)).join("\n");
  for (const required of [
    "_diagnosticOnly",
    'Some("fixture")',
    "profile.width()",
    "profile.height()",
    "profile.frames()",
    "LTX_CANARY_TILE_EDGE",
    "LTX_CANARY_OVERLAP",
    "profile.video_mode_identity()",
    '"status": profile.completion_status()',
    '"canaryIdentity": profile.identity()',
    '"promotable": false',
    '"ingestible": false',
    'strategy["spatialDecodeTiles"]',
    '"preProviderActiveBytes": pre_provider.active',
    '"preProviderCacheBytes": pre_provider.cache',
    '"identity": LTX_CANARY_ONES_CACHE_IDENTITY',
    '"bytes": expected_persistent_active',
  ]) assert.ok(canary.includes(required), `canary must retain ${required}`);
  const limitsInstalled = canary.indexOf("let limits = LtxCanaryLimits::install()?");
  const baselineCaptured = canary.indexOf("let pre_provider = AllocatorState::capture_current()");
  const providerLoadSpec = canary.indexOf("ltx_load_spec(request, \"q4\", &selection)?");
  assert.ok(limitsInstalled >= 0 && limitsInstalled < baselineCaptured,
    "the allocator baseline must be captured after canary limits are installed");
  assert.ok(baselineCaptured < providerLoadSpec,
    "the allocator baseline must be captured before provider/model resolution");
  assert.match(canary, /clear_cache\(\);\n\s*let pre_provider = AllocatorState::capture_current\(\);/,
    "the pre-provider baseline must exclude reclaimable allocator cache");
  assert.match(canary, /validate_ltx_canary_pre_provider\(pre_provider\)\?;/);
  assert.match(
    canary,
    /validate_ltx_canary_cleanup\(pre_provider, cleanup, expected_persistent_active\)\?;/,
    "successful canary output must require the exact named persistent allocation",
  );
  assert.doesNotMatch(campaign, /validate_ltx_canary_(?:pre_provider|cleanup)/,
    "production generation must not use the diagnostic canary residue exception");

  const profiles = adapter.slice(
    adapter.indexOf("enum LtxCanaryProfile"),
    adapter.indexOf("/// LTX's video VAE"),
  );
  for (const required of [
    'Self::Safety => Some("no_audio")',
    "Self::ProductEnvelope => None",
    'Self::Safety => "diagnostic_canary_complete"',
    'Self::ProductEnvelope => "diagnostic_product_envelope_canary_complete"',
    'Self::Safety => "a sunlit pine branch, static camera"',
    'Self::ProductEnvelope => "sc-20169-product-envelope"',
  ]) assert.ok(profiles.includes(required), `diagnostic profiles must retain ${required}`);
  const generationRequest = rustFunctionSource(adapter, "ltx_canary_generation_request_for");
  assert.match(
    generationRequest,
    /video_mode: profile\.video_mode\(\)\.map\(str::to_owned\)/,
    "the canary must skip the downstream audio decoder and vocoder",
  );
  const admissionBridge = ["ltx_canary_request_for_provider_admission", "restore_ltx_canary_no_audio_after_configuration", "scoped_generate_ltx_no_audio_canary"].map((name) => rustFunctionSource(adapter, name)).join("\n");
  assert.match(admissionBridge, /request\.video_mode = None;/);
  assert.match(admissionBridge, /request\.video_mode = Some\("no_audio"\.to_owned\(\)\);/);
  assert.match(admissionBridge, /scoped_generate_observed_after_configuration\(/);
  const genericScope = rustFunctionSource(adapter, "scoped_generate_observed");
  assert.match(genericScope, /None,/,
    "ordinary production generation must not gain the canary-only post-configure override");
  const configuredScope = rustFunctionSource(adapter, "scoped_generate_observed_after_configuration");
  assert.ok(
    configuredScope.indexOf(".configure_request(&mut request)")
      < configuredScope.indexOf("after_configuration(&mut request)"),
    "the canary restores no_audio only after ordinary provider configuration",
  );
  assert.ok(
    configuredScope.indexOf("after_configuration(&mut request)")
      < configuredScope.indexOf("generator.generate(&request"),
    "the exact no_audio override must be restored before generation",
  );
  for (const lifecycle of ["enter_phase", "leave_phase", "scope.finish", "settle_scoped_generation"]) {
    assert.ok(configuredScope.includes(lifecycle), `canary scope must retain ${lifecycle}`);
  }
  const diagnosticRun = rustFunctionSource(adapter, "run_ltx_canary_for");
  assert.match(
    diagnosticRun,
    /LtxCanaryProfile::ProductEnvelope => scoped_generate\(/,
    "the product-envelope canary must use the ordinary provider request-scope lifecycle",
  );
  assert.doesNotMatch(
    diagnosticRun,
    /LtxCanaryProfile::ProductEnvelope => scoped_generate_ltx_no_audio_canary/,
  );
  for (const required of [
    "LTX_PRODUCT_CANARY_WIDTH",
    "LTX_PRODUCT_CANARY_HEIGHT",
    "LTX_PRODUCT_CANARY_FRAMES",
    "spatial_tile_count",
    "validate_diagnostic_audio",
  ]) assert.ok(adapter.includes(required), `product-envelope canary must retain ${required}`);

  const limitsLifecycle = adapter.slice(
    adapter.indexOf("impl LtxCanaryLimits"),
    adapter.indexOf("impl LtxDecodePlan"),
  );
  assert.match(limitsLifecycle, /set_wired_limit\(self\.previous_wired\);/);
  assert.match(limitsLifecycle, /set_memory_limit\(self\.previous_memory\);/);
  assert.match(limitsLifecycle, /impl Drop for LtxCanaryLimits[\s\S]*self\.restore\(\);/);
});

test("the SC-20318 provider phase profile is exact across runner, watchdog and adapter", async () => {
  const [runner, watchdog, adapter] = await Promise.all([
    source("scripts/run-ltx-safety-canary.mjs"),
    source("scripts/memory-calibration-watchdog.py"),
    source("crates/sceneworks-memory-adapter/src/bin/mlx.rs"),
  ]);
  const campaignPhases = [
    "common_load", "primary_conditioning", "primary_denoise", "primary_decode",
    "lifecycle_warm_repeat", "lifecycle_cancel", "lifecycle_cancel_recovery",
    "lifecycle_error", "lifecycle_error_recovery", "cleanup",
  ];
  const boundedPhases = [
    "common_load", "primary_conditioning", "primary_denoise", "primary_decode", "cleanup",
  ];
  const quotedValues = (sourceText, expression, label) => {
    const match = sourceText.match(expression);
    assert.ok(match, `${label} must remain a literal exact contract`);
    return [...match[1].matchAll(/"([^"]+)"/g)].map((entry) => entry[1]);
  };

  assert.deepEqual(quotedValues(
    watchdog,
    /^CAMPAIGN_ENTRY_PROVIDER_PHASES = \(([\s\S]*?)^\)$/m,
    "Python campaign-entry phases",
  ), campaignPhases);
  assert.deepEqual(quotedValues(
    watchdog,
    /^BOUNDED_CARRIER_PROVIDER_PHASES = \(([\s\S]*?)^\)$/m,
    "Python bounded-carrier phases",
  ), boundedPhases);
  assert.deepEqual(quotedValues(
    watchdog,
    /^BOUNDED_CAMPAIGN_ENTRY_PROVIDER_PHASES = \(([\s\S]*?)^\)$/m,
    "Python bounded-campaign-entry phases",
  ), boundedPhases);
  const pythonProfiles = watchdog.slice(
    watchdog.indexOf("PROVIDER_PHASE_PROFILES = {"),
    watchdog.indexOf("\n}\n", watchdog.indexOf("PROVIDER_PHASE_PROFILES = {")) + 2,
  );
  assert.match(pythonProfiles,
    /"campaign-entry": CAMPAIGN_ENTRY_PROVIDER_PHASES/);
  assert.match(pythonProfiles,
    /"bounded-carrier": BOUNDED_CARRIER_PROVIDER_PHASES/);
  assert.match(pythonProfiles,
    /"bounded-campaign-entry": BOUNDED_CAMPAIGN_ENTRY_PROVIDER_PHASES/);

  assert.deepEqual(quotedValues(
    runner,
    /export const PROVIDER_PHASES = Object\.freeze\(\[([\s\S]*?)\]\);/,
    "runner campaign-entry phases",
  ), campaignPhases);
  assert.deepEqual(quotedValues(
    runner,
    /export const BOUNDED_CARRIER_PHASES = Object\.freeze\(\[([\s\S]*?)\]\);/,
    "runner bounded phases",
  ), boundedPhases);
  assert.match(runner,
    /export const BOUNDED_CAMPAIGN_ENTRY_PROFILE = "bounded-campaign-entry";/);
  assert.match(runner,
    /export const BOUNDED_CAMPAIGN_ENTRY_Q8_PROFILE = "bounded-campaign-entry-q8";/);
  assert.match(runner,
    /export const BOUNDED_CAMPAIGN_ENTRY_BF16_PROFILE = "bounded-campaign-entry-bf16";/);
  assert.match(runner,
    /phaseProfile: "bounded-campaign-entry",\n\s*childName: `\$\{boundedSpec\.story\}-\$\{boundedSpec\.tier\}-bounded-campaign-entry`/);

  assert.deepEqual(quotedValues(
    adapter,
    /const LTX_PROVIDER_PHASE_NAMES: \[&str; 10\] = \[([\s\S]*?)\];/,
    "Rust campaign-entry phases",
  ), campaignPhases);
  assert.deepEqual(quotedValues(
    adapter,
    /const LTX_BOUNDED_CARRIER_PHASE_NAMES: \[&str; 5\] = \[([\s\S]*?)\];/,
    "Rust bounded phases",
  ), boundedPhases);
  assert.match(adapter,
    /const LTX_BOUNDED_CAMPAIGN_PHASE_PROFILE: &str = "bounded-campaign-entry";/);
  assert.match(adapter,
    /Some\(LTX_BOUNDED_CAMPAIGN_ACTION\) => Some\(\(\n\s*LTX_BOUNDED_CAMPAIGN_PHASE_PROFILE,\n\s*&LTX_BOUNDED_CARRIER_PHASE_NAMES,/);
});

test("the MLX FLUX.2 calibration arm is bound to the direct reference-free T2I contract", async () => {
  const adapter = await source("crates/sceneworks-memory-adapter/src/bin/mlx.rs");
  const context = rustFunctionSource(adapter, "flux2_admission_context");
  // sc-22727 generalized `run_flux2_dev` to the whole family (`run_flux2`), resolved from the
  // plan's `(provider, modelId)`; the reference-free T2I claim below is unchanged and now covers
  // every member.
  const arm = rustFunctionSource(adapter, "run_flux2");
  const table = adapter.match(/struct Flux2Arm \{[\s\S]*?\n\}/)?.[0] ?? "";

  assert.ok(context.length > 0 && arm.length > 0 && table.length > 0, "FLUX.2 adapter seams must exist");
  assert.match(context, /mode: MemoryMode::TextToImage/);
  assert.match(context, /has_reference: false/);
  assert.match(context, /reference_count: 0/);
  assert.doesNotMatch(context, /MemoryMode::Edit|reference_count: 2/);

  // The contract, the load and the admission scenarios are all keyed on the RESOLVED member, never
  // on a hardcoded provider id: that is what keeps a KV plan off the base klein artifact.
  assert.match(arm, /memory_strategy_contract\(arm\.provider, &spec\)/);
  assert.match(arm, /registry\s*\.load\(arm\.provider, &spec\)/);
  assert.match(arm, /registered_dev_t2i_safety_check\(/);
  assert.match(arm, /generator\.memory_strategy_safety_check\(&admission_context\(/);
  assert.match(arm, /generator\.memory_strategy_contract\(\)/);
  assert.match(arm, /loaded_contract != &contract/);
  assert.doesNotMatch(arm, /registered_dev_safety_check|FLUX2_CONTRACT_PROVIDER/);

  // E4: the load goes through the production catalog the worker composes, not a crate-local
  // replica registry.
  assert.match(arm, /runtime_macos::catalog\(\)/);
  assert.doesNotMatch(arm, /mlx_gen_flux2::provider_registry\(\)/);

  // Exactly three members, each binding its own artifact family. Two share the klein provider id,
  // so `model_id` — which reaches the engine as `resolved_route` — is the discriminator.
  for (const constant of ["FLUX2_DEV_ARM", "FLUX2_KLEIN_ARM", "FLUX2_KLEIN_KV_ARM"]) {
    assert.match(adapter, new RegExp(`const ${constant}: Flux2Arm = Flux2Arm \\{`));
  }
  assert.match(table, /model_id: &'static str/);
  assert.match(adapter, /\.with_resolved_route\(arm\.model_id\)/);
  for (const env of [
    "SCENEWORKS_FLUX2_ROOT",
    "SCENEWORKS_FLUX2_KLEIN_ROOT",
    "SCENEWORKS_FLUX2_KLEIN_KV_ROOT",
  ]) {
    assert.ok(adapter.includes(`"${env}"`), `${env} must bind exactly one member's artifact`);
  }
});

// =====================================================================================
// sc-18921 — macos-mlx.yml's fatal guards, pinned as fatal.
//
// sc-18691 closed this on the CANDLE lane by counting PowerShell `throw`s per step
// ("every failure mode a weights-only dispatch can hit is still fatal", above). The MLX
// lane had the identical exposure in bash form and nothing closed it: macos-mlx.yml
// carried 18 `exit 1` guards and this file contained zero occurrences of `exit 1`, so
// downgrading ANY of them to a bare `echo` left the whole suite green. That lane is the
// sole producer of config/engine-capabilities/capabilities.mlx.json and of every MLX
// five-rung / memory-calibration capture, so a silently non-fatal guard there does not
// merely miss a break — it publishes a wrong measurement as evidence.
//
// WHY THIS IS NOT A HAND-COUNTED COPY OF THE CANDLE TEST. That one carries per-step
// literals (13, 0, 2, 2, 4) beside the predicate they describe, which is the sc-18932
// defect shape: a literal next to a changed predicate is a new false green. Here NOTHING
// is counted by hand. The lane's own text supplies both sides:
//
//   * fatality  — `exit 1` as a whole statement;
//   * the guard — a FAILURE DIAGNOSTIC: an `echo` that writes to stderr or emits
//                 `::error::`. A downgrade removes the exit and LEAVES the diagnostic,
//                 so "every diagnostic is immediately followed by `exit 1`" goes red on
//                 the downgrade without any number being maintained anywhere.
//
// The enumeration below is therefore not a count. It is the answer to "WHICH failure",
// one row per guard, and it is cross-checked against the file scan in both directions:
// a guard deleted outright (diagnostic AND exit together, which the equality above
// cannot see) drops out of the table lookup, and a guard added anywhere on the lane
// leaves an `exit 1` no row claims.
// =====================================================================================

const MLX_LANE = ".github/workflows/macos-mlx.yml";

// THE lane-wide fatality predicate. A whole statement, so `exit 1` inside a quoted
// message or a comment cannot satisfy it.
const MLX_FATAL_EXIT = "exit 1";

// THE lane-wide guard predicate, and the one that makes a downgrade visible: a downgrade
// deletes the exit and keeps the message. Deliberately narrow — `::warning::` and
// `::notice::` are NOT diagnostics, so a step that genuinely wants to report without
// failing has a spelling available that this contract does not claim.
function isMlxFailureDiagnostic(statement) {
  return /^echo\b/.test(statement) && (/>&2$/.test(statement) || /::error::/.test(statement));
}

// A job's steps, each reduced to LOGICAL statements: comment lines dropped (both YAML and
// bash comment with `#`, and this lane's prose quotes its own guards), backslash
// continuations joined (the two `::error::` messages span four and five lines), blanks
// dropped, indentation normalised.
//
// Scoped to ONE JOB rather than reusing the file-wide `stepBody()` above, because
// macos-mlx.yml has two jobs and "Fetch the pinned inference release" appears in both —
// a file-wide lookup by name silently resolves to whichever comes first.
function mlxJobSteps(workflow, job) {
  const start = workflow.indexOf(`\n  ${job}:\n`);
  assert.ok(start >= 0, `${MLX_LANE} must keep a ${job} job`);
  const rest = workflow.slice(start + 1);
  // Job keys are the only two-space keys in the file; everything inside a job is deeper.
  const end = rest.slice(1).search(/\n {2}[a-z][a-z0-9-]*:\n/);
  const body = end === -1 ? rest : rest.slice(0, end + 1);

  const steps = [];
  const marker = "\n      - ";
  for (let at = body.indexOf(marker); at !== -1; ) {
    const next = body.indexOf(marker, at + 1);
    const chunk = body.slice(at, next === -1 ? undefined : next);
    at = next;
    const named = chunk.match(/^\n {6}- name: (.*)$/m);
    const used = chunk.match(/^\n {6}- uses: (.*)$/m);
    const statements = [];
    let joined = "";
    for (const line of chunk.split("\n")) {
      if (/^\s*#/.test(line)) continue;
      const text = line.trim();
      if (text === "") continue;
      if (text.endsWith("\\")) {
        joined += (joined ? " " : "") + text.slice(0, -1).trim();
        continue;
      }
      statements.push(joined ? `${joined} ${text}` : text);
      joined = "";
    }
    if (joined) statements.push(joined);
    steps.push({ name: named ? named[1] : `uses:${used ? used[1].trim() : "?"}`, statements });
  }
  return steps;
}

// The jobs that carry fatal guards, scanned as ONE set. Both, not just `nax-worker`: main
// moved "Verify capabilities.mlx.json content against a fresh dump" onto the hosted
// `macos-checks` job, because it is a weights-free registry walk that has no business on the
// scarce M5/NAX pool. The guard was not weakened — it still ends every branch in `exit 1` —
// it changed jobs, and the `laneExits` assertion below (which counts the WHOLE FILE) is what
// caught it: that assertion exists precisely so a guard living outside the scanned job cannot
// ship unpinned, and the fix it asks for is to enumerate that job, which is this.
const MLX_GUARD_JOBS = ["macos-checks", "macos-gate", "nax-worker", "moss-native-api-mlx", "browser-fixture-artifact"];

function mlxGuardSteps(workflow) {
  return MLX_GUARD_JOBS.flatMap((job) => mlxJobSteps(workflow, job));
}

// ONE ROW PER FATAL GUARD, saying which failure it detects — not merely that the step
// fails somehow. `branch` is the statement chain that reaches the diagnostic, matched
// exactly and in order, which is what distinguishes guards whose MESSAGE is identical:
// "Resolve exact Qwen calibration snapshot" emits the same "not available on this runner"
// string from an `else` fallthrough and from a following `-d` re-check, and the two
// "Validate ..." steps share both the `INFERENCE_PIN` condition and its message.
const MLX_FATAL_GUARDS = [
  {
    step: "Require both hosted halves",
    detects: "a hosted macOS half that failed, was cancelled, or was skipped without the change gate declaring the lane irrelevant",
    branch: ['if [ "$complete" != true ]; then'],
    diagnostic: /^echo "::error::macOS hosted lane incomplete:/,
  },
  {
    step: "Reject conflicting browser fixture selectors before setup",
    detects: "a selected browser artifact dispatch combined with any legacy model or calibration selector",
    branch: ['if [ "${!selector}" = "true" ]; then'],
    diagnostic: /^echo "::error::browser-fixture-artifact cannot be combined with \$selector"$/,
  },
  {
    step: "Refuse conflicting MOSS validation inputs before compiler setup",
    detects: "a MOSS model-validation dispatch combined with another profile or provisioning selector",
    branch: [
      'if [ "$HOSTED_ONLY" = true ] || [ "$VERIFICATION_PROFILE" != legacy ] || [ "$RUN_MEMORY_CALIBRATION" = true ] || [ "$RUN_FIVE_RUNG_REFERENCE" = true ] || [ "$PROVISION_QWEN_SNAPSHOT" = true ] || [ "$PROVISION_Z_IMAGE_SNAPSHOT" = true ]; then',
    ],
    diagnostic: /^echo '::error::MOSS native validation must be dispatched alone:/,
  },
  {
    step: "Validate hosted-only dispatch intent",
    detects: "a hosted-only artifact dispatch combined with calibration, provisioning, or an unexpected model-flag serialization",
    branch: ['if [ "${!flag}" != "false" ]; then'],
    diagnostic: /^echo "::error::hosted_only requires \$flag=false;/,
  },
  {
    step: "Verify capabilities.mlx.json content against a fresh dump",
    detects: "the checked-in MLX facts file differs in capability content from a fresh dump at this pin",
    branch: [
      'if ! node scripts/compare-engine-capability-facts.mjs config/engine-capabilities/capabilities.mlx.json "$scratch/capabilities.mlx.json"; then',
    ],
    diagnostic: /^echo "::error::config\/engine-capabilities\/capabilities\.mlx\.json differs in capability"/,
  },
  {
    step: "Verify capabilities.mlx.json content against a fresh dump",
    detects:
      "the checked-in RUNTIME facts file differs in capability content from inference's fresh snapshot",
    branch: [
      'if ! node scripts/compare-engine-capability-facts.mjs config/engine-capabilities/runtime/capabilities.mlx.json "$scratch/runtime/capabilities.mlx.json"; then',
    ],
    diagnostic:
      /^echo "::error::config\/engine-capabilities\/runtime\/capabilities\.mlx\.json does not"/,
  },
  {
    step: "Verify capabilities.mlx.json content against a fresh dump",
    detects: "the checked-in AUDIO facts file differs in capability content — the one dump BOTH lanes write",
    branch: [
      'if ! node scripts/compare-engine-capability-facts.mjs config/engine-capabilities/audio/capabilities.candle.json "$scratch/audio/capabilities.candle.json"; then',
    ],
    diagnostic:
      /^echo "::error::config\/engine-capabilities\/audio\/capabilities\.candle\.json does not"/,
  },
  {
    step: "Validate Qwen provisioning mode",
    detects: "a ~57 GiB Qwen download requested by a dispatch that will not calibrate",
    branch: [
      'if [[ "$PROVISION_QWEN_SNAPSHOT" == "true" && "$RUN_MEMORY_CALIBRATION" != "true" ]]; then',
    ],
    diagnostic: /^echo "provision_qwen_snapshot requires run_memory_calibration=true" >&2$/,
  },
  {
    step: "Validate Z-Image provisioning mode",
    detects: "a Z-Image download requested by a dispatch that will not capture the reference",
    branch: [
      'if [[ "$PROVISION_Z_IMAGE_SNAPSHOT" == "true" && "$RUN_FIVE_RUNG_REFERENCE" != "true" ]]; then',
    ],
    diagnostic: /^echo "provision_z_image_snapshot requires run_five_rung_reference=true" >&2$/,
  },
  {
    step: "Validate memory-strategy calibration identities",
    detects: "a calibration dispatch whose inference_revision is not an exact 40-hex commit",
    branch: ['if [[ ! "$INFERENCE_REVISION" =~ ^[0-9a-f]{40}$ ]]; then'],
    diagnostic: /^echo "inference_revision must be an exact lowercase 40-hex commit" >&2$/,
  },
  {
    step: "Validate memory-strategy calibration identities",
    detects: "a calibration dispatch whose qwen_revision is not an exact 40-hex artifact revision",
    branch: ['if [[ ! "$QWEN_REVISION" =~ ^[0-9a-f]{40}$ ]]; then'],
    diagnostic: /^echo "qwen_revision must be an exact lowercase 40-hex artifact revision" >&2$/,
  },
  {
    step: "Validate memory-strategy calibration identities",
    detects: "calibration pointed at some repository other than the fixed Qwen artifact",
    branch: ['if [[ "$QWEN_REPOSITORY" != "SceneWorks/qwen-image-mlx" ]]; then'],
    diagnostic:
      /^echo "qwen_repository must be the fixed SceneWorks\/qwen-image-mlx calibration artifact" >&2$/,
  },
  {
    step: "Validate memory-strategy calibration identities",
    detects: "a qwen_tier outside the three declared quantization tiers",
    branch: [
      'if [[ "$QWEN_TIER" != "bf16" && "$QWEN_TIER" != "q4" && "$QWEN_TIER" != "q8" ]]; then',
    ],
    diagnostic: /^echo "qwen_tier must be one of bf16, q4, or q8" >&2$/,
  },
  {
    step: "Validate memory-strategy calibration identities",
    detects:
      "calibration evidence stamped with a revision the adapter was NOT compiled against",
    branch: ['if [[ "$PIN" != "$INFERENCE_REVISION" ]]; then'],
    diagnostic:
      /^echo "input inference_revision does not match the adapter's compiled INFERENCE_PIN" >&2$/,
  },
  {
    step: "Validate five-rung reference identities",
    detects: "a five-rung dispatch whose inference_revision is not an exact 40-hex commit",
    branch: ['if [[ ! "$INFERENCE_REVISION" =~ ^[0-9a-f]{40}$ ]]; then'],
    diagnostic: /^echo "inference_revision must be an exact lowercase 40-hex commit" >&2$/,
  },
  {
    step: "Validate five-rung reference identities",
    detects:
      "a five-rung dispatch whose z_image_revision is not an exact 40-hex artifact revision",
    branch: ['if [[ ! "$Z_IMAGE_REVISION" =~ ^[0-9a-f]{40}$ ]]; then'],
    diagnostic: /^echo "z_image_revision must be an exact lowercase 40-hex artifact revision" >&2$/,
  },
  {
    step: "Validate five-rung reference identities",
    detects: "a five-rung capture pointed at some repository other than the fixed Z-Image artifact",
    branch: ['if [[ "$Z_IMAGE_REPOSITORY" != "SceneWorks/z-image-turbo-mlx" ]]; then'],
    diagnostic:
      /^echo "z_image_repository must be the fixed SceneWorks\/z-image-turbo-mlx reference artifact" >&2$/,
  },
  {
    step: "Validate five-rung reference identities",
    detects: "five-rung evidence stamped with a revision the adapter was NOT compiled against",
    branch: ['if [[ "$PIN" != "$INFERENCE_REVISION" ]]; then'],
    diagnostic:
      /^echo "input inference_revision does not match the adapter's compiled INFERENCE_PIN" >&2$/,
  },
  {
    step: "Resolve exact Qwen calibration snapshot",
    detects: "the Qwen snapshot is in NEITHER the HF cache nor the Application Support cache",
    branch: [
      'if [[ -d "$QWEN_HF_ROOT" ]]; then',
      'QWEN_ROOT="$QWEN_HF_ROOT"',
      'elif [[ -d "$QWEN_APP_ROOT" ]]; then',
      'QWEN_ROOT="$QWEN_APP_ROOT"',
      "else",
    ],
    diagnostic:
      /^echo "the exact Qwen calibration snapshot is not available on this runner" >&2$/,
  },
  {
    step: "Resolve exact Qwen calibration snapshot",
    detects: "the resolved Qwen root — override included — is not a directory",
    branch: ['if [[ ! -d "$QWEN_ROOT" ]]; then'],
    diagnostic:
      /^echo "the exact Qwen calibration snapshot is not available on this runner" >&2$/,
  },
  {
    step: "Resolve exact Qwen calibration snapshot",
    detects:
      "a real directory that is NOT the requested repository+revision+tier — the dangerous one: " +
      "downgraded, a per-tier measurement runs against the wrong weights and is published as evidence",
    branch: ['if [[ "$QWEN_ROOT" != *"$EXPECTED_SUFFIX" ]]; then'],
    diagnostic:
      /^echo "the Qwen calibration root does not match the fixed repository and exact revision" >&2$/,
  },
  {
    step: "Resolve exact Z-Image reference snapshot",
    detects: "the Z-Image snapshot is in NEITHER the HF cache nor the Application Support cache",
    branch: [
      'if [[ -d "$Z_IMAGE_HF_ROOT" ]]; then',
      'Z_IMAGE_ROOT="$Z_IMAGE_HF_ROOT"',
      'elif [[ -d "$Z_IMAGE_APP_ROOT" ]]; then',
      'Z_IMAGE_ROOT="$Z_IMAGE_APP_ROOT"',
      "else",
    ],
    diagnostic:
      /^echo "the exact Z-Image reference snapshot is not available on this runner" >&2$/,
  },
  {
    step: "Resolve exact Z-Image reference snapshot",
    detects: "a real directory that is NOT the requested Z-Image repository+revision+tier",
    branch: ['if [[ "$Z_IMAGE_ROOT" != *"$EXPECTED_SUFFIX" ]]; then'],
    diagnostic:
      /^echo "the Z-Image reference root does not match the fixed repository and exact revision" >&2$/,
  },
];

// Reachability is the sibling of fatality: a guard whose step never runs is exactly as
// silent as one that never fails. The dispatch-only guards are dispatch-only BY DESIGN, so
// the contract is the exact expression, not its presence. `null` means the step is
// unconditional and must stay that way.
//
// The content-verify step reads `if: ${{ always() }}` since main moved it to `macos-checks`, and
// that is MORE reachable than unconditional, not less: `always()` on a step's `if:` makes it
// run even when an earlier step in the job already failed. It does not swallow this step's own
// failures — only `continue-on-error` and `|| true` do that, and both remain banned below. The
// reason main wants it is stated in the workflow: a pin bump deliberately makes descriptor-
// backed tests fail closed, and `always()` lets the producer and its paired upload still run so
// the fresh facts can be committed, instead of deadlocking the bootstrap.
const MLX_GUARD_STEP_REACHABILITY = {
  "Require both hosted halves": null,
  "Reject conflicting browser fixture selectors before setup": null,
  "Refuse conflicting MOSS validation inputs before compiler setup": null,
  "Validate hosted-only dispatch intent": "if: ${{ github.event_name == 'workflow_dispatch' && inputs.hosted_only }}",
  "Verify capabilities.mlx.json content against a fresh dump": "if: ${{ always() }}",
  "Validate Qwen provisioning mode": "if: ${{ github.event_name == 'workflow_dispatch' }}",
  "Validate Z-Image provisioning mode": "if: ${{ github.event_name == 'workflow_dispatch' }}",
  "Validate memory-strategy calibration identities":
    "if: ${{ github.event_name == 'workflow_dispatch' && inputs.run_memory_calibration }}",
  "Validate five-rung reference identities":
    "if: ${{ github.event_name == 'workflow_dispatch' && inputs.run_five_rung_reference }}",
  "Resolve exact Qwen calibration snapshot":
    "if: ${{ github.event_name == 'workflow_dispatch' && inputs.run_memory_calibration }}",
  "Resolve exact Z-Image reference snapshot":
    "if: ${{ github.event_name == 'workflow_dispatch' && inputs.run_five_rung_reference }}",
};

test("every failure diagnostic on the MLX lane is fatal, derived from the lane's own text", async () => {
  const workflow = await source(MLX_LANE);
  const steps = mlxGuardSteps(workflow);

  // ANTI-VACUITY. If the splitter stops recognising steps, every loop below is trivially
  // satisfied and this test means nothing — which is exactly how the sibling audit in this
  // file silently emptied itself when sc-18691 changed a guard's polarity.
  assert.ok(
    steps.length >= 20,
    `expected ${MLX_GUARD_JOBS.join(" + ")} to still split into steps, derived ${steps.length}`,
  );
  // Per-job anti-vacuity too: the union above stays over the floor even if one job's splitter
  // silently returns nothing, which would hide every guard that job carries.
  for (const job of MLX_GUARD_JOBS) {
    assert.ok(
      mlxJobSteps(workflow, job).length > 0,
      `expected the ${job} job to still split into steps`,
    );
  }

  const diagnostics = [];
  const exits = [];
  for (const step of steps) {
    step.statements.forEach((statement, at) => {
      if (isMlxFailureDiagnostic(statement)) diagnostics.push({ step, statement, at });
      if (statement === MLX_FATAL_EXIT) exits.push({ step, at });
    });
  }

  // The one number in this test, and it is derived on BOTH sides: the enumeration below is
  // one row per guard, and the scan above is the lane's own text. A guard added without a
  // row, or a row without a guard, breaks this before any message is compared.
  assert.equal(
    diagnostics.length,
    MLX_FATAL_GUARDS.length,
    `${MLX_LANE} carries ${diagnostics.length} failure diagnostics but MLX_FATAL_GUARDS ` +
      `enumerates ${MLX_FATAL_GUARDS.length}. Add or remove the row that says which failure ` +
      "the guard detects — an unenumerated guard is one nothing pins as fatal.",
  );

  // THE DOWNGRADE DETECTOR. `exit 1` -> `echo`, `::warning::`, `exit 0` or deletion all
  // leave the diagnostic standing and remove the exit after it. No count is maintained by
  // hand anywhere in this assertion; both operands come out of the file.
  for (const { step, statement, at } of diagnostics) {
    assert.equal(
      step.statements[at + 1],
      MLX_FATAL_EXIT,
      `${MLX_LANE} / "${step.name}": the diagnostic\n    ${statement}\nmust be followed ` +
        `immediately by \`${MLX_FATAL_EXIT}\`, found ${JSON.stringify(step.statements[at + 1])}. ` +
        "A reported-but-not-fatal failure on this lane publishes a wrong capability dump or a " +
        "wrong memory measurement as evidence. To report without failing, use ::warning::.",
    );
  }

  // The mirror direction, so a fatal exit cannot appear with no diagnostic saying WHY, and
  // so the equality above cannot be satisfied by moving an exit between steps.
  for (const step of steps) {
    const stepDiagnostics = step.statements.filter(isMlxFailureDiagnostic).length;
    const stepExits = step.statements.filter((s) => s === MLX_FATAL_EXIT).length;
    assert.equal(
      stepExits,
      stepDiagnostics,
      `${MLX_LANE} / "${step.name}": ${stepExits} fatal exit(s) against ${stepDiagnostics} ` +
        "failure diagnostic(s). Every fatal exit needs a diagnostic saying which failure it is.",
    );
  }

  // WHOLE FILE, not just the scanned jobs. A guard added anywhere else in the lane would be
  // invisible to the job-scoped scan above and would ship unpinned. This is the assertion that
  // caught main moving the restamp guard into `macos-checks`; the answer it demands is to
  // enumerate that job (see MLX_GUARD_JOBS), never to relax the count. Comment lines stripped
  // so prose cannot move the number either way.
  const laneExits = workflow
    .split("\n")
    .filter((line) => !/^\s*#/.test(line))
    .filter((line) => line.trim() === MLX_FATAL_EXIT).length;
  assert.equal(
    laneExits,
    exits.length,
    `${MLX_LANE} has ${laneExits} fatal exits but only ${exits.length} are inside ` +
      `${MLX_GUARD_JOBS.join(" + ")}. A guard outside those jobs is pinned by nothing here; ` +
      "enumerate its job.",
  );
});

test("each MLX-lane fatal guard is pinned individually, by which failure it detects", async () => {
  const workflow = await source(MLX_LANE);
  const steps = mlxGuardSteps(workflow);
  const byName = new Map(steps.map((step) => [step.name, step]));
  const claimed = new Set();

  for (const guard of MLX_FATAL_GUARDS) {
    const step = byName.get(guard.step);
    assert.ok(step, `${MLX_LANE} must keep a ${MLX_GUARD_JOBS.join(" or ")} step named "${guard.step}"`);

    // Located by the branch chain AND the message together. Either alone is ambiguous on
    // this lane: two guards share the "not available on this runner" message, and two share
    // both the INFERENCE_PIN condition and its message across sibling steps.
    const found = [];
    step.statements.forEach((statement, at) => {
      if (!guard.diagnostic.test(statement)) return;
      const chain = step.statements.slice(at - guard.branch.length, at);
      if (chain.length !== guard.branch.length) return;
      if (chain.every((line, i) => line === guard.branch[i])) found.push(at);
    });
    assert.equal(
      found.length,
      1,
      `${MLX_LANE} / "${guard.step}": expected exactly one guard against ${guard.detects}, ` +
        `matched ${found.length}. Its branch chain is\n    ${guard.branch.join("\n    ")}`,
    );

    const at = found[0];
    assert.equal(
      step.statements[at + 1],
      MLX_FATAL_EXIT,
      `${MLX_LANE} / "${guard.step}": the guard against ${guard.detects} must stay FATAL. ` +
        `Found ${JSON.stringify(step.statements[at + 1])} where \`${MLX_FATAL_EXIT}\` belongs.`,
    );
    claimed.add(`${guard.step}#${at + 1}`);
  }

  // Every fatal exit on the lane is claimed by exactly one row. Without this, deleting a
  // guard outright and adding an unrelated one elsewhere keeps the totals equal.
  for (const step of steps) {
    step.statements.forEach((statement, at) => {
      if (statement !== MLX_FATAL_EXIT) return;
      assert.ok(
        claimed.has(`${step.name}#${at}`),
        `${MLX_LANE} / "${step.name}": a fatal guard at statement ${at} is claimed by no row ` +
          "in MLX_FATAL_GUARDS. Say which failure it detects, so a downgrade names it.",
      );
    });
  }
});

test("MLX-lane guard steps stay reachable and cannot be degraded into warnings", async () => {
  const workflow = await source(MLX_LANE);
  const steps = mlxGuardSteps(workflow);
  const byName = new Map(steps.map((step) => [step.name, step]));

  // Derived from the guards, not hand-listed beside them: every step that carries a row is
  // a step this contract must hold for.
  const guardSteps = [...new Set(MLX_FATAL_GUARDS.map((guard) => guard.step))];
  assert.deepEqual(
    guardSteps.slice().sort(),
    Object.keys(MLX_GUARD_STEP_REACHABILITY).sort(),
    "every step carrying a fatal guard needs a reachability pin, and vice versa",
  );

  for (const name of guardSteps) {
    const step = byName.get(name);
    assert.ok(step, `${MLX_LANE} must keep a ${MLX_GUARD_JOBS.join(" or ")} step named "${name}"`);
    const conditions = step.statements.filter((statement) => statement.startsWith("if: "));
    const expected = MLX_GUARD_STEP_REACHABILITY[name];
    if (expected === null) {
      assert.deepEqual(
        conditions,
        [],
        `${MLX_LANE} / "${name}" must stay unconditional — it is the lane's only check that ` +
          "the checked-in capability dump is real, and it has to run on every PR.",
      );
    } else {
      assert.deepEqual(
        conditions,
        [expected],
        `${MLX_LANE} / "${name}": a guard that never runs is as silent as one that never ` +
          "fails. Pin the exact condition here when the step's reachability changes.",
      );
    }

    // Degrading by SWALLOWING: `continue-on-error` makes every `exit 1` in the step
    // advisory without touching one of them, and `|| true` does it per command. Neither is
    // ever allowed, on any statement.
    for (const statement of step.statements) {
      assert.doesNotMatch(
        statement,
        /continue-on-error|\|\| true/,
        `${MLX_LANE} / "${name}": "${statement}" degrades a guard failure into a warning.`,
      );
    }

    // `always()` is banned everywhere EXCEPT as the step's own pinned `if:` condition, which
    // the `deepEqual` above already fixes to an exact string. The distinction is real:
    // `always()` in a step `if:` makes the step run even after an earlier step in the job
    // failed — strictly more reachable, and it does not touch this step's own exit status.
    // Anywhere else (inside a `run:` body, on a nested expression) it is a swallow. Comparing
    // against `expected` rather than allowing the substring means a step can only carry
    // `always()` if a reachability row deliberately says so.
    for (const statement of step.statements) {
      if (expected !== null && statement === expected) continue;
      assert.doesNotMatch(
        statement,
        /always\(\)/,
        `${MLX_LANE} / "${name}": "${statement}" degrades a guard failure into a warning.`,
      );
    }
  }

  // The content-verify step is the one guard step that runs several commands and a `trap`, and it
  // opts into strictness explicitly. `pipefail` and `-u` are NOT GitHub's defaults (the
  // default shell is `bash -e {0}`), so this is a real declaration, not a restatement of
  // one: without it a failing `cargo run` inside a pipeline, or an unset `$scratch`, reaches
  // the comparison and the guard compares against nothing.
  assert.ok(
    byName
      .get("Verify capabilities.mlx.json content against a fresh dump")
      .statements.includes("set -euo pipefail"),
    `${MLX_LANE}: the content-verify step must keep \`set -euo pipefail\``,
  );
});

// SC-18902 historical acceptance evidence. The real Windows/CUDA baseline proved the former Eros
// Candle route unusable. The published cond_safe LoRA was not a valid candidate for Candle's adapter
// surface (3,320 source keys versus 768 accepted keys), so the retained harness pins the exact
// rejected baseline rather than pretending a partial adapter is usable. The mutation loop is load-bearing:
// each historically plausible drift is injected into an in-memory copy and must make this same
// validator fail, proving the positive assertions are sensitive rather than decorative.
test("the rejected LTX Eros CUDA baseline keeps renderer and product timelines distinct", async () => {
  const documents = {
    manifestText: await source("config/manifests/builtin.models.jsonc"),
    workflow: await source(".github/workflows/windows-candle.yml"),
    harness: await source("crates/sceneworks-worker/src/ltx_eros_gpu_smoke.rs"),
    workerLib: await source("crates/sceneworks-worker/src/lib.rs"),
  };

  const validate = ({ manifestText, workflow, harness, workerLib }) => {
    const manifest = JSON.parse(stripJsoncComments(manifestText));
    const base = manifest.models.find((entry) => entry.id === "ltx_2_3");
    const eros = manifest.models.find((entry) => entry.id === "ltx_2_3_eros");
    assert.ok(base, "the base ltx_2_3 manifest route must remain present");
    assert.ok(eros, "the ltx_2_3_eros manifest route must remain present");
    const shippedDefaults = {
      duration: 6,
      fps: 25,
      resolution: "768x512",
      quality: "balanced",
      steps: 8,
    };
    assert.deepEqual(eros.defaults, shippedDefaults, "Eros manifest defaults must stay fixed");
    assert.deepEqual(base.defaults, shippedDefaults, "base LTX manifest defaults must stay untouched");
    assert.equal(
      base.mlx?.autoDistillLora,
      undefined,
      "the evidence harness must not add the Eros distill recipe to base ltx_2_3",
    );
    assert.deepEqual(
      eros.mlx?.autoDistillLora,
      { stage1Strength: 1, stage2Strength: 0.4 },
      "the existing MLX-only two-pass recipe is context, not a Candle recipe to copy",
    );

    assert.match(
      workflow,
      /run_ltx_eros_acceptance:\s+description:[^\n]+\s+required: false\s+type: boolean\s+default: false/,
      "the expensive real-weight capture must be explicit and off by default",
    );
    assert.doesNotMatch(
      `${workflow}\n${harness}`,
      /AdapterKind|AdapterSpec|LTX_EROS_RECIPE|LTX_EROS_DISTILL_LORA|ltx_eros_recipe|single-pass-distill|DISTILL_(?:REPOSITORY|REVISION|FILE)/,
      "the baseline harness must not expose or construct an unsupported filtered-LoRA candidate",
    );
    assert.match(
      workflow,
      /timeout-minutes: \$\{\{ github\.event_name == 'workflow_dispatch' && inputs\.run_ltx_eros_acceptance && 360 \|\|/,
      "the real-weight render needs the guarded six-hour ceiling",
    );
    for (const [repository, revision] of [
      ["TenStrip/LTX2.3-10Eros", "84a05a13610d78dbe4340d1be23fd8185e10f697"],
      ["SceneWorks/ltx-2.3-mlx", "01df27d308466533aa09d251e3aebdcc627d07eb"],
    ]) {
      assert.ok(workflow.includes(`repo_id="${repository}"`), `${repository} must be exact`);
      assert.ok(workflow.includes(revision), `${repository} must use its exact revision`);
    }
    const provisioning = workflow.slice(
      workflow.indexOf("- name: Provision exact public LTX Eros acceptance artifacts"),
      workflow.indexOf("- name: Render the fixed LTX Eros CUDA acceptance artifact"),
    );
    assert.equal(
      provisioning.match(/token=False/g)?.length,
      2,
      "both HF downloads must explicitly refuse implicit credentials",
    );
    assert.match(provisioning, /HF_HUB_DISABLE_IMPLICIT_TOKEN: "1"/);
    assert.doesNotMatch(
      provisioning,
      /secrets\.|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|google\/gemma/,
      "the harness must not use a secret or a gated Gemma source",
    );
    assert.match(
      workflow,
      /cargo test -p sceneworks-worker --features backend-candle --release ltx_eros_candle_gpu_smoke -- --ignored --nocapture --test-threads=1/,
    );
    assert.match(
      workflow,
      /ffmpeg [^\n]*-framerate 25[^\n]*-c:v libx264[^\n]*-r 25 \$videoOnly/,
      "the source frames must first be encoded as the product's H.264 video stream",
    );
    assert.match(
      workflow,
      /ffmpeg [^\n]*-i \$videoOnly -i \$audio[^\n]*-c:v copy[^\n]*-c:a aac[^\n]*-shortest[^\n]*-map_metadata 0[^\n]*\$mp4/,
      "the evidence MP4 must use the product's copy-video/AAC/-shortest mux contract",
    );
    assert.match(
      workflow,
      /\$videoOnly = Join-Path \$out 'ltx_eros\.rendered-frames\.mp4'/,
      "the complete 153-frame renderer output must survive beside the product-faithful MP4",
    );
    assert.match(workflow, /stream=index,codec_name,codec_type[^'\n]+duration:format=duration/);
    assert.match(
      workflow,
      /\$video\.codec_name -ne 'h264'/,
      "the MP4 verifier must require the production H.264 video codec",
    );
    assert.match(
      workflow,
      /\$sound\.codec_name -ne 'aac'/,
      "the MP4 verifier must require the production AAC audio codec",
    );
    assert.match(
      workflow,
      /\$wavAudio\.codec_name -ne 'pcm_s16le'/,
      "the source audio verifier must require the worker's PCM16 WAV codec",
    );
    assert.match(
      workflow,
      /\$renderedVideo\.r_frame_rate -ne '25\/1' -or \[int\]\$renderedVideo\.nb_read_frames -ne 153/,
      "the complete renderer output must still prove all 153 frames",
    );
    assert.match(
      workflow,
      /\$productFrames -lt 150 -or \$productFrames -gt 151/,
      "the product-faithful mux must end at the six-second audio boundary",
    );
    assert.match(workflow, /\$renderedDurationSeconds = 153\.0 \/ 25\.0/);
    assert.match(workflow, /\$requestedProductDurationSeconds = 6\.0/);
    assert.match(
      workflow,
      /\$audioDurationSeconds = \[Convert\]::ToDouble\(\$metadata\.result\.audio\.durationSeconds, \[Globalization\.CultureInfo\]::InvariantCulture\)/,
      "the synchronized audio timeline must come from renderer metadata",
    );
    assert.match(
      workflow,
      /\$audioDurationSeconds -lt \$requestedProductDurationSeconds -or \$audioDurationSeconds -gt \$renderedDurationSeconds/,
      "renderer audio must remain bounded by the request and rendered-frame timelines",
    );
    assert.match(workflow, /\$productBoundarySeconds = \[Math\]::Min\(\$renderedDurationSeconds, \$audioDurationSeconds\)/);
    assert.match(workflow, /\$productVideoDurationSeconds = \$productFrames \/ 25\.0/);
    assert.match(
      workflow,
      /\$durationToleranceSeconds = 1\.0 \/ 25\.0/,
      "duration tolerance must remain exactly one output frame",
    );
    for (const invocation of [
      "Assert-DurationNear 'complete rendered-frame video stream' $renderedVideo.duration $renderedDurationSeconds",
      "Assert-DurationNear 'complete rendered-frame container' $renderedProbe.format.duration $renderedDurationSeconds",
      "Assert-DurationNear 'source WAV stream' $wavAudio.duration $audioDurationSeconds",
      "Assert-DurationNear 'source WAV container' $wavProbe.format.duration $audioDurationSeconds",
      "Assert-DurationNear 'product MP4 video stream' $video.duration $productVideoDurationSeconds",
      "Assert-DurationNear 'product MP4 audio stream' $sound.duration $productBoundarySeconds",
      "Assert-DurationNear 'product MP4 container' $probe.format.duration $productBoundarySeconds",
    ]) {
      assert.ok(workflow.includes(invocation), `${invocation} must remain exact`);
    }
    assert.match(workflow, /ffprobe-mp4\.json/);
    assert.match(workflow, /ffprobe-rendered-frames\.json/);
    assert.match(workflow, /ffprobe-wav\.json/);
    assert.match(
      workflow,
      /sc-18902-ltx-eros-\$\{\{ github\.run_id \}\}-\$\{\{ github\.run_attempt \}\}\/ltx_eros\.rendered-frames\.mp4/,
      "the inspected artifact must include the untrimmed renderer output",
    );
    assert.match(
      workflow,
      /"\$productHash  ltx_eros\.mp4"\s+"\$renderedHash  ltx_eros\.rendered-frames\.mp4"/,
      "the checksum manifest must bind both inspectable MP4s",
    );
    assert.match(
      workflow,
      /\$productHash = \(Get-FileHash -Algorithm SHA256 -LiteralPath \$mp4\)\.Hash\.ToLowerInvariant\(\)/,
      "the product checksum must hash the product-faithful MP4",
    );
    assert.match(
      workflow,
      /\$renderedHash = \(Get-FileHash -Algorithm SHA256 -LiteralPath \$videoOnly\)\.Hash\.ToLowerInvariant\(\)/,
      "the renderer checksum must hash the complete rendered-frame MP4",
    );
    assert.match(
      workflow,
      /\$metadata\.captureKind -ne 'current-candle-route-baseline'/,
      "uploaded metadata must identify the product-neutral current-route baseline",
    );
    assert.match(
      workflow,
      /\$ffmpegVersionLines = @\(& ffmpeg -version\)\s+if \(\$LASTEXITCODE -ne 0\) \{ throw 'ffmpeg version probe failed' \}\s+\$ffmpegVersion = \(\$ffmpegVersionLines \| Select-Object -First 1\)\.Trim\(\)/,
      "the runner probe must consume ffmpeg output before selecting its version line",
    );
    assert.doesNotMatch(
      workflow,
      /ffmpeg -version \| Select-Object -First 1/,
      "an early-closing native pipeline must not leak exit code 1 into the Actions wrapper",
    );
    assert.match(workflow, /ffmpeg = \$ffmpegVersion/);
    assert.match(
      workflow,
      /if: \$\{\{ success\(\) && github\.event_name == 'workflow_dispatch' && inputs\.run_ltx_eros_acceptance \}\}\s+uses: actions\/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9/,
      "only a verified capture may publish the MP4/stills/metadata bundle",
    );

    for (const declaration of [
      "const WIDTH: u32 = 768;",
      "const HEIGHT: u32 = 512;",
      "const DURATION_SECONDS: u32 = 6;",
      "const FPS: u32 = 25;",
      "const STEPS: u32 = 8;",
      "const RENDERED_FRAMES: u32 = 153;",
      "const SEED: u64 = 18_902;",
      "assert_eq!(request.sampler, None);",
      'const CAPTURE_KIND: &str = "current-candle-route-baseline";',
    ]) {
      assert.ok(harness.includes(declaration), `fixed harness contract missing: ${declaration}`);
    }
    assert.doesNotMatch(
      harness,
      /sampler:\s*Some\(/,
      "the current-route baseline must preserve the manifest-default absent sampler",
    );
    assert.match(
      harness,
      /"sampler": null/,
      "capture metadata must record the manifest-default absent sampler",
    );
    assert.match(harness, /const PROMPT: &str = "A wide locked camera shot of a red fox/);
    assert.doesNotMatch(
      `${workflow}\n${harness}`,
      /LTX_EROS_(?:PROMPT|SEED|WIDTH|HEIGHT|DURATION|FPS|STEPS)/,
      "evidence-defining request fields must not be environment-overridable",
    );
    assert.match(harness, /fn load_spec\(eros_dir: PathBuf, gemma_dir: PathBuf\) -> LoadSpec/);
    assert.doesNotMatch(harness, /\.with_adapters\(/);
    assert.match(harness, /assert!\(spec\.adapters\.is_empty\(\)\)/);
    assert.match(harness, /"captureKind": CAPTURE_KIND/);
    assert.match(harness, /adapter_reports\.is_empty\(\)/);
    assert.match(harness, /"pairDeltas": pair_deltas/);
    assert.match(harness, /"frameStats": frame_stats/);
    assert.match(harness, /"renderedFramesDurationSeconds": RENDERED_FRAMES as f64 \/ FPS as f64/);
    assert.match(harness, /"productDurationSeconds": DURATION_SECONDS/);
    assert.doesNotMatch(harness, /"encodedDurationSeconds"/);
    assert.match(harness, /audio\.expect\("Candle LTX Eros must return its synchronized audio track"\)/);
    assert.match(
      workerLib,
      /#\[cfg\(all\(test, not\(target_os = "macos"\), feature = "backend-candle"\)\)\]\s*\nmod ltx_eros_gpu_smoke;/,
      "the ignored real-weight test must compile on the actual Windows Candle lane",
    );
  };

  assert.doesNotThrow(() => validate(documents));

  const manifestObject = JSON.parse(stripJsoncComments(documents.manifestText));
  const manifestMutation = (mutate) => {
    const copy = structuredClone(manifestObject);
    mutate(copy);
    return JSON.stringify(copy);
  };
  const mutations = [
    {
      name: "manifest duration drift",
      expected: /Eros manifest defaults must stay fixed/,
      documents: {
        ...documents,
        manifestText: manifestMutation((copy) => {
          copy.models.find((entry) => entry.id === "ltx_2_3_eros").defaults.duration = 5;
        }),
      },
    },
    {
      name: "base route contamination",
      expected: /must not add the Eros distill recipe to base/,
      documents: {
        ...documents,
        manifestText: manifestMutation((copy) => {
          copy.models.find((entry) => entry.id === "ltx_2_3").mlx.autoDistillLora = {
            stage1Strength: 1,
            stage2Strength: 0.4,
          };
        }),
      },
    },
    {
      name: "auto-dispatch regression",
      expected: /must be explicit and off by default/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          /(run_ltx_eros_acceptance:[\s\S]*?default:) false/,
          "$1 true",
        ),
      },
    },
    {
      name: "credentialed HF regression",
      expected: /both HF downloads must explicitly refuse implicit credentials/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          /(repo_id="TenStrip\/LTX2\.3-10Eros"[\s\S]*?)token=False/,
          "$1token=True",
        ),
      },
    },
    {
      name: "unsupported candidate mode introduced",
      expected: /must not expose or construct an unsupported filtered-LoRA candidate/,
      documents: {
        ...documents,
        workflow: `${documents.workflow}\nltx_eros_recipe: single-pass-distill`,
      },
    },
    {
      name: "production shortest mux removed",
      expected: /copy-video\/AAC\/-shortest mux contract/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          "-b:a 192k -shortest -map_metadata",
          "-b:a 192k -map_metadata",
        ),
      },
    },
    {
      name: "H.264 verification weakened",
      expected: /must require the production H\.264 video codec/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          "$video.codec_name -ne 'h264'",
          "$video.codec_name -ne 'hevc'",
        ),
      },
    },
    {
      name: "duration tolerance widened",
      expected: /duration tolerance must remain exactly one output frame/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          "$durationToleranceSeconds = 1.0 / 25.0",
          "$durationToleranceSeconds = 2.0 / 25.0",
        ),
      },
    },
    {
      name: "product MP4 audio duration verification removed",
      expected: /product MP4 audio stream.*must remain exact/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          "Assert-DurationNear 'product MP4 audio stream' $sound.duration $productBoundarySeconds",
          "",
        ),
      },
    },
    {
      name: "renderer duration wired to the product timeline",
      expected: /complete rendered-frame video stream.*must remain exact/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          "Assert-DurationNear 'complete rendered-frame video stream' $renderedVideo.duration $renderedDurationSeconds",
          "Assert-DurationNear 'complete rendered-frame video stream' $renderedVideo.duration $productBoundarySeconds",
        ),
      },
    },
    {
      name: "product duration wired to the renderer timeline",
      expected: /product MP4 container.*must remain exact/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          "Assert-DurationNear 'product MP4 container' $probe.format.duration $productBoundarySeconds",
          "Assert-DurationNear 'product MP4 container' $probe.format.duration $renderedDurationSeconds",
        ),
      },
    },
    {
      name: "early-closing ffmpeg version pipeline restored",
      expected: /must consume ffmpeg output before selecting its version line|must not leak exit code 1/,
      documents: {
        ...documents,
        workflow: documents.workflow
          .replace("$ffmpegVersionLines = @(& ffmpeg -version)", "$ffmpegVersionLines = & ffmpeg -version | Select-Object -First 1")
          .replace("$ffmpegVersion = ($ffmpegVersionLines | Select-Object -First 1).Trim()", "$ffmpegVersion = $ffmpegVersionLines.Trim()"),
      },
    },
    {
      name: "renderer checksum omitted",
      expected: /checksum manifest must bind both inspectable MP4s/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          '            "$renderedHash  ltx_eros.rendered-frames.mp4"\n',
          "",
        ),
      },
    },
    {
      name: "renderer checksum hashes the product MP4",
      expected: /renderer checksum must hash the complete rendered-frame MP4/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          "$renderedHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $videoOnly)",
          "$renderedHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $mp4)",
        ),
      },
    },
    {
      name: "complete renderer frame assertion weakened",
      expected: /must still prove all 153 frames/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          "[int]$renderedVideo.nb_read_frames -ne 153",
          "[int]$renderedVideo.nb_read_frames -lt 150",
        ),
      },
    },
    {
      name: "product mux accepts the untrimmed lattice",
      expected: /must end at the six-second audio boundary/,
      documents: {
        ...documents,
        workflow: documents.workflow.replace(
          "$productFrames -gt 151",
          "$productFrames -gt 153",
        ),
      },
    },
    {
      name: "explicit sampler alias reintroduced",
      expected: /manifest-default absent sampler/,
      documents: {
        ...documents,
        harness: documents.harness.replace(
          "steps: Some(STEPS),",
          'steps: Some(STEPS),\n        sampler: Some("rectified-flow".to_owned()),',
        ),
      },
    },
  ];
  for (const mutation of mutations) {
    assert.throws(
      () => validate(mutation.documents),
      mutation.expected,
      `${mutation.name} must be killed by the acceptance contract`,
    );
  }
});


test("hosted macOS aligns dev/test and proc-macro debug settings", async () => {
  const hosted = workflowJob(await source(".github/workflows/macos-mlx.yml"), "macos-checks");
  for (const profile of ["DEV", "TEST", "DEV_BUILD_OVERRIDE", "TEST_BUILD_OVERRIDE"]) {
    assert.ok(hosted.includes(`CARGO_PROFILE_${profile}_DEBUG: line-tables-only`), profile);
  }
});


test("hosted parity Rust keeps lean profiles and cache restores compatible without weakening checks", async () => {
  const job = workflowJob(await source(".github/workflows/check.yml"), "parity-rust");
  const expected = {
    CARGO_PROFILE_DEV_DEBUG: "line-tables-only", CARGO_PROFILE_TEST_DEBUG: "line-tables-only",
    CARGO_PROFILE_DEV_BUILD_OVERRIDE_DEBUG: "line-tables-only", CARGO_PROFILE_TEST_BUILD_OVERRIDE_DEBUG: "line-tables-only",
    CARGO_INCREMENTAL: "0", CARGO_BUILD_JOBS: "2", CARGO_NET_OFFLINE: "true", SCENEWORKS_REQUIRE_FFMPEG: "1",
  };
  function validate(candidate) {
    const settings = Object.fromEntries([...candidate.slice(0, candidate.indexOf("\n    steps:")).matchAll(/^      ([A-Z_]+): (.+)$/gm)]
      .map(([, key, value]) => [key, value.replace(/^"|"$/g, "")]));
    for (const [key, value] of Object.entries(expected)) assert.equal(settings[key], value, key);
    const cache = candidate.match(/      - uses: Swatinem\/rust-cache@[^\n]+[\s\S]*?(?=\n      - )/)?.[0];
    assert.ok(cache, "existing Rust cache remains selected");
    assert.match(cache, /prefix-key: v1-rust-parity-lean/);
    assert.match(cache, /add-rust-environment-hash-key: true/);
    assert.match(cache, /save-if: \$\{\{ github\.ref == 'refs\/heads\/main' \}\}/);
    assert.doesNotMatch(cache, /v0-rust/);
    assert.match(candidate, /run: cargo fetch --locked/);
    assert.match(candidate, /run: bash scripts\/ensure-ci-ffmpeg\.sh/);
    assert.match(candidate, /run: node scripts\/unit-hf-sandbox\.mjs -- npm run rust:check/);
    assert.match(candidate, /run: python -m pytest -q -m e2e --strict-markers/);
    assert.match(candidate, /run: python -m pytest -q -m parity --strict-markers/);
    return settings;
  }
  const settings = validate(job);
  for (const [before, after] of [
    ["CARGO_PROFILE_DEV_DEBUG: line-tables-only", 'CARGO_PROFILE_DEV_DEBUG: "2"'],
    ["CARGO_PROFILE_TEST_DEBUG: line-tables-only", 'CARGO_PROFILE_TEST_DEBUG: "2"'],
    ["CARGO_PROFILE_DEV_BUILD_OVERRIDE_DEBUG: line-tables-only", 'CARGO_PROFILE_DEV_BUILD_OVERRIDE_DEBUG: "2"'],
    ["CARGO_PROFILE_TEST_BUILD_OVERRIDE_DEBUG: line-tables-only", 'CARGO_PROFILE_TEST_BUILD_OVERRIDE_DEBUG: "2"'],
    ['CARGO_INCREMENTAL: "0"', 'CARGO_INCREMENTAL: "1"'],
    ["prefix-key: v1-rust-parity-lean", "prefix-key: v0-rust"],
    ["add-rust-environment-hash-key: true", "add-rust-environment-hash-key: false"],
  ]) assert.throws(() => validate(job.replace(before, after)), before);

  // Execute only the assembled environment wrapper with a metadata-only Node child.
  // This checks inheritance into the actual command boundary, never invoking Cargo/models.
  const temporary = await mkdtemp(path.join(await realpath(tmpdir()), "parity-rust-profile-"));
  try {
    const executable = fileURLToPath(new URL("./unit-hf-sandbox.mjs", import.meta.url));
    const program = `console.log(JSON.stringify(Object.fromEntries(${JSON.stringify(Object.keys(expected))}.map(key => [key, process.env[key]]))))`;
    const { stdout } = await promisify(execFile)(process.execPath, [executable, "--", process.execPath, "-e", program], {
      cwd: fileURLToPath(new URL("..", import.meta.url)),
      env: { ...process.env, ...settings, RUNNER_TEMP: temporary, GITHUB_RUN_ID: "1", GITHUB_RUN_ATTEMPT: "1", GITHUB_JOB: "parity-rust" },
      timeout: 5000,
    });
    assert.deepEqual(JSON.parse(stdout), expected);
  } finally { await rm(temporary, { recursive: true, force: true }); }
});
