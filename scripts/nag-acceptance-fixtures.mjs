// SW-F388: NAG cases and pure evidence checks for the shared dispatch-only guidance runner.
import assert from "node:assert/strict";

export const NAG_DEFAULTS = Object.freeze({ phi: 4, tau: 2.5, alpha: 0.25 });
export const NAG_CUSTOM = Object.freeze({ phi: 2, tau: 1.5, alpha: 0.5 });
const PROMPT = "A studio photograph of a person wearing eyeglasses, clearly visible face, neutral pale background, natural skin texture, realistic photography.";
const NEGATIVE = "eyeglasses";
const ACCELERATOR = Object.freeze({ repo: "Comfy-Org/Krea-2", revision: "952f49d49653cb42e7d6cf7cbfad74738073ec7d", files: ["loras/krea2_turbo_lora_rank_64_bf16.safetensors"], componentId: "lora:krea2_turbo_accel", provider: "huggingface", coRequisite: true });

export function createNagRoutes(templates) {
  const make = (template, id, overrides = {}) => {
    assert.ok(templates[template], `missing guidance fixture template ${template}`);
    const route = structuredClone(templates[template]);
    delete route.pagOn;
    delete route.expectedReport;
    route.id = id;
    route.kind = "nag_focused";
    route.body.advanced = { ...route.body.advanced, guidanceScale: 0, steps: 8 };
    route.body.negativePrompt = "";
    route.nagOn = { negativePrompt: NEGATIVE, ...NAG_DEFAULTS };
    route.at = ["NAG-AT1", "NAG-AT4", "NAG-AT5"];
    return Object.assign(route, overrides);
  };
  const krea = make("krea-turbo-t2i", "nag-krea-turbo-t2i", { kind: "nag_ab" });
  krea.body.prompt = PROMPT;
  const rawTurbo = make("krea-raw-g1-t2i", "nag-krea-turbo-on-raw", { kind: "nag_ab", extraHuggingFaceRows: [ACCELERATOR], expectedSamplingRegime: "krea_2_turbo" });
  rawTurbo.body.prompt = PROMPT;
  rawTurbo.body.loras = [{ id: "krea2_turbo_accel", weight: 1 }];
  const z = make("z-image-turbo-t2i", "nag-z-image-turbo-t2i", { kind: "nag_ab" });
  z.body.prompt = PROMPT;
  const raw = make("krea-raw-g1-t2i", "nag-krea-raw-t2i");
  raw.body.prompt = PROMPT;
  // Freeze the advertised Raw sampling budget for meaningful image-quality review.
  // Turbo and Turbo-on-Raw remain at eight steps.
  raw.body.advanced.steps = 52;
  const edit = make("krea-turbo-edit", "nag-krea-turbo-edit");
  edit.nagOn.negativePrompt = "brown feathers";
  const rawEdit = structuredClone(edit);
  rawEdit.id = "nag-krea-raw-edit";
  rawEdit.model = "krea_2_raw";
  rawEdit.body.model = "krea_2_raw";
  rawEdit.body.advanced.steps = 52;
  const img2img = (template, id, model, steps = 8) => {
    const route = make(template, id, { references: "img2img_single", mode: "img2img" });
    route.model = model;
    route.body.model = model;
    route.body.prompt = PROMPT;
    route.body.advanced.strength = 0.6;
    route.body.advanced.steps = steps;
    return route;
  };
  const zLora = make("z-image-turbo-lora", "nag-z-image-turbo-lora");
  zLora.body.prompt = PROMPT;
  const defaultRoutes = Object.freeze([krea, rawTurbo, z, raw, edit, rawEdit, zLora,
    img2img("krea-turbo-t2i", "nag-krea-turbo-img2img", "krea_2_turbo"),
    img2img("krea-raw-g1-t2i", "nag-krea-raw-img2img", "krea_2_raw", 52),
    img2img("z-image-turbo-t2i", "nag-z-image-turbo-img2img", "z_image_turbo")]);
  // Frozen reference controls from 977bbc797. These cases require explicit selection.
  const reference = (route, id) => {
    const selected = structuredClone(route);
    selected.id = id;
    selected.body.prompt = "Portrait of AI researcher.";
    selected.nagOn.negativePrompt = "Glasses.";
    selected.nagCustom = { ...NAG_DEFAULTS, phi: 5 };
    return selected;
  };
  return { defaultRoutes, referenceRoutes: [
    reference(krea, "nag-krea-turbo-reference-t2i"),
    reference(z, "nag-z-image-turbo-reference-t2i"),
  ] };
}

export function nagCustomSettings(route) {
  return { ...route.nagOn, ...(route.nagCustom ?? NAG_CUSTOM) };
}

export function nagRunSpecs(route) {
  const runs = [{ label: "off", nag: null }];
  if (route.kind === "nag_ab") {
    runs.push({ label: "phi_zero", nag: { ...route.nagOn, phi: 0 } }, { label: "alpha_zero", nag: { ...route.nagOn, alpha: 0 } });
  }
  runs.push({ label: "nag_default", nag: { ...route.nagOn } });
  if (route.kind === "nag_ab") runs.push({ label: "nag_custom", nag: nagCustomSettings(route) });
  return runs;
}

// Mutate a valid, fully bound fixture one option at a time, so an unrelated admission failure
// cannot stand in for the NAG refusal under test.
export function nagRefusalCases(body, controlImage) {
  const { advanced } = body;
  const withNag = (edit) => ({ advanced: { ...advanced, nag: { ...advanced.nag, ...edit } } });
  const withAdvanced = (edit) => ({ advanced: { ...advanced, ...edit } });
  return [
    ["phi_out_of_range", withNag({ phi: 20.0000001 }), /nag\.phi/i],
    ["tau_out_of_range", withNag({ tau: 0 }), /nag\.tau/i],
    ["alpha_out_of_range", withNag({ alpha: 1.01 }), /nag\.alpha/i],
    ["blank_negative", withNag({ negativePrompt: "   " }), /nonblank negative prompt/i],
    ["active_cfg", withAdvanced({ guidanceScale: 3.5 }), /NAG requires CFG off/i],
    ["active_pag", withAdvanced({ pag: { scale: 1 } }), /NAG cannot be combined with active PAG/i],
    ["strict_control", withAdvanced({ controlMode: "canny", controlImage }), /NAG is unsupported on dedicated control\/pose routes/i],
  ].map(([label, patch, detail]) => ({ label, body: { ...body, ...patch }, detail }));
}

// Native load and prompt preparation also publish progress. Require an actual incomplete
// denoiser step so a cancellation during setup cannot satisfy this acceptance case.
export function observedNagDenoiseStep(job, workerId) {
  if (job.status !== "running" || job.stage !== "generating" || job.workerId !== workerId) return null;
  const step = /\bstep (\d+)\/(\d+)\b/i.exec(job.message ?? "");
  if (!step || !(Number(step[1]) > 0 && Number(step[1]) < Number(step[2]))) return null;
  if (!(Number.isFinite(job.progress) && job.progress > 0 && job.progress < 1)) return null;
  return { step: Number(step[1]), totalSteps: Number(step[2]), progress: job.progress };
}

function containsNagReceipt(result) {
  return result != null && typeof result === "object" &&
    Object.entries(result).some(([key, value]) =>
      ((key === "nagExecutionReport" || key === "nag_execution_report") && value != null) ||
      containsNagReceipt(value));
}

export function assertNagCancellation({ terminal, resultItems, newAssetIds, workerId }) {
  assert.equal(terminal?.status, "canceled", "NAG cancellation did not reach terminal canceled");
  assert.equal(terminal.stage, "canceled");
  assert.equal(terminal.workerId, workerId, "NAG cancellation ran on a different worker");
  const result = terminal.result ?? {};
  for (const key of ["assets", "assetIds", "assetWrites"]) {
    assert.ok(!(result[key]?.length > 0), `canceled NAG job returned ${key}`);
  }
  assert.equal(resultItems?.total, 0, "canceled NAG job returned result items");
  assert.deepEqual(newAssetIds, [], "canceled NAG job persisted an asset");
  assert.ok(!containsNagReceipt(result), "canceled NAG job fabricated an execution receipt");
}

function expectedNagActiveSteps(route) {
  const { steps, strength } = route.body.advanced;
  if (route.mode !== "img2img" || !(strength > 0)) return steps;
  // gen_core::sampling::init_time_step uses f32 reference fidelity on both backends.
  return steps - Math.max(1, Math.floor(Math.fround(steps * Math.fround(strength))));
}

function missingNagMetrics(metrics) {
  return [
    ["totalMs", "native job timing"],
    ["peakMemoryBytes", "native peak memory"],
  ].filter(([key]) => !(Number.isFinite(metrics?.[key]) && metrics[key] > 0)).map(([, description]) => description);
}

// Terminal status and the asset can arrive before the worker posts its hardware metrics.
// The owned API supplies a per-request timeout; this deadline bounds polling for publication.
export async function waitForNagMetrics(readMetrics, label, {
  timeoutMs = 30_000,
  now = () => performance.now(),
  pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
} = {}) {
  const deadline = now() + timeoutMs;
  let missing;
  do {
    const metrics = await readMetrics();
    missing = missingNagMetrics(metrics);
    const remaining = deadline - now();
    if (missing.length === 0 && remaining >= 0) return metrics;
    if (remaining <= 0) break;
    await pause(Math.min(500, remaining));
  } while (now() < deadline);
  const detail = missing.length ? `missing ${missing.join(" and ")}` : "metrics arrived after the deadline";
  throw new Error(`${label}: timed out after ${timeoutMs}ms waiting for NAG metrics (${detail})`);
}

function assertNagRunCompleted(run, route, label) {
  assert.equal(run.status, "completed", `${route.id}/${label}: ${run.error ?? "job did not complete"}`);
}

export function assertNagRunEvidence(run, spec, route) {
  assertNagRunCompleted(run, route, spec.label);
  assert.ok(run.progress.monotonicProgress, `${route.id}/${spec.label}: progress regressed`);
  const active = spec.nag && spec.nag.phi > 0 && spec.nag.alpha > 0;
  if (!active) {
    assert.equal(run.nagReport, null, `${route.id}/${spec.label}: inactive NAG has receipt`);
    assert.equal(run.shareNagReport, null, `${route.id}/${spec.label}: inactive NAG PNG receipt`);
  } else {
    for (const [name, report] of [["recipe", run.nagReport], ["PNG", run.shareNagReport]]) {
      assert.ok(report, `${route.id}/${spec.label}: missing ${name} NAG receipt`);
      for (const key of ["phi", "tau", "alpha"]) assert.equal(report[key], spec.nag[key], `${name}.${key}`);
      assert.equal(report.activeSteps, expectedNagActiveSteps(route), `${route.id}/${spec.label}: ${name}.activeSteps differs from the executed schedule`);
    }
  }
  for (const [name, authored] of [["recipe", run.requestedRecipeNag], ["PNG", run.shareNag]]) {
    assert.deepEqual(authored ?? null, spec.nag, `${route.id}/${spec.label}: ${name} requested NAG drift`);
  }
  const missingMetrics = missingNagMetrics(run.jobMetrics);
  assert.equal(missingMetrics.length, 0, `${route.id}/${spec.label}: missing ${missingMetrics.join(" and ")}`);
  if (route.expectedSamplingRegime) {
    assert.equal(run.samplingRegime, route.expectedSamplingRegime, `${route.id}/${spec.label}: wrong sampling regime`);
  }
}

export function evaluateNagRuns(route, runs) {
  // An unsuccessful arm stops the run loop, so later arms may be absent.
  const failed = runs.find((run) => run.status !== "completed");
  if (failed) assertNagRunCompleted(failed, route, failed.label);
  const specs = nagRunSpecs(route);
  assert.equal(runs.length, specs.length);
  specs.forEach((spec, index) => assertNagRunEvidence(runs[index], spec, route));
  for (const run of runs.filter((r) => r.label === "phi_zero" || r.label === "alpha_zero")) {
    assert.equal(run.contentSha256, runs[0].contentSha256, `${route.id}/${run.label}: disabled NAG changed decoded pixels`);
  }
  const guided = runs.find((r) => r.label === "nag_default");
  assert.notEqual(guided.contentSha256, runs[0].contentSha256, `${route.id}: active NAG made no image change`);
  const custom = runs.find((r) => r.label === "nag_custom");
  if (custom) assert.notEqual(custom.contentSha256, guided.contentSha256, `${route.id}: changed NAG settings made no image change`);
  return { verdict: "passed", reason: "Native NAG receipts, requested settings, progress, metrics and applicable exact bypass checks passed; retained renders require semantic suppression review.", needsVisualReview: true };
}
