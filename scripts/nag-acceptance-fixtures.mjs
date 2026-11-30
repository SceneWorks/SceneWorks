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
  const edit = make("krea-turbo-edit", "nag-krea-turbo-edit");
  edit.nagOn.negativePrompt = "brown feathers";
  const rawEdit = structuredClone(edit);
  rawEdit.id = "nag-krea-raw-edit";
  rawEdit.model = "krea_2_raw";
  rawEdit.body.model = "krea_2_raw";
  const img2img = (template, id, model) => {
    const route = make(template, id, { references: "img2img_single", mode: "img2img" });
    route.model = model;
    route.body.model = model;
    route.body.prompt = PROMPT;
    route.body.referenceStrength = 0.6;
    return route;
  };
  const zLora = make("z-image-turbo-lora", "nag-z-image-turbo-lora");
  zLora.body.prompt = PROMPT;
  return Object.freeze([krea, rawTurbo, z, raw, edit, rawEdit, zLora,
    img2img("krea-turbo-t2i", "nag-krea-turbo-img2img", "krea_2_turbo"),
    img2img("krea-raw-g1-t2i", "nag-krea-raw-img2img", "krea_2_raw"),
    img2img("z-image-turbo-t2i", "nag-z-image-turbo-img2img", "z_image_turbo")]);
}

export function nagRunSpecs(route) {
  const runs = [{ label: "off", nag: null }];
  if (route.kind === "nag_ab") {
    runs.push({ label: "phi_zero", nag: { ...route.nagOn, phi: 0 } }, { label: "alpha_zero", nag: { ...route.nagOn, alpha: 0 } });
  }
  runs.push({ label: "nag_default", nag: { ...route.nagOn } });
  if (route.kind === "nag_ab") runs.push({ label: "nag_custom", nag: { ...route.nagOn, ...NAG_CUSTOM } });
  return runs;
}

export function assertNagRunEvidence(run, spec, route) {
  assert.equal(run.status, "completed", `${route.id}/${spec.label}: ${run.error ?? "job did not complete"}`);
  assert.ok(run.progress.monotonicProgress, `${route.id}/${spec.label}: progress regressed`);
  const active = spec.nag && spec.nag.phi > 0 && spec.nag.alpha > 0;
  if (!active) {
    assert.equal(run.nagReport, null, `${route.id}/${spec.label}: inactive NAG has receipt`);
    assert.equal(run.shareNagReport, null, `${route.id}/${spec.label}: inactive NAG PNG receipt`);
  } else {
    for (const [name, report] of [["recipe", run.nagReport], ["PNG", run.shareNagReport]]) {
      assert.ok(report, `${route.id}/${spec.label}: missing ${name} NAG receipt`);
      for (const key of ["phi", "tau", "alpha"]) assert.equal(report[key], spec.nag[key], `${name}.${key}`);
      assert.ok(Number.isInteger(report.activeSteps) && report.activeSteps > 0 && report.activeSteps <= route.body.advanced.steps, `${name}.activeSteps`);
    }
  }
  for (const [name, authored] of [["recipe", run.requestedRecipeNag], ["PNG", run.shareNag]]) {
    assert.deepEqual(authored ?? null, spec.nag, `${route.id}/${spec.label}: ${name} requested NAG drift`);
  }
  assert.ok(Number.isFinite(run.jobMetrics?.totalMs) && run.jobMetrics.totalMs > 0, `${route.id}/${spec.label}: missing native job timing`);
  assert.ok(Number.isFinite(run.jobMetrics?.peakMemoryBytes) && run.jobMetrics.peakMemoryBytes > 0, `${route.id}/${spec.label}: missing native peak memory`);
  if (route.expectedSamplingRegime) {
    assert.equal(run.samplingRegime, route.expectedSamplingRegime, `${route.id}/${spec.label}: wrong sampling regime`);
  }
}

export function evaluateNagRuns(route, runs) {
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
