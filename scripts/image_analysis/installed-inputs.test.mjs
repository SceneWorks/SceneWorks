import assert from "node:assert/strict";
import test from "node:test";
import { resolveSource, verifyGate } from "./installed-inputs.mjs";

const revision = "a".repeat(40);
const hash = "b".repeat(64);
const profile = "robust-confirmation";

test("source must belong to the exact same-repo manual run and commit", async () => {
  const artifact = { id: 2, expired: false, name: "fixture", digest: "sha256:" + hash,
    workflow_run: { head_sha: revision, id: 12 } };
  const run = { id: 12, run_attempt: 1, head_sha: revision, event: "workflow_dispatch",
    head_repository: { full_name: "SceneWorks/SceneWorks" }, conclusion: "success", path: ".github/workflows/example.yml" };
  const read = async path => path === "artifacts/2" ? artifact : run;
  const resolve = () => resolveSource("2", revision, read, "SceneWorks/SceneWorks");
  assert.equal((await resolve()).runId, "12");
  run.head_repository.full_name = "other/SceneWorks";
  await assert.rejects(resolve);
  run.head_repository.full_name = "SceneWorks/SceneWorks";
  artifact.expired = true;
  await assert.rejects(resolve);
  artifact.expired = false;
  artifact.workflow_run.head_sha = "c".repeat(40);
  await assert.rejects(resolve);
});

function gate() {
  const names = ["camera", "illustration", "screenshot", "cgi", "edited", "generated"];
  const corpus = names.flatMap(category => Array.from({ length: 20 }, () => ({ category, split: "test" })));
  const categories = Object.fromEntries(names.map(name => [name, { strong: { count: name === "generated" ? 14 : 1, total: 20 } }]));
  const frozen = { profile, confirmation_manifest_sha256: hash, selected: { bands: [13, 99] },
    prompt_audit: { fresh_known_prompts: 16, fresh_unknown_prompts: 4 },
    models: { sample: { sha256: hash, asset: `https://huggingface.co/org/repo/resolve/${revision}/file.onnx`, revision } } };
  const report = { profile, launch_target_status: "met", providers: ["CPUExecutionProvider"],
    selected: frozen.selected, prompt_audit: frozen.prompt_audit, frozen_sha256: hash, corpus_sha256: hash,
    results: { mixture: { original: { categories, meets_point_targets: true } } } };
  const provenance = { scope: profile, manifest_sha256: hash, corpus_sha256: hash };
  const fixture = { qualification: { artifactId: "2", frozenSha256: hash }, models: [
    { repo: "org/repo", path: `cache/huggingface/hub/models--org--repo/snapshots/${revision}/file.onnx`, sha256: hash },
  ] };
  return { check: () => verifyGate(report, frozen, corpus, provenance, fixture, "2"), report, categories, fixture };
}

test("boundary counts pass, recalled misses and category false positives fail even with passing status", () => {
  const { check, categories, report } = gate();
  check();
  categories.generated.strong.count = 13;
  assert.throws(check, /generated/);
  categories.generated.strong.count = 14;
  categories.edited.strong.count = 2;
  assert.throws(check, /edited/);
  categories.edited.strong.count = 1;
  categories.cgi.strong.total = 19;
  assert.throws(check, /incomplete cgi/);
  report.launch_target_status = "missed";
  assert.throws(check, /qualification missed/);
});

test("fixture references must belong to this exact E4 decision and snapshots", () => {
  const { check, fixture } = gate();
  fixture.qualification.artifactId = "3";
  assert.throws(check);
  fixture.qualification.artifactId = "2";
  fixture.models[0].path += ".other";
  assert.throws(check, /fixture weights/);
});
