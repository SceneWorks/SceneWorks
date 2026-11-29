import assert from "node:assert/strict";
import test from "node:test";
import { packageChanges, resolveInstalledPackage, resolvePrecisionFixture, resolveSource, verifyGate } from "./installed-inputs.mjs";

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

test("installed platform selects only its exact package and default verifies both", async () => {
  const packages = {
    "1": { name: "sceneworks-desktop-linux", workflow: ".github/workflows/desktop-linux.yml" },
    "2": { name: "sceneworks-desktop-windows-nsis", workflow: ".github/workflows/desktop-windows.yml" },
  };
  for (const [platform, id] of [["linux", "1"], ["windows", "2"]]) {
    const calls = [];
    const resolve = async (artifactId, sha) => {
      calls.push(artifactId);
      assert.equal(sha, revision);
      assert.ok(packages[artifactId], "missing package artifact");
      return packages[artifactId];
    };
    assert.deepEqual(await resolveInstalledPackage({ platform, [platform]: id }, platform, revision, resolve), packages[id]);
    assert.deepEqual(calls, [id]);
    calls.length = 0;
    assert.deepEqual(await resolveInstalledPackage({ linux: "1", windows: "2" }, platform, revision, resolve), packages[id]);
    assert.deepEqual(calls, ["1", "2"]);
    await assert.rejects(resolveInstalledPackage({ [platform]: id }, platform, revision, resolve), /missing package/);
    await assert.rejects(resolveInstalledPackage({ platform }, platform, revision, resolve), /missing package/);
    await assert.rejects(resolveInstalledPackage({ platform, [platform]: id === "1" ? "2" : "1" }, platform, revision, resolve));
  }
});

test("installed dispatch rejects invalid selections and platform mismatches before package lookup", async () => {
  for (const platform of ["macos", "both", "Windows", "", null, {}, ["linux"]]) {
    await assert.rejects(resolveInstalledPackage({ platform }, "linux", revision, assert.fail), /expected platform/);
  }
  await assert.rejects(resolveInstalledPackage({ platform: "windows" }, "linux", revision, assert.fail), /differs from the runner/);
});

const dispatchSha = "c".repeat(40);
const workflowPath = ".github/workflows/cv-provider-validation.yml";
const modifiedFile = { filename: workflowPath, status: "modified", additions: 1, deletions: 1,
  patch: "@@ -1 +1 @@\n-old\n+new" };

function comparison() {
  return { status: "ahead", base_commit: { sha: revision }, merge_base_commit: { sha: revision },
    ahead_by: 1, behind_by: 0, total_commits: 1, commits: [{ sha: dispatchSha }], files: [{ ...modifiedFile }] };
}

test("matching package sources bypass compare, changed sources require the exact forward comparison", async () => {
  assert.deepEqual(await packageChanges(revision, revision, assert.fail), []);
  const paths = await packageChanges(revision, dispatchSha, async path => {
    assert.equal(path, `compare/${revision}...${dispatchSha}`);
    return comparison();
  });
  assert.deepEqual(paths, [workflowPath]);
});

test("package reuse rejects unrelated ancestry and incomplete or unbound comparison results", async () => {
  for (const fields of [
    { status: "diverged" }, { base_commit: { sha: dispatchSha } }, { merge_base_commit: { sha: dispatchSha } },
    { behind_by: 1 }, { total_commits: 2 }, { commits: [] }, { commits: [{ sha: revision }] },
  ]) {
    await assert.rejects(packageChanges(revision, dispatchSha, async () => ({ ...comparison(), ...fields })));
  }
  await assert.rejects(packageChanges("HEAD", dispatchSha, assert.fail), /full package commit/);
});

test("package reuse rejects missing files, overflow, rename, truncated patch and product changes", async () => {
  for (const files of [
    undefined, [], Array(5).fill(modifiedFile), Array(2).fill(modifiedFile),
    [{ ...modifiedFile, filename: "apps/desktop/src/main.rs" }], [{ ...modifiedFile, status: "renamed" }],
    [{ ...modifiedFile, previous_filename: "Cargo.lock" }], [{ ...modifiedFile, patch: undefined }],
    [{ ...modifiedFile, patch: "@@ -1 +1 @@\n-old" }],
  ]) {
    await assert.rejects(packageChanges(revision, dispatchSha, async () => ({ ...comparison(), files })));
  }
});

test("only x86-64 packages can reuse the exact Apple Silicon-only session configuration change", async () => {
  const filename = "crates/sceneworks-worker/src/image_analysis_model.rs";
  const patch = [
    "@@ -220,6 +220,11 @@ fn load(path: &Path, profile: ImageAnalysisProfile) -> WorkerResult<Session> {",
    "         .map_err(engine_error)?",
    "         .with_inter_threads(1)",
    "         .map_err(engine_error)?;",
    "+    // Keep the qualified CPU numerics on Apple Silicon with SME acceleration.",
    '+    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]',
    "+    let builder = builder",
    '+        .with_config_entry("mlas.disable_kleidiai", "1")',
    "+        .map_err(engine_error)?;",
    "     let session = model_io::ort_session(builder, path, model_io::OnnxStorage::SingleFile)?;",
    "     let ([input], [output]) = (session.inputs(), session.outputs()) else {",
    "         return Err(engine_error(",
  ].join("\n");
  const file = { filename, status: "modified", additions: 5, deletions: 0, patch };
  const compare = (change = file, commit = "0ddd62a82ba65c4a9d80b5067bbbd8a517501a81") => async () => ({
    ...comparison(), ahead_by: 2, total_commits: 2, commits: [{ sha: commit }, { sha: dispatchSha }], files: [change],
  });
  for (const platform of ["windows", "linux"]) {
    assert.deepEqual(await packageChanges(revision, dispatchSha, compare(), platform), [filename]);
  }
  await assert.rejects(packageChanges(revision, dispatchSha, compare(), "macos"), /package reuse excludes/);
  await assert.rejects(packageChanges(revision, dispatchSha, compare(file, revision), "windows"), /package reuse excludes/);
  await assert.rejects(packageChanges(revision, dispatchSha,
    compare({ ...file, patch: patch.replace("macos", "windows") }), "windows"), /package reuse excludes/);
});

test("package reuse accepts only the named new macOS witness files", async () => {
  const filename = "scripts/image_analysis/macos-installed/witness.py";
  const added = { filename, status: "added", additions: 1, deletions: 0, patch: "@@ -0,0 +1 @@\n+test" };
  const compare = (file) => async () => ({ ...comparison(), files: [file] });
  assert.deepEqual(await packageChanges(revision, dispatchSha, compare(added)), [filename]);
  await assert.rejects(packageChanges(revision, dispatchSha, compare({ ...added, filename: workflowPath })));
  await assert.rejects(packageChanges(revision, dispatchSha, compare({ ...added, filename: "apps/desktop/new.rs" })));
});

test("precision package reuse accepts only the exact added diagnostic and its test", async () => {
  const file = filename => ({ filename, status: "added", additions: 1, deletions: 0, patch: "@@ -0,0 +1 @@\n+test" });
  const files = ["cpu_precision.py", "test_cpu_precision.py"].map(name => file("scripts/image_analysis/" + name));
  const compare = files => async () => ({ ...comparison(), files });
  assert.deepEqual(await packageChanges(revision, dispatchSha, compare(files)), files.map(f => f.filename));
  await assert.rejects(packageChanges(revision, dispatchSha, compare([file("scripts/image_analysis/models.py")])));
});

test("precision artifact must be the frozen same-repo fixture at its expected digest", async () => {
  const req = { fixture: "15329509355", fixtureSha: "9151952e3611d2dd2bfc56b79f0a0b181ed95ceb",
    fixtureDigest: "sha256:f6a187224dfff028081e4ecad358544845ad191e849178fad17e630b71db6fc3" };
  const source = { name: "installed-image-analysis-fixtures", workflow: workflowPath, digest: req.fixtureDigest };
  const resolve = async (id, sha) => { assert.equal(id, req.fixture); assert.equal(sha, req.fixtureSha); return source; };
  assert.deepEqual(await resolvePrecisionFixture(req, resolve), source);
  for (const wrong of [{ fixture: "1" }, { fixtureSha: revision }, { fixtureDigest: "sha256:" + hash }]) {
    await assert.rejects(resolvePrecisionFixture({ ...req, ...wrong }, assert.fail));
  }
  await assert.rejects(resolvePrecisionFixture(req, async () => ({ ...source, digest: "sha256:" + hash })));
});

test("package reuse accepts only the named Windows native witness files", async () => {
  const scripts = ["probe.mjs", "probe-ui.ps1", "automation.ps1", "witness.mjs", "witness.test.mjs"].map(name => `scripts/image_analysis/windows-installed/${name}`);
  const files = scripts.map(filename => ({
    filename, status: "added", additions: 1, deletions: 0, patch: "@@ -0,0 +1 @@\n+test",
  }));
  assert.deepEqual(await packageChanges(revision, dispatchSha, async () => ({ ...comparison(), files })), scripts);
  const unlisted = { ...files[0], filename: "scripts/image_analysis/windows-installed/other.ps1" };
  await assert.rejects(packageChanges(revision, dispatchSha, async () => ({ ...comparison(), files: [unlisted] })));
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
