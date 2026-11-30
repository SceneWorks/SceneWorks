import assert from "node:assert/strict";
import { appendFileSync, existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { isAbsolute, join, relative, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";
import { sha256 } from "../lib/file-sha256.mjs";
import { lockedInferenceRevision } from "../select-windows-cargo-cache.mjs";

const sha = /^[0-9a-f]{40}$/;
const digest = /^[0-9a-f]{64}$/;
const profile = "robust-confirmation";
const categories = ["camera", "illustration", "screenshot", "cgi", "edited", "generated"];
const json = file => JSON.parse(readFileSync(file));

export async function resolveSource(id, expectedSha, readApi, repository) {
  assert.match(id, /^[1-9][0-9]*$/, "expected an immutable Actions artifact ID");
  assert.match(expectedSha, sha, "expected a full source commit");
  const artifact = await readApi(`artifacts/${id}`);
  assert.equal(String(artifact.id), id);
  assert.equal(artifact.expired, false, "artifact expired");
  assert.match(artifact.digest, /^sha256:[0-9a-f]{64}$/);
  assert.equal(artifact.workflow_run.head_sha, expectedSha);
  const run = await readApi(`runs/${artifact.workflow_run.id}`);
  assert.equal(run.id, artifact.workflow_run.id);
  assert.equal(run.head_repository.full_name, repository);
  assert.equal(run.head_sha, expectedSha);
  assert.equal(run.event, "workflow_dispatch");
  assert.equal(run.conclusion, "success", "producer must have completed successfully");
  return { id, digest: artifact.digest, name: artifact.name, workflow: run.path,
    runId: String(run.id), attempt: String(run.run_attempt), sourceSha: expectedSha };
}

const macosWitnessFiles = new Set([
  "scripts/image_analysis/macos-installed/README.md",
  "scripts/image_analysis/macos-installed/ax_broker.py",
  "scripts/image_analysis/macos-installed/launch.py",
  "scripts/image_analysis/macos-installed/scene_ax.swift",
  "scripts/image_analysis/macos-installed/seal.py",
  "scripts/image_analysis/macos-installed/test_seal.py",
  "scripts/image_analysis/macos-installed/test_witness.py",
  "scripts/image_analysis/macos-installed/witness.py",
]);
const newEvidenceFiles = new Set([
  "scripts/image_analysis/arm-kernel-probe/Cargo.toml",
  "scripts/image_analysis/arm-kernel-probe/Cargo.lock",
  "scripts/image_analysis/arm-kernel-probe/probe.rs",
  "scripts/image_analysis/cpu_precision.py",
  "scripts/image_analysis/test_cpu_precision.py",
  ...macosWitnessFiles,
  "scripts/image_analysis/windows-installed/probe.mjs",
  "scripts/image_analysis/windows-installed/probe-ui.ps1",
  "scripts/image_analysis/windows-installed/automation.ps1",
  "scripts/image_analysis/windows-installed/witness.mjs",
  "scripts/image_analysis/windows-installed/witness.test.mjs",
]);
const witnessFiles = new Set([
  ...newEvidenceFiles,
  ".github/workflows/cv-provider-validation.yml",
  ".github/workflows/cv-oracle-provision.yml",
  "apps/desktop/scripts/check-installed-cpu-startup.mjs",
  "apps/desktop/scripts/check-installed-image-analysis.mjs",
  "apps/desktop/scripts/check-installed-image-analysis-windows.ps1",
  "scripts/image_analysis/installed-inputs.mjs",
  "scripts/image_analysis/installed-inputs.test.mjs",
  "scripts/image_analysis/installed.md",
  "scripts/platform-review-contracts.test.mjs",
  "scripts/cv-provider-validation.test.mjs",
]);

export async function packageChanges(packageSha, sourceSha, readRepository) {
  assert.match(packageSha, sha, "expected a full package commit");
  assert.match(sourceSha, sha, "expected a full dispatch commit");
  if (packageSha === sourceSha) return [];

  const comparison = await readRepository(`compare/${packageSha}...${sourceSha}`);
  assert.equal(comparison.status, "ahead", "dispatch must descend from the package commit");
  assert.equal(comparison.base_commit.sha, packageSha);
  assert.equal(comparison.merge_base_commit.sha, packageSha);
  assert.equal(comparison.behind_by, 0);
  assert.ok(comparison.ahead_by > 0 && comparison.ahead_by === comparison.total_commits);
  assert.equal(comparison.commits.length, comparison.total_commits, "incomplete commit comparison");
  assert.equal(comparison.commits.at(-1).sha, sourceSha);
  // GitHub caps the changed-file list at 300. A truncated comparison cannot fit this allowlist.
  const files = comparison.files;
  assert.ok(Array.isArray(files) && files.length > 0 && files.length <= witnessFiles.size, "unexpected changed-file count");
  const paths = files.map(file => {
    assert.ok(witnessFiles.has(file.filename), `package reuse excludes ${file.filename}`);
    assert.ok((file.status === "modified" || (file.status === "added" && newEvidenceFiles.has(file.filename))) &&
      !("previous_filename" in file), "expected an unrenamed witness file");
    assert.ok(typeof file.patch === "string" && file.patch.startsWith("@@ "), "missing text diff");
    const lines = file.patch.split("\n");
    assert.equal(lines.filter(line => line.startsWith("+")).length, file.additions, "incomplete text diff");
    assert.equal(lines.filter(line => line.startsWith("-")).length, file.deletions, "incomplete text diff");
    return file.filename;
  });
  assert.equal(new Set(paths).size, paths.length, "duplicate changed file");
  return paths;
}

export async function resolveInstalledPackage(request, platform, packageSha, resolveArtifact) {
  if (platform === "macos") {
    const app = await resolveArtifact(request.macos, packageSha);
    assert.equal(app.workflow, ".github/workflows/cv-provider-validation.yml");
    assert.equal(app.name, `macos-acceptance-app-${app.runId}-${app.attempt}`);
    return app;
  }
  const platforms = request.platform === undefined ? ["linux", "windows"] : [request.platform];
  assert.ok(platforms.every(name => name === "linux" || name === "windows"), "expected platform windows or linux");
  assert.ok(platforms.includes(platform), "installed dispatch platform differs from the runner");
  const packages = await Promise.all(platforms.map(async name => {
    const app = await resolveArtifact(request[name], packageSha);
    assert.equal(app.workflow, `.github/workflows/desktop-${name}.yml`);
    assert.equal(app.name, name === "linux" ? "sceneworks-desktop-linux" : "sceneworks-desktop-windows-nsis");
    return app;
  }));
  return packages[platforms.indexOf(platform)];
}

export async function resolvePrecisionFixture(request, resolveArtifact) {
  // The CPU precision experiment controls the inputs of installed run 46316148975.
  assert.equal(request.fixture, "15329509355");
  assert.equal(request.fixtureSha, "9151952e3611d2dd2bfc56b79f0a0b181ed95ceb");
  assert.equal(request.fixtureDigest, "sha256:f6a187224dfff028081e4ecad358544845ad191e849178fad17e630b71db6fc3");
  const fixture = await resolveArtifact(request.fixture, request.fixtureSha);
  assert.equal(fixture.digest, request.fixtureDigest);
  assert.equal(fixture.name, "installed-image-analysis-fixtures");
  assert.equal(fixture.workflow, ".github/workflows/cv-provider-validation.yml");
  return fixture;
}

export async function resolveQualificationInference(sourceSha, readRepository) {
  assert.match(sourceSha, sha);
  const file = await readRepository(`contents/Cargo.lock?ref=${sourceSha}`);
  assert.equal(file.path, "Cargo.lock");
  assert.equal(file.type, "file");
  assert.equal(file.encoding, "base64");
  assert.ok(typeof file.content === "string" && file.content.length > 0);
  const lock = Buffer.from(file.content, "base64");
  assert.equal(lock.length, file.size, "incomplete qualification Cargo lock");
  return lockedInferenceRevision(lock.toString("utf8"));
}

async function metadata(command) {
  const { INSTALLED_INPUTS, SOURCE_SHA, INFERENCE_SHA, GITHUB_REPOSITORY, GITHUB_SHA, RUNNER_OS } = process.env;
  const request = JSON.parse(INSTALLED_INPUTS);
  assert.equal(SOURCE_SHA, GITHUB_SHA);
  assert.match(SOURCE_SHA, sha);
  assert.equal(INFERENCE_SHA, lockedInferenceRevision(readFileSync("Cargo.lock", "utf8")));
  const readRepository = async path => {
    const response = await fetch(`${process.env.GITHUB_API_URL}/repos/${GITHUB_REPOSITORY}/${path}`, {
      headers: { Authorization: `Bearer ${process.env.GH_TOKEN}`, Accept: "application/vnd.github+json" },
    });
    assert.ok(response.ok, `GitHub ${path}: ${response.status}`);
    return response.json();
  };
  const readApi = path => readRepository(`actions/${path}`);
  const resolveArtifact = (id, sha) => resolveSource(id, sha, readApi, GITHUB_REPOSITORY);
  if (command === "precision-metadata" || command === "arm-kernel-metadata") {
    const fixture = await resolvePrecisionFixture(request, resolveArtifact);
    const sources = { sourceSha: SOURCE_SHA, inferenceSha: INFERENCE_SHA, fixture };
    if (command === "arm-kernel-metadata") {
      const pkg = await resolveInstalledPackage({ macos: "15330981439" }, "macos",
        "821a2c08994981840d880e78d30972fe17bb5cb8", resolveArtifact);
      assert.equal(pkg.digest, "sha256:bdd752d1db6ee13b656a70d226bc36a483add08969b51f2157857489f047ad1a");
      sources.package = pkg;
      appendFileSync(process.env.GITHUB_OUTPUT, `package_id=${pkg.id}\npackage_run=${pkg.runId}\n`);
    }
    const out = join(process.env.PRECISION_ROOT, "precision-evidence");
    mkdirSync(out, { recursive: true });
    writeFileSync(join(out, "sources.json"), JSON.stringify(sources, null, 2));
    appendFileSync(process.env.GITHUB_OUTPUT, `fixture_id=${fixture.id}\nfixture_run=${fixture.runId}\n`);
    return;
  }
  const packageSha = request.packageSha === undefined ? SOURCE_SHA : request.packageSha;
  const changedPaths = await packageChanges(packageSha, SOURCE_SHA, readRepository);
  const platform = { Windows: "windows", Linux: "linux", macOS: "macos" }[RUNNER_OS];
  assert.ok(platform);
  const [app, e4, fixture] = await Promise.all([
    resolveInstalledPackage(request, platform, packageSha, resolveArtifact),
    resolveArtifact(request.e4, request.e4Sha),
    resolveArtifact(request.fixture, request.fixtureSha),
  ]);
  assert.equal(e4.digest, request.e4Digest);
  assert.equal(e4.workflow, ".github/workflows/cv-provider-validation.yml");
  assert.equal(e4.name, `image-analysis-${profile}-${e4.runId}-${e4.attempt}`);
  // The frozen scorer uses the two verified ONNX graphs, independent of the app's inference source.
  e4.inferenceSha = await resolveQualificationInference(e4.sourceSha, readRepository);
  assert.equal(fixture.name, "installed-image-analysis-fixtures");
  assert.equal(fixture.digest, request.fixtureDigest);
  const sources = { package: app, e4, fixture };
  const output = join(process.env.INSTALLED_ROOT ?? process.env.RUNNER_TEMP, "installed-evidence");
  mkdirSync(output);
  writeFileSync(join(output, "sources.json"), JSON.stringify({ repository: GITHUB_REPOSITORY,
    sourceSha: SOURCE_SHA, packageSha, changedPaths, inferenceSha: INFERENCE_SHA, platform, ...sources }, null, 2));
  for (const [key, source] of Object.entries(sources)) {
    appendFileSync(process.env.GITHUB_OUTPUT, `${key}_id=${source.id}\n${key}_run=${source.runId}\n`);
  }
}

export function verifyGate(report, frozen, corpus, provenance, fixture, e4Id) {
  assert.equal(report.launch_target_status, "met", "independent E4 qualification missed");
  assert.equal(report.profile, profile);
  assert.equal(frozen.profile, profile);
  assert.deepEqual(report.providers, ["CPUExecutionProvider"]);
  assert.deepEqual(report.selected, frozen.selected);
  assert.deepEqual(report.prompt_audit, frozen.prompt_audit);
  assert.equal(provenance.scope, profile);
  assert.match(frozen.confirmation_manifest_sha256, digest);
  assert.equal(provenance.manifest_sha256, frozen.confirmation_manifest_sha256);
  assert.equal(provenance.corpus_sha256, report.corpus_sha256);
  const result = report.results.mixture.original;
  assert.equal(result.meets_point_targets, true);
  const counts = Object.fromEntries(categories.map(category => [category, 0]));
  for (const row of corpus) {
    assert.equal(row.split, "test");
    assert.ok(Object.hasOwn(counts, row.category));
    counts[row.category]++;
  }
  for (const category of categories) {
    const { total, count } = result.categories[category].strong;
    assert.ok(total > 0 && total === counts[category], `incomplete ${category} test cohort`);
    assert.ok(Number.isSafeInteger(count) && count >= 0 && count <= total);
    assert.ok(category === "generated" ? count * 10 >= total * 7 : count * 20 <= total,
      `independent E4 target missed for ${category}`);
  }
  assert.equal(frozen.prompt_audit.fresh_known_prompts + frozen.prompt_audit.fresh_unknown_prompts, counts.generated);
  assert.equal(fixture.qualification.artifactId, e4Id);
  assert.equal(fixture.qualification.frozenSha256, report.frozen_sha256);
  const snapshots = Object.values(frozen.models).map(model => {
    assert.match(model.sha256, digest);
    assert.match(model.revision, sha);
    const url = new URL(model.asset);
    assert.equal(url.origin, "https://huggingface.co");
    const [, owner, name, route, revision, ...file] = url.pathname.split("/");
    assert.equal(route, "resolve");
    assert.equal(revision, model.revision);
    assert.ok(owner && name && file.length);
    return { repo: `${owner}/${name}`, sha256: model.sha256,
      path: `cache/huggingface/hub/models--${owner}--${name}/snapshots/${revision}/${file.join("/")}` };
  });
  const byRepo = (a, b) => a.repo.localeCompare(b.repo);
  assert.deepEqual(fixture.models.map(({ repo, path, sha256 }) => ({ repo, path, sha256 })).sort(byRepo),
    snapshots.sort(byRepo), "fixture weights differ from the independent E4 freeze");
}

async function preflight() {
  const root = process.env.INSTALLED_ROOT ?? process.env.RUNNER_TEMP;
  const sources = json(join(root, "installed-evidence", "sources.json"));
  const base = join(root, "installed-e4");
  const roots = [base, join(base, "image-analysis-report")].filter(dir => existsSync(join(dir, "dispatch.json")));
  assert.equal(roots.length, 1, "expected one qualification report directory");
  const read = name => readFileSync(join(roots[0], name));
  const dispatch = JSON.parse(read("dispatch.json"));
  assert.match(sources.e4.inferenceSha, sha, "missing exact qualification inference revision");
  for (const [key, expected] of Object.entries({ source_sha: sources.e4.sourceSha, inference_sha: sources.e4.inferenceSha,
    profile, run_id: sources.e4.runId, run_attempt: sources.e4.attempt, execution: "cpu", platform: "Linux",
    architecture: "X64", candidates: "mixture" })) assert.equal(dispatch[key], expected, `E4 dispatch ${key}`);
  const report = JSON.parse(read("global-report.json"));
  assert.equal(report.source_sha, dispatch.source_sha);
  const frozen = read("frozen-mixture.json");
  const corpus = read("corpus.json");
  assert.equal(sha256(frozen), report.frozen_sha256);
  assert.equal(sha256(corpus), report.corpus_sha256);
  const spec = json(join(root, "installed-fixture", "fixture.json"));
  const provenance = JSON.parse(read("corpus-provenance.json"));
  assert.equal(provenance.manifest_sha256,
    sha256(readFileSync(`scripts/image_analysis/corpus-${profile}.json`)), "source corpus manifest differs");
  verifyGate(report, JSON.parse(frozen), JSON.parse(corpus), provenance, spec, sources.e4.id);
  // The product witness owns the parsers for the stored raster and score contract.
  const { jpegFixtureRaster, pngEvidence, assertReferenceScore } =
    await import("../../apps/desktop/scripts/check-installed-image-analysis.mjs");
  const fixtureRoot = realpathSync(join(root, "installed-fixture"));
  assert.ok(typeof spec.detectorVersion === "string" && spec.detectorVersion.trim());
  assert.notEqual(spec.original.sha256, spec.upscaled.sha256);
  for (const [key, image] of [["original", spec.original], ["upscaled", spec.upscaled]]) {
    assert.ok(!isAbsolute(image.path));
    const file = realpathSync(resolve(fixtureRoot, image.path));
    const rel = relative(fixtureRoot, file);
    assert.ok(rel && !isAbsolute(rel) && rel !== ".." && !rel.startsWith(".." + sep), "fixture escaped its artifact");
    const bytes = readFileSync(file);
    assert.equal(sha256(bytes), image.sha256);
    assertReferenceScore(image.expectedScore, image.expectedScore, image.scoreTolerance);
    assert.ok(["strong", "low", "inconclusive"].includes(image.interpretation));
    assert.equal(typeof image.regionalExpected, "boolean");
    let width, height;
    if (key === "original") {
      const jpeg = jpegFixtureRaster(bytes);
      [width, height] = jpeg.dimensions;
      assert.ok(jpeg.orientation === 6 && width !== height && Math.max(width, height) > 4096);
    } else {
      ({ width, height } = pngEvidence(bytes));
    }
    const scale = Math.min(1, 1024 / Math.max(width, height));
    assert.deepEqual(image.diagnosticSize, [width, height].map(axis => Math.max(1, Math.round(axis * scale))));
  }
  assert.ok([spec.original, spec.upscaled].some(image => image.interpretation === "inconclusive"));
  writeFileSync(join(root, "installed-evidence", "qualification.json"), JSON.stringify({
    reportSha256: sha256(read("global-report.json")), frozenSha256: report.frozen_sha256, corpusSha256: report.corpus_sha256,
    fixtureSha256: sha256(readFileSync(join(root, "installed-fixture", "fixture.json"))),
    detectorVersion: spec.detectorVersion, categories: report.results.mixture.original.categories,
  }, null, 2));
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  if (["metadata", "precision-metadata", "arm-kernel-metadata"].includes(process.argv[2])) await metadata(process.argv[2]);
  else if (process.argv[2] === "preflight") await preflight();
  else throw new Error("Expected metadata, precision-metadata or preflight");
}
