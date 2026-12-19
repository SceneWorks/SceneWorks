// The inference checkout a pin bump derives from (scripts/bump-inference.mjs).
//
// Without `--repo` the bump shallow-fetches inference into a temp dir, and it used to leave that dir
// behind on every run: 19 leaked `bump-inference-*` dirs held 63 GB of the dev Mac's disk on
// 2026-09-16. These drive the real helper with a fake fetch, so they need no network and no
// inference clone.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { execFile, execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { promisify } from "node:util";

import {
  directInferenceCrates,
  fetchInferenceSnapshot,
  parseCliArgs,
  prepareCandleNnPatch,
  prepareInferencePatches,
  reconcileCargoLock,
  SGA_CAPABILITY_EXPORTS,
  stageVerifiedSgaCapabilityArtifacts,
  discardStagedSgaExports,
  verifyCandleNnResolution,
  withInferenceCheckout,
  withRevisionWorktree,
} from "./bump-inference.mjs";
import { SECURITY_BACKPORT } from "./ci/zip9-source-overrides.mjs";

const SCRIPT = resolve(dirname(fileURLToPath(import.meta.url)), "bump-inference.mjs");
const SHA = "a".repeat(40);

function capabilityArtifacts(t) {
  const root = mkdtempSync(join(tmpdir(), "pin-capability-artifacts-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const repo = join(root, "inference");
  mkdirSync(repo);
  const git = (...args) => execFileSync("git", ["-C", repo, ...args], { encoding: "utf8" }).trim();
  git("init", "-q");
  writeFileSync(join(repo, "source.txt"), "exact source");
  git("add", "source.txt");
  git("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "fixture");
  const sha = git("rev-parse", "HEAD");
  const tree = git("rev-parse", "HEAD^{tree}");
  for (const backend of ["candle", "mlx"]) {
    const dir = join(root, backend);
    mkdirSync(dir);
    const hashes = {};
    for (const entry of SGA_CAPABILITY_EXPORTS.filter((entry) => entry.backend === backend)) {
      const raw = JSON.stringify({ schema_version: "sga.capabilities/2", feature_set: entry.featureSet,
        backend: entry.backend, platform: entry.platform, routes: { x: { id: "x" } }, trainers: {}, audio_routes: {} });
      writeFileSync(join(dir, entry.file), raw);
      hashes[entry.file] = createHash("sha256").update(raw).digest("hex");
    }
    writeFileSync(join(dir, "provenance.json"), JSON.stringify({ commit: sha, tree, rustc: "rustc fixture", cargo: "cargo fixture", sha256: hashes }));
  }
  return { root, repo, sha };
}

test("native CI exports stage all profiles only for the exact source commit, tree and bytes", (t) => {
  const fixture = capabilityArtifacts(t);
  const staged = stageVerifiedSgaCapabilityArtifacts(fixture.repo, fixture.sha, fixture.root);
  try {
    assert.deepEqual(staged.files.map((file) => file.file), SGA_CAPABILITY_EXPORTS.map((entry) => entry.file));
    for (const entry of SGA_CAPABILITY_EXPORTS) {
      assert.equal(staged.files.find((file) => file.file === entry.file).doc.feature_set, entry.featureSet);
    }
  } finally {
    discardStagedSgaExports(staged);
  }
});

for (const mutation of ["commit", "tree", "hash", "missing", "profile", "incomplete", "compiler"]) {
  test(`native CI capability staging refuses ${mutation} mismatch before applying facts`, (t) => {
    const fixture = capabilityArtifacts(t);
    const dir = join(fixture.root, "mlx");
    const file = join(dir, "macos-mlx.json");
    const provenanceFile = join(dir, "provenance.json");
    const provenance = JSON.parse(readFileSync(provenanceFile, "utf8"));
    if (mutation === "commit") provenance.commit = "b".repeat(40);
    if (mutation === "tree") provenance.tree = "b".repeat(40);
    if (mutation === "hash") writeFileSync(file, `${readFileSync(file, "utf8")} `);
    if (mutation === "missing") rmSync(file);
    if (mutation === "incomplete") delete provenance.sha256["ios-media.json"];
    if (mutation === "compiler") delete provenance.rustc;
    if (mutation === "profile") {
      const doc = JSON.parse(readFileSync(file, "utf8"));
      doc.feature_set = "ios-media";
      const raw = JSON.stringify(doc);
      writeFileSync(file, raw);
      provenance.sha256["macos-mlx.json"] = createHash("sha256").update(raw).digest("hex");
    }
    writeFileSync(provenanceFile, JSON.stringify(provenance));
    assert.throws(() => stageVerifiedSgaCapabilityArtifacts(fixture.repo, fixture.sha, fixture.root));
    assert.equal(existsSync(join(fixture.repo, "config")), false);
  });
}

test("a newer inference pin retires only the exact old engine security overrides", () => {
  const manifest = '[patch."https://github.com/huggingface/candle"]\n'
    + 'candle-core = { path = "vendor/zip9-candle-core" }\n'
    + '[patch.crates-io]\ntauri-plugin-updater = { path = "vendor/zip9-tauri-plugin-updater" }\n'
    + '# Exact 91ff leaf source with ZIP9 security ports, not an inference-pin advance.\n'
    + '[patch."https://github.com/SceneWorks/inference"]\n'
    + 'candle-core = { path = "vendor/zip9-candle-core" }\n'
    + 'candle-audio-kokoro = { path = "vendor/zip9-candle-audio-kokoro" }\n'
    + 'mlx-gen = { path = "vendor/zip9-mlx-gen" }\n';
  assert.equal(prepareInferencePatches(manifest, SECURITY_BACKPORT.engine_revision), manifest);
  const next = prepareInferencePatches(manifest, SHA);
  assert(next.includes(`candle-core = { git = "https://github.com/SceneWorks/inference", rev = "${SHA}" }`));
  assert(!next.includes('[patch."https://github.com/SceneWorks/inference"]'));
  assert(next.includes('tauri-plugin-updater = { path = "vendor/zip9-tauri-plugin-updater" }'));
  assert.equal(prepareInferencePatches(next, SHA), next, 'a completed transition is idempotent');
  assert.throws(() => prepareInferencePatches(manifest.replace(
    'mlx-gen = { path = "vendor/zip9-mlx-gen" }', 'mlx-gen = { path = "vendor/unreviewed" }'), SHA),
  /review changed inference security overrides/);
});

test("the bump mirrors the target Candle NN fork only in the Candle git patch table", () => {
  const header = '[patch."https://github.com/huggingface/candle"]';
  const registry = '[patch.crates-io]\nregex = { path = "vendor/clip-regex/regex" }';
  const older = `${header}\ncandle-core = { path = "vendor/candle-core" }\n${registry}\n`;
  const vendor = 'candle-nn = { path = "crates/media/candle-gen/vendor/candle-nn" }';
  const newer = older.replace(header, `${header}\n${vendor}`);
  const git = `{ git = "https://github.com/SceneWorks/inference", rev = "${SHA}" }`;
  const app = `${header}\ncandle-core = ${git}\n[workspace.dependencies]\ncandle-nn = "0.10"\n`;
  const required = app.replace(header, `${header}\ncandle-nn = ${git}`);
  for (const invalid of [
    'candle-nn = { git = "https://example.org/candle-nn", rev = "other" }',
    'candle-nn = { path = "unrelated/candle-nn" }',
    `${vendor}\n${vendor}`,
  ]) {
    assert.throws(() => prepareCandleNnPatch(required, newer.replace(vendor, invalid), SHA),
      /unrecognized inference candle-nn patch/);
  }
  assert.equal(prepareCandleNnPatch(app, older, SHA), app);
  assert.equal(prepareCandleNnPatch(app, newer, SHA), required);
  assert.equal(prepareCandleNnPatch(required, newer, SHA), required);
  assert.equal(prepareCandleNnPatch(required, older, SHA), app);
  const lock = `[[package]]\nname = "candle-nn"\nversion = "0.10.2"\nsource = "git+https://github.com/SceneWorks/inference?rev=${SHA}#${SHA}"\n`;
  const foreign = lock.replace("SceneWorks/inference", "huggingface/candle");
  verifyCandleNnResolution(required, lock, SHA);
  verifyCandleNnResolution(app, foreign, SHA);
  for (const broken of [foreign, lock + foreign, foreign + lock.replace("[[package]]", "[[patch.unused]]")]) {
    assert.throws(() => verifyCandleNnResolution(required, broken, SHA), /one resolved candle-nn/);
  }
  assert.throws(() => prepareCandleNnPatch(required.replace(git, '{ path = "foreign" }'), newer, SHA),
    /root Candle .*candle-nn/);
});

test("an interrupted same-pin Candle NN transition repairs the lock once", () => {
  const repo = "https://github.com/SceneWorks/inference";
  const target = `git+${repo}?rev=${SHA}#${SHA}`;
  const manifest = `[patch."https://github.com/huggingface/candle"]\ncandle-nn = { git = "${repo}", rev = "${SHA}" }\n`;
  const core = `[[package]]\nname = "sceneworks-gen-core"\nversion = "0.1.0"\nsource = "${target}"\n`;
  const nn = `[[package]]\nname = "candle-nn"\nversion = "0.10.2"\nsource = "${target}"\n`;
  for (const interrupted of [core, core + nn.replace(target, "git+https://github.com/huggingface/candle#old")]) {
    let lock = interrupted;
    const calls = [];
    const retry = () => reconcileCargoLock(SHA, true, {
      rootManifest: manifest,
      readLock: () => lock,
      update: () => { calls.push("update"); lock = core + nn; },
      verify: () => calls.push("verify"),
    });
    assert.equal(retry(), "updated");
    assert.equal(retry(), "verified");
    assert.deepEqual(calls, ["update", "verify"]);
  }
});

function snapshotFixture(t) {
  const root = mkdtempSync(join(tmpdir(), "pin-snapshot-cache-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const source = join(root, "source");
  mkdirSync(source);
  const git = (repo, ...args) => execFileSync("git", ["-C", repo, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
  git(source, "init", "-q");
  const commit = (content) => {
    writeFileSync(join(source, "source.txt"), content);
    git(source, "add", "source.txt");
    git(source, "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "commit", "-q", "-m", content);
    return git(source, "rev-parse", "HEAD");
  };
  const first = commit("first");
  const second = commit("second");
  const cacheRoot = join(root, "cache");
  const checkout = (name) => {
    const dir = join(root, name);
    mkdirSync(dir);
    git(dir, "init", "-q");
    return dir;
  };
  return { root, source, cacheRoot, first, second, checkout, git };
}

test("exact source snapshots survive the temporary checkout and avoid an offline origin", (t) => {
  const f = snapshotFixture(t);
  const options = { cacheRoot: f.cacheRoot, origin: f.source };
  const cold = f.checkout("cold");
  fetchInferenceSnapshot(cold, f.first, options);
  assert.equal(f.git(cold, "show", `${f.first}:source.txt`), "first");

  // A new checkout cannot possibly fetch the original network/local source now.
  // The persisted source objects, not a cached result string, permit the same derivation.
  const offline = join(f.root, "offline-source");
  renameSync(f.source, offline);
  const warm = f.checkout("warm");
  fetchInferenceSnapshot(warm, f.first, options);
  assert.equal(f.git(warm, "show", `${f.first}:source.txt`), "first");
  assert.throws(() => fetchInferenceSnapshot(warm, f.second, options), /could not fetch exact inference revision/);

  renameSync(offline, f.source);
  fetchInferenceSnapshot(warm, f.second, options);
  assert.equal(f.git(warm, "show", `${f.second}:source.txt`), "second");
  renameSync(f.source, offline);
  const repeat = f.checkout("repeat");
  for (const sha of [f.first, f.second]) fetchInferenceSnapshot(repeat, sha, options);
  assert.equal(f.git(repeat, "show", `${f.first}:source.txt`), "first");
  assert.equal(f.git(repeat, "show", `${f.second}:source.txt`), "second");

  // The temporary checkout contains its own objects; removing the cache cannot break it.
  renameSync(f.cacheRoot, join(f.root, "old-cache"));
  assert.equal(f.git(repeat, "show", `${f.first}:source.txt`), "first");
});

test("a cache with the wrong origin or a tampered immutable ref is refused", (t) => {
  const f = snapshotFixture(t);
  const dest = f.checkout("dest");
  const options = { cacheRoot: f.cacheRoot, origin: f.source };
  fetchInferenceSnapshot(dest, f.first, options);
  fetchInferenceSnapshot(dest, f.second, options);
  assert.throws(() => fetchInferenceSnapshot(dest, f.first, { ...options, origin: join(f.root, "foreign") }), /wrong repository or origin/);
  f.git(join(f.cacheRoot, "inference.git"), "update-ref", `refs/sceneworks-pin-cache/${f.first}`, f.second);
  assert.throws(() => fetchInferenceSnapshot(dest, f.first, options), /does not identify commit/);
});

test("simultaneous cold revision fetches publish one valid store and both immutable refs", async (t) => {
  const f = snapshotFixture(t);
  const run = promisify(execFile);
  const moduleUrl = pathToFileURL(SCRIPT).href;
  const launch = (sha, dest) => run(process.execPath, ["--input-type=module", "-e",
    `import { fetchInferenceSnapshot } from ${JSON.stringify(moduleUrl)}; fetchInferenceSnapshot(process.argv[1], process.argv[2], {cacheRoot: process.argv[3], origin: process.argv[4]});`,
    dest, sha, f.cacheRoot, f.source], { timeout: 70_000 });
  const left = f.checkout("left");
  const right = f.checkout("right");
  await Promise.all([launch(f.first, left), launch(f.second, right)]);
  assert.equal(f.git(left, "show", `${f.first}:source.txt`), "first");
  assert.equal(f.git(right, "show", `${f.second}:source.txt`), "second");
  const cache = join(f.cacheRoot, "inference.git");
  assert.equal(f.git(cache, "rev-parse", `refs/sceneworks-pin-cache/${f.first}`), f.first);
  assert.equal(f.git(cache, "rev-parse", `refs/sceneworks-pin-cache/${f.second}`), f.second);
  assert.deepEqual(readdirSync(f.cacheRoot), ["inference.git"]);
});

// Stands in for the shallow fetch: records where it was asked to clone and leaves clone-shaped
// content there, including a read-only pack file like the ones git writes. `fail` models a fetch
// that dies mid-transfer, after the partial clone is already on disk.
function fakeFetch(calls, { fail = false } = {}) {
  return (sha, dir) => {
    calls.push({ sha, dir });
    mkdirSync(join(dir, ".git/objects/pack"), { recursive: true });
    writeFileSync(join(dir, ".git/objects/pack/pack-0.pack"), "pack", { mode: 0o444 });
    if (fail) throw new Error("fetch died mid-transfer");
    writeFileSync(join(dir, "Cargo.toml"), "[workspace]\n");
  };
}

// A regression would leak into the real temp dir; remove whatever the fake fetch was handed.
const removeFetched = (t, calls) =>
  t.after(() => {
    for (const { dir } of calls) rmSync(dir, { recursive: true, force: true });
  });

test("a fetched checkout is removed once the steps that read it return", (t) => {
  const calls = [];
  removeFetched(t, calls);
  let seen = null;
  const result = withInferenceCheckout(
    SHA,
    null,
    (repo) => {
      seen = repo;
      assert.ok(existsSync(join(repo, "Cargo.toml")), "the steps run against the fetched clone");
      return "derived";
    },
    { fetch: fakeFetch(calls) },
  );
  assert.equal(result, "derived");
  assert.equal(calls.length, 1);
  assert.equal(calls[0].sha, SHA);
  assert.equal(seen, calls[0].dir);
  assert.equal(existsSync(calls[0].dir), false, `the temp clone survived: ${calls[0].dir}`);
});

test("a fetched checkout is removed when a later step throws", (t) => {
  const calls = [];
  removeFetched(t, calls);
  assert.throws(
    () =>
      withInferenceCheckout(
        SHA,
        null,
        () => {
          throw new Error("cargo update failed");
        },
        { fetch: fakeFetch(calls) },
      ),
    /cargo update failed/,
  );
  assert.equal(calls.length, 1);
  assert.equal(existsSync(calls[0].dir), false, `the temp clone survived: ${calls[0].dir}`);
});

test("a partial clone is removed when the fetch itself fails", (t) => {
  const calls = [];
  removeFetched(t, calls);
  let used = false;
  assert.throws(
    () =>
      withInferenceCheckout(
        SHA,
        null,
        () => {
          used = true;
        },
        { fetch: fakeFetch(calls, { fail: true }) },
      ),
    /fetch died mid-transfer/,
  );
  assert.equal(used, false, "no step runs against a failed fetch");
  assert.equal(calls.length, 1);
  assert.equal(existsSync(calls[0].dir), false, `the partial clone survived: ${calls[0].dir}`);
});

test("an explicit --repo is used as-is and never deleted, even when a step throws", (t) => {
  const repo = mkdtempSync(join(tmpdir(), "caller-inference-repo-"));
  t.after(() => rmSync(repo, { recursive: true, force: true }));
  writeFileSync(join(repo, "Cargo.toml"), "[workspace]\n");
  const calls = [];
  removeFetched(t, calls);

  let seen = null;
  const result = withInferenceCheckout(
    SHA,
    repo,
    (checkout) => {
      seen = checkout;
      return "derived";
    },
    { fetch: fakeFetch(calls) },
  );
  assert.equal(result, "derived");
  assert.equal(seen, repo);
  assert.ok(existsSync(join(repo, "Cargo.toml")), `the caller's --repo was deleted: ${repo}`);

  assert.throws(
    () =>
      withInferenceCheckout(
        SHA,
        repo,
        () => {
          throw new Error("verifyNoSkew failed");
        },
        { fetch: fakeFetch(calls) },
      ),
    /verifyNoSkew failed/,
  );
  assert.ok(existsSync(join(repo, "Cargo.toml")), `the caller's --repo was deleted: ${repo}`);
  assert.deepEqual(calls, [], "an explicit --repo is never replaced by a fetch");
});

// The import guard that lets this file load the module must still let a direct run through. A bad
// SHA exits before anything is read, written or fetched.
test("running the script directly still reaches its CLI", () => {
  const run = spawnSync(process.execPath, [SCRIPT, "--sha", "not-a-sha"], { encoding: "utf8" });
  assert.equal(run.status, 2, `${run.stdout}${run.stderr}`);
  assert.match(run.stderr, /not a 40-char commit SHA: not-a-sha/);
});

// The CLI guard. A `--help` that falls through does not merely print the wrong thing: with no
// `--sha` it resolves the latest inference SHA over the network, fetches a clone, rewrites three
// manifests and runs `cargo update`. Each case runs the real CLI with a TMPDIR of its own and
// asserts nothing was cloned into it, which is what proves the guard ran BEFORE the fetch.
function runCli(t, argv) {
  const box = mkdtempSync(join(tmpdir(), "bump-cli-tmpdir-"));
  t.after(() => rmSync(box, { recursive: true, force: true }));
  const result = spawnSync(process.execPath, [SCRIPT, ...argv], {
    encoding: "utf8",
    cwd: resolve(dirname(SCRIPT), ".."),
    env: { ...process.env, TMPDIR: box },
  });
  return { result, leaked: readdirSync(box) };
}

test("--help prints usage and bumps nothing", (t) => {
  const { result, leaked } = runCli(t, ["--help"]);
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /usage: node scripts\/bump-inference\.mjs/);
  assert.match(result.stdout, /--sha <sha40>/);
  assert.deepEqual(leaked, [], "a help invocation must not fetch a checkout");
});

test("-h is the same door", (t) => {
  const { result, leaked } = runCli(t, ["-h"]);
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /usage: node scripts\/bump-inference\.mjs/);
  assert.deepEqual(leaked, []);
});

test("a mistyped flag is refused instead of bumping to the latest SHA", (t) => {
  const { result, leaked } = runCli(t, ["--halp"]);
  assert.equal(result.status, 2);
  assert.match(result.stderr, /unexpected argument: --halp/);
  assert.match(result.stderr, /usage: node scripts\/bump-inference\.mjs/);
  assert.deepEqual(leaked, [], "a refused argument must not fetch a checkout");
});

test("a SHA passed positionally is refused, not silently replaced by the latest", (t) => {
  const { result, leaked } = runCli(t, ["b".repeat(40)]);
  assert.equal(result.status, 2);
  assert.match(result.stderr, /unexpected argument: b{40}/);
  assert.deepEqual(leaked, []);
});

test("the flags the bump really takes still parse", () => {
  for (const argv of [
    [],
    ["--dry-run"],
    ["--sha", "c".repeat(40)],
    ["--repo", "/tmp/inference"],
    ["--sha", "c".repeat(40), "--repo", "/tmp/inference", "--dry-run", "--no-deps"],
    ["--self-test"],
  ]) {
    assert.deepEqual(parseCliArgs(argv), { help: false }, argv.join(" "));
  }
  assert.deepEqual(parseCliArgs(["--sha", SHA, "--capability-artifacts", "native-ci"]), { help: false });
  // A value that looks like a flag is still a value, never an unknown argument.
  assert.deepEqual(parseCliArgs(["--repo", "--dry-run"]), { help: false });
});

// sc-26691: inference sc-27252 split gen-core into sibling crates the workspace now depends on
// directly. The bump must refresh every one of them, so the update set is discovered from the
// manifests rather than read from a list that rots with the next split.
test("directInferenceCrates discovers every direct inference dependency, not the Candle patch", () => {
  const git = '{ git = "https://github.com/SceneWorks/inference", rev = "' + SHA + '" }';
  const worker = [
    "[dependencies]",
    "sceneworks-gen-core = " + git,
    "sceneworks-gen-core-iris = " + git,
    'serde = { version = "1.0", features = ["derive"] }',
    'other = { git = "https://github.com/someone/else", rev = "' + SHA + '" }',
    "",
    "[target.'cfg(target_os = \"macos\")'.dependencies]",
    'mlx-gen-ltx = { git = "https://github.com/SceneWorks/inference", rev = "' + SHA + '", optional = true }',
  ].join("\n");
  const root = ['[patch."https://github.com/huggingface/candle"]', "candle-core = " + git].join("\n");
  const core = ["[dependencies]", "sceneworks-gen-core-checkpoint = " + git, "sceneworks-gen-core-iris = " + git].join("\n");
  assert.deepEqual(directInferenceCrates([root, worker, core]), [
    "mlx-gen-ltx",
    "sceneworks-gen-core",
    "sceneworks-gen-core-checkpoint",
    "sceneworks-gen-core-iris",
  ]);
});

// The capability exports BUILD the checkout, so they must see the pinned revision and nothing else.
test("a --repo on another commit or with local edits is exported from a worktree of the pin", (t) => {
  const repo = mkdtempSync(join(tmpdir(), "caller-inference-git-"));
  t.after(() => rmSync(repo, { recursive: true, force: true }));
  const git = (...args) =>
    execFileSync(
      "git",
      ["-C", repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", ...args],
      { encoding: "utf8" },
    ).trim();
  const commit = (text) => {
    writeFileSync(join(repo, "engine.txt"), text);
    git("add", "engine.txt");
    git("commit", "-q", "--no-verify", "-m", text);
    return git("rev-parse", "HEAD");
  };
  git("init", "-q");
  const pinned = commit("pinned");
  const read = (checkout) => ({ checkout, text: readFileSync(join(checkout, "engine.txt"), "utf8") });

  // Exactly the pin: no second checkout is made.
  assert.deepEqual(withRevisionWorktree(repo, pinned, read), { checkout: repo, text: "pinned" });

  // Local edits at the pin, then a newer HEAD: both read the pinned text and leave the repo alone.
  writeFileSync(join(repo, "engine.txt"), "edited");
  const edited = withRevisionWorktree(repo, pinned, read);
  assert.equal(edited.text, "pinned");
  assert.equal(readFileSync(join(repo, "engine.txt"), "utf8"), "edited");
  const newer = commit("newer");
  const moved = withRevisionWorktree(repo, pinned, read);
  assert.equal(moved.text, "pinned");
  assert.equal(git("rev-parse", "HEAD"), newer);

  // The worktree is removed, also when the step throws.
  let used = null;
  assert.throws(
    () =>
      withRevisionWorktree(repo, pinned, (checkout) => {
        used = checkout;
        throw new Error("no export binary");
      }),
    /no export binary/,
  );
  for (const checkout of [edited.checkout, moved.checkout, used]) assert.equal(existsSync(checkout), false);
  assert.equal(git("worktree", "list", "--porcelain").match(/^worktree /gm).length, 1);
});
