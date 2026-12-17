import { access, constants, readdir, readFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { promptGuideRequiredForModel } from "../apps/web/src/promptGuideContract.js";
import { describeXmlCommentDefect, findXmlCommentDefects } from "../apps/web/src/entitlementsPlistContract.js";
import { stripJsoncComments } from "./lib/jsonc.mjs";

const root = process.cwd();

const requiredPaths = [
  "apps/web/package.json",
  "apps/web/src/main.jsx",
  "apps/web/src/styles.css",
  "apps/rust-api/Cargo.toml",
  "apps/rust-api/src/main.rs",
  "apps/desktop/Cargo.toml",
  "apps/desktop/src/main.rs",
  "crates/sceneworks-core/Cargo.toml",
  "crates/sceneworks-core/src/lib.rs",
  "Cargo.toml",
  "rust-toolchain.toml",
  "packages/schemas/model-manifest.schema.json",
  "packages/schemas/lora-manifest.schema.json",
  "packages/schemas/recipe-preset.schema.json",
  "packages/schemas/styles.schema.json",
  "packages/schemas/control-overlays.schema.json",
  "packages/schemas/prompt-builder.schema.json",
  "config/manifests/builtin.models.jsonc",
  "config/manifests/builtin.loras.jsonc",
  "config/manifests/builtin.recipe-presets.jsonc",
  "config/manifests/builtin.styles.jsonc",
  "config/manifests/builtin.control_overlays.jsonc",
  "config/manifests/builtin.prompt-builder.json",
  "data/projects/.gitkeep",
  "data/models/.gitkeep",
  "data/loras/.gitkeep",
  "data/cache/.gitkeep",
  "docker-compose.yml",
  "docker/rust.Dockerfile",
  "docker/web.Dockerfile",
  ".cargo/config.toml",
];

const inferenceCargoWorkflows = [
  ".github/workflows/check.yml",
  ".github/workflows/desktop-linux.yml",
  ".github/workflows/desktop-linux-check.yml",
  ".github/workflows/desktop-macos-check.yml",
  ".github/workflows/desktop-windows.yml",
  ".github/workflows/macos-mlx.yml",
  ".github/workflows/release.yml",
  ".github/workflows/server-candle-linux.yml",
  ".github/workflows/windows-candle.yml",
];

async function assertDesktopLinuxPackagingWorkflow() {
  const workflowPath = ".github/workflows/desktop-linux.yml";
  const body = await readFile(path.join(root, workflowPath), "utf8");
  const serverCandleBody = await readFile(
    path.join(root, ".github/workflows/server-candle-linux.yml"),
    "utf8",
  );

  // Keep the heavy lane opt-in. An accidental pull_request/push trigger would
  // turn every desktop edit into a full nvcc release build.
  if (!/on:\s*\n\s+workflow_dispatch:\s*(?:\n|$)/m.test(body)) {
    throw new Error(`${workflowPath} must remain workflow_dispatch-only`);
  }
  if (/^\s{2}(?:pull_request|push):/m.test(body)) {
    throw new Error(`${workflowPath} must not run automatically on pull requests or pushes`);
  }

  const cudaPin = body.match(/^\s+cuda:\s*"([^"]+)"/m)?.[1];
  const serverCudaPin = serverCandleBody.match(/^\s+cuda:\s*"([^"]+)"/m)?.[1];
  if (!cudaPin || cudaPin !== serverCudaPin) {
    throw new Error(
      `${workflowPath} CUDA pin (${cudaPin ?? "missing"}) must match ` +
        `.github/workflows/server-candle-linux.yml (${serverCudaPin ?? "missing"})`,
    );
  }
  const cudaAction = body.match(/uses:\s*Jimver\/cuda-toolkit@(\S+)/)?.[1];
  const serverCudaAction = serverCandleBody.match(
    /uses:\s*Jimver\/cuda-toolkit@(\S+)/,
  )?.[1];
  if (!cudaAction || cudaAction !== serverCudaAction) {
    throw new Error(
      `${workflowPath} CUDA installer action (${cudaAction ?? "missing"}) must match ` +
        `.github/workflows/server-candle-linux.yml (${serverCudaAction ?? "missing"})`,
    );
  }

  const requiredCommands = [
    "gstreamer1.0-libav",
    "scripts/check-gen-core-skew.sh --self-test",
    "sceneworks-worker --features backend-candle",
    "sceneworks-rust-api --features embed-web,backend-candle",
    "npm --prefix apps/desktop run build:linux",
    "${{ env.SCENEWORKS_TARGET_DIR }}/release/bundle/appimage/*.AppImage",
    "${{ env.SCENEWORKS_TARGET_DIR }}/release/bundle/deb/*.deb",
    "if-no-files-found: error",
  ];
  for (const command of requiredCommands) {
    if (!body.includes(command)) {
      throw new Error(`${workflowPath} is missing required packaging contract: ${command}`);
    }
  }
}

async function assertDesktopLinuxReleaseWorkflow() {
  const workflowPath = ".github/workflows/release.yml";
  const body = await readFile(path.join(root, workflowPath), "utf8");
  const packageBody = await readFile(
    path.join(root, ".github/workflows/desktop-linux.yml"),
    "utf8",
  );
  const linuxJob = body.match(/\n  linux:\n([\s\S]*?)(?=\n  [a-z][\w-]*:|$)/)?.[1];
  if (!linuxJob) {
    throw new Error(`${workflowPath} must define a Linux release job`);
  }

  for (const field of [
    "runs-on: ubuntu-22.04",
    "gstreamer1.0-libav",
    "scripts/check-gen-core-skew.sh --self-test",
    "sceneworks-worker --features backend-candle",
    "sceneworks-rust-api --features embed-web,backend-candle",
    "--bundles appimage,deb --config updater.release.conf.json",
    'tar -cf release-linux.tar -C "$SCENEWORKS_TARGET_DIR"/release/bundle appimage deb',
    "name: release-linux",
    "if-no-files-found: error",
  ]) {
    if (!linuxJob.includes(field)) {
      throw new Error(
        `${workflowPath} Linux release job is missing required contract: ${field}`,
      );
    }
  }

  const publisher = body.match(/\n  publish-desktop:\n([\s\S]*?)(?=\n  [a-z][\w-]*:|$)/)?.[1];
  if (!publisher) throw new Error(`${workflowPath} must define a desktop publication job`);
  for (const field of [
    "needs: [macos, windows, linux]",
    "name: release-windows",
    "name: release-linux",
    "tar -xf release-artifacts/windows/release-windows.tar -C target/release/bundle",
    "tar -xf release-artifacts/linux/release-linux.tar -C target/release/bundle",
    "target/release/bundle/appimage/*.AppImage",
    "target/release/bundle/deb/*.deb",
    "--target windows-x86_64",
    "--target linux-x86_64",
    "gh release upload",
    "gh release download",
  ]) {
    if (!publisher.includes(field)) throw new Error(`${workflowPath} desktop publisher is missing required contract: ${field}`);
  }
  if (/^    needs:/m.test(linuxJob) || linuxJob.includes("gh release upload")) {
    throw new Error(`${workflowPath} Linux build must run independently and defer release mutation to the publisher`);
  }

  const cudaPin = linuxJob.match(/^\s+cuda:\s*"([^"]+)"/m)?.[1];
  const packageCudaPin = packageBody.match(/^\s+cuda:\s*"([^"]+)"/m)?.[1];
  const cudaAction = linuxJob.match(/uses:\s*Jimver\/cuda-toolkit@(\S+)/)?.[1];
  const packageCudaAction = packageBody.match(
    /uses:\s*Jimver\/cuda-toolkit@(\S+)/,
  )?.[1];
  if (cudaPin !== packageCudaPin || cudaAction !== packageCudaAction) {
    throw new Error(
      `${workflowPath} Linux release CUDA action/version must match desktop-linux.yml`,
    );
  }

  const signingStep = linuxJob.match(
    /- name: Build Linux candle packages \+ signed AppImage updater([\s\S]*?)(?=\n      - name:)/,
  )?.[0];
  if (
    !signingStep?.includes("TAURI_SIGNING_PRIVATE_KEY:") ||
    !signingStep.includes("TAURI_SIGNING_PRIVATE_KEY_PASSWORD:")
  ) {
    throw new Error(
      `${workflowPath} Linux updater key must be scoped to the bundle step`,
    );
  }
  const outsideSigningStep = linuxJob.replace(signingStep, "");
  if (outsideSigningStep.includes("secrets.TAURI_SIGNING_PRIVATE_KEY")) {
    throw new Error(
      `${workflowPath} Linux updater key must never be job-wide or visible to other steps`,
    );
  }
}

// Every config schema whose draft + `$id` conventions are pinned. `tier-integrity` is not a *manifest*
// schema (its config lives at config/tier-integrity.jsonc, outside config/manifests/), but the
// conventions asserted below are repo-wide, and leaving it off this list is exactly why it drifted to
// draft-07 with a `sceneworks.dev` id while every sibling requires 2020-12 / `sceneworks.local`
// (sc-15799 review). `scripts/check-tier-integrity.mjs` applies it to the ledger.
const manifestSchemaPaths = [
  "packages/schemas/model-manifest.schema.json",
  "packages/schemas/lora-manifest.schema.json",
  "packages/schemas/recipe-preset.schema.json",
  "packages/schemas/styles.schema.json",
  "packages/schemas/control-overlays.schema.json",
  "packages/schemas/prompt-builder.schema.json",
  "packages/schemas/tier-integrity.schema.json",
];

const manifestPaths = [
  "config/manifests/builtin.models.jsonc",
  "config/manifests/builtin.loras.jsonc",
  "config/manifests/builtin.recipe-presets.jsonc",
  "config/manifests/builtin.styles.jsonc",
  "config/manifests/builtin.control_overlays.jsonc",
  "config/manifests/builtin.prompt-builder.json",
];

const manifestSchemaPairs = [
  {
    manifestPath: "config/manifests/builtin.models.jsonc",
    schemaPath: "packages/schemas/model-manifest.schema.json",
  },
  {
    manifestPath: "config/manifests/builtin.loras.jsonc",
    schemaPath: "packages/schemas/lora-manifest.schema.json",
  },
  {
    manifestPath: "config/manifests/builtin.recipe-presets.jsonc",
    schemaPath: "packages/schemas/recipe-preset.schema.json",
  },
  {
    manifestPath: "config/manifests/builtin.styles.jsonc",
    schemaPath: "packages/schemas/styles.schema.json",
  },
  {
    manifestPath: "config/manifests/builtin.control_overlays.jsonc",
    schemaPath: "packages/schemas/control-overlays.schema.json",
  },
  {
    manifestPath: "config/manifests/builtin.prompt-builder.json",
    schemaPath: "packages/schemas/prompt-builder.schema.json",
  },
];

async function assertReadable(relativePath) {
  const absolutePath = path.join(root, relativePath);
  await access(absolutePath, constants.R_OK);
}

async function assertContains(relativePath, expected) {
  const body = await readFile(path.join(root, relativePath), "utf8");
  if (!body.includes(expected)) {
    throw new Error(`${relativePath} does not contain ${expected}`);
  }
}

// Every CI definition on disk: workflows plus composite actions. Used for the NEGATIVE assertions,
// which must cover lanes nobody remembered to add to a list (sc-17879).
async function discoverCiDefinitions() {
  const found = [];
  for (const entry of await readdir(path.join(root, ".github/workflows"), {
    withFileTypes: true,
  })) {
    if (entry.isFile() && /\.ya?ml$/.test(entry.name)) {
      found.push(`.github/workflows/${entry.name}`);
    }
  }
  for (const entry of await readdir(path.join(root, ".github/actions"), {
    withFileTypes: true,
    recursive: true,
  })) {
    if (entry.isFile() && /^action\.ya?ml$/.test(entry.name)) {
      const dir = path.relative(root, entry.parentPath ?? entry.path).replaceAll("\\", "/");
      found.push(`${dir}/${entry.name}`);
    }
  }
  if (found.length < 10) {
    throw new Error(`CI definition scan found only ${found.length} files; the walk is broken`);
  }
  return found;
}

async function assertLacks(relativePath, forbidden, why) {
  const body = await readFile(path.join(root, relativePath), "utf8");
  if (body.includes(forbidden)) {
    throw new Error(`${relativePath} must not contain ${forbidden} -- ${why}`);
  }
}

async function assertEmbeddedApiDockerTarget() {
  const dockerfilePath = "docker/rust.Dockerfile";
  const body = await readFile(path.join(root, dockerfilePath), "utf8");
  const stage = (name) => {
    const match = new RegExp(`^FROM [^\\r\\n]+ AS ${name}\\r?$`, "m").exec(body);
    if (!match) return undefined;
    const start = match.index + match[0].length;
    const next = body.indexOf("\nFROM ", start);
    return body.slice(start, next === -1 ? undefined : next);
  };

  const plainBuilder = stage("builder");
  const webBuilder = stage("web-builder");
  const embedBuilder = stage("embed-builder");
  const embedRuntime = stage("rust-api-embed");
  if (!plainBuilder || !webBuilder || !embedBuilder || !embedRuntime) {
    throw new Error(
      `${dockerfilePath} must define builder, web-builder, embed-builder, and rust-api-embed stages`,
    );
  }
  if (plainBuilder.includes("embed-web")) {
    throw new Error(`${dockerfilePath} plain builder must remain free of the embed-web feature`);
  }
  for (const command of [
    "npm ci --prefix apps/web",
    'ENV VITE_API_BASE_URL=""',
    "npm run build --prefix apps/web",
    "! grep -R -q \"http://localhost:8000\" apps/web/dist",
    "COPY apps/desktop/licenses ./apps/desktop/licenses",
  ]) {
    if (!webBuilder.includes(command)) {
      throw new Error(
        `${dockerfilePath} web-builder is missing required build contract: ${command}`,
      );
    }
  }
  if (!embedBuilder.includes("COPY --from=web-builder /app/apps/web/dist ./apps/web/dist")) {
    throw new Error(
      `${dockerfilePath} embed-builder must copy the production SPA into the Rust build tree`,
    );
  }
  if (!embedBuilder.includes("--features embed-web")) {
    throw new Error(
      `${dockerfilePath} embed-builder must compile sceneworks-rust-api with embed-web`,
    );
  }
  if (!/^FROM rust-api AS rust-api-embed$/m.test(body)) {
    throw new Error(
      `${dockerfilePath} rust-api-embed must inherit the unchanged rust-api runtime`,
    );
  }
}

async function readJsonc(relativePath) {
  return JSON.parse(stripJsoncComments(await readFile(path.join(root, relativePath), "utf8")));
}

async function assertManifestSchemasParse() {
  for (const schemaPath of manifestSchemaPaths) {
    const schema = JSON.parse(await readFile(path.join(root, schemaPath), "utf8"));
    if (schema.$schema !== "https://json-schema.org/draft/2020-12/schema") {
      throw new Error(`${schemaPath} must declare JSON Schema draft 2020-12`);
    }
    if (!schema.$id?.startsWith("https://sceneworks.local/schemas/")) {
      throw new Error(`${schemaPath} must declare a sceneworks.local schema id`);
    }
  }
}

async function assertManifestSchemaReferences() {
  for (const manifestPath of manifestPaths) {
    const manifest = await readJsonc(manifestPath);
    if (typeof manifest.$schema !== "string") {
      throw new Error(`${manifestPath} must declare a local $schema path`);
    }
    if (!manifest.$schema.startsWith("../../packages/schemas/")) {
      throw new Error(`${manifestPath} must reference packages/schemas, got ${manifest.$schema}`);
    }
    await assertReadable(path.normalize(path.join(path.dirname(manifestPath), manifest.$schema)));
  }
}

function assertJsonType(relativePath, key, value, expectedType) {
  if (expectedType === "integer") {
    if (!Number.isInteger(value)) {
      throw new Error(`${relativePath} ${key} must be an integer`);
    }
    return;
  }
  if (expectedType === "array") {
    if (!Array.isArray(value)) {
      throw new Error(`${relativePath} ${key} must be an array`);
    }
    return;
  }
  if (typeof value !== expectedType) {
    throw new Error(`${relativePath} ${key} must be a ${expectedType}`);
  }
}

async function assertManifestRootsMatchSchemas() {
  for (const { manifestPath, schemaPath } of manifestSchemaPairs) {
    const manifest = await readJsonc(manifestPath);
    const schema = JSON.parse(await readFile(path.join(root, schemaPath), "utf8"));
    for (const key of schema.required ?? []) {
      if (!(key in manifest)) {
        throw new Error(`${manifestPath} is missing required schema field ${key}`);
      }
      const expectedType = schema.properties?.[key]?.type;
      if (typeof expectedType === "string") {
        assertJsonType(manifestPath, key, manifest[key], expectedType);
      }
    }
  }
}

async function assertBuiltinPromptGuides() {
  const manifestPath = "config/manifests/builtin.models.jsonc";
  const manifest = await readJsonc(manifestPath);
  for (const model of manifest.models ?? []) {
    // Non-picker entries (type:"utility") never reach a Studio prompt-guide surface, so the schema
    // exempts them and this gate must too — otherwise a schema-valid utility entry REDs the lane
    // (sc-13783). The shared predicate is the single source of truth both authorities read; the
    // schema encodes the identical exemption and promptGuideScaffoldSchemaContract.test.js asserts
    // they can't diverge.
    if (!promptGuideRequiredForModel(model)) {
      continue;
    }
    const guide = model.ui?.promptGuide;
    if (!guide?.title || !guide?.path) {
      throw new Error(`${manifestPath} model ${model.id} is missing ui.promptGuide title/path`);
    }
    if (!Array.isArray(guide.sources) || guide.sources.length === 0) {
      throw new Error(`${manifestPath} model ${model.id} promptGuide needs source links`);
    }
    if (!guide.path.startsWith("/prompt-guides/") || !guide.path.endsWith(".md")) {
      throw new Error(`${manifestPath} model ${model.id} promptGuide path is invalid: ${guide.path}`);
    }
    await assertReadable(path.join("apps/web/public", guide.path.slice(1)));
  }
}

function parseCargoWorkspaceVersion(relativePath, body) {
  // The root Cargo.toml carries MANY `version = "…"` lines (workspace deps, the
  // [patch] rev, member crates inherit via `version.workspace = true`). Only the
  // one under [workspace.package] is the product version, so parse section-scoped
  // rather than grabbing the first `version =` in the file.
  const header = "[workspace.package]";
  const start = body.indexOf(header);
  if (start === -1) {
    throw new Error(`${relativePath} has no [workspace.package] table`);
  }
  const afterHeader = start + header.length;
  const rest = body.slice(afterHeader);
  const nextHeaderRel = rest.search(/\n\[/);
  const section = nextHeaderRel === -1 ? rest : rest.slice(0, nextHeaderRel);
  const match = section.match(/^version\s*=\s*"([^"]*)"/m);
  if (!match) {
    throw new Error(`${relativePath} [workspace.package] has no version key`);
  }
  return match[1];
}

async function readWorkspaceMemberCrateNames(cargoTomlBody) {
  // The [workspace] members array holds directory paths; each member's own
  // Cargo.toml declares the crate `name` that Cargo.lock records. Derive the set
  // dynamically (rather than hardcoding) so a new/renamed member is covered
  // automatically. Only the top-level `members = [...]` array — NOT
  // `default-members` (line starts with `default-`, so the ^members anchor skips
  // it) and NOT [workspace.dependencies].
  const membersMatch = cargoTomlBody.match(/^\s*members\s*=\s*\[([\s\S]*?)\]/m);
  if (!membersMatch) {
    throw new Error("Cargo.toml has no [workspace] members array");
  }
  const memberDirs = [...membersMatch[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]);
  const names = [];
  for (const dir of memberDirs) {
    const memberToml = await readFile(path.join(root, dir, "Cargo.toml"), "utf8");
    const nameMatch = memberToml.match(/^\s*name\s*=\s*"([^"]+)"/m);
    if (!nameMatch) {
      throw new Error(`${dir}/Cargo.toml has no package name`);
    }
    names.push(nameMatch[1]);
  }
  return names;
}

function parseCargoLockVersions(body) {
  // Build a name -> version map from Cargo.lock's [[package]] blocks. Splitting on
  // the block delimiter keeps each package's own `name`/`version` together (so we
  // don't cross-read a dependency edge). Workspace members appear here with their
  // inherited version; a stale lock is exactly what makes `cargo fetch --locked`
  // fail in CI, so we assert these against the product version.
  const map = new Map();
  for (const block of body.split(/\n\[\[package\]\]\n/).slice(1)) {
    const name = block.match(/^name = "([^"]+)"/m)?.[1];
    const packageVersion = block.match(/^version = "([^"]+)"/m)?.[1];
    if (name && packageVersion) {
      map.set(name, packageVersion);
    }
  }
  return map;
}

async function assertVersionsAligned() {
  // sync-version.mjs's contract is that one root `npm version` bumps every
  // product-version field atomically (root + web + desktop package.json,
  // tauri.conf.json, and the root Cargo.toml [workspace.package] version), so
  // the git tag can never drift from the shipped version. Assert the invariant
  // here: if these diverge, a root `npm version patch` can emit a tag BELOW the
  // version users already run — the Tauri auto-updater (sc-1355) compares against
  // latest.json and would then serve no update. Cargo.toml is in the set because
  // its workspace version feeds logs, /health payloads, and the project-file
  // appVersion; it had silently drifted (0.2.0 vs a 0.8.0 product — sc-13613)
  // because sync-version.mjs did not touch it and this gate did not cover it.
  // Cargo.lock's workspace-member versions are asserted too: bumping the
  // workspace version without refreshing the lock leaves it stale, and CI's
  // `cargo fetch --locked` (parity/release/candle/windows) hard-fails on that
  // skew — so this gate catches lock drift before it ships, not in a red lane.
  const cargoTomlBody = await readFile(path.join(root, "Cargo.toml"), "utf8");
  const versionSources = [
    { path: "package.json", version: JSON.parse(await readFile(path.join(root, "package.json"), "utf8")).version },
    { path: "apps/web/package.json", version: JSON.parse(await readFile(path.join(root, "apps/web/package.json"), "utf8")).version },
    { path: "apps/desktop/package.json", version: JSON.parse(await readFile(path.join(root, "apps/desktop/package.json"), "utf8")).version },
    { path: "apps/desktop/tauri.conf.json", version: JSON.parse(await readFile(path.join(root, "apps/desktop/tauri.conf.json"), "utf8")).version },
    { path: "Cargo.toml", version: parseCargoWorkspaceVersion("Cargo.toml", cargoTomlBody) },
  ];
  const lockVersions = parseCargoLockVersions(await readFile(path.join(root, "Cargo.lock"), "utf8"));
  for (const crateName of await readWorkspaceMemberCrateNames(cargoTomlBody)) {
    versionSources.push({ path: `Cargo.lock:${crateName}`, version: lockVersions.get(crateName) });
  }
  // Scope of this assert: cross-file ALIGNMENT only. Using versionSources[0]
  // (root package.json) purely as the equality reference means we verify all
  // fields are equal, NOT that the version moved upward. A hypothetical
  // synchronized all-down edit would pass this check. That's deliberate:
  // upward-DIRECTION is owned by scripts/sync-version.mjs, whose only mutation
  // path is `npm version`, and `npm version` never moves a version down. There
  // is no committed floor to compare against here — these files ARE the
  // version sources — so a hardcoded baseline would be a rot-prone footgun
  // rather than a real guard. Alignment is the invariant this file owns.
  const reference = versionSources[0].version;
  const mismatched = versionSources.filter((source) => source.version !== reference);
  if (mismatched.length) {
    const detail = versionSources.map((source) => `${source.path}=${source.version}`).join(", ");
    throw new Error(
      `Product version fields are not aligned: ${detail}. Run one root ` +
        `\`npm version <x.y.z>\` (which invokes scripts/sync-version.mjs) so they all move together.`,
    );
  }
}

async function assertCharacterImageTuningSurface() {
  // Catch the sc-2017 picker UX mismatch at build time: a model that opts out
  // of the IP-Adapter Reference-strength slider via `ui.hideReferenceStrength`
  // must surface a `ui.variationStrength` slider in its place, otherwise the
  // "With character" picker leaves the user with no identity-tuning control.
  // The engine-wiring half of the sc-2018 guard lives in pytest because the
  // scaffold can't see worker MODEL_TARGETS without parsing Python.
  const manifestPath = "config/manifests/builtin.models.jsonc";
  const manifest = await readJsonc(manifestPath);
  const unbalanced = [];
  for (const model of manifest.models ?? []) {
    const ui = model.ui ?? {};
    if (ui.hideReferenceStrength && !ui.variationStrength) {
      unbalanced.push(model.id);
    }
  }
  if (unbalanced.length) {
    throw new Error(
      `${manifestPath} models hide the Reference-strength slider without declaring ` +
        `ui.variationStrength: ${unbalanced.join(", ")}. Add variationStrength or ` +
        `drop hideReferenceStrength.`,
    );
  }
}

// The macOS entitlements plist(s) the desktop app ships. codesign/AMFI reads these at
// signing time with a STRICT XML parser; this list is validated as a class (not a single
// hard-coded line). Add any new desktop entitlements/plist here so it inherits the guard.
const desktopEntitlementsPlistPaths = ["apps/desktop/Entitlements.plist"];

async function assertEntitlementsPlistsWellFormed() {
  // Guard the sc-13609 class: an XML comment body containing `--` (e.g.
  // `codesign --force --options runtime`) is illegal XML. codesign's AMFI parser
  // (AMFIUnserializeXML) rejects it at real signing time, but `plutil -lint` is lenient
  // and NO CI lane codesigns — so it merges green and only breaks the release/notarize
  // lane. This runs in the PR-time scaffold gate (parity lane) so it can never reach
  // signing again. findXmlCommentDefects encodes the exact XML rule (`--` legal only as
  // the leading two chars of the closing `-->`); the shared module is unit-tested.
  for (const relativePath of desktopEntitlementsPlistPaths) {
    const body = await readFile(path.join(root, relativePath), "utf8");
    // Basic plist sanity: it must actually be an XML property list.
    if (!body.includes("<?xml") || !body.includes("<plist")) {
      throw new Error(
        `${relativePath} does not look like an XML property list (missing <?xml or <plist).`,
      );
    }
    const defects = findXmlCommentDefects(body);
    if (defects.length) {
      const detail = defects.map(describeXmlCommentDefect).join("; ");
      throw new Error(
        `${relativePath} is not codesign/AMFI-safe XML — ${detail}. codesign/AMFI ` +
          `(AMFIUnserializeXML) rejects \`--\` (double-hyphen) inside an XML comment body ` +
          `("Comment must not contain double-hyphen"), which breaks macOS app signing even ` +
          `though plutil -lint passes and no CI lane codesigns (sc-13609). Reword the comment ` +
          `so no comment body contains \`--\`.`,
      );
    }
  }
}

for (const requiredPath of requiredPaths) {
  await assertReadable(requiredPath);
}

await assertContains("apps/web/src/App.jsx", "/api/v1/health");
await assertContains("Cargo.toml", "apps/rust-api");
await assertContains("Cargo.toml", "apps/desktop");
await assertContains("crates/sceneworks-core/src/lib.rs", "/api/v1/health");
await assertContains("docker-compose.yml", "NVIDIA_VISIBLE_DEVICES");
await assertContains("docker-compose.yml", "dockerfile: docker/rust.Dockerfile");
await assertContains("docker-compose.yml", "SCENEWORKS_RUST_WORKER_GPU_ID:-cpu");
await assertContains("docker-compose.yml", "/sceneworks/data/cache/jobs.db");
await assertContains("docker-compose.yml", "SCENEWORKS_ALLOW_OPEN_BIND");
await assertContains(".env.example", "SCENEWORKS_RUST_WORKER_GPU_ID=cpu");
await assertContains("docker/rust.Dockerfile", "sceneworks-rust-api");
await assertContains("docker/rust.Dockerfile", "cargo build --offline");
await assertEmbeddedApiDockerTarget();
await assertContains(".cargo/config.toml", "git-fetch-with-cli = true");
// sc-17879: `SceneWorks/inference` is public and always was, so nothing needs a credential to
// fetch the pinned revision -- verified anonymously with no credential helper, GIT_CONFIG_NOSYSTEM=1
// and HOME=/nonexistent. The `url.…insteadOf` rewrite these lanes carried bought nothing and
// actively BROKE fork pull requests, where `secrets.*` expands to empty and the rewrite emits
// `https://x-access-token:@github.com/...`. Guard both halves of that rewrite -- the injection
// mechanism AND the rewritten URL -- because a copy-paste that swapped `x-access-token` for
// `oauth2` would otherwise reintroduce it on a green build. Scanned over EVERY workflow and
// composite action on disk, not a hand-maintained list, so a lane added later cannot regrow it.
for (const ciPath of await discoverCiDefinitions()) {
  await assertLacks(
    ciPath,
    "GIT_CONFIG_KEY_0",
    "SceneWorks/inference is public; the credential rewrite is vestigial and breaks fork PRs (sc-17879)",
  );
  await assertLacks(
    ciPath,
    "x-access-token:",
    "SceneWorks/inference is public; no credential belongs in a dependency URL (sc-17879)",
  );
}
// The fetch step is the ONE place allowed online; every build and build.rs after it runs under the
// job-level `CARGO_NET_OFFLINE: "true"`. Count rather than substring-match: release.yml has three
// fetch steps, and a file-level `includes` would stay green with two of the three left offline --
// which fails only at tag time, where nobody is watching (sc-17879).
for (const workflowPath of [...inferenceCargoWorkflows, ".github/workflows/publish-runpod.yml"]) {
  const body = await readFile(path.join(root, workflowPath), "utf8");
  const fetches = body.match(/cargo fetch --locked/g)?.length ?? 0;
  const online = body.match(/CARGO_NET_OFFLINE: "false"/g)?.length ?? 0;
  if (fetches < 1) throw new Error(`${workflowPath} no longer fetches the pinned inference release`);
  if (online !== fetches) {
    throw new Error(
      `${workflowPath} has ${fetches} \`cargo fetch --locked\` steps but ${online} carry ` +
        `CARGO_NET_OFFLINE: "false" -- an unmarked fetch runs offline and fails (sc-17879)`,
    );
  }
}
for (const workflowPath of inferenceCargoWorkflows) {
  await assertContains(workflowPath, 'CARGO_NET_OFFLINE: "true"');
}
await assertLacks(
  "docker/rust.Dockerfile",
  "x-access-token:",
  "the container build fetches the public inference repo anonymously (sc-17879)",
);
await assertLacks(
  "docker/rust.Dockerfile",
  "GIT_CONFIG_KEY_0",
  "the container build needs no credential rewrite for a public repo (sc-17879)",
);
await assertLacks(
  "docker/rust.Dockerfile",
  "id=inference_token",
  "the BuildKit credential mount is vestigial; a required=true secret makes fork builds fail (sc-17879)",
);
await assertContains("README.md", "SCENEWORKS_ACCESS_TOKEN");
await assertManifestSchemasParse();
await assertManifestSchemaReferences();
await assertManifestRootsMatchSchemas();
await assertVersionsAligned();
await assertDesktopLinuxPackagingWorkflow();
await assertDesktopLinuxReleaseWorkflow();
await assertBuiltinPromptGuides();
await assertCharacterImageTuningSurface();
await assertEntitlementsPlistsWellFormed();

console.log("SceneWorks scaffold check passed.");
