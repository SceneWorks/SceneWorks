// Generate the two dependency notice documents displayed by About → Licenses.
// Rust metadata resolves the locked shipping roots for each platform separately;
// npm's installed production dependency closure supplies the browser notices.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const output = path.join(root, "apps/desktop/licenses/dependencies");
const web = path.join(root, "apps/web");
const compare = (left, right) => left < right ? -1 : left > right ? 1 : 0;
const byName = (left, right) => compare(left.name, right.name);
const noticeName = /^(?:licen[cs]es?|copying|copyright|notices?|authors|unlicense)(?:$|[._ -])/i;
const skippedDirectories = new Set([".git", "target", "node_modules"]);
const stableText = (text) => text.replace(/\r\n/g, "\n");
// Plain-text presentation: preserve wording and paragraph boundaries, rendering
// formal page breaks as blank lines and removing trailing typesetting spaces.
const displayText = (text) => stableText(text).replace(/\f/g, "\n\n").replace(/[ \t]+$/gm, "");
const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
const fileText = (filename) => stableText(new TextDecoder("utf-8", { fatal: true }).decode(readFileSync(filename)));

const nativeRoots = ["sceneworks-desktop", "sceneworks-rust-api", "sceneworks-rust-worker"];
const cargoTargets = [
  { platform: "macOS arm64", triple: "aarch64-apple-darwin", features: "sceneworks-rust-api/embed-web", roots: nativeRoots },
  { platform: "Windows x64", triple: "x86_64-pc-windows-msvc", features: "sceneworks-rust-api/embed-web,sceneworks-rust-api/backend-candle", roots: nativeRoots },
  { platform: "Linux x64", triple: "x86_64-unknown-linux-gnu", features: "sceneworks-rust-api/embed-web,sceneworks-rust-api/backend-candle", roots: nativeRoots },
  { platform: "WebAssembly", triple: "wasm32-unknown-unknown", features: "", roots: ["sceneworks-options-wasm"] },
];

/** Resolve non-development edges, including build inputs, from the named package roots. */
export function reachableCargoPackages(metadata, rootNames) {
  const packages = new Map(metadata.packages.map((entry) => [entry.id, entry]));
  const nodes = new Map(metadata.resolve.nodes.map((entry) => [entry.id, entry]));
  const workspace = new Set(metadata.workspace_members);
  const roots = metadata.workspace_members.filter((id) => rootNames.includes(packages.get(id).name));
  if (roots.length !== rootNames.length) throw new Error(`Missing Cargo roots: ${rootNames.join(", ")}`);
  const visited = new Set();
  const pending = [...roots];
  while (pending.length) {
    const id = pending.pop();
    if (visited.has(id)) continue;
    visited.add(id);
    for (const dependency of nodes.get(id).deps) {
      if (dependency.dep_kinds.some((kind) => kind.kind !== "dev")) pending.push(dependency.pkg);
    }
  }
  return [...visited].filter((id) => !workspace.has(id)).map((id) => packages.get(id));
}

function readCargoTargets() {
  return cargoTargets.map((target) => {
    const args = ["metadata", "--locked", "--format-version", "1", "--filter-platform", target.triple];
    if (target.features) args.push("--features", target.features);
    const metadata = JSON.parse(execFileSync("cargo", args, { cwd: root, maxBuffer: 80 * 1024 * 1024 }));
    return { ...target, metadata };
  });
}

function noticeFiles(directory, recursive = true, insideNoticeDirectory = false) {
  const files = [];
  for (const entry of readdirSync(directory, { withFileTypes: true }).sort(byName)) {
    const filename = path.join(directory, entry.name);
    if (entry.isFile() && (insideNoticeDirectory || noticeName.test(entry.name))) files.push(filename);
    if (entry.isDirectory() && !skippedDirectories.has(entry.name) && (recursive || noticeName.test(entry.name))) {
      files.push(...noticeFiles(filename, recursive, insideNoticeDirectory || noticeName.test(entry.name)));
    }
  }
  return files;
}

function cargoNoticeFiles(pkg) {
  const directory = path.dirname(pkg.manifest_path);
  const files = new Set(noticeFiles(directory));
  if (pkg.license_file) files.add(path.resolve(directory, pkg.license_file));
  // A git dependency's crate can inherit a top-level repository license. Only
  // examine ancestors inside the checked-out git tree, never the Cargo cache root.
  if (pkg.source?.startsWith("git+")) {
    const checkout = directory.split(path.sep);
    const marker = checkout.indexOf("checkouts");
    if (marker >= 0) {
      const gitRoot = checkout.slice(0, marker + 3).join(path.sep);
      for (let current = path.dirname(directory); current.startsWith(gitRoot + path.sep) || current === gitRoot; current = path.dirname(current)) {
        noticeFiles(current, false).forEach((file) => files.add(file));
      }
    }
  }
  return [...files].sort(compare).map((file) => ({ label: path.relative(directory, file).split(path.sep).join("/"), text: fileText(file) }));
}

function upstreamDocument(document) {
  const filename = path.join(output, document.path);
  const text = fileText(filename);
  if (sha256(readFileSync(filename)) !== document.sha256 && sha256(text) !== document.sha256) {
    throw new Error(`Upstream notice digest mismatch: ${document.path}`);
  }
  return { label: document.label ?? document.path, source: document.url, text };
}

function supplementalDocuments(entry, license, standard) {
  if (!entry) return [];
  const documents = entry.documents.map(upstreamDocument);
  if (entry.standardText) {
    for (const token of license.replace(/[()]/g, "").split(/\s+(?:OR|AND)\s+/)) {
      if (!standard[token]) throw new Error(`Missing canonical license text for ${token}`);
      documents.push({ ...upstreamDocument(standard[token]), label: `Canonical ${token} text (upstream declaration)` });
    }
  }
  return documents;
}

function cargoPackages(targets, overrides) {
  const packages = new Map();
  for (const target of targets) {
    for (const pkg of reachableCargoPackages(target.metadata, target.roots)) {
      const source = pkg.source ?? `workspace patch: ${path.relative(root, path.dirname(pkg.manifest_path)).split(path.sep).join("/")}`;
      const key = `${pkg.name}@${pkg.version} (${source})`;
      if (!packages.has(key)) packages.set(key, { pkg, source, platforms: new Set() });
      packages.get(key).platforms.add(target.platform);
    }
  }
  return [...packages.values()].map(({ pkg, source, platforms }) => {
    const license = pkg.license ?? `See declared license file ${pkg.license_file}`;
    const override = pkg.source?.startsWith("registry+") ? overrides.cargo[`${pkg.name}@${pkg.version}`] : undefined;
    const documents = [...cargoNoticeFiles(pkg), ...supplementalDocuments(override, license, overrides.standard)];
    if (!documents.length) throw new Error(`No license text for ${pkg.name}@${pkg.version}. Add exact-version upstream evidence.`);
    return { name: pkg.name, version: pkg.version, license, source, repository: override?.upstream ?? pkg.repository ?? pkg.homepage, authors: pkg.authors ?? [], platforms: [...platforms], documents };
  });
}

export function productionNpmPackages(lock) {
  return Object.entries(lock.packages).filter(([location, entry]) => location && !entry.dev);
}

function npmPackages(lock, overrides) {
  return productionNpmPackages(lock).map(([location, entry]) => {
    const directory = path.join(web, location);
    const pkg = JSON.parse(readFileSync(path.join(directory, "package.json"), "utf8"));
    if (pkg.version !== entry.version) throw new Error(`Wrong installed npm version for ${location}; run npm ci --prefix apps/web.`);
    const license = typeof pkg.license === "string" ? pkg.license : entry.license;
    if (!license) throw new Error(`Missing npm license declaration for ${pkg.name}@${pkg.version}`);
    const override = overrides.npm[`${pkg.name}@${pkg.version}`];
    const documents = [
      ...noticeFiles(directory).sort(compare).map((file) => ({ label: path.relative(directory, file).split(path.sep).join("/"), text: fileText(file) })),
      ...supplementalDocuments(override, license, overrides.standard),
    ];
    if (!documents.length) throw new Error(`No license text for ${pkg.name}@${pkg.version}. Add exact-version upstream evidence.`);
    return { name: pkg.name, version: pkg.version, license, source: `${location} (${entry.resolved ?? "local package"})`, repository: override?.upstream ?? (typeof pkg.repository === "string" ? pkg.repository : pkg.repository?.url), authors: [typeof pkg.author === "string" ? pkg.author : pkg.author?.name].filter(Boolean), platforms: ["Embedded web"], documents };
  });
}

/** Deduplicate identical notice texts without losing the package-to-text mapping. */
export function renderNoticeDocument(title, provenance, packages) {
  const texts = new Map();
  const index = packages.sort((left, right) => compare(left.name, right.name) || compare(left.version, right.version) || compare(left.source, right.source)).map((pkg) => {
    const notices = pkg.documents.map((document) => {
      const text = displayText(document.text);
      const hash = sha256(text);
      if (!texts.has(hash)) texts.set(hash, text);
      return `  ${document.label}: SHA256 ${hash}${document.source ? ` (${document.source})` : ""}`;
    });
    return [`${pkg.name} ${pkg.version}`, `License: ${pkg.license}`, `Source: ${pkg.source}`, `Targets: ${pkg.platforms.join(", ")}`, pkg.repository ? `Upstream: ${pkg.repository}` : null, pkg.authors.length ? `Authors (package metadata): ${pkg.authors.join(", ")}` : null, ...notices].filter(Boolean).join("\n");
  });
  const body = [...texts].sort(([left], [right]) => compare(left, right)).map(([hash, text]) => `----- SHA256 ${hash} -----\n${text}\n`);
  return `${title}\n${provenance}\n${packages.length} packages; ${texts.size} distinct notice texts.\n\nPACKAGE INDEX\n\n${index.join("\n\n")}\n\nNOTICE TEXTS (referenced by SHA256 above)\n\n${body.join("\n")}`.trimEnd() + "\n";
}

function main() {
  const check = process.argv.includes("--check");
  if (process.argv.slice(2).some((arg) => arg !== "--check")) throw new Error("Usage: node scripts/generate-dependency-notices.mjs [--check]");
  const overrides = JSON.parse(readFileSync(path.join(output, "upstream-notices.json"), "utf8"));
  const cargoLock = path.join(root, "Cargo.lock");
  const npmLock = path.join(web, "package-lock.json");
  const cargo = cargoPackages(readCargoTargets(), overrides);
  const npm = npmPackages(JSON.parse(readFileSync(npmLock, "utf8")), overrides);
  const results = [
    ["cargo-dependencies/CARGO_THIRD_PARTY_NOTICES.txt", renderNoticeDocument("Rust dependency notices", `Cargo.lock SHA256: ${sha256(readFileSync(cargoLock))}\nConservative union of locked non-development runtime and build dependencies of shipped native and WebAssembly roots. Target-specific entries may not be present in every build.`, cargo)],
    ["npm-dependencies/NPM_THIRD_PARTY_NOTICES.txt", renderNoticeDocument("Embedded web dependency notices", `apps/web/package-lock.json SHA256: ${sha256(readFileSync(npmLock))}\nLocked production npm closure, including vendor notices distributed within those packages.`, npm)],
  ];
  for (const [name, text] of results) {
    const filename = path.join(path.dirname(output), name);
    if (check) {
      if (!existsSync(filename) || fileText(filename) !== text) throw new Error(`${name} is stale. Regenerate dependency notices.`);
    } else writeFileSync(filename, text);
  }
  console.log(`Dependency notices: ${cargo.length} Cargo and ${npm.length} npm packages ${check ? "verified" : "generated"}.`);
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) main();
