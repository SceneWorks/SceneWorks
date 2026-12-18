import assert from "node:assert/strict";
import test from "node:test";
import { productionNpmPackages, reachableCargoPackages, renderNoticeDocument } from "./generate-dependency-notices.mjs";

test("Cargo notices follow normal and build edges, including transitive versions, and exclude development/workspace-only rows", () => {
  const pkg = (id, name = id) => ({ id, name });
  const dependency = (id, kind) => ({ pkg: id, dep_kinds: [{ kind }] });
  const metadata = {
    packages: [pkg("root"), pkg("internal"), pkg("lib1", "lib"), pkg("lib2", "lib"), pkg("builder"), pkg("test"), pkg("unrelated")],
    workspace_members: ["root", "internal", "unrelated"],
    resolve: { nodes: [
      { id: "root", deps: [dependency("internal", null), dependency("lib1", null), dependency("test", "dev"), dependency("builder", "build")] },
      { id: "internal", deps: [dependency("lib2", null)] },
      ...["lib1", "lib2", "builder", "test", "unrelated"].map((id) => ({ id, deps: [] })),
    ] },
  };
  assert.deepEqual(reachableCargoPackages(metadata, ["root"]).map((entry) => entry.id).sort(), ["builder", "lib1", "lib2"]);
});

test("npm notices include nested production package versions and exclude dev-only packages", () => {
  const lock = { packages: { "": {}, "node_modules/lib": { version: "2" }, "node_modules/lib/node_modules/shared": { version: "1" }, "node_modules/test": { dev: true } } };
  assert.deepEqual(productionNpmPackages(lock).map(([location]) => location), ["node_modules/lib", "node_modules/lib/node_modules/shared"]);
});

test("notice rendering deduplicates texts while preserving sources and package-to-license mapping", () => {
  const pkg = (name, platform) => ({ name, version: "1", license: "MIT", source: "registry", platforms: [platform], authors: [], documents: [{ label: "LICENSE", text: "shared notice", source: `https://example.com/${name}/LICENSE` }] });
  const first = renderNoticeDocument("title", "provenance", [pkg("b", "Windows"), pkg("a", "macOS")]);
  const second = renderNoticeDocument("title", "provenance", [pkg("a", "macOS"), pkg("b", "Windows")]);
  assert.equal(first, second);
  assert.match(first, /2 packages; 1 distinct notice texts/);
  assert.match(first, /https:\/\/example.com\/a\/LICENSE/);
  assert.match(first, /https:\/\/example.com\/b\/LICENSE/);
  assert.equal(first.match(/shared notice/g).length, 1);
});
