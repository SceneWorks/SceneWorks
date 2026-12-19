// Unit tests for the inference-provenance scanner's pure surface (sc-15191).
//
// Two things are worth testing here without an inference clone:
//   * the MARKER vocabulary — it exists to catch honest port phrasings, and it regressed into
//     invisibility once already (sc-15138: `mirroring` / `from the reference` matched nothing, so a
//     whole new crate never entered the audit). The negative cases matter just as much: an
//     over-broad marker drags first-party crates into an inventory that then ASSERTS they are ports.
//   * the crate-prefix inventory's serialize/parse/hash round trip, which the fail-closed coverage
//     guard in check-license-coverage.mjs pins its population against.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import {
  MARKER,
  ROOT_CRATE_PREFIX,
  cratePopulationSha256,
  parseCrates,
  scanCrates,
  serializeCrates,
} from "./scan-inference-provenance.mjs";

const matches = (text) => {
  MARKER.lastIndex = 0;
  return MARKER.test(text);
};

test("MARKER keeps the long-standing port vocabulary", () => {
  for (const phrase of [
    "//! Adapted from the reference implementation.",
    "// ported from diffusers",
    "//! A faithful Rust port of the sampler",
    "// vendored from candle-transformers",
    "// transcribed from Cephes",
    "// copied essentially verbatim from upstream",
  ]) {
    assert.ok(matches(phrase), `expected a marker match: ${phrase}`);
  }
});

test("MARKER catches the sc-15138 phrasings that made a whole crate invisible", () => {
  for (const phrase of [
    "//! Mirrors the reference `causal_model.py` block schedule.",
    "//! mirroring the reference KV-cache eviction",
    "/// Mirrors upstream `rope_params` exactly.",
    "// derived from the original torch implementation",
    "//! reimplemented from the diffusers pipeline",
    "// translated from the python prototype",
    "//! The 3-axis factorization from the reference is preserved.",
    "// based on the upstream scheduler",
    "// follows the reference ordering",
  ]) {
    assert.ok(matches(phrase), `expected a marker match: ${phrase}`);
  }
});

test("MARKER catches the port phrasings the first broadening still missed", () => {
  // Every one of these was verified NO MATCH against the sc-15191 vocabulary. `follows diffusers`
  // is the internal inconsistency that motivated the rest: `based on` was anchored to the full
  // port-object list while `follow` was anchored only to reference|upstream, so the same claim
  // matched or missed depending on the verb.
  for (const phrase of [
    "//! A Rust rewrite of ComfyUI's `k_diffusion` sampler.",
    "/// Modeled after the diffusers `AutoencoderKL`.",
    "// Modelled after the diffusers scheduler.",
    "//! Follows diffusers' scheduler ordering exactly.",
    "// Ported to Rust from ComfyUI.",
    "/// Reimplements the diffusers pipeline.",
    "//! Transliterated from the Python reference kernel.",
    "// 1:1 with the reference implementation.",
    "//! Line-for-line with upstream `causal_model.py`.",
    "// mirrors the original implementation",
    "/// derived from the original repository",
  ]) {
    assert.ok(matches(phrase), `expected a marker match: ${phrase}`);
  }
});

test("MARKER does not fire on the verified anchoring false positives", () => {
  // 🔴 These are not hypotheticals. The first three were SHIPPED in
  // config/inference-provenance-candidates.tsv and each forced a ported-source area asserting an
  // upstream port that does not exist. The rest are the same two defects — bare `original` as a
  // port object, `followed` as a port verb — written as ordinary first-party doc comments.
  //
  // This test is the reason the anchoring claim is checkable instead of asserted: loosen
  // PORT_OBJECT back to bare `original`, drop the `reference(?!-)` lookahead, or re-add `followed`,
  // and one of these fails.
  for (const phrase of [
    // crates/contracts/gen-core/src/generator.rs — `\b` fires on the hyphen of a product noun.
    "/// it is a stylistic nudge, distinct from the reference-image [`strength`](Self::strength) lever.",
    // crates/media/candle-gen/candle-gen-flux2/src/edit_provider.rs — sequencing prose.
    "//! velocity tokens and steps only the target, followed by the reference grids.",
    // Both bernini providers — the INPUT IMAGE's dimensions, not an upstream project.
    "/// Original source `(height, width)` (for the conversation's `image` message).",
    // Constructed first-party sentences with the same shape.
    "/// The cache mirrors the original request ordering so retries are stable.",
    "/// Errors are derived from the original request, not the transport.",
    "/// The chunks are emitted in order, followed by the original tail.",
  ]) {
    assert.ok(!matches(phrase), `expected NO marker match: ${phrase}`);
  }
});

test("MARKER does NOT fire on ordinary technical English", () => {
  // Every one of these appears in first-party inference crates (catalogs, bundle composition roots,
  // the gen-core testkit). Matching them would force a ported-source area whose disposition claims
  // an upstream port that does not exist — a false statement in the audit, not a harmless extra row.
  for (const phrase of [
    "// mirrors the `gen_core` lib-name convention",
    "/// Asserted against the catalog's own compile-time answer, mirroring the gate above.",
    "/// a value derived from the seed and the clip's pixels",
    "/// The negatives are derived from the descriptor's advertised surface.",
    "// mirror padding on both edges",
    "// the request shape is derived from the descriptor's kind",
  ]) {
    assert.ok(!matches(phrase), `expected NO marker match: ${phrase}`);
  }
});

test("crate inventory round-trips through serialize/parse", () => {
  const crates = ["crates/a", "crates/b/c", "crates/d"];
  const parsed = parseCrates(serializeCrates(crates));
  assert.deepEqual(parsed, crates);
});

test("crate population hash is order- and content-sensitive", () => {
  const base = ["crates/a", "crates/b"];
  assert.equal(cratePopulationSha256(base), cratePopulationSha256(["crates/a", "crates/b"]));
  assert.notEqual(cratePopulationSha256(base), cratePopulationSha256(["crates/b", "crates/a"]));
  assert.notEqual(cratePopulationSha256(base), cratePopulationSha256([...base, "crates/c"]));
});

test("parseCrates rejects a malformed row rather than silently dropping a crate", () => {
  assert.throws(() => parseCrates("crates/a\ncrates/b c\n"), /malformed crate prefix row/);
});

test("an empty crate prefix is rejected instead of becoming match-all or disappearing", () => {
  assert.throws(
    () => serializeCrates(["", "crates/a"]),
    /empty crate prefix is unsafe; use "\." for the root Cargo manifest/,
  );
});

test("root-owned Rust uses an explicit narrow label and does not swallow a nested crate", (t) => {
  const repo = fs.mkdtempSync(path.join(os.tmpdir(), "inference-provenance-root-crate-"));
  t.after(() => fs.rmSync(repo, { recursive: true, force: true }));

  fs.mkdirSync(path.join(repo, "crates/media/nested/src"), { recursive: true });
  fs.writeFileSync(path.join(repo, "Cargo.toml"), '[workspace]\nmembers = ["crates/media/nested"]\n');
  fs.writeFileSync(
    path.join(repo, "crates/media/root_owned.rs"),
    "pub const ROOT_OWNED: bool = true;\n",
  );
  fs.writeFileSync(
    path.join(repo, "crates/media/nested/Cargo.toml"),
    '[package]\nname = "nested"\nversion = "0.1.0"\nedition = "2021"\n',
  );
  fs.writeFileSync(path.join(repo, "crates/media/nested/src/lib.rs"), "pub fn nested() {}\n");

  execFileSync("git", ["init", "-q", repo]);
  execFileSync("git", ["-C", repo, "add", "."]);
  execFileSync(
    "git",
    ["-C", repo, "-c", "user.name=Codex Test", "-c", "user.email=codex@example.invalid", "commit", "-qm", "fixture"],
  );
  const revision = execFileSync("git", ["-C", repo, "rev-parse", "HEAD"], {
    encoding: "utf8",
  }).trim();

  assert.equal(ROOT_CRATE_PREFIX, ".");
  assert.deepEqual(scanCrates(repo, revision), [ROOT_CRATE_PREFIX, "crates/media/nested"]);
  assert.deepEqual(
    parseCrates(serializeCrates(scanCrates(repo, revision))),
    [ROOT_CRATE_PREFIX, "crates/media/nested"],
  );
});


test("pinned source include coordinates reject unrelated lines, wrong literals, and incomplete generated ranges", async () => {
  const { verifyIncludeSites } = await import("./scan-inference-provenance.mjs");
  const revision = "a".repeat(40);
  const contents = [
    "// include_bytes!(\"../assets/token.json\")",
    "const TOKEN: &[u8] = include_bytes!(\"../assets/token.json\");",
    'const A: &str = include_str!(concat!(env!("OUT_DIR"), "/a.ptx"));',
    'const B: &str = include_str!(concat!(env!("OUT_DIR"), "/b.ptx"));',
    "fn main() {}",
  ].join("\n");
  const read = (file) => { assert.equal(file, "src/fixture.rs"); return contents; };
  const exact = { source: "src/fixture.rs:2", included: "assets/token.json" };
  const generated = { source: "src/fixture.rs:3-4", included: "OUT_DIR/*.ptx" };
  assert.deepEqual(verifyIncludeSites("unused", [exact, generated], revision, read), []);
  assert.match(verifyIncludeSites("unused", [{ ...exact, source: "src/fixture.rs:1" }], revision, read)[0], /matching call at line\(s\) 2/);
  assert.match(verifyIncludeSites("unused", [{ ...exact, included: "other/token.json" }], revision, read)[0], /no matching call/);
  assert.match(verifyIncludeSites("unused", [{ ...generated, source: "src/fixture.rs:3-5" }], revision, read)[0], /matching call at line\(s\) 3, 4/);
});
