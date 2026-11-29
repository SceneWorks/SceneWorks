import assert from "node:assert/strict";
import test from "node:test";
import {
  assertActiveFirewallAudit, assertDisplayedDiagnostic, assertExactScore, assertReferenceScore, jpegFixtureRaster, pngEvidence,
} from "./check-installed-image-analysis.mjs";

test("reads JPEG stored dimensions separately from EXIF orientation", () => {
  const orientation = "45786966000049492a0008000000010012010300010000000600000000000000";
  const jpeg = Buffer.from("ffd8ffe10022" + orientation + "ffc0000b080900120001011100ffd9", "hex");
  assert.deepEqual(jpegFixtureRaster(jpeg), { dimensions: [4608, 2304], orientation: 6 });
  assert.throws(() => jpegFixtureRaster(jpeg.subarray(0, 8)), /truncated JPEG marker/);
});

test("reads dimensions from the diagnostic PNG header", () => {
  const png = Buffer.from("89504e470d0a1a0a0000000d494844520000040000000200", "hex");
  assert.deepEqual([pngEvidence(png).width, pngEvidence(png).height], [1024, 512]);
});

test("requires the exact localized score numerator, independent of the scale", () => {
  assert.doesNotThrow(() => assertExactScore({ numerator: " 12,3 ", denominator: "/ 100", expected: "12,3" }));
  assert.throws(() => assertExactScore({ numerator: "0", denominator: "/ 100", expected: "100" }), /numerator/);
});

test("requires the corresponding diagnostic blob and its raster dimensions", () => {
  const png = { width: 1024, height: 512, sha256: "published" };
  assert.doesNotThrow(() => assertDisplayedDiagnostic(png, png));
  assert.throws(() => assertDisplayedDiagnostic({ ...png, sha256: "previous" }, png), /displayed diagnostic/);
  assert.throws(() => assertDisplayedDiagnostic({ ...png, height: 1024 }, png), /displayed diagnostic/);
});

test("enforces the explicit score reference tolerance", () => {
  assert.doesNotThrow(() => assertReferenceScore(50.5, 50, 0.5));
  assert.throws(() => assertReferenceScore(50.6, 50, 0.5), /qualified fixture reference/);
  assert.throws(() => assertReferenceScore(50, 50), /valid score tolerance/);
});

test("rejects a finalized or retired Windows firewall audit when starting a WebView test", () => {
  const active = { runId: "test", verifiedBefore: "2026-11-29T22:00:00Z" };
  assert.doesNotThrow(() => assertActiveFirewallAudit(active));
  for (const flag of ["verifiedAfter", "rulesRemoved"]) {
    assert.throws(() => assertActiveFirewallAudit({ ...active, [flag]: active.verifiedBefore }), /active, same-run/);
  }
});
