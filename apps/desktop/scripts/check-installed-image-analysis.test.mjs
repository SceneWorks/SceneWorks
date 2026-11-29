import assert from "node:assert/strict";
import test from "node:test";
import { jpegFixtureRaster, pngEvidence } from "./check-installed-image-analysis.mjs";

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
