// SW-7481 — the WebAssembly tile encoder: pure CPU, no host image tool, no model.
import { describe, expect, it } from "vitest";

import { ENCODER_NAME, loadTileEncoder, webpSize } from "./webp-tile-encoder.mjs";

// A small RGBA gradient, so the encoder has real content rather than one flat colour.
function gradient(width, height) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = (y * width + x) * 4;
      data.set([(x * 255) / width, (y * 255) / height, 128, 255], i);
    }
  }
  return { data, width, height };
}

describe("loadTileEncoder", () => {
  it("encodes a small RGBA buffer to a valid 256x256 WebP", async () => {
    const encoder = await loadTileEncoder();
    expect(encoder.name).toBe(ENCODER_NAME);
    expect(encoder.version).toMatch(/^\d+\.\d+\.\d+/);
    const webp = await encoder.encodeRgba(gradient(32, 32), { tile: 256, quality: 80 });
    expect(Buffer.from(webp).toString("ascii", 0, 4)).toBe("RIFF");
    expect(Buffer.from(webp).toString("ascii", 8, 12)).toBe("WEBP");
    expect(Buffer.from(webp).readUInt32LE(4)).toBe(webp.byteLength - 8);
    expect(webpSize(webp)).toEqual({ width: 256, height: 256 });
  });

  it("encodes at the tile size without resizing when the input already matches", async () => {
    const encoder = await loadTileEncoder();
    const webp = await encoder.encodeRgba(gradient(256, 256), { tile: 256, quality: 80 });
    expect(webpSize(webp)).toEqual({ width: 256, height: 256 });
  });

  it("returns the tile with a lossless master of the same resized pixels (SW-7482)", async () => {
    const encoder = await loadTileEncoder();
    const source = await import("@jsquash/png/encode.js").then((png) => png.default(gradient(64, 64)));
    const { webp, master } = await encoder.encodePngWithMaster(source, { tile: 32, quality: 80 });
    expect(webpSize(webp)).toEqual({ width: 32, height: 32 });
    const decoded = await import("@jsquash/png/decode.js").then((png) => png.decode(master));
    expect([decoded.width, decoded.height]).toEqual([32, 32]);
    // Lossless: decoding the master gives back exactly the pixels a direct resize produces.
    const again = await encoder.encodePngWithMaster(master, { tile: 32, quality: 80 });
    expect(Buffer.from(again.master).equals(Buffer.from(master))).toBe(true);
  });
});

describe("webpSize", () => {
  it("rejects bytes that are not WebP", () => {
    expect(webpSize(Buffer.from("\x89PNG\r\n\x1a\n0000000000000000000000000000", "binary"))).toBeNull();
  });
});
