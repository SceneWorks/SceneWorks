import { describe, expect, it } from "vitest";
import { bayerRows, photositeNoise, SENSOR_FULL_WELL, SENSOR_READ_SIGMA } from "./deAiBayer.js";
import { gaussianSamples, randomUint32 } from "./deAiMath.js";

function rgba(width, height, color) {
  const src = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) src.set(color(x, y), (y * width + x) * 4);
  }
  return src;
}

function run(src, width, height, options, seed = 4312, opaque = true) {
  const out = new Uint8ClampedArray(src.length);
  for (const row of bayerRows(src, width, height, options, { seed, opaque, out })) void row;
  return out;
}

function patchChroma(pixels, width, start, end) {
  let sum = 0;
  let count = 0;
  for (let y = start; y < end; y += 1) {
    for (let x = 4; x < width - 4; x += 1) {
      const i = (y * width + x) * 4;
      sum += Math.abs(pixels[i] - pixels[i + 1]) + Math.abs(pixels[i + 2] - pixels[i + 1]);
      count += 2;
    }
  }
  return sum / count;
}

describe("Bayer sensor simulation", () => {
  it("produces more false color near the sensor grid frequency and leaves flat patches neutral", () => {
    const width = 128;
    const height = 96;
    const src = rgba(width, height, (x, y) => {
      const f = y < 32 ? 0.06 : 0.49;
      const v = y >= 64 ? 128 : Math.round(128 + 45 * Math.sin(2 * Math.PI * (x * f + y * f / 2)));
      return [v, v, v, 255];
    });
    const full = run(src, width, height, { moire: 1 });
    const half = run(src, width, height, { moire: 0.5 });
    const fine = patchChroma(full, width, 36, 60);
    expect(fine).toBeGreaterThan(8);
    expect(fine).toBeGreaterThan(patchChroma(full, width, 4, 28) * 5);
    expect(patchChroma(half, width, 36, 60)).toBeCloseTo(fine / 2, 0);
    expect(patchChroma(full, width, 69, 92)).toBe(0);
    expect(run(src, width, height, { moire: 0, sensorNoise: 0.01 })).toEqual(src);
  });

  it("retains solid colors at small image dimensions and ignores invisible RGB near cutouts", () => {
    for (const [width, height] of [[1, 1], [1, 5], [5, 1], [2, 2], [7, 3]]) {
      const src = rgba(width, height, () => [64, 120, 196, 255]);
      expect(run(src, width, height, { moire: 1 })).toEqual(src);
    }
    const width = 48;
    const height = 24;
    const src = rgba(width, height, (x) => x < 8 ? [0, 0, 0, 0] : [92, 146, 202, x < 12 ? 128 : 255]);
    const invisible = src.slice();
    for (let i = 0; i < invisible.length; i += 4) {
      if (!invisible[i + 3]) invisible.set([230, 22, 170], i);
    }
    const options = { moire: 1, sensorNoise: 0.7 };
    const out = run(src, width, height, options, 7, false);
    expect(run(invisible, width, height, options, 7, false)).toEqual(out);
    expect(out.every((v, i) => i % 4 !== 3 || v === src[i])).toBe(true);
  });

  it("follows shot plus read variance over a range of linear exposures", () => {
    const count = 32000;
    const strength = 0.75;
    const normal = gaussianSamples();
    for (const signal of [0, 0.0006, 0.02, 0.18, 0.8]) {
      const random = randomUint32(9911);
      let sum = 0;
      let squares = 0;
      for (let i = 0; i < count; i += 1) {
        const v = photositeNoise(signal, strength, random(), normal);
        sum += v;
        squares += v * v;
      }
      const expected = strength ** 2 * (signal / SENSOR_FULL_WELL + SENSOR_READ_SIGMA ** 2);
      const mean = sum / count;
      const variance = squares / count - mean ** 2;
      expect(Math.abs(mean)).toBeLessThan(0.035 * Math.sqrt(expected));
      expect(variance / expected).toBeGreaterThan(0.96);
      expect(variance / expected).toBeLessThan(1.04);
    }
  });

  it("reconstructs repeatable, spatially correlated color noise", () => {
    const width = 96;
    const height = 96;
    const src = rgba(width, height, () => [112, 112, 112, 255]);
    const options = { sensorNoise: 1 };
    const out = run(src, width, height, options);
    expect(run(src, width, height, options)).toEqual(out);
    expect(run(src, width, height, options, 4313)).not.toEqual(out);
    expect(patchChroma(out, width, 5, 90)).toBeGreaterThan(0.25);
    let adjacent = 0;
    let variance = 0;
    for (let y = 3; y < height - 3; y += 1) {
      for (let x = 3; x < width - 3; x += 1) {
        const i = (y * width + x) * 4;
        const residual = out[i] - 112;
        adjacent += residual * (out[i + 4] - 112);
        variance += residual ** 2;
      }
    }
    expect(adjacent / variance).toBeGreaterThan(0.15);
  });
});
