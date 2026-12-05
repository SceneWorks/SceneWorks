import { describe, expect, it } from "vitest";
import { lensRows } from "./deAiLens.js";

const size = 301;
const center = (size - 1) / 2;

function warp(pixel, lensDistortion, chromaticAberration = 0) {
  const src = new Uint8ClampedArray(size * size * 4);
  const out = new Uint8ClampedArray(src.length);
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) src.set(pixel(x, y), (y * size + x) * 4);
  }
  for (const _ of lensRows(src, size, size, { lensDistortion, chromaticAberration }, out)) void _;
  return out;
}

function get(data, x, y, channel) {
  return data[(y * size + x) * 4 + channel];
}

describe("De-AI lens optics", () => {
  it("bends a straight edge in opposite directions and keeps opaque frames covered", () => {
    const edge = (x) => x >= 255 ? [255, 255, 255, 255] : [0, 0, 0, 255];
    const barrel = warp(edge, 1);
    const pincushion = warp(edge, -1);
    const crossing = (pixels, y) => {
      for (let x = 0; x < size; x += 1) if (get(pixels, x, y, 0) >= 128) return x;
      return -1;
    };
    expect(crossing(barrel, center)).toBeGreaterThan(crossing(barrel, 0));
    expect(crossing(pincushion, center)).toBeLessThan(crossing(pincushion, 0));
    for (const output of [barrel, pincushion]) {
      expect(output.every((value, i) => i % 4 !== 3 || value === 255)).toBe(true);
    }
  });

  it("separates channels toward the edges and leaves the optical center neutral", () => {
    const stripes = (x) => [x % 2 ? 255 : 0, x % 2 ? 255 : 0, x % 2 ? 255 : 0, 255];
    const result = warp(stripes, 0, 1);
    expect(get(result, center, center, 0)).toBe(get(result, center, center, 2));
    const separation = (x, y) => Math.abs(get(result, x, y, 0) - get(result, x, y, 2));
    expect(separation(290, 2)).toBeGreaterThan(separation(161, center) + 10);
  });

  it("mixes edge colors in linear light and keeps invisible RGB out of soft cutout edges", () => {
    const colors = warp((x) => x > 250 ? [255, 255, 255, 255] : [0, 0, 0, 255], 1);
    // A half-covered black/white boundary in linear RGB is brighter than an encoded-space average.
    const tinted = warp((x) => x > 250 ? [255, 0, 0, 255] : [0, 0, 255, 0], 1);
    let soft = 0;
    let midpoint = 0;
    for (let i = 0; i < tinted.length; i += 4) {
      const alpha = tinted[i + 3];
      if (alpha > 0 && alpha < 255) {
        soft += 1;
        if (alpha > 120 && alpha < 136 && colors[i] > 178) midpoint += 1;
        if (tinted[i] !== 255 || tinted[i + 1] || tinted[i + 2]) {
          throw new Error("Invisible blue leaked into a resampled red edge");
        }
      }
    }
    expect(soft).toBeGreaterThan(200);
    expect(midpoint).toBeGreaterThan(0);
  });
});
