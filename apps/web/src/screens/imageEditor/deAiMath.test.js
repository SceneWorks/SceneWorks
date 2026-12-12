import { describe, expect, it } from "vitest";
import {
  DE_AI_DEFAULTS,
  DE_AI_PRESETS,
  deAiRows,
  grainSigmas,
  highPassRows,
  isIdentityDeAi,
  isOpaque,
  normalizeDeAiSettings,
  resolveDeAi,
  softLight,
} from "./deAiMath.js";

const OFF = { sharpening: 0, radius: 0, shadows: 0, midtones: 0, highlights: 0, preset: "none", presetStrength: 1 };

function drain(rows) {
  while (!rows.next().done);
}

function image(width, height, pixel) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const [r, g, b, a = 255] = pixel(x, y);
      data.set([r, g, b, a], (y * width + x) * 4);
    }
  }
  return data;
}

function highPass(data, width, height, radius) {
  const detail = new Int16Array(width * height * 3);
  drain(highPassRows(data, width, height, radius, detail, isOpaque(data)));
  return detail;
}

function render(data, width, height, settings, seed = 1) {
  const resolved = { ...OFF, ...settings };
  const out = new Uint8ClampedArray(data.length);
  const detail = resolved.radius > 0 ? highPass(data, width, height, resolved.radius) : null;
  drain(deAiRows(data, width, height, resolved, { detail, seed, out }));
  return out;
}

const channel = (data, c) => data.filter((_, i) => i % 4 === c);
function stats(values) {
  const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
  return { mean, sd: Math.sqrt(values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length) };
}

describe("De-AI settings", () => {
  it("uses the recipe as tuned at 3552 × 4704 and scales radius and noise, not opacity, to other sizes", () => {
    expect(resolveDeAi(DE_AI_DEFAULTS, 3552, 4704)).toEqual({
      sharpening: 0.3, radius: 2, shadows: 3, midtones: 2, highlights: 1, preset: "none", presetStrength: 1,
    });
    expect(resolveDeAi(DE_AI_DEFAULTS, 1776, 2352)).toMatchObject({
      sharpening: 0.3, radius: 1, shadows: 1.5, midtones: 1, highlights: 0.5,
    });
  });

  it("moves the three noise amounts together with Grain and leaves the radius alone", () => {
    expect(resolveDeAi({ ...DE_AI_DEFAULTS, grain: 2 }, 3552, 4704)).toMatchObject({
      radius: 2, shadows: 6, midtones: 4, highlights: 2,
    });
  });

  it("is an identity only when every step is off", () => {
    const at = (patch) => isIdentityDeAi(resolveDeAi({ ...DE_AI_DEFAULTS, ...patch }, 1024, 1024));
    expect(at({ sharpening: 0, grain: 0 })).toBe(true);
    expect(at({ sharpening: 0 })).toBe(false);
    expect(at({ grain: 0 })).toBe(false);
    expect(at({ sharpening: 0, grain: 0, preset: "faded" })).toBe(false);
    expect(at({ sharpening: 0, grain: 0, preset: "faded", presetStrength: 0 })).toBe(true);
  });

  it("repairs stored settings: missing, out-of-range and junk values", () => {
    expect(normalizeDeAiSettings(null)).toEqual(DE_AI_DEFAULTS);
    expect(normalizeDeAiSettings({ grain: 99, radius: -1, shadows: "3", midtones: NaN, preset: "sepia" })).toEqual({
      ...DE_AI_DEFAULTS, grain: 3, radius: 0,
    });
    expect(normalizeDeAiSettings({ preset: "faded", sharpening: 0.5 })).toEqual({
      ...DE_AI_DEFAULTS, preset: "faded", sharpening: 0.5,
    });
  });
});

describe("De-AI sharpening", () => {
  it("uses Photoshop's soft light curve, neutral at middle gray", () => {
    for (const base of [0, 0.1, 0.5, 0.9, 1]) expect(softLight(base, 0.5)).toBeCloseTo(base, 10);
    // W3C soft light, the canvas mode, gives 0.1296 here.
    expect(softLight(0.1, 0.6)).toBeCloseTo(0.08 + Math.sqrt(0.1) * 0.2, 10);
    expect(softLight(0.6, 0.2)).toBeCloseTo(0.456, 10);
  });

  it("matches a directly computed gaussian high pass, edges included", () => {
    const width = 13;
    const height = 9;
    const data = image(width, height, (x, y) => [(x * 37 + y * 91) % 256, (x * y * 13) % 256, x < 6 ? 20 : 220]);
    const radius = 1.3;
    const reach = Math.ceil(radius * 3);
    const detail = highPass(data, width, height, radius);
    for (const [x, y] of [[0, 0], [6, 4], [12, 8], [5, 0]]) {
      for (let c = 0; c < 3; c += 1) {
        let sum = 0;
        let total = 0;
        for (let dy = -reach; dy <= reach; dy += 1) {
          for (let dx = -reach; dx <= reach; dx += 1) {
            const weight = Math.exp(-(dx * dx + dy * dy) / (2 * radius * radius));
            const sx = Math.min(width - 1, Math.max(0, x + dx));
            const sy = Math.min(height - 1, Math.max(0, y + dy));
            sum += weight * data[(sy * width + sx) * 4 + c];
            total += weight;
          }
        }
        expect(detail[(y * width + x) * 3 + c] / 64).toBeCloseTo(data[(y * width + x) * 4 + c] - sum / total, 1);
      }
    }
  });

  it("leaves flat areas alone and raises contrast across an edge", () => {
    const data = image(24, 8, (x) => (x < 12 ? [90, 90, 90] : [150, 150, 150]));
    const out = render(data, 24, 8, { sharpening: 1, radius: 1 });
    const row = channel(out, 0).slice(0, 24);
    expect(row[0]).toBe(90);
    expect(row[23]).toBe(150);
    expect(row[11]).toBeLessThan(90);
    expect(row[12]).toBeGreaterThan(150);
  });

  it("does not let see-through pixels darken the edge of a cutout", () => {
    const data = image(16, 8, (x) => (x < 8 ? [200, 120, 60, 255] : [0, 0, 0, 0]));
    const detail = highPass(data, 16, 8, 1);
    for (let x = 0; x < 8; x += 1) expect(Array.from(detail.slice(x * 3, x * 3 + 3))).toEqual([0, 0, 0]);
  });
});

describe("De-AI grain", () => {
  it("gives each tonal range its own amount, with the midpoints in between", () => {
    const sigmas = grainSigmas({ shadows: 3, midtones: 2, highlights: 1 });
    expect(sigmas[0]).toBeCloseTo(3 * 2.55, 4);
    expect((sigmas[127] + sigmas[128]) / 2).toBeCloseTo(2 * 2.55, 4);
    expect(sigmas[255]).toBeCloseTo(2.55, 4);
    expect(sigmas[64]).toBeCloseTo(2.5 * 2.55, 1);
  });

  it("is monochromatic, zero-mean gaussian noise of the requested strength", () => {
    const size = 256;
    const data = image(size, size, () => [120, 128, 136]);
    const out = render(data, size, size, { shadows: 3, midtones: 3, highlights: 3 });
    const offsets = [0, 1, 2].map((c) => Array.from(channel(out, c), (v) => v - [120, 128, 136][c]));
    expect(offsets[1]).toEqual(offsets[0]);
    expect(offsets[2]).toEqual(offsets[0]);
    const { mean, sd } = stats(offsets[0]);
    expect(Math.abs(mean)).toBeLessThan(0.15);
    expect(sd).toBeGreaterThan(7.65 * 0.98);
    expect(sd).toBeLessThan(7.65 * 1.02);
    const within = offsets[0].filter((v) => Math.abs(v) <= 7).length / offsets[0].length;
    expect(within).toBeGreaterThan(0.65);
    expect(within).toBeLessThan(0.7);
  });

  it("repeats for the same seed and differs for another", () => {
    const data = image(16, 16, () => [100, 100, 100]);
    const grain = { shadows: 3, midtones: 2, highlights: 1 };
    expect(render(data, 16, 16, grain, 7)).toEqual(render(data, 16, 16, grain, 7));
    expect(render(data, 16, 16, grain, 8)).not.toEqual(render(data, 16, 16, grain, 7));
  });
});

describe("De-AI color presets", () => {
  const ramp = image(64, 4, (x, y) => [x * 4, 255 - x * 4, y * 60]);

  it("changes nothing with None, or at zero strength", () => {
    expect(render(ramp, 64, 4, {})).toEqual(ramp);
    expect(render(ramp, 64, 4, { preset: "faded", presetStrength: 0 })).toEqual(ramp);
  });

  it("gives every preset its own look", () => {
    const looks = DE_AI_PRESETS.map(({ key }) => render(ramp, 64, 4, { preset: key }).join());
    expect(new Set(looks).size).toBe(DE_AI_PRESETS.length);
  });

  it("makes Black & White gray and blends by strength", () => {
    const full = render(ramp, 64, 4, { preset: "blackWhite" });
    expect(channel(full, 1)).toEqual(channel(full, 0));
    expect(channel(full, 2)).toEqual(channel(full, 0));
    const half = render(ramp, 64, 4, { preset: "blackWhite", presetStrength: 0.5 });
    for (let i = 0; i < half.length; i += 4) expect(Math.abs(half[i] - (ramp[i] + full[i]) / 2)).toBeLessThanOrEqual(0.5);
  });
});

it("paints visible pixels opaque and leaves empty ones empty, for source-atop compositing", () => {
  const data = image(3, 1, (x) => [80, 80, 80, [0, 90, 255][x]]);
  expect(Array.from(channel(render(data, 3, 1, { preset: "faded" }), 3))).toEqual([0, 255, 255]);
});
