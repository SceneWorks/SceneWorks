// Pixel math for the Image Editor's De-AI tool (SW-7373): high pass sharpening, tonal grain
// and color presets. No React or DOM: it works on flat RGBA buffers, so the preview and the
// applied layer come from the same pass and the math can be unit-tested.
//
// After optional camera effects: high pass blended back with soft light, then
// monochromatic noise, then the preset.
import { IDENTITY_CURVE, buildCurveLut } from "../../colorGrade.js";

// The recipe was tuned on an image of this size. Radius and noise scale from it, so a smaller
// image looks like the full-size result shrunk down.
export const DE_AI_REFERENCE_PIXELS = 3552 * 4704;

const curve = (...points) => points.map(([x, y]) => ({ x, y }));

// Each preset is a saturation change followed by tone curves (per channel, then master).
export const DE_AI_PRESETS = [
  { key: "none", label: "None" },
  {
    key: "naturalFilm",
    label: "Natural Film",
    saturation: -0.1,
    curves: {
      master: curve([0, 8], [64, 60], [128, 130], [192, 198], [255, 248]),
      r: curve([0, 0], [128, 131], [255, 255]),
      b: curve([0, 6], [128, 126], [255, 248]),
    },
  },
  {
    key: "faded",
    label: "Faded",
    saturation: -0.18,
    curves: { master: curve([0, 28], [64, 78], [128, 134], [192, 190], [255, 238]) },
  },
  {
    key: "warmPortrait",
    label: "Warm Portrait",
    saturation: -0.04,
    curves: {
      master: curve([0, 4], [128, 131], [255, 252]),
      r: curve([0, 2], [128, 136], [255, 255]),
      g: curve([0, 0], [128, 129], [255, 252]),
      b: curve([0, 6], [128, 118], [255, 240]),
    },
  },
  {
    key: "coolMuted",
    label: "Cool Muted",
    saturation: -0.25,
    curves: {
      master: curve([0, 6], [64, 62], [128, 126], [192, 192], [255, 250]),
      r: curve([0, 0], [128, 121], [255, 248]),
      g: curve([0, 0], [128, 125], [255, 250]),
      b: curve([0, 10], [128, 134], [255, 255]),
    },
  },
  {
    key: "blackWhite",
    label: "Black & White",
    saturation: -1,
    curves: { master: curve([0, 4], [64, 54], [128, 128], [192, 202], [255, 252]) },
  },
];

// Slider ranges, in the units the settings are stored in. `radius` and the three noise
// amounts are values at the reference size; `resolveDeAi` turns them into this image's.
export const DE_AI_RANGES = {
  sharpening: { min: 0, max: 1, step: 0.01 },
  grain: { min: 0, max: 3, step: 0.05 },
  presetStrength: { min: 0, max: 1, step: 0.01 },
  radius: { min: 0, max: 10, step: 0.1 },
  shadows: { min: 0, max: 10, step: 0.1 },
  midtones: { min: 0, max: 10, step: 0.1 },
  highlights: { min: 0, max: 10, step: 0.1 },
  lensDistortion: { min: -1, max: 1, step: 0.01 },
  chromaticAberration: { min: 0, max: 1, step: 0.01 },
  moire: { min: 0, max: 1, step: 0.01 },
  sensorNoise: { min: 0, max: 1, step: 0.01 },
};

export const DE_AI_DEFAULTS = Object.freeze({
  sharpening: 0.3,
  grain: 1,
  preset: "none",
  presetStrength: 1,
  radius: 2,
  shadows: 3,
  midtones: 2,
  highlights: 1,
  camera: false,
  lensDistortion: 0,
  chromaticAberration: 0,
  moire: 0,
  noiseType: "tonal",
  sensorNoise: 0.4,
});

// Stored settings can be missing fields or hold junk; anything unusable takes its default.
export function normalizeDeAiSettings(raw) {
  const settings = { ...DE_AI_DEFAULTS };
  for (const [key, { min, max }] of Object.entries(DE_AI_RANGES)) {
    const value = raw?.[key];
    if (typeof value === "number" && Number.isFinite(value)) settings[key] = Math.min(max, Math.max(min, value));
  }
  if (DE_AI_PRESETS.some(({ key }) => key === raw?.preset)) settings.preset = raw.preset;
  settings.camera = raw?.camera === true;
  settings.noiseType = raw?.noiseType === "sensor" ? "sensor" : "tonal";
  return settings;
}

export function deAiScale(width, height) {
  return Math.sqrt((width * height) / DE_AI_REFERENCE_PIXELS);
}

// The values actually used on a width×height image: radius in pixels, noise in percent.
export function resolveDeAi(settings, width, height) {
  const scale = deAiScale(width, height);
  const sensor = settings.camera && settings.noiseType === "sensor";
  const noise = sensor ? 0 : scale * settings.grain;
  return {
    sharpening: settings.sharpening,
    radius: settings.radius * scale,
    shadows: settings.shadows * noise,
    midtones: settings.midtones * noise,
    highlights: settings.highlights * noise,
    preset: settings.preset,
    presetStrength: settings.presetStrength,
    ...(settings.camera ? {
      lensDistortion: settings.lensDistortion,
      chromaticAberration: settings.chromaticAberration,
      moire: settings.moire,
      ...(sensor ? { sensorNoise: settings.sensorNoise } : null),
    } : null),
  };
}

export const sharpens = ({ sharpening, radius }) => sharpening > 0 && radius > 0;
const addsGrain = ({ shadows, midtones, highlights }) => shadows > 0 || midtones > 0 || highlights > 0;
const grades = ({ preset, presetStrength }) => preset !== "none" && presetStrength > 0;

export const changesLens = ({ lensDistortion, chromaticAberration }) =>
  Boolean(lensDistortion || chromaticAberration);

export const changesSensor = ({ moire, sensorNoise }) => Boolean(moire || sensorNoise);

export const isIdentityDeAi = (resolved) =>
  !changesLens(resolved) && !changesSensor(resolved) && !sharpens(resolved) && !addsGrain(resolved) && !grades(resolved);

// Photoshop's soft light. The canvas "soft-light" mode uses a different curve for dark
// tones (W3C), so it cannot stand in for this. Both inputs are 0..1.
export function softLight(base, blend) {
  return blend <= 0.5
    ? 2 * base * blend + base * base * (1 - 2 * blend)
    : 2 * base * (1 - blend) + Math.sqrt(base) * (2 * blend - 1);
}

// ── High pass ───────────────────────────────────────────────────────────────
// `image − gaussian blur`, per channel, in 1/64ths of a level (±255·64 fits an Int16). The
// blur runs a row at a time over a ring of horizontally blurred rows, so it never holds a
// full-size float copy of the image. Partly transparent images blur alpha-weighted, which
// keeps the color of see-through pixels out of the visible edge.
//
// A generator that yields after every row, so the caller can spread the work over frames.
const DETAIL_SCALE = 64;

export function* highPassRows(src, width, height, radius, detail, opaque) {
  const reach = Math.max(1, Math.ceil(radius * 3));
  const taps = reach * 2 + 1;
  const kernel = new Float32Array(taps);
  let total = 0;
  for (let i = -reach; i <= reach; i += 1) total += kernel[i + reach] = Math.exp((-i * i) / (2 * radius * radius));
  for (let i = 0; i < taps; i += 1) kernel[i] /= total;

  const channels = opaque ? 3 : 4;
  const stride = width * channels;
  const ring = Array.from({ length: taps }, () => new Float32Array(stride));
  const line = new Float32Array((width + reach * 2) * channels);
  const sum = new Float32Array(stride);

  const blurRow = (y) => {
    for (let x = -reach; x < width + reach; x += 1) {
      const from = (y * width + Math.min(width - 1, Math.max(0, x))) * 4;
      const to = (x + reach) * channels;
      const weight = opaque ? 1 : src[from + 3] / 255;
      line[to] = src[from] * weight;
      line[to + 1] = src[from + 1] * weight;
      line[to + 2] = src[from + 2] * weight;
      if (!opaque) line[to + 3] = weight;
    }
    const row = ring[y % taps];
    row.fill(0);
    for (let t = 0; t < taps; t += 1) {
      const k = kernel[t];
      const offset = t * channels;
      for (let i = 0; i < stride; i += 1) row[i] += k * line[i + offset];
    }
  };

  let ready = -1; // last row blurred horizontally
  for (let y = 0; y < height; y += 1) {
    const last = Math.min(height - 1, y + reach);
    while (ready < last) blurRow((ready += 1));
    sum.fill(0);
    for (let t = -reach; t <= reach; t += 1) {
      const row = ring[Math.min(height - 1, Math.max(0, y + t)) % taps];
      const k = kernel[t + reach];
      for (let i = 0; i < stride; i += 1) sum[i] += k * row[i];
    }
    for (let x = 0; x < width; x += 1) {
      const from = (y * width + x) * 4;
      const to = (y * width + x) * 3;
      const at = x * channels;
      // A pixel with no alpha is never shown, so its detail does not matter.
      const weight = opaque ? 1 : sum[at + 3] || 1;
      for (let c = 0; c < 3; c += 1) detail[to + c] = Math.round((src[from + c] - sum[at + c] / weight) * DETAIL_SCALE);
    }
    yield;
  }
}

// ── Grain ───────────────────────────────────────────────────────────────────
// Standard normal quantiles, so one random 16-bit index gives one Gaussian sample
// (Acklam's approximation of the inverse normal CDF).
let gaussianTable = null;
export function gaussianSamples() {
  if (gaussianTable) return gaussianTable;
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const poly = (coefficients, x) => coefficients.reduce((value, k) => value * x + k, 0);
  const tail = (p) => {
    const q = Math.sqrt(-2 * Math.log(p));
    return poly(c, q) / (poly(d, q) * q + 1);
  };
  const size = 65536;
  gaussianTable = new Float32Array(size);
  for (let i = 0; i < size; i += 1) {
    const p = (i + 0.5) / size;
    if (p < 0.02425) gaussianTable[i] = tail(p);
    else if (p > 1 - 0.02425) gaussianTable[i] = -tail(1 - p);
    else {
      const q = p - 0.5;
      const r = q * q;
      gaussianTable[i] = (poly(a, r) * q) / (poly(b, r) * r + 1);
    }
  }
  return gaussianTable;
}

export function randomUint32(seed) {
  let state = seed | 0;
  return () => {
    // Mulberry32. Addition wraps to 32 bits before mixing.
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  };
}

// How many levels (of 255) one percent of Photoshop's Gaussian "Add Noise" spreads, as a
// standard deviation. Photoshop does not document this; SW-7374 checks it against a real pair.
const NOISE_LEVELS_PER_PERCENT = 2.55;

// Noise standard deviation, in levels, for each luma: the shadow amount at black, the midtone
// amount at middle gray and the highlight amount at white, with a straight line between them.
export function grainSigmas({ shadows, midtones, highlights }) {
  const sigmas = new Float32Array(256);
  for (let v = 0; v < 256; v += 1) {
    const t = v / 127.5;
    const percent = t <= 1 ? shadows + (midtones - shadows) * t : midtones + (highlights - midtones) * (t - 1);
    sigmas[v] = percent * NOISE_LEVELS_PER_PERCENT;
  }
  return sigmas;
}

const clamp255 = (value) => (value < 0 ? 0 : value > 255 ? 255 : value);

// ── The full pass ───────────────────────────────────────────────────────────
// Writes the finished pixels to `out`. `detail` is highPassRows' output, and is only read
// when the settings sharpen. The same inputs and `seed` always give the same pixels.
//
// The original recipe uses source-atop to take alpha from the layers below.
// Lens output carries its own transformed alpha for normal compositing.
export function* deAiRows(src, width, height, resolved, { detail, seed, out, preserveAlpha = false }) {
  const sharpen = sharpens(resolved);
  const grain = addsGrain(resolved);
  const grade = grades(resolved);
  const { sharpening, presetStrength } = resolved;
  const sigmas = grain ? grainSigmas(resolved) : null;
  const samples = grain ? gaussianSamples() : null;
  const random = grain ? randomUint32(seed) : null;

  let saturation = 1;
  let luts = null;
  if (grade) {
    const preset = DE_AI_PRESETS.find(({ key }) => key === resolved.preset);
    saturation = 1 + preset.saturation;
    const master = buildCurveLut(preset.curves.master ?? IDENTITY_CURVE);
    luts = ["r", "g", "b"].map((c) => buildCurveLut(preset.curves[c] ?? IDENTITY_CURVE).map((v) => master[v]));
  }

  const blend = (value, delta) => {
    const base = value / 255;
    const high = Math.min(1, Math.max(0, 0.5 + delta / (DETAIL_SCALE * 255)));
    return value + sharpening * (softLight(base, high) - base) * 255;
  };
  const tone = (value, luma, lut) => {
    const graded = lut[Math.round(clamp255(luma + saturation * (value - luma)))];
    return value + presetStrength * (graded - value);
  };

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const p = y * width + x;
      const i = p * 4;
      if (preserveAlpha && !src[i + 3]) {
        out[i] = out[i + 1] = out[i + 2] = out[i + 3] = 0;
        continue;
      }
      let r = src[i];
      let g = src[i + 1];
      let b = src[i + 2];

      if (sharpen) {
        const d = p * 3;
        r = blend(r, detail[d]);
        g = blend(g, detail[d + 1]);
        b = blend(b, detail[d + 2]);
      }

      if (grain) {
        const luma = Math.round(clamp255(0.299 * r + 0.587 * g + 0.114 * b));
        const noise = samples[random() >>> 16] * sigmas[luma];
        r += noise;
        g += noise;
        b += noise;
      }

      if (grade) {
        r = clamp255(r);
        g = clamp255(g);
        b = clamp255(b);
        const luma = 0.299 * r + 0.587 * g + 0.114 * b;
        r = tone(r, luma, luts[0]);
        g = tone(g, luma, luts[1]);
        b = tone(b, luma, luts[2]);
      }

      // `out` is a Uint8ClampedArray: it rounds and clamps.
      out[i] = r;
      out[i + 1] = g;
      out[i + 2] = b;
      out[i + 3] = preserveAlpha ? src[i + 3] : src[i + 3] ? 255 : 0;
    }
    yield;
  }
}

export function isEmpty(data) {
  for (let i = 3; i < data.length; i += 4) if (data[i]) return false;
  return true;
}

export function isOpaque(data) {
  for (let i = 3; i < data.length; i += 4) if (data[i] !== 255) return false;
  return true;
}
