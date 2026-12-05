import { cameraTransferTables } from "./deAiLens.js";
import { gaussianSamples, randomUint32 } from "./deAiMath.js";

// A generic Bayer sensor at unit strength, with signal normalized to full well.
// Shot variance is signal / full well, plus the constant read variance.
export const SENSOR_FULL_WELL = 22000;
export const SENSOR_READ_SIGMA = 0.0018;

export function photositeNoise(signal, strength, bits, normal) {
  const electrons = signal * SENSOR_FULL_WELL;
  const read = normal[bits >>> 16];
  if (electrons >= 32) {
    // At higher counts, approximate the sum of the Poisson and read noise by
    // one Gaussian with their combined variance (Brooks et al., CVPR 2019).
    return strength * read * Math.sqrt(signal / SENSOR_FULL_WELL + SENSOR_READ_SIGMA ** 2);
  }
  // Retain the discrete Poisson distribution in very dark photosites. The
  // lower bits draw the count independently of the Gaussian read sample.
  const u = ((bits & 65535) + 0.5) / 65536;
  let mass = Math.exp(-electrons);
  let cumulative = mass;
  let count = 0;
  while (cumulative < u) {
    count += 1;
    mass *= electrons / count;
    cumulative += mass;
  }
  return strength * ((count - electrons) / SENSOR_FULL_WELL + SENSOR_READ_SIGMA * read);
}

// The separable footprint integrates bilinear samples at x offsets
// (-0.20, +0.38) and y offsets (-0.35, +0.13) in sensor pixels. Its finite
// width models an optical low-pass filter while retaining near-grid detail.
const FOOTPRINT_X = [0.1, 0.71, 0.19];
const FOOTPRINT_Y = [0.175, 0.76, 0.065];
const [LEFT, CENTER, RIGHT] = FOOTPRINT_X;

function opaqueFootprint(src, toLinear, stride, x, y, width, height, channel) {
  const i = y * stride + x * 4 + channel;
  const l = x > 0 ? -4 : 0;
  const r = x + 1 < width ? 4 : 0;
  const u = y > 0 ? i - stride : i;
  const d = y + 1 < height ? i + stride : i;
  return FOOTPRINT_Y[0] * (LEFT * toLinear[src[u + l]] + CENTER * toLinear[src[u]] + RIGHT * toLinear[src[u + r]])
    + FOOTPRINT_Y[1] * (LEFT * toLinear[src[i + l]] + CENTER * toLinear[src[i]] + RIGHT * toLinear[src[i + r]])
    + FOOTPRINT_Y[2] * (LEFT * toLinear[src[d + l]] + CENTER * toLinear[src[d]] + RIGHT * toLinear[src[d + r]]);
}

function alphaFootprint(src, toLinear, stride, x, y, width, height, channel, coverage) {
  let alpha = 0;
  let value = 0;
  let minimum = 255;
  for (let dy = -1; dy <= 1; dy += 1) {
    const row = Math.min(height - 1, Math.max(0, y + dy)) * stride;
    for (let dx = -1; dx <= 1; dx += 1) {
      const i = row + Math.min(width - 1, Math.max(0, x + dx)) * 4;
      const a = src[i + 3];
      const w = a * FOOTPRINT_X[dx + 1] * FOOTPRINT_Y[dy + 1];
      minimum = Math.min(minimum, a);
      alpha += w;
      value += w * toLinear[src[i + channel]];
    }
  }
  coverage[x + 2] = minimum;
  return alpha > 0 ? value / alpha : 0;
}

// Reflect through the center of the outermost photosite to retain CFA parity
// at both image edges. This also defines the stencil for one-pixel dimensions.
function reflect(index, size) {
  if (size === 1) return 0;
  const period = 2 * (size - 1);
  const at = (index % period + period) % period;
  return at < size ? at : period - at;
}

function pad(row, width) {
  row[0] = row[2 + reflect(-2, width)];
  row[1] = row[2 + reflect(-1, width)];
  row[width + 2] = row[2 + reflect(width, width)];
  row[width + 3] = row[2 + reflect(width + 1, width)];
}

// Malvar–He–Cutler 5×5 filters, factored into their common taps. The
// red/blue-at-green kernels transpose with the Bayer orientation.
function demosaic(n2, n1, row, s1, s2, i, redRow, colorSite, rgb) {
  const c = row[i];
  const h1 = row[i - 1] + row[i + 1];
  const v1 = n1[i] + s1[i];
  const h2 = row[i - 2] + row[i + 2];
  const v2 = n2[i] + s2[i];
  const diagonal = n1[i - 1] + n1[i + 1] + s1[i - 1] + s1[i + 1];
  if (colorSite) {
    rgb[redRow ? 0 : 2] = c;
    rgb[1] = (4 * c + 2 * (h1 + v1) - h2 - v2) / 8;
    rgb[redRow ? 2 : 0] = (6 * c + 2 * diagonal - 1.5 * (h2 + v2)) / 8;
  } else {
    rgb[1] = c;
    rgb[redRow ? 0 : 2] = (5 * c + 4 * h1 - diagonal - h2 + 0.5 * v2) / 8;
    rgb[redRow ? 2 : 0] = (5 * c + 4 * v1 - diagonal - v2 + 0.5 * h2) / 8;
  }
}

function stencilCoverage(n2, n1, row, s1, s2, i) {
  // Fade sensor effects near an alpha boundary where missing colors make the
  // signed demosaic taps unreliable. Alpha itself travels with the base pixel.
  return Math.min(
    row[i - 2], row[i - 1], row[i], row[i + 1], row[i + 2], n2[i], s2[i],
    n1[i - 1], n1[i], n1[i + 1], s1[i - 1], s1[i], s1[i + 1],
  ) / 255;
}

// Hold only five raw rows per signal. Keeping clean and noise residuals
// separate exploits the linear demosaic: sensor noise can be added without
// introducing deterministic CFA aliasing when the moiré strength is zero.
export function* bayerRows(src, width, height, settings, { seed, opaque, out }) {
  // A one-pixel-wide axis cannot contain a full Bayer cell. Keep its original
  // colors and apply only the noise residual when the user selects it.
  const moire = width > 1 && height > 1 ? settings.moire ?? 0 : 0;
  const sensorNoise = settings.sensorNoise ?? 0;
  const { toLinear, toSrgb } = cameraTransferTables();
  const stride = width * 4;
  const ring = () => Array.from({ length: 5 }, () => new Float32Array(width + 4));
  const cleanRows = moire ? ring() : null;
  const noiseRows = sensorNoise ? ring() : null;
  const coverageRows = opaque ? null : ring();
  const normal = noiseRows ? gaussianSamples() : null;
  const random = noiseRows ? randomUint32(seed ^ 0x42617965) : null;
  const cleanRgb = new Float64Array(3);
  const noiseRgb = new Float64Array(3);

  const sampleRow = (y) => {
    const clean = cleanRows?.[y % 5];
    const noise = noiseRows?.[y % 5];
    const coverage = coverageRows?.[y % 5];
    const redRow = (y & 1) === 0;
    for (let x = 0; x < width; x += 1) {
      const channel = ((x ^ y) & 1) ? 1 : redRow ? 0 : 2;
      const signal = opaque
        ? opaqueFootprint(src, toLinear, stride, x, y, width, height, channel)
        : alphaFootprint(src, toLinear, stride, x, y, width, height, channel, coverage);
      if (clean) clean[x + 2] = signal;
      if (noise) noise[x + 2] = photositeNoise(signal, sensorNoise, random(), normal);
    }
    if (clean) pad(clean, width);
    if (noise) pad(noise, width);
    if (coverage) pad(coverage, width);
  };

  let sampled = -1;
  for (let y = 0; y < height; y += 1) {
    const last = Math.min(height - 1, y + 2);
    while (sampled < last) {
      sampleRow((sampled += 1));
      yield;
    }
    const n2 = reflect(y - 2, height) % 5;
    const n1 = reflect(y - 1, height) % 5;
    const c = y % 5;
    const s1 = reflect(y + 1, height) % 5;
    const s2 = reflect(y + 2, height) % 5;
    const redRow = (y & 1) === 0;
    for (let x = 0; x < width; x += 1) {
      const offset = y * stride + x * 4;
      const alpha = src[offset + 3];
      out[offset + 3] = alpha;
      if (alpha === 0) {
        out[offset] = out[offset + 1] = out[offset + 2] = 0;
        continue;
      }
      const i = x + 2;
      const coverage = coverageRows
        ? stencilCoverage(coverageRows[n2], coverageRows[n1], coverageRows[c], coverageRows[s1], coverageRows[s2], i)
        : 1;
      const colorSite = ((x ^ y) & 1) === 0;
      if (cleanRows && coverage) demosaic(cleanRows[n2], cleanRows[n1], cleanRows[c], cleanRows[s1], cleanRows[s2], i, redRow, colorSite, cleanRgb);
      if (noiseRows && coverage) demosaic(noiseRows[n2], noiseRows[n1], noiseRows[c], noiseRows[s1], noiseRows[s2], i, redRow, colorSite, noiseRgb);
      for (let ch = 0; ch < 3; ch += 1) {
        const base = toLinear[src[offset + ch]];
        const value = base + coverage * (moire * (cleanRgb[ch] - base) + noiseRgb[ch]);
        out[offset + ch] = toSrgb[Math.round(Math.min(1, Math.max(0, value)) * 65535)];
      }
    }
    yield;
  }
}
