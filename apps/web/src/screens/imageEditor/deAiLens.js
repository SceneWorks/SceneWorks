import { srgbToLinear } from "./colorKeyMath.js";

let toLinear;
let toSrgb;

export function cameraTransferTables() {
  toLinear ??= Float32Array.from({ length: 256 }, (_, i) => srgbToLinear(i));
  toSrgb ??= Uint8ClampedArray.from({ length: 65536 }, (_, i) => {
    const value = i / 65535;
    return 255 * (value <= 0.0031308 ? 12.92 * value : 1.055 * value ** (1 / 2.4) - 0.055);
  });
  return { toLinear, toSrgb };
}

// Precompute the four offsets and their premultiplied bilinear weights. Canvas
// ImageData stores straight alpha, so interpolating RGB on its own would mix
// invisible pixels into soft edges. The transmitted color stays in linear light
// until after interpolation and unpremultiplication.
function sampleAt(src, maxX, maxY, x, y, sample) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const stride = (maxX + 1) * 4;
  const a = iy * stride + ix * 4;
  const b = a + (ix < maxX ? 4 : 0);
  const c = a + (iy < maxY ? stride : 0);
  const d = c + (b - a);
  const wa = (1 - fx) * (1 - fy) * src[a + 3];
  const wb = fx * (1 - fy) * src[b + 3];
  const wc = (1 - fx) * fy * src[c + 3];
  const wd = fx * fy * src[d + 3];
  sample[0] = a;
  sample[1] = b;
  sample[2] = c;
  sample[3] = d;
  sample[4] = wa;
  sample[5] = wb;
  sample[6] = wc;
  sample[7] = wd;
  return wa + wb + wc + wd;
}

function sampleColor(src, sample, channel, alpha) {
  const linear = toLinear[src[sample[0] + channel]] * sample[4]
    + toLinear[src[sample[1] + channel]] * sample[5]
    + toLinear[src[sample[2] + channel]] * sample[6]
    + toLinear[src[sample[3] + channel]] * sample[7];
  return toSrgb[Math.round((linear / alpha) * 65535)];
}

// Brown–Conrady inverse map, using its first radial coefficient k1. Opposite
// small offsets of k1 for red and blue model wavelength-dependent magnification.
// Radius is normalized to the corner. A single uniform scale fits the most
// outward channel inside the source, preserving full coverage at the same size.
export function* lensRows(src, width, height, { lensDistortion, chromaticAberration }, out) {
  cameraTransferTables();
  const maxX = width - 1;
  const maxY = height - 1;
  const cx = maxX / 2;
  const cy = maxY / 2;
  const inverseRadius2 = 1 / (cx * cx + cy * cy || 1);
  const k = lensDistortion * 0.065;
  const dispersion = chromaticAberration * 0.0012;
  const frameScale = 1 / (1 + Math.max(0, k + dispersion));
  const radialX2 = Float64Array.from({ length: width }, (_, x) => (x - cx) ** 2 * inverseRadius2);
  const sample = new Float64Array(8);
  const sampleChannel = (dx, dy, scale, channel, fallback) => {
    // The clamp handles roundoff at the image border after fitting the frame.
    const x = Math.min(maxX, Math.max(0, cx + dx * scale));
    const y = Math.min(maxY, Math.max(0, cy + dy * scale));
    const alpha = sampleAt(src, maxX, maxY, x, y, sample);
    return alpha > 0 ? sampleColor(src, sample, channel, alpha) : fallback;
  };

  for (let y = 0; y < height; y += 1) {
    const dy = y - cy;
    const radialY2 = dy * dy * inverseRadius2;
    for (let x = 0; x < width; x += 1) {
      const i = (y * width + x) * 4;
      const dx = x - cx;
      const r2 = radialX2[x] + radialY2;
      const scale = (1 + k * r2) * frameScale;
      const sx = Math.min(maxX, Math.max(0, cx + dx * scale));
      const sy = Math.min(maxY, Math.max(0, cy + dy * scale));
      const alpha = sampleAt(src, maxX, maxY, sx, sy, sample);
      out[i + 3] = alpha;
      if (!out[i + 3]) {
        out[i] = out[i + 1] = out[i + 2] = 0;
        continue;
      }
      const red = sampleColor(src, sample, 0, alpha);
      out[i + 1] = sampleColor(src, sample, 1, alpha);
      const blue = sampleColor(src, sample, 2, alpha);
      const offset = dispersion * r2 * frameScale;
      out[i] = offset ? sampleChannel(dx, dy, scale + offset, 0, red) : red;
      out[i + 2] = offset ? sampleChannel(dx, dy, scale - offset, 2, blue) : blue;
    }
    yield;
  }
}
