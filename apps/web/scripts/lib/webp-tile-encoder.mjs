// WebP tile encoder for the dev-time image generators (SW-7481).
//
// One code path on every host: the rendered PNG is decoded, resized and encoded as WebP by the
// WebAssembly builds of libpng, the squoosh resizer and libwebp (@jsquash/png, @jsquash/resize,
// @jsquash/webp, all apps/web devDependencies). No host tool (cwebp, sips, ffmpeg) and no native
// addon is involved, so the dev Mac, nax-macos-2 and a Windows CUDA host encode identically.
// Nothing under src/ imports this module, so the codecs never enter the shipped bundle.
//
// The packages' default loaders fetch their .wasm by URL, which Node's fetch cannot do for file:
// URLs, so each codec is handed its compiled module read from disk.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);

export const ENCODER_NAME = "@jsquash/webp";
// cwebp's slowest, smallest method; tiles are encoded once, so the extra time is worth it.
export const WEBP_METHOD = 6;

async function compile(specifier) {
  return WebAssembly.compile(readFileSync(require.resolve(specifier)));
}

/**
 * Load the codecs. Resolves to `{ name, version, encodePng, encodeRgba, encodePngWithMaster }` or
 * rejects with one clear error naming the package that failed, so a caller can stop before
 * rendering anything. `encodePng(pngBytes, { tile, quality })` and
 * `encodeRgba({ data, width, height }, { tile, quality })` both return the WebP bytes of a
 * `tile`×`tile` image; `encodePngWithMaster` returns `{ webp, master }`, master being the same
 * resized pixels as a lossless PNG.
 */
export async function loadTileEncoder() {
  let step = ENCODER_NAME;
  try {
    const webp = await import("@jsquash/webp/encode.js");
    // init() picks the SIMD glue whenever the runtime supports wasm SIMD (every Node this repo
    // supports), so it gets the SIMD build.
    await webp.init(await compile("@jsquash/webp/codec/enc/webp_enc_simd.wasm"));
    step = "@jsquash/png";
    const png = await import("@jsquash/png/decode.js");
    const pngModule = await compile("@jsquash/png/codec/pkg/squoosh_png_bg.wasm");
    await png.init(pngModule);
    const pngEncoder = await import("@jsquash/png/encode.js");
    await pngEncoder.init(pngModule);
    step = "@jsquash/resize";
    const resizer = await import("@jsquash/resize/lib/resize/pkg/squoosh_resize.js");
    await resizer.default(await compile("@jsquash/resize/lib/resize/pkg/squoosh_resize_bg.wasm"));
    const { version } = require("@jsquash/webp/package.json");

    const resizeTo = (image, tile) => {
      if (image.width === tile && image.height === tile) return image;
      // lanczos3 (index 3), premultiplied alpha, linear-light: @jsquash/resize's defaults.
      const data = resizer.resize(new Uint8Array(image.data.buffer, image.data.byteOffset, image.data.byteLength), image.width, image.height, tile, tile, 3, true, true);
      return { data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength), width: tile, height: tile };
    };
    const encodeRgba = async (image, { tile, quality }) =>
      new Uint8Array(await webp.default(resizeTo(image, tile), { quality, method: WEBP_METHOD }));
    const encodePng = async (pngBytes, options) => encodeRgba(await png.decode(pngBytes), options);
    // The tile plus its master: the same resized pixels as a lossless PNG, so a later change of
    // codec or quality can re-encode from them instead of from the lossy tile (SW-7482).
    const encodePngWithMaster = async (pngBytes, { tile, quality }) => {
      const pixels = resizeTo(await png.decode(pngBytes), tile);
      const [tileBytes, master] = await Promise.all([
        webp.default(pixels, { quality, method: WEBP_METHOD }),
        pngEncoder.default(pixels),
      ]);
      return { webp: new Uint8Array(tileBytes), master: new Uint8Array(master) };
    };
    return { name: ENCODER_NAME, version, encodePng, encodeRgba, encodePngWithMaster };
  } catch (error) {
    throw new Error(
      `The WebP tile encoder could not load (${step}: ${error.message}). Run \`npm ci\` in apps/web; the codecs are WebAssembly devDependencies and need no host tool.`,
      { cause: error },
    );
  }
}

/** Width and height of a WebP file from its RIFF header, or null when the bytes are not WebP. */
export function webpSize(bytes) {
  const buf = Buffer.from(bytes.buffer ?? bytes, bytes.byteOffset ?? 0, bytes.byteLength ?? bytes.length);
  if (buf.length < 30 || buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WEBP") return null;
  const chunk = buf.toString("ascii", 12, 16);
  if (chunk === "VP8X") return { width: 1 + buf.readUIntLE(24, 3), height: 1 + buf.readUIntLE(27, 3) };
  if (chunk === "VP8L") {
    const bits = buf.readUInt32LE(21);
    return { width: 1 + (bits & 0x3fff), height: 1 + ((bits >> 14) & 0x3fff) };
  }
  if (chunk === "VP8 ") return { width: buf.readUInt16LE(26) & 0x3fff, height: buf.readUInt16LE(28) & 0x3fff };
  return null;
}
