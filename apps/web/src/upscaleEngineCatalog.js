// Upscale engines + their valid factors (sc-2433). Real-ESRGAN 2x/4x is the cross-platform default
// (`ort`: CoreML on Mac / CUDA off-Mac, sc-3489 / sc-5499); SeedVR2 2x/4x is the one-step diffusion
// upscaler (native MLX on Mac / candle off-Mac, epic 4811 / sc-5928 / sc-5160) and exposes a
// detail/softness control (`softness: true`). AuraSR is retired (SW-7541): a stale saved `aura-sr`
// selection is no longer an entry here, so `isOfferedUpscaleEngine` reports it unavailable and the
// studios keep it visible as an unavailable choice until the user picks a supported engine.
//
// `iris` (sc-25683) is the Iris-3B restoration transform. It is NOT sized by `factors`: it takes any
// positive `scale` (default 4×; 1× restores without resizing) plus input sizing and colour fix, and
// its preview comes from the engine planner (see irisRestore.js). `factors: [4]` only keeps the
// shared factor state defined while it is selected; no surface renders factors for a `restoration`
// engine. It is offered only where a native lane exists AND its own task entry is installed.
export const DEFAULT_UPSCALE_CREATIVITY = 4;

export const UPSCALE_ENGINES = [
  { key: "real-esrgan", label: "Real-ESRGAN", factors: [2, 4] },
  { key: "seedvr2", label: "SeedVR2", factors: [2, 4], softness: true },
  { key: "kandinsky-imagesr", label: "Kandinsky ImageSR 2.0", factors: [2, 4], creativity: true },
  { key: "iris", label: "Iris restore", factors: [4], restoration: true },
];

// Spellings of a shipped engine that older recipes recorded and the worker still accepts
// (`upscale_jobs.rs` / `image_jobs.rs` canonicalize `realesrgan` and `real_esrgan` to `real-esrgan`).
const UPSCALE_ENGINE_ALIASES = { realesrgan: "real-esrgan", real_esrgan: "real-esrgan" };

// The catalog key an engine spelling names, case- and whitespace-insensitive like the worker.
// An unknown spelling (including the retired `aura-sr`) is returned as recorded.
export function canonicalUpscaleEngineKey(engineKey) {
  if (typeof engineKey !== "string") return engineKey;
  const normalized = engineKey.trim().toLowerCase();
  return UPSCALE_ENGINE_ALIASES[normalized] ?? normalized;
}

function upscaleEngineEntry(engineKey) {
  const key = canonicalUpscaleEngineKey(engineKey);
  return UPSCALE_ENGINES.find((entry) => entry.key === key);
}

// Whether an engine key names an upscaler SceneWorks still ships, under any spelling the worker
// accepts. A saved selection that fails this (the retired `aura-sr`) is preserved as recorded —
// never swapped for another engine — and the generation stays blocked until the user picks a
// supported engine.
export function isOfferedUpscaleEngine(engineKey) {
  return Boolean(upscaleEngineEntry(engineKey));
}

export function upscaleFactorsForEngine(engineKey) {
  const found = upscaleEngineEntry(engineKey);
  return found ? found.factors : [2, 4];
}

export function upscaleEngineHasSoftness(engineKey) {
  return Boolean(upscaleEngineEntry(engineKey)?.softness);
}

export function upscaleEngineHasCreativity(engineKey) {
  return Boolean(UPSCALE_ENGINES.find((entry) => entry.key === engineKey)?.creativity);
}

// Whether an engine is a scale-sized restoration engine (Iris, sc-25683) rather than a 2×/4× factor
// upscaler.
export function upscaleEngineIsRestoration(engineKey) {
  return Boolean(upscaleEngineEntry(engineKey)?.restoration);
}

const KANDINSKY_KEYS = ["oneStepT", "overlap", "tileBatchSize", "tileSize"];

// Extract optional advanced Kandinsky ImageSR controls carried on a recipe or saved settings.
export function kandinskyControlsFromRecord(rec) {
  if (!rec || typeof rec !== "object") return null;
  const out = {};
  for (const k of KANDINSKY_KEYS) {
    const v = rec[k];
    if (typeof v !== "number" || !Number.isFinite(v)) continue;
    if ((k === "tileBatchSize" || k === "tileSize") && (!Number.isInteger(v) || v < 1)) continue;
    out[k] = v;
  }
  return Object.keys(out).length ? out : null;
}

// Build Kandinsky ImageSR upscale fields, keeping `creativity` and `oneStepT` mutually exclusive.
export function kandinskyRequestControls(creativity, extras) {
  const k = kandinskyControlsFromRecord(extras);
  return k?.oneStepT != null ? k : { ...(typeof creativity === "number" ? { creativity } : {}), ...k };
}
