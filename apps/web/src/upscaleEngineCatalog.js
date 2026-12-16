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
export const UPSCALE_ENGINES = [
  { key: "real-esrgan", label: "Real-ESRGAN", factors: [2, 4] },
  { key: "seedvr2", label: "SeedVR2", factors: [2, 4], softness: true },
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

// Whether an engine is a scale-sized restoration engine (Iris, sc-25683) rather than a 2×/4× factor
// upscaler.
export function upscaleEngineIsRestoration(engineKey) {
  return Boolean(upscaleEngineEntry(engineKey)?.restoration);
}
