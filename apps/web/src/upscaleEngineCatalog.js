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

// Whether an engine key names an upscaler SceneWorks still ships. A saved selection that fails this
// (the retired `aura-sr`) is preserved as recorded — never swapped for another engine — and the
// generation stays blocked until the user picks a supported engine.
export function isOfferedUpscaleEngine(engineKey) {
  return UPSCALE_ENGINES.some((entry) => entry.key === engineKey);
}

export function upscaleFactorsForEngine(engineKey) {
  const found = UPSCALE_ENGINES.find((entry) => entry.key === engineKey);
  return found ? found.factors : [2, 4];
}

export function upscaleEngineHasSoftness(engineKey) {
  return Boolean(UPSCALE_ENGINES.find((entry) => entry.key === engineKey)?.softness);
}

// Whether an engine is a scale-sized restoration engine (Iris, sc-25683) rather than a 2×/4× factor
// upscaler.
export function upscaleEngineIsRestoration(engineKey) {
  return Boolean(UPSCALE_ENGINES.find((entry) => entry.key === engineKey)?.restoration);
}
