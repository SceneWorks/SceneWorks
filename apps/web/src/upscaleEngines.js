// Single source of truth for the upscale-engine table + its stale-selection
// fallback (sc-8853). The table lived twice — here-adjacent in imageJobs.js
// (keyed `key`) and copy-pasted into ImageStudio (keyed `id`) — and the
// "gated-out engine falls back to real-esrgan" effect was copy-pasted into
// both ImageStudio and ImageEditor. Unifying here means adding/gating an engine
// is a one-place edit.
//
// The canonical shape keys on `key` (imageJobs.js already exported it that way
// and ImageEditor reads `entry.key`); the former ImageStudio `.id` consumers
// were migrated to `.key`.
//
// This module owns the React hook; imageJobs.js re-exports the pure table +
// helpers so its React/Konva-free contract (and existing importers) are
// unchanged.
import { useEffect } from "react";
import { UPSCALE_ENGINES, isOfferedUpscaleEngine, upscaleFactorsForEngine } from "./upscaleEngineCatalog.js";
import { IRIS_RESTORE_ENGINE, irisRestoreRunnable } from "./irisRestore.js";
import { upscaleEngineBlocked } from "./modelEligibility.js";

export {
  DEFAULT_UPSCALE_CREATIVITY,
  UPSCALE_ENGINES,
  isOfferedUpscaleEngine,
  upscaleFactorsForEngine,
  upscaleEngineHasSoftness,
  upscaleEngineHasCreativity,
  upscaleEngineIsRestoration,
  kandinskyControlsFromRecord,
  kandinskyRequestControls,
} from "./upscaleEngineCatalog.js";

// The guaranteed-available cross-platform upscaler; the fallback target when a
// saved/selected engine is gated out on this platform.
export const DEFAULT_UPSCALE_ENGINE = "real-esrgan";
export const KANDINSKY_IMAGESR_ENGINE = "kandinsky-imagesr";
export const KANDINSKY_IMAGESR_MODEL_ID = "kandinsky_imagesr_2";

export function kandinskyImagesrInstalled(models) {
  return Array.isArray(models) && models.some(
    (entry) => entry?.id === KANDINSKY_IMAGESR_MODEL_ID && entry?.installState === "installed",
  );
}

// The engines offered in the picker on this platform (SeedVR2 is
// platform-intrinsic) — filters the shared table so both studios build the
// dropdown identically.
//
// Iris restoration (sc-25683) and Kandinsky ImageSR 2.0 (SW-7281) run cache-only from their own
// Model Manager entries, so each is offered only once installed (`models` absent ⇒ unknown ⇒ not
// offered). Every other engine is unaffected by `models`.
export function availableUpscaleEngines(macCapabilities, models) {
  return UPSCALE_ENGINES.filter(
    (engine) =>
      !upscaleEngineBlocked(macCapabilities, engine.key) &&
      (engine.key !== IRIS_RESTORE_ENGINE || irisRestoreRunnable(models)) &&
      (engine.key !== KANDINSKY_IMAGESR_ENGINE || kandinskyImagesrInstalled(models)),
  );
}

// A selected Iris or Kandinsky engine whose checkpoint is (now) known to be NOT installed. Only
// judged once the catalog has loaded (a non-empty `models`), so a restored selection is not
// snapped away before the model list arrives.
function irisSelectionUninstalled(engine, models) {
  return engine === IRIS_RESTORE_ENGINE && Array.isArray(models) && models.length > 0 && !irisRestoreRunnable(models);
}

function kandinskySelectionUninstalled(engine, models) {
  return engine === KANDINSKY_IMAGESR_ENGINE && Array.isArray(models) && models.length > 0 && !kandinskyImagesrInstalled(models);
}

// If the currently-selected upscale engine is a shipped engine gated out on this
// platform (SeedVR2 without its lane, an uninstalled Iris or Kandinsky task), snap it back to
// the default engine and clamp the factor to one the default supports — so the
// user never submits a job the native workers refuse. Shared by ImageStudio and
// ImageEditor, which previously each copy-pasted this effect.
//
// A RETIRED engine (`aura-sr`, SW-7541) is deliberately left alone: swapping a
// recipe's recorded engine for a different upscaler would silently change what
// the replay produces. The studio shows it as unavailable and blocks the run
// until the user picks a supported engine.
export function useUpscaleEngineFallback({
  macCapabilities,
  models,
  upscaleEngine,
  setUpscaleEngine,
  upscaleFactor,
  setUpscaleFactor,
}) {
  useEffect(() => {
    if (!isOfferedUpscaleEngine(upscaleEngine)) return;
    if (
      !upscaleEngineBlocked(macCapabilities, upscaleEngine) &&
      !irisSelectionUninstalled(upscaleEngine, models) &&
      !kandinskySelectionUninstalled(upscaleEngine, models)
    ) return;
    setUpscaleEngine(DEFAULT_UPSCALE_ENGINE);
    const factors = upscaleFactorsForEngine(DEFAULT_UPSCALE_ENGINE);
    if (!factors.includes(upscaleFactor)) setUpscaleFactor(factors[0]);
  }, [macCapabilities, models, upscaleEngine, upscaleFactor, setUpscaleEngine, setUpscaleFactor]);
}
