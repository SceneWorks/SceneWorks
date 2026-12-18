import { useCallback, useEffect, useState } from "react";
import { availableUpscaleEngines as upscaleEnginesForPlatform, isOfferedUpscaleEngine, kandinskyControlsFromRecord, upscaleEngineIsRestoration, upscaleFactorsForEngine, useUpscaleEngineFallback } from "../../upscaleEngines.js";
import { IRIS_RESTORE_DEFAULTS, irisRestoreControls } from "../../irisRestore.js";

export function useImageFinishState({ saved, macCapabilities, models, usePid, setUsePid }) {
  const [upscaleEnabled, setUpscaleEnabled] = useState(saved.upscaleEnabled ?? false);
  const [upscaleFactor, setUpscaleFactor] = useState(saved.upscaleFactor ?? 2);
  const [upscaleEngine, setUpscaleEngine] = useState(saved.upscaleEngine ?? "real-esrgan");
  // SeedVR2 detail/softness knob (0..1, sc-4815) — only used by the seedvr2 engine.
  const [upscaleSoftness, setUpscaleSoftness] = useState(saved.upscaleSoftness ?? 0);
  // Kandinsky ImageSR calibrated creativity preset (0..=8, default 4, SW-7281) plus optional
  // advanced controls (`oneStepT`, `overlap`, `tileBatchSize`, `tileSize`) preserved on replay.
  const [upscaleCreativity, setUpscaleCreativity] = useState(saved.upscaleCreativity ?? 4);
  const [upscaleKandinsky, setUpscaleKandinsky] = useState(() =>
    kandinskyControlsFromRecord(saved.upscaleKandinsky),
  );
  const handleUpscaleCreativityChange = useCallback((v) => {
    setUpscaleCreativity(v);
    setUpscaleKandinsky((p) => (p?.oneStepT == null ? p : kandinskyControlsFromRecord({ ...p, oneStepT: null })));
  }, []);
  // Iris restoration controls (sc-25683) — only used by the `iris` engine, which is sized by `scale`.
  const [upscaleRestore, setUpscaleRestore] = useState(() =>
    irisRestoreControls(saved.upscaleRestore ?? IRIS_RESTORE_DEFAULTS),
  );
  const [restorePlanStatus, setRestorePlanStatus] = useState({ ready: false, blocked: false, error: null });
  const [hiresFixEnabled, setHiresFixEnabled] = useState(saved.hiresFixEnabled ?? false);
  const [hiresFixSteps, setHiresFixSteps] = useState(saved.hiresFixSteps ?? 0);
  const [hiresFixDenoisingStrength, setHiresFixDenoisingStrength] = useState(
    saved.hiresFixDenoisingStrength ?? 0.7,
  );
  const [hiresFixUpscaleBy, setHiresFixUpscaleBy] = useState(saved.hiresFixUpscaleBy ?? 2);
  const [hiresFixCfgScale, setHiresFixCfgScale] = useState(saved.hiresFixCfgScale ?? "");

  const handleUpscaleEngineChange = useCallback((nextEngine) => {
    setUpscaleEngine(nextEngine);
    const factors = upscaleFactorsForEngine(nextEngine);
    if (!factors.includes(upscaleFactor)) {
      setUpscaleFactor(factors[0]);
    }
  }, [upscaleFactor]);

  // Engines offered in the picker on this platform.
  // Iris restoration (sc-25683) is offered only once its own `iris_3b_restore` task is installed.
  const availableUpscaleEngines = upscaleEnginesForPlatform(macCapabilities, models);
  const irisUpscale = upscaleEnabled && upscaleEngineIsRestoration(upscaleEngine);
  // A saved or replayed engine SceneWorks no longer ships (the retired `aura-sr`, SW-7541) keeps its
  // recorded identity rather than being swapped for another upscaler; the run stays blocked until
  // the user picks a supported engine.
  const retiredUpscaleEngine = upscaleEnabled && !isOfferedUpscaleEngine(upscaleEngine);
  // If a restored/saved shipped engine is gated out on this platform, fall back to the default
  // real-esrgan engine so the user never submits a job the native workers refuse (sc-8853).
  useUpscaleEngineFallback({
    macCapabilities,
    models,
    upscaleEngine,
    setUpscaleEngine,
    upscaleFactor,
    setUpscaleFactor,
  });

  // PiD, post-generation Upscale, and Hires.fix are mutually exclusive super-resolution paths.
  // If restored state carries PiD plus either option, keep the explicit upscale process and drop PiD.
  useEffect(() => {
    if (usePid && (upscaleEnabled || hiresFixEnabled)) {
      setUsePid(false);
    }
    if (upscaleEnabled && hiresFixEnabled) {
      setUpscaleEnabled(false);
    }
  }, [usePid, upscaleEnabled, hiresFixEnabled, setUsePid]);

  return {
    upscaleEnabled,
    setUpscaleEnabled,
    upscaleFactor,
    setUpscaleFactor,
    upscaleEngine,
    setUpscaleEngine,
    upscaleSoftness,
    setUpscaleSoftness,
    upscaleCreativity,
    setUpscaleCreativity,
    upscaleKandinsky,
    setUpscaleKandinsky,
    handleUpscaleCreativityChange,
    upscaleRestore,
    setUpscaleRestore,
    restorePlanStatus,
    setRestorePlanStatus,
    hiresFixEnabled,
    setHiresFixEnabled,
    hiresFixSteps,
    setHiresFixSteps,
    hiresFixDenoisingStrength,
    setHiresFixDenoisingStrength,
    hiresFixUpscaleBy,
    setHiresFixUpscaleBy,
    hiresFixCfgScale,
    setHiresFixCfgScale,
    handleUpscaleEngineChange,
    availableUpscaleEngines,
    irisUpscale,
    retiredUpscaleEngine,
  };
}
