import { isMossImage, mossEditDefaults, MOSS_EDIT_SAMPLER, MOSS_EDIT_SCHEDULER } from "../../mossImage.js";
import { useEffect } from "react";

// Extracted from ImageStudio along its existing concern boundary.
export function useMossImageTransition({
  model,
  selectedModel,
  mossEditTransition,
  mossEdit,
  mossImage,
  resolution,
  stepsOverride,
  guidanceOverride,
  schedulerShift,
  negativePrompt,
  widthOverride,
  heightOverride,
  setResolution,
  setStepsOverride,
  setGuidanceOverride,
  setSchedulerShift,
  setWidthOverride,
  setHeightOverride,
  setMossImageEdit,
  setMossImage,
  setNegativePrompt,
  sampler,
  scheduler,
  mossOrdinarySampling,
  setSampler = () => {},
  setScheduler = () => {},
  setMossOrdinarySampling = () => {},
  mossDmdSteps,
  mossAccelGuidance,
  mossAccelShift,
  setMossDmdSteps = () => {},
  setMossAccelGuidance = () => {},
  setMossAccelShift = () => {}
}) {
  useEffect(() => {
    const transition = mossEditTransition.current;
    if (transition.active === mossEdit) return;
    transition.active = mossEdit;
    if (transition.replay) { transition.replay = false; return; }
    if (mossEdit) {
      transition.ordinary = { mossImage, resolution, stepsOverride, guidanceOverride, schedulerShift, negativePrompt, widthOverride, heightOverride, sampler, scheduler, mossOrdinarySampling, mossDmdSteps, mossAccelGuidance, mossAccelShift };
      // The edit author's settings start every edit. They are defaults: acceleration, sampler,
      // schedule, skipped layers and SLG all stay adjustable.
      setResolution("512x512"); setStepsOverride(30); setGuidanceOverride(4); setSchedulerShift(5);
      setWidthOverride(""); setHeightOverride("");
      setSampler(MOSS_EDIT_SAMPLER); setScheduler(MOSS_EDIT_SCHEDULER); setMossOrdinarySampling(null);
      setMossImage((current) => ({ ...current, acceleration: "off", uncond_skip_layers: [], slg: null }));
      // An accelerated edit starts from its LoRA's own steps, CFG and shift; leaving Edit restores the
      // text-to-image accelerated settings rather than keeping the edit's.
      setMossDmdSteps(8); setMossAccelGuidance(""); setMossAccelShift(null);
      setMossImageEdit(mossEditDefaults());
    } else if (transition.ordinary && isMossImage(selectedModel ?? model)) {
      const ordinary = transition.ordinary;
      setMossImage(ordinary.mossImage); setResolution(ordinary.resolution);
      setStepsOverride(ordinary.stepsOverride); setGuidanceOverride(ordinary.guidanceOverride);
      setSchedulerShift(ordinary.schedulerShift); setNegativePrompt(ordinary.negativePrompt);
      setWidthOverride(ordinary.widthOverride); setHeightOverride(ordinary.heightOverride);
      if (ordinary.sampler !== undefined) setSampler(ordinary.sampler);
      if (ordinary.scheduler !== undefined) setScheduler(ordinary.scheduler);
      setMossOrdinarySampling(ordinary.mossOrdinarySampling ?? null);
      if (ordinary.mossDmdSteps !== undefined) setMossDmdSteps(ordinary.mossDmdSteps);
      if (ordinary.mossAccelGuidance !== undefined) setMossAccelGuidance(ordinary.mossAccelGuidance);
      if (ordinary.mossAccelShift !== undefined) setMossAccelShift(ordinary.mossAccelShift);
      transition.ordinary = null;
    }
    // Only mode-boundary transitions seed or restore defaults. Editing knobs never resets them.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mossEdit]);
}
