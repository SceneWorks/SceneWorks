import { useConsentRequestOwner } from "../../hooks/useConsentRequestOwner.js";
import { mossAdvancedDefaults } from "../../mossImageAdvanced.js";
import { isMossImage, isMossEdit, mossEditDefaults, mossDefaults, mossAccelerated, mossDmd2, mossEightStep, mossFourStep, mossLegacyDmd } from "../../mossImage.js";
import { mossComponentState } from "../../mossImageComponents.js";
import { useEffect, useRef, useState } from "react";

// Extracted from ImageStudio along its existing concern boundary.
export function useMossImageState({
  model,
  saved,
  mode,
  imageModels,
  activeProject,
  token,
  jobs,
  downloadConditionalComponents
}) {
  const [mossImage, setMossImage] = useState(() => saved.mossImage ?? mossDefaults());

  const [mossImageEdit, setMossImageEdit] = useState(() => saved.mossImageEdit ?? mossEditDefaults());

  const [mossImageAdvanced, setMossImageAdvanced] = useState(() => saved.mossImageAdvanced ?? mossAdvancedDefaults());

  const [mossPromptBatch, setMossPromptBatch] = useState(() => saved.mossPromptBatch ?? []);

  const [mossDmdSteps, setMossDmdSteps] = useState(saved.mossDmdSteps ?? 8);

  // The CFG scale and shift of the 4-step, 8-step and DMD2 modes, kept apart from ordinary sampling's
  // like their step count. Blank uses the mode's own default (CFG 1, the shift it was distilled on);
  // any other value is the user's to try.
  const [mossAccelGuidance, setMossAccelGuidance] = useState(saved.mossAccelGuidance ?? "");
  const [mossAccelShift, setMossAccelShift] = useState(saved.mossAccelShift ?? null);

  // The sampler and scheduler in use before 8-step was selected, put back on leaving it.
  const [mossOrdinarySampling, setMossOrdinarySampling] = useState(saved.mossOrdinarySampling ?? null);

  const [mossDownload, setMossDownload] = useState({ busy: false, error: "", jobs: [] });

  const selectedModel = imageModels.find((item) => item.id === model) ?? model;
  const moss = isMossImage(selectedModel);

  const mossEdit = isMossEdit(selectedModel, mode);

  // Edit runs the 4-step, 8-step and DMD2 LoRAs like text to image does. DMD's fixed step codes have no
  // edit sampler, so an edit never runs them.
  const mossDmd = moss && mossAccelerated(mossImage) && !(mossEdit && mossLegacyDmd(mossImage));

  const mossComponents = moss ? mossComponentState(imageModels.find((item) => item.id === model), mossImage, mode) : { ready: true };

  const mossDownloadScope = `${activeProject?.id ?? ""}/${model}/${mode}/${mossComponents.purpose ?? ""}`;

  const captureMossDownloadOwner = useConsentRequestOwner(token, imageModels, undefined, mossDownloadScope);

  useEffect(() => { setMossDownload({ busy: false, error: "", jobs: [] }); }, [token, mossDownloadScope]);

  useEffect(() => { setMossDownload((current) => current.busy ? { ...current, busy: false } : current); }, [imageModels]);

  const mossDownloadJobs = mossDownload.jobs.map((queued) => jobs.find((job) => job.id === queued.id) ?? queued);

  const mossDownloadProgress = mossDownloadJobs.map((job) => `${job.payload?.files?.join(", ") ?? "component"}: ${job.status ?? "queued"}${Number.isFinite(job.progress) ? ` ${Math.round(job.progress * 100)}%` : ""}`).join("; ");

  const setMossField = (key, value) => {
    if (key === "acceleration" && value !== mossImage.acceleration && value !== "off") {
      // Changing precision or sampling within one distillation keeps its step count.
      const next = { acceleration: value };
      if (![mossEightStep, mossFourStep].some((same) => same(mossImage) && same(next))) {
        setMossDmdSteps(mossFourStep(next) ? 4 : 8);
      } else if (mossLegacyDmd(next)) {
        // The original DMD sampler runs only its trained prefixes (1-8 steps); a longer flow count
        // chosen under the 8-step LoRA comes back to its full eight.
        setMossDmdSteps((steps) => (Number(steps) >= 1 && Number(steps) <= 8 ? steps : 8));
      }
      // DMD2 was distilled on its own shift; a shift chosen for the other LoRAs does not carry over.
      if (mossDmd2(mossImage) !== mossDmd2(next)) setMossAccelShift(null);
    }
    setMossImage((current) => ({ ...current, [key]: value }));
  };

  // Each optional MOSS package downloads by its conditional purpose: the selected acceleration,
  // or the prompt enhancer's output head.
  async function downloadMossComponent(purpose) {
    const ownsRequest = captureMossDownloadOwner(token);
    if (!ownsRequest()) return;
    setMossDownload({ busy: true, error: "", jobs: [] });
    try {
      const result = await downloadConditionalComponents(model, purpose);
      if (!ownsRequest()) return;
      setMossDownload({ busy: false, error: "", jobs: result?.jobs ?? [] });
    } catch (error) {
      if (!ownsRequest()) return;
      setMossDownload({ busy: false, error: error.message, jobs: [] });
    }
  }

  const downloadMossAcceleration = () => downloadMossComponent(mossComponents.purpose);
  const downloadMossEnhancer = () => downloadMossComponent("moss_prompt_enhancer");

  const mossEditTransition = useRef({ active: mossEdit, ordinary: null, replay: false });
  return { mossImage, setMossImage, mossImageEdit, setMossImageEdit, mossImageAdvanced, setMossImageAdvanced, mossPromptBatch, setMossPromptBatch, mossDmdSteps, setMossDmdSteps, mossAccelGuidance, setMossAccelGuidance, mossAccelShift, setMossAccelShift, mossOrdinarySampling, setMossOrdinarySampling, mossDownload, moss, mossEdit, mossDmd, mossComponents, mossDownloadProgress, setMossField, downloadMossAcceleration, downloadMossEnhancer, mossEditTransition };
}
