import { modelsApi } from "../api/modelsResources.js";
import React, { useState } from "react";

import { mossComponentState } from "../mossImage.js";
import { MossTensorControls } from "./MossTensorControls.jsx";
import { GeneratedOptionControl, GeneratedOptionDisclosure } from "../optionPanels/GeneratedOptionControl.jsx";
import {
  createMossTensorRenderer,
  createStructuredRendererRegistry,
} from "../optionPanels/structuredRenderers.jsx";

const MOSS_EDIT_RENDERERS = /*#__PURE__*/ createStructuredRendererRegistry({
  mossTensor: createMossTensorRenderer(MossTensorControls),
});
const MAX_EDGE_SPEC = { id: "advanced.mossImageEdit.reference_max_edge", ui: { label: "Reference maximum edge", renderer: "number", min: 16, max: 4096, step: 1 } };
const KV_CACHE_SPEC = { id: "advanced.mossImageEdit.use_kv_cache", ui: { label: "Cache reference K/V", renderer: "checkbox" } };
const NEG_PROMPT_SPEC = { id: "mossEdit.negativePrompt", ui: { label: "Negative prompt", renderer: "textarea" } };
const TENSOR_SPEC = { id: "advanced.mossImageAdvanced", ui: { label: "Optional tensor inputs", renderer: "mossTensor" } };
const GEN_FIELDS = [
  ["width", "Output width", 16, 4096, 16],
  ["height", "Output height", 16, 4096, 16],
  ["steps", "Steps", 1, undefined, 1],
  ["guidanceScale", "Guidance", 0, undefined, "any"],
  ["schedulerShift", "Schedule shift", 0, undefined, "any"],
  ["training_shift", "Training shift", 0, undefined, "any"],
  ["max_sequence_length", "Context limit", 1, 4096, 1],
];

// The exact conditional edit package is managed independently of generic LoRAs and DMD.
export function MossImageEditControls({ model, token, jobs = [], options, onChange, generation, onGenerationChange, advanced, onAdvancedChange, assets, importAsset, promptBatch, onPromptBatchChange, sharedGuidance = false }) {
  const [download, setDownload] = useState({ busy: false, error: "", jobs: [] });
  const [acknowledged, setAcknowledged] = useState(false);
  const state = mossComponentState(model, null, "edit_image");
  const pending = download.jobs.map((queued) => jobs.find((job) => job.id === queued.id) ?? queued);
  const failed = pending.find((job) => job.status === "failed" || job.status === "canceled");
  async function install() {
    setDownload({ busy: true, error: "", jobs: [] });
    try {
      const result = await modelsApi.mossImageEditDownload(model.id, token, {
        method: "POST", body: JSON.stringify({ licenseAcknowledged: acknowledged }),
      });
      setDownload({ busy: false, error: "", jobs: result.jobs ?? [] });
    } catch (error) {
      setDownload({ busy: false, error: error.message, jobs: [] });
    }
  }
  return <div className="moss-edit-controls">
    {!state.ready ? <p className="field-hint">Exact adapter: chinoll/Moss-Image-Edit. Weight license: unspecified; base-model and code licenses do not establish adapter terms.</p> : null}
    <p className="field-hint" role="status">Edit adapter: {state.ready ? "installed" : download.busy ? "queueing" : state.state}.
      {pending.map((job) => ` ${job.status}${Number.isFinite(job.progress) ? ` ${Math.round(job.progress * 100)}%` : ""}`).join(";")}</p>
    {!state.ready ? <>
      <label><input type="checkbox" checked={acknowledged} onChange={(event) => setAcknowledged(event.target.checked)} />I acknowledge the adapter source and unspecified weight license.</label>
      <button type="button" disabled={!acknowledged || download.busy || state.state === "blocked" || pending.some((job) => !["failed", "canceled", "completed"].includes(job.status))} onClick={install}>Install MOSS edit adapter</button>
    </> : null}
    {download.error || failed ? <p role="alert">{download.error || failed.error || "Edit adapter installation failed. Repair or retry the package before editing."}</p> : null}
    {state.state === "incomplete" || state.state === "blocked" ? <p role="alert">The pinned edit package is incomplete, corrupt, or blocked. Repair it in Models before editing.</p> : null}
    <GeneratedOptionDisclosure className="moss-edit-advanced" summary="Advanced (optional)">
      {state.ready ? <p className="field-hint">Exact adapter: chinoll/Moss-Image-Edit. Weight license: unspecified; base-model and code licenses do not establish adapter terms.</p> : null}
      <p>Normal editing only needs reference images and a prompt. Tensor files and the settings below are optional.</p>
      <GeneratedOptionControl spec={MAX_EDGE_SPEC} binding={{ parse: Number, value: options.reference_max_edge, onChange: (v) => onChange({ ...options, reference_max_edge: v }) }} />
      <GeneratedOptionControl spec={KV_CACHE_SPEC} binding={{ className: "", value: options.use_kv_cache, onChange: (v) => onChange({ ...options, use_kv_cache: v }) }} />
      {generation ? <>
        {GEN_FIELDS.filter(([key]) => !(sharedGuidance && key === "guidanceScale")).map(([key, label, min, max, step]) => (
          <GeneratedOptionControl
            key={key}
            spec={{ id: `mossEdit.${key}`, ui: { label, renderer: "number", min, max, step } }}
            binding={{ parse: Number, value: generation[key] ?? (key === "training_shift" ? 1 : ""), onChange: (v) => onGenerationChange({ ...generation, [key]: v }) }}
          />
        ))}
        <GeneratedOptionControl spec={NEG_PROMPT_SPEC} binding={{ ariaLabel: "Negative prompt", value: generation.negativePrompt, onChange: (v) => onGenerationChange({ ...generation, negativePrompt: v }) }} />
      </> : null}
      {onAdvancedChange ? (
        <GeneratedOptionControl
          customRenderers={MOSS_EDIT_RENDERERS}
          spec={TENSOR_SPEC}
          binding={{ assets, importAsset, onChange: onAdvancedChange, onPromptBatchChange, promptBatch, value: advanced }}
        />
      ) : null}
      <p>References retain their aspect ratios and are resized without crop, aligned to 16 pixels. Their order and repeated slots are preserved.</p>
    </GeneratedOptionDisclosure>
  </div>;
}
