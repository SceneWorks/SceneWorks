import React, { useEffect, useState } from "react";
import { useConsentRequestOwner } from "../hooks/useConsentRequestOwner.js";
import { mossFourStep, mossDmd2 } from "../mossImage.js";
import { mossComponentState } from "../mossImageComponents.js";
import { mossAccelerationName } from "../mossEditSampling.js";
import {
  MOSS_DMD2_SCHEDULE_LABEL, mossAccelerationChoice, mossAccelerationChoices, mossAccelerationDeclared,
  mossAccelerationSamplingPatch, mossAccelerationStepPatch, mossPrecisionChoices, mossSamplingModel,
} from "../mossImageStudio.js";
import { nagCapabilityForModel } from "../nagControls.js";
import { GeneratedOptionControl, GeneratedOptionDisclosure } from "../optionPanels/GeneratedOptionControl.jsx";
import { IMAGE_OPTION_REGISTRY } from "../optionPanels/imageSchema.js";
import { supportsPag } from "../pagControls.js";
import {
  SAMPLER_LABELS, SCHEDULER_LABELS, samplerOptionsFromModel, schedulerDefaultFromModel, schedulerOptionsFromModel,
} from "../samplerOptions.js";
import { MossOrdinaryControls } from "../screens/imageStudio/MossOrdinaryControls.jsx";
import { NagControl } from "./NagControl.jsx";
import { PagControl } from "./PagControl.jsx";

const DMD2_SCHEDULER_LABELS = { ...SCHEDULER_LABELS, default: MOSS_DMD2_SCHEDULE_LABEL };
const noDownload = { busy: false, error: "", jobs: [] };

// The sampling and guidance controls Image Studio offers a MOSS edit, for the Image Editor. Steps,
// Guidance and shift stay with the editor's other edit settings. `onChange` takes a state updater.
export function MossEditSamplingControls({ token, model, backend, settings, onChange, pagError, jobs = [], onDownload }) {
  const [download, setDownload] = useState(noDownload);
  const { ready, purpose, state } = mossComponentState(model, settings, "edit_image");
  const scope = `${model?.id}/${purpose}`;
  useEffect(() => { setDownload(noDownload); }, [token, scope]);
  // A late answer for another package, model or session must not touch this one's state.
  const captureOwner = useConsentRequestOwner(token, undefined, undefined, scope);
  const patch = (values) => onChange((current) => ({ ...current, ...values }));
  const draft = (key) => (update) => onChange((current) => ({ ...current, [key]: update(current[key]) }));
  const declared = mossAccelerationDeclared(model, settings.acceleration);
  const selected = mossAccelerationChoice(settings);
  const choices = mossAccelerationChoices(model);
  const samplingModel = mossSamplingModel(model, settings, "edit_image");
  // The value in use stays listed even when the model's own menu leaves it out: it is the edit default.
  const menu = (options, value) => options.includes(value) ? options : [value, ...options];
  const precision = mossPrecisionChoices(model, settings);
  const nagCapability = nagCapabilityForModel(model);
  const queued = download.jobs.map((item) => jobs.find((job) => job.id === item.id) ?? item);
  const failed = queued.find((job) => job.status === "failed" || job.status === "canceled");
  const running = queued.some((job) => !["failed", "canceled", "completed"].includes(job.status));

  const selectAcceleration = (acceleration) => onChange((current) => ({
    ...current,
    ...mossAccelerationStepPatch(current, acceleration),
    ...mossAccelerationSamplingPatch(current, acceleration, schedulerDefaultFromModel(model)),
    acceleration,
  }));
  async function install() {
    const owns = captureOwner(token);
    setDownload({ ...noDownload, busy: true });
    try {
      const result = await onDownload(model.id, purpose);
      if (owns()) setDownload({ ...noDownload, jobs: result?.jobs ?? [] });
    } catch (error) {
      if (owns()) setDownload({ ...noDownload, error: error.message });
    }
  }

  return <div className="moss-edit-controls moss-edit-sampling">
    {choices.length || selected !== "off" ? <GeneratedOptionControl
      spec={IMAGE_OPTION_REGISTRY.require("advanced.mossImage.acceleration")}
      binding={{
        value: selected,
        onChange: selectAcceleration,
        options: [
          { value: "off", label: "Off" },
          ...choices,
          ...(declared || selected === "off" ? [] : [{ value: selected, label: `${mossAccelerationName(settings)} (not available for this model)`, disabled: true }]),
        ],
      }}
    /> : null}
    {precision.length > 1 ? <GeneratedOptionControl
      spec={IMAGE_OPTION_REGISTRY.require("advanced.mossImage.acceleration")}
      binding={{ label: "Acceleration precision", value: settings.acceleration, onChange: selectAcceleration, options: precision }}
    /> : null}
    {mossFourStep(settings) ? <p className="field-hint">Use 4 steps around 1MP, 6 around 1536 wide, or 8 at 2048 square.</p> : null}
    {declared && !ready && purpose !== "moss_image_edit" ? <div className="moss-acceleration-download" role="status">
      <p className="ie-note">{mossAccelerationName(settings)} package: {download.busy ? "queueing" : state}. {queued.map((job) => `${job.status}${Number.isFinite(job.progress) ? ` ${Math.round(job.progress * 100)}%` : ""}`).join("; ") || "Install the selected acceleration components before editing."}</p>
      <button className="ie-btn" type="button" disabled={download.busy || running || state === "blocked"} onClick={install}>Download acceleration components</button>
    </div> : null}
    {download.error || failed ? <p role="alert">{download.error || failed.error || "The acceleration download did not finish. Try it again."}</p> : null}
    <GeneratedOptionDisclosure summary="Sampling and guidance (optional)">
      <GeneratedOptionControl
        spec={IMAGE_OPTION_REGISTRY.require("advanced.sampler")}
        binding={{ value: settings.sampler, onChange: (sampler) => patch({ sampler }), options: menu(samplerOptionsFromModel(samplingModel, backend), settings.sampler), optionLabels: SAMPLER_LABELS }}
      />
      <GeneratedOptionControl
        spec={IMAGE_OPTION_REGISTRY.require("advanced.scheduler")}
        binding={{ value: settings.scheduler, onChange: (scheduler) => patch({ scheduler }), options: menu(schedulerOptionsFromModel(samplingModel, backend), settings.scheduler), optionLabels: mossDmd2(settings) ? DMD2_SCHEDULER_LABELS : SCHEDULER_LABELS }}
      />
      <MossOrdinaryControls showTrainingShift={false} options={settings} onChange={(key, value) => patch({ [key]: value })} uncondPlaceholder="[] (edit default); [22] skips" />
      {supportsPag(model) ? <PagControl value={settings.pag} onChange={draft("pag")} capability={model.pag} error={pagError} /> : null}
      {nagCapability || settings.nag.enabled ? <NagControl label={IMAGE_OPTION_REGISTRY.require("advanced.nag").ui.label} value={settings.nag} onChange={draft("nag")} capability={nagCapability} /> : null}
    </GeneratedOptionDisclosure>
  </div>;
}
