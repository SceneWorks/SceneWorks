import { useSamplerControls } from "../hooks/useSamplerControls.js";
import React from "react";

import { GeneratedOptionDisclosure } from "../optionPanels/GeneratedOptionControl.jsx";
import { GeneratedOptionPanel } from "../optionPanels/GeneratedOptionPanel.jsx";
import { CHARACTER_OPTION_REGISTRY } from "../optionPanels/characterSchema.js";
import { buildOptionContext } from "../optionPanels/predicates.js";
import {
  SAMPLER_LABELS,
  SCHEDULER_LABELS,
  negativePromptInertAtGuidance,
  guidanceDefaultFromModel,
  samplerDefaultFromModel,
  schedulerDefaultFromModel,
  stepsDefaultFromModel,
} from "../samplerOptions.js";
import { pidToggleVisible } from "../pidEligibility.js";
import { pidDecodeHeadsUp } from "../pidDecodeNotice.js";

// Shared advanced-generation controls for Character Studio's Angle Set and Pose
// Library panels (sc-3857). Sampling menus, reconciliation and fields are shared
// with the studios; this owner retains Character-specific payload and tuning.
//
// State lives in `useCharacterAdvancedOptions(model, { defaultNegativePrompt })`;
// `<CharacterAdvancedOptions state={…} />` is purely presentational.
// `buildAdvanced(base)` folds the chosen knobs into the job's `advanced` dict and
// emits ONLY non-default values, so leaving a control untouched preserves the
// worker's model default (no behavioural change from today's hardcoded payload).
//
// The Sampler / Scheduler dropdowns render only when the model declares
// `limits.samplers` / `limits.schedulers` with more than one option (same gate as
// Image Studio). InstantID does not declare those yet — the worker sampler
// registry is flow-matching-only and needs epsilon-aware specs before an SDXL
// model can honour a sampler swap (sc-3857 §C). The control is therefore
// forward-compatible: it lights up the moment the manifest + worker land, with no
// change here.

export function useCharacterAdvancedOptions(
  model,
  { defaultNegativePrompt = "", identityStructureMode = "single", catalog = [] } = {},
) {
  // Character generation is an image lane. Its catalog axes are opt-out so
  // legacy entries with no `image` block retain both controls.
  const supportsGuidance = model?.image?.supportsGuidance !== false;
  const supportsNegativePrompt = model?.image?.supportsNegativePrompt !== false;
  const ui = model?.ui ?? {};
  const hideReferenceStrength = Boolean(ui.hideReferenceStrength);
  const variationStrength = ui.variationStrength ?? null;
  const referenceStrengthDefault =
    typeof ui.referenceStrengthDefault === "number" ? ui.referenceStrengthDefault : 0.8;
  const trueCfgScaleDefault =
    typeof variationStrength?.default === "number" ? variationStrength.default : 4.0;
  const identityStructure = ui.identityStructure ?? null;
  // The Identity-structure (controlnetConditioningScale) lock defaults lower for an angle set than
  // for single-image generation (sc-8354): the softer lock sharpens the off-axis views. Track the
  // backbone's `angleSetDefault` in that mode, falling back to the single-image `default`.
  const identityStructureDefault =
    identityStructureMode === "angleSet" && typeof identityStructure?.angleSetDefault === "number"
      ? identityStructure.angleSetDefault
      : typeof identityStructure?.default === "number"
        ? identityStructure.default
        : 0.8;

  const [open, setOpen] = React.useState(false);
  const [ipAdapterScale, setIpAdapterScale] = React.useState(referenceStrengthDefault);
  const [trueCfgScale, setTrueCfgScale] = React.useState(trueCfgScaleDefault);
  const [controlnetScale, setControlnetScale] = React.useState(identityStructureDefault);
  // Guidance / Steps stay "" = "use the model default"; the placeholder shows the
  // resolved default and the worker reads it off MODEL_TARGETS when unset.
  const [guidance, setGuidance] = React.useState("");
  const negativePromptCfgOff = negativePromptInertAtGuidance(model, guidance);
  const [steps, setSteps] = React.useState("");
  const [sampler, setSampler] = React.useState(samplerDefaultFromModel(model));
  const [scheduler, setScheduler] = React.useState(schedulerDefaultFromModel(model));
  const [schedulerShift, setSchedulerShift] = React.useState("");
  const [seed, setSeed] = React.useState("");
  const [negativePrompt, setNegativePrompt] = React.useState(
    supportsNegativePrompt ? defaultNegativePrompt : "",
  );
  // PiD decoder toggle (epic 7840, sc-8372): off = the model's native VAE decode; on emits
  // `advanced.usePid: true`, routing Angles/Poses decode through the optional PiD pixel-diffusion
  // decoder (2K/4K super-resolve). Mirrors the Image Studio toggle. The toggle only renders + emits
  // when the model is PiD-eligible AND its checkpoint is installed (showPidToggle), so a stale `true`
  // on a non-eligible model is inert — same gating discipline as ImageStudio.
  const [usePid, setUsePid] = React.useState(false);
  // PiD output tier (sc-10054): PiD super-resolves the base render 4×, so this picks the output size —
  // "4k" (~4096px, the default) or "2k" (~2048px, faster + less GPU memory). Rides `advanced.pidTarget`,
  // emitted only when the toggle is shown+on AND "2k" is picked ("4k" is the worker default). Mirrors
  // Image Studio.
  const [pidTarget, setPidTarget] = React.useState("4k");
  const showPidToggle = pidToggleVisible(model, catalog);

  const { samplerOptions, schedulerOptions, showSamplerPicker } = useSamplerControls(model, null, { sampler, scheduler, setSampler, setScheduler, setSchedulerShift, reconcile: "model-reset" });
  // Reset the model-derived tuning whenever the backbone changes so a value from a
  // different model never leaks (mirrors ImageStudio's reference-tuning reset).
  const modelId = model?.id;
  React.useEffect(() => {
    setIpAdapterScale(referenceStrengthDefault);
    setTrueCfgScale(trueCfgScaleDefault);
    setControlnetScale(identityStructureDefault);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelId]);

  // Re-seed the editable negative prompt with the curated baseline when it changes
  // (e.g. switching character/panel). The user edits from that starting point.
  React.useEffect(() => {
    if (supportsNegativePrompt) {
      setNegativePrompt(defaultNegativePrompt);
    }
  }, [defaultNegativePrompt, supportsNegativePrompt]);

  function buildAdvanced(base = {}) {
    const advanced = { ...base };
    if (!hideReferenceStrength) {
      advanced.ipAdapterScale = ipAdapterScale;
    }
    if (variationStrength) {
      advanced.trueCfgScale = trueCfgScale;
    }
    if (identityStructure) {
      advanced.controlnetConditioningScale = controlnetScale;
    }
    if (supportsGuidance && guidance !== "" && Number.isFinite(Number(guidance))) {
      advanced.guidanceScale = Number(guidance);
    }
    if (steps !== "" && Number.isFinite(Number(steps))) {
      advanced.steps = Number(steps);
    }
    if (samplerOptions.length > 0 && sampler && sampler !== "default") {
      advanced.sampler = sampler;
    }
    if (schedulerOptions.length > 0 && scheduler && scheduler !== "default") {
      advanced.scheduler = scheduler;
    }
    if (model?.image?.supportsSchedulerShift !== false && schedulerShift !== "" && schedulerShift != null && Number.isFinite(Number(schedulerShift))) {
      advanced.schedulerShift = Number(schedulerShift);
    }
    // PiD decoder (sc-8372): emit usePid:true only when the toggle is shown (model PiD-eligible AND
    // checkpoint installed) AND on. The worker swaps the native VAE for the PiD decode + 2K/4K
    // super-resolve; mirrors Image Studio. A stale `true` on a hidden toggle stays inert.
    if (showPidToggle && usePid) {
      advanced.usePid = true;
      // PiD output tier (sc-10054): "4k" is the worker default, so only "2k" is emitted — keeps existing
      // usePid recipes byte-identical.
      if (pidTarget === "2k") {
        advanced.pidTarget = "2k";
      }
    }
    return advanced;
  }

  return {
    open,
    setOpen,
    ipAdapterScale,
    setIpAdapterScale,
    trueCfgScale,
    setTrueCfgScale,
    controlnetScale,
    setControlnetScale,
    guidance,
    setGuidance,
    steps,
    setSteps,
    sampler,
    setSampler,
    scheduler,
    setScheduler,
    schedulerShift,
    setSchedulerShift,
    seed,
    setSeed,
    negativePrompt: negativePromptCfgOff ? "" : negativePrompt,
    negativePromptDraft: negativePrompt,
    negativePromptCfgOff,
    setNegativePrompt,
    usePid,
    setUsePid,
    pidTarget,
    setPidTarget,
    showPidToggle,
    supportsGuidance,
    supportsNegativePrompt,
    model,
    identityStructure,
    hideReferenceStrength,
    variationStrength,
    // Optional label/range override for the primary reference-strength slider (sc-8278: klein maps
    // it to image-guidance over 1.0–2.5). Absent ⇒ the legacy "Reference strength" 0–1 slider.
    referenceStrength: ui.referenceStrength ?? null,
    samplerOptions,
    schedulerOptions,
    showSamplerPicker,
    buildAdvanced,
    // Top-level job-payload seed: null when blank (worker derives from the prompt).
    seedValue: seed === "" ? null : Number(seed),
  };
}

export function CharacterAdvancedOptions({ state, baseWidth, baseHeight }) {
  const {
    open,
    setOpen,
    ipAdapterScale,
    setIpAdapterScale,
    trueCfgScale,
    setTrueCfgScale,
    controlnetScale,
    setControlnetScale,
    guidance,
    setGuidance,
    steps,
    setSteps,
    sampler,
    setSampler,
    scheduler,
    setScheduler,
    schedulerShift,
    setSchedulerShift,
    seed,
    setSeed,
    negativePrompt,
    negativePromptDraft,
    negativePromptCfgOff,
    setNegativePrompt,
    usePid,
    setUsePid,
    pidTarget,
    setPidTarget,
    showPidToggle,
    supportsGuidance,
    supportsNegativePrompt,
    model,
    identityStructure,
    hideReferenceStrength,
    variationStrength,
    referenceStrength: referenceStrengthCfg,
    samplerOptions,
    schedulerOptions,
  } = state;

  // PiD high-res decode heads-up (sc-10144): Character angle/pose generations render at a fixed base
  // (baseWidth/baseHeight, passed by the panel — 1024² today), which the default 4K PiD tier
  // super-resolves 4× to 4096² — a multi-minute decode. Surface the same "it's working, not stuck"
  // heads-up as Image Studio so a long Character decode never reads as hung. null on the fast 2K tier.
  const pidDecodeNotice = pidDecodeHeadsUp({ usePid, pidTarget, width: baseWidth, height: baseHeight });

  const guidancePlaceholder = (() => {
    const value = guidanceDefaultFromModel(model);
    return value == null ? "" : String(value);
  })();
  const stepsPlaceholder = (() => {
    const value = stepsDefaultFromModel(model);
    return value == null ? "" : String(value);
  })();

  const optionContext = buildOptionContext({
    operation: "character_image",
    model: model ?? { type: "image" },
  });

  const items = [
    {
      id: "advanced.ipAdapterScale",
      visible: !hideReferenceStrength,
      skipPredicate: true,
      binding: {
        renderer: "range",
        className: "reference-strength",
        label:
          referenceStrengthCfg?.label ??
          (identityStructure ? "Identity strength" : "Reference strength"),
        min: referenceStrengthCfg?.min ?? 0,
        max: referenceStrengthCfg?.max ?? 1,
        step: referenceStrengthCfg?.step ?? 0.05,
        parse: Number,
        value: ipAdapterScale,
        onChange: setIpAdapterScale,
        valueDisplay: ipAdapterScale.toFixed(2),
      },
    },
    {
      id: "advanced.trueCfgScale",
      visible: Boolean(variationStrength),
      skipPredicate: true,
      binding: {
        renderer: "range",
        className: "variation-strength",
        label: variationStrength?.label ?? "Variation",
        min: variationStrength?.min ?? 1,
        max: variationStrength?.max ?? 10,
        step: variationStrength?.step ?? 0.5,
        parse: Number,
        value: trueCfgScale,
        onChange: setTrueCfgScale,
        valueDisplay: trueCfgScale.toFixed(2),
      },
    },
    {
      id: "advanced.controlnetConditioningScale",
      visible: Boolean(identityStructure),
      skipPredicate: true,
      binding: {
        renderer: "range",
        className: "reference-strength",
        label: identityStructure?.label ?? "Identity structure",
        min: identityStructure?.min ?? 0,
        max: identityStructure?.max ?? 1,
        step: identityStructure?.step ?? 0.05,
        parse: Number,
        value: controlnetScale,
        onChange: setControlnetScale,
        valueDisplay: controlnetScale.toFixed(2),
      },
    },
    {
      id: "advanced.guidanceScale",
      visible: supportsGuidance,
      skipPredicate: true,
      binding: {
        placeholder: guidancePlaceholder,
        step: "any",
        value: guidance,
        onChange: setGuidance,
      },
    },
    {
      id: "advanced.steps",
      skipPredicate: true,
      binding: {
        min: "1",
        max: "80",
        placeholder: stepsPlaceholder,
        value: steps,
        onChange: setSteps,
      },
    },
    {
      id: "advanced.sampler",
      visible: samplerOptions.length > 0,
      skipPredicate: true,
      binding: {
        value: sampler,
        onChange: setSampler,
        options: samplerOptions,
        optionLabels: SAMPLER_LABELS,
      },
    },
    {
      id: "advanced.scheduler",
      visible: schedulerOptions.length > 0,
      skipPredicate: true,
      binding: {
        value: scheduler,
        onChange: setScheduler,
        options: schedulerOptions,
        optionLabels: SCHEDULER_LABELS,
      },
    },
    {
      id: "advanced.schedulerShift",
      skipPredicate: true,
      binding: {
        disabled: model?.image?.supportsSchedulerShift === false,
        inputTitle:
          model?.image?.supportsSchedulerShift === false
            ? "This model has no native flow schedule shift."
            : undefined,
        min: "0",
        step: "any",
        placeholder:
          model?.defaults?.schedulerShift == null
            ? "Model default"
            : String(model.defaults.schedulerShift),
        value: schedulerShift,
        onChange: setSchedulerShift,
      },
    },
    {
      id: "image.seed",
      skipPredicate: true,
      binding: {
        placeholder: "Random",
        value: seed,
        onChange: setSeed,
      },
    },
    {
      id: "image.negativePrompt",
      visible: supportsNegativePrompt,
      skipPredicate: true,
      binding: {
        className: "prompt-field",
        disabled: negativePromptCfgOff,
        value: negativePromptDraft ?? negativePrompt,
        onChange: setNegativePrompt,
        inputProps: { rows: 3 },
      },
    },
    {
      id: "advanced.usePid",
      visible: Boolean(showPidToggle),
      skipPredicate: true,
      binding: {
        className: "checkline pid-decoder-toggle",
        labelSuffix: (
          <>
            {" "}
            <span className="badge badge-nc">Non-Commercial</span>
          </>
        ),
        value: usePid,
        onChange: setUsePid,
      },
    },
    {
      id: "advanced.pidTarget",
      visible: Boolean(showPidToggle && usePid),
      skipPredicate: true,
      binding: {
        className: "pid-target-select",
        value: pidTarget,
        onChange: setPidTarget,
        options: [
          { value: "4k", label: "4K · max detail" },
          { value: "2k", label: "2K · faster" },
        ],
        hint: pidDecodeNotice ? (
          <span className="field-hint pid-decode-hint" role="status">
            {pidDecodeNotice.message}
          </span>
        ) : null,
      },
    },
  ];

  return (
    <div className="character-advanced">
      <GeneratedOptionDisclosure
        hint="cleared values → model default"
        onToggle={() => setOpen((value) => !value)}
        open={open}
        variant="section"
      >
        <GeneratedOptionPanel
          className="advanced-panel"
          context={optionContext}
          items={items}
          registry={CHARACTER_OPTION_REGISTRY}
        />
      </GeneratedOptionDisclosure>
    </div>
  );
}
