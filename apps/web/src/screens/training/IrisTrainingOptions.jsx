import React from "react";

import { IRIS_OPTION_SPECS, irisOptionInPlay, irisRunLabel, irisRunOutcome, shownBool } from "../../training/irisOptions.js";
import { GeneratedOptionControl, GeneratedOptionDisclosure } from "../../optionPanels/GeneratedOptionControl.jsx";
import { TRAINING_OPTION_REGISTRY } from "../../optionPanels/trainingSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";
import { TRAINING_CUSTOM_RENDERERS } from "./trainingOptionRenderers.jsx";
import { HelpLink } from "../../help/HelpLink.jsx";

// Iris-3B training options (sc-25685 / sc-25686). Rendered inside the Configure panel's Advanced
// disclosure only for the `iris_train` kernel, as its own collapsed disclosure (busy page →
// collapsed by default). Every control maps 1:1 to an `advanced.iris` engine option the trainer
// accepts (crates/sceneworks-core/src/training/iris.rs); a control whose option is not in play for
// this run (muon extras under AdamW, EMA decay with EMA off, init for an adapter, resume knobs
// without a resume, logit-normal knobs on the uniform sampler) is not rendered, matching what the
// snapshot sends. An empty value means "trainer / backbone default" and is not sent.

const choiceLabels = {
  weights: "Released weights",
  random: "Random init (train from scratch)",
  cached: "Cached (frees the text encoder before training)",
  on_the_fly: "On the fly",
  warn: "Warn and truncate",
  error: "Stop the run",
  silent: "Truncate silently",
  raw: "Raw weights",
  ema: "EMA weights",
  fp32: "FP32",
  bf16: "BF16",
  none: "None",
  sqrt: "Square-root scaling",
  linear: "Linear scaling",
  rms_norm: "RMS norm",
  spectral_norm: "Spectral norm",
  exact: "Exact (continue the same data order)",
  new_phase: "New phase (fresh data pass)",
  v: "v-prediction",
  x: "x-prediction",
  sd3: "SD3",
  flux: "Flux",
};

function choiceLabel(value) {
  return choiceLabels[value] ?? value;
}

export function IrisTrainingOptions({
  configDraft,
  updateConfigDraft,
  configValidity,
  previousRuns = [],
  fullRuns = [],
  captionFieldOptions = ["caption"],
}) {
  const iris = configDraft.iris ?? {};
  const setIris = (key, value) => updateConfigDraft("iris", { ...(configDraft.iris ?? {}), [key]: value });
  const inPlay = (key) => irisOptionInPlay(key, configDraft);
  const isFull = String(configDraft.networkType ?? "").trim().toLowerCase() === "full";
  const emaOff = iris.ema_enabled === false;
  const resuming = Boolean(String(configDraft.resumeFromJobId ?? "").trim());
  const optionContext = buildOptionContext({ target: { kernel: "iris_train" } });

  const irisSpec = (key) => TRAINING_OPTION_REGISTRY.require(`training.advanced.iris.${key}`);

  const numberField = (key, label, { step = "any", min, max, placeholder, title } = {}) => (
    <GeneratedOptionControl
      binding={{
        label,
        max,
        min,
        onChange: (value) => setIris(key, value),
        placeholder,
        renderer: "number",
        step,
        tooltip: title,
        validationField: `iris.${key}`,
        value: iris[key] ?? "",
      }}
      ctx={optionContext}
      key={key}
      spec={irisSpec(key)}
      validationSummary={configValidity}
    />
  );

  const selectField = (key, label, values, { defaultLabel, title, disabledValue } = {}) => (
    <GeneratedOptionControl
      binding={{
        label,
        leadingOptions: defaultLabel ? <option value="">{defaultLabel}</option> : null,
        onChange: (value) => setIris(key, value),
        options: values.map((value) => ({
          disabled: Boolean(disabledValue?.(value)),
          label: choiceLabel(value),
          value,
        })),
        renderer: "select",
        tooltip: title,
        validationField: `iris.${key}`,
        value: iris[key] ?? "",
      }}
      ctx={optionContext}
      key={key}
      spec={irisSpec(key)}
      validationSummary={configValidity}
    />
  );

  const triStateField = (key, label) => (
    <GeneratedOptionControl
      binding={{
        label,
        onChange: (value) => setIris(key, value === "" ? "" : value === "true"),
        options: [
          { value: "", label: "Trainer default" },
          { value: "true", label: "On" },
          { value: "false", label: "Off" },
        ],
        renderer: "select",
        validationField: `iris.${key}`,
        value: typeof iris[key] === "boolean" ? String(iris[key]) : "",
      }}
      ctx={optionContext}
      key={key}
      spec={irisSpec(key)}
      validationSummary={configValidity}
    />
  );

  const checkboxField = (key, label) => (
    <GeneratedOptionControl
      binding={{
        className: "training-checkbox-field",
        label,
        onChange: (checked) => setIris(key, checked),
        renderer: "checkbox",
        validationField: `iris.${key}`,
        value: shownBool(iris[key], IRIS_OPTION_SPECS[key]),
      }}
      ctx={optionContext}
      key={key}
      spec={irisSpec(key)}
      validationSummary={configValidity}
    />
  );

  const captionFields = Array.isArray(iris.caption_fields) ? iris.caption_fields : [];
  const captionFieldChoices = Array.from(
    new Set([...captionFieldOptions, ...(iris.caption_field ? [iris.caption_field] : [])]),
  );
  const namedFieldChoices = Array.from(
    new Set([...captionFieldOptions.filter((name) => name !== "caption"), ...captionFields]),
  );
  const toggleCaptionField = (name, checked) =>
    setIris(
      "caption_fields",
      checked ? [...captionFields.filter((field) => field !== name), name] : captionFields.filter((field) => field !== name),
    );
  const emaChoiceBlocked = (value) => value === "ema" && emaOff;

  const selectedResume = previousRuns.find((job) => job.id === configDraft.resumeFromJobId);
  const selectedLoad = fullRuns.find((job) => job.id === configDraft.loadFromJobId);
  const runWarnings = (job) => (Array.isArray(job?.result?.warnings) ? job.result.warnings : []);

  return (
    <GeneratedOptionDisclosure
      ariaLabel="Iris training options"
      className="training-iris-options"
      summary="Iris training options"
    >
      <div className="training-advanced-grid">
        {inPlay("init")
          ? selectField("init", "Initialization", ["weights", "random"], {
              title: "A full fine-tune can start from the released weights or train from random init.",
            })
          : null}
        {numberField("text_dropout", "Caption dropout", {
          min: 0,
          max: 1,
          step: "0.05",
          title: "Probability that each image in a batch trains with an empty caption (for classifier-free guidance). The draw is per image, so one batch can mix captioned and uncaptioned images.",
        })}
        {numberField("gradient_clip", "Gradient clip", { min: 0, step: "0.1" })}
        {numberField("num_epochs", "Epochs", {
          min: 1,
          step: "1",
          placeholder: "Steps decide",
          title: "Optional. Stop after this many passes over the dataset; empty = run the configured steps.",
        })}
        {numberField("nan_loss_tolerance", "NaN-loss tolerance", {
          min: 0,
          step: "1",
          title: "How many non-finite losses or gradient norms the run skips before it stops. The count covers the whole run (it never resets, and a resume carries it over), not consecutive steps.",
        })}
        {selectField("text_conditioning", "Text conditioning", ["cached", "on_the_fly"])}
      </div>
      <div className="training-advanced-toggles">
        {checkboxField("ema_enabled", "EMA of the trained weights")}
      </div>
      {inPlay("ema_decay") ? (
        <div className="training-advanced-grid">{numberField("ema_decay", "EMA decay", { min: 0, max: 1, step: "0.0001" })}</div>
      ) : null}

      <p className="training-field-hint"><strong>Captions</strong></p>
      <div className="training-advanced-grid">
        {selectField("caption_field", "Caption field", captionFieldChoices, {
          title: "Which caption each item trains on. “caption” is the item's ordinary caption.",
        })}
        {selectField("on_caption_overflow", "Caption overflow", ["warn", "error", "silent"], {
          title: "What happens when a caption is longer than the text encoder's context.",
        })}
      </div>
      {namedFieldChoices.length ? (
        <fieldset className="training-iris-caption-fields">
          <legend>Sample each step from these caption fields (falls back to the caption field)</legend>
          {namedFieldChoices.map((name) => (
            <label className="training-checkbox-field" key={name}>
              <input
                checked={captionFields.includes(name)}
                onChange={(event) => toggleCaptionField(name, event.target.checked)}
                type="checkbox"
              />
              {name}
            </label>
          ))}
        </fieldset>
      ) : null}

      <p className="training-field-hint"><strong>Previews</strong></p>
      <div className="training-advanced-grid">
        {selectField("preview_weights", "Preview weights", ["raw", "ema"], {
          defaultLabel: "Trainer default",
          disabledValue: emaChoiceBlocked,
          title: "Trainer default: EMA for a full run with EMA on, raw for adapters.",
        })}
        <GeneratedOptionControl
          binding={{
            label: "Preview negative prompt",
            onChange: (value) => setIris("preview_negative_prompt", value),
            renderer: "text",
            validationField: "iris.preview_negative_prompt",
            value: iris.preview_negative_prompt ?? "",
          }}
          ctx={optionContext}
          spec={irisSpec("preview_negative_prompt")}
          validationSummary={configValidity}
        />
      </div>
      <div className="training-advanced-toggles">
        {checkboxField("upstream_validation_prompts", "Use Iris' seven built-in validation prompts")}
      </div>

      <p className="training-field-hint"><strong>Checkpoints and export</strong></p>
      <div className="training-advanced-grid">
        {numberField("keep_last_checkpoints", "Keep last checkpoints", {
          min: 0,
          step: "1",
          title: "0 keeps every checkpoint. A full-model checkpoint is ~48 GB.",
        })}
        <GeneratedOptionControl
          binding={{
            label: "Milestone optimizer steps",
            onChange: (value) => setIris("milestone_steps", value),
            placeholder: "e.g. 1000, 5000",
            renderer: "text",
            tooltip: "Optimizer steps (not micro-steps) whose checkpoints are always kept, comma-separated.",
            validationField: "iris.milestone_steps",
            value: iris.milestone_steps ?? "",
          }}
          ctx={optionContext}
          spec={irisSpec("milestone_steps")}
          validationSummary={configValidity}
        />
        {selectField("export_weights", "Export weights", ["raw", "ema"], {
          defaultLabel: "Trainer default",
          disabledValue: emaChoiceBlocked,
        })}
        {selectField("export_dtype", "Export precision", ["fp32", "bf16"])}
      </div>

      <p className="training-field-hint"><strong>Optimizer</strong></p>
      <div className="training-advanced-grid">
        <GeneratedOptionControl
          binding={{
            entries: [
              { key: "beta-1", label: "Beta 1", min: "0", max: "1", step: "0.01" },
              { key: "beta-2", label: "Beta 2", min: "0", max: "1", step: "0.001" },
            ],
            onChange: (next) => setIris("betas", next),
            renderer: "numberPair",
            validationField: "iris.betas",
            value: iris.betas ?? ["", ""],
          }}
          ctx={optionContext}
          customRenderers={TRAINING_CUSTOM_RENDERERS}
          spec={irisSpec("betas")}
          validationSummary={configValidity}
        />
        {inPlay("muon_momentum") ? numberField("muon_momentum", "Muon momentum", { min: 0, max: 1, step: "0.01", placeholder: "Trainer default" }) : null}
        {inPlay("muon_nesterov") ? triStateField("muon_nesterov", "Muon Nesterov") : null}
        {inPlay("muon_adjust_lr")
          ? selectField("muon_adjust_lr", "Muon LR adjustment", ["rms_norm", "spectral_norm", "none"], { defaultLabel: "Trainer default" })
          : null}
        {selectField("auto_lr", "Auto LR scaling", ["none", "sqrt", "linear"], {
          title: "Scale the learning rate by the effective batch relative to the base batch size.",
        })}
        {inPlay("base_batch_size") ? numberField("base_batch_size", "Base batch size", { min: 1, step: "1" }) : null}
      </div>

      <GeneratedOptionDisclosure className="training-iris-subsection" summary="Flow objective (advanced)">
        <p className="training-field-hint">Empty fields use the backbone&apos;s own config.</p>
        <div className="training-advanced-grid">
          {selectField("prediction", "Prediction target", ["v", "x"], { defaultLabel: "Backbone default" })}
          {numberField("flow_shift", "Flow shift", { min: 0, step: "0.1", placeholder: "Backbone default" })}
          {selectField("shift_law", "Shift law", ["none", "sd3", "flux"], { defaultLabel: "Backbone default" })}
          {numberField("shift_base_tokens", "Shift base tokens", { min: 1, step: "1", placeholder: "Backbone default" })}
          {inPlay("logit_mean") ? numberField("logit_mean", "Logit-normal mean", { step: "0.1", placeholder: "Backbone default" }) : null}
          {inPlay("logit_std") ? numberField("logit_std", "Logit-normal std", { step: "0.1", placeholder: "Backbone default" }) : null}
          {numberField("x_pred_sigma_min", "x-prediction sigma floor", { step: "0.01", placeholder: "Backbone default" })}
        </div>
      </GeneratedOptionDisclosure>

      <GeneratedOptionDisclosure className="training-iris-subsection" summary="Resume / continue">
        <div className="training-advanced-grid">
          <GeneratedOptionControl
            binding={{
              label: "Resume a previous run",
              leadingOptions: <option value="">Start a new run</option>,
              onChange: (value) => updateConfigDraft("resumeFromJobId", value),
              options: previousRuns.map((job) => ({ value: job.id, label: irisRunLabel(job) })),
              renderer: "select",
              tooltip: "Continue a previous Iris run from its newest durable checkpoint.",
              validationField: "resumeFromJobId",
              value: configDraft.resumeFromJobId ?? "",
            }}
            ctx={optionContext}
            spec={TRAINING_OPTION_REGISTRY.require("training.advanced.resumeFromJobId")}
            validationSummary={configValidity}
          />
          {resuming ? selectField("resume_data_policy", "Data policy", ["exact", "new_phase"], { defaultLabel: "Trainer default" }) : null}
          {isFull ? (
            <GeneratedOptionControl
              binding={{
                disabled: resuming || iris.init === "random",
                label: "Start from a previous full run's weights",
                leadingOptions: <option value="">Released weights</option>,
                onChange: (value) => updateConfigDraft("loadFromJobId", value),
                options: fullRuns.map((job) => ({ value: job.id, label: irisRunLabel(job) })),
                renderer: "select",
                tooltip: "Start this full run from a previous full run's trained weights (fresh optimizer state).",
                validationField: "loadFromJobId",
                value: configDraft.loadFromJobId ?? "",
              }}
              ctx={optionContext}
              spec={TRAINING_OPTION_REGISTRY.require("training.advanced.loadFromJobId")}
              validationSummary={configValidity}
            />
          ) : null}
        </div>
        {resuming ? (
          <div className="training-advanced-toggles">
            {checkboxField("override_lr_on_resume", "Use this form's learning rate instead of the checkpoint's")}
          </div>
        ) : null}
        {!previousRuns.length ? (
          <p className="training-field-hint">No finished Iris runs in this project yet. <HelpLink topic="training-studio" anchor="target-notes-and-required-models" /></p>
        ) : null}
        {[selectedResume, selectedLoad].filter(Boolean).map((job) => (
          <p className="training-field-hint" key={job.id}>
            {job.payload?.outputName ?? job.id}: {irisRunOutcome(job)}
            {runWarnings(job).map((warning) => (
              <span className="inline-warning" key={warning}> {warning}</span>
            ))}
          </p>
        ))}
      </GeneratedOptionDisclosure>
    </GeneratedOptionDisclosure>
  );
}
