import React, { useState } from "react";

import { errorMessage } from "../../errorMessage.js";
import { irisRunLabel, shownBool } from "../../training/irisOptions.js";
import { IRIS_TASK_SPECS, POLICY_TEXT, irisCheckSummary, irisTaskOptionInPlay } from "../../training/irisTaskOptions.js";
import { GeneratedOptionControl, GeneratedOptionDisclosure } from "../../optionPanels/GeneratedOptionControl.jsx";
import { TRAINING_OPTION_REGISTRY } from "../../optionPanels/trainingSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";
import { TRAINING_CUSTOM_RENDERERS } from "./trainingOptionRenderers.jsx";

// Iris-3B depth (sc-25687) / restoration (sc-25688) training options. The run-defining choices (the
// start, the depth training size, the invalid-example policy) and the dataset check sit in the
// panel; every other `advanced.iris` / `advanced.iris_restore` option is in a collapsed disclosure,
// rendered from the objective's spec so each control maps 1:1 to an engine option. A control whose
// option is not in play for this run is not rendered (and not sent).

const GROUPS = {
  depth: [
    ["Paired transforms (RGB, depth, mask move together)", ["resize", "crop", "hflip_prob"]],
    ["Loss and targets", ["gradient_weight", "low_percentile", "high_percentile", "clip_target", "loss_reduction", "min_valid_pixels", "reducer_init"]],
    ["Optimizer", ["betas", "gradient_clip", "muon_momentum", "muon_nesterov", "muon_adjust_lr", "auto_lr", "base_batch_size", "ema_enabled", "ema_decay", "num_epochs", "nan_loss_tolerance"]],
    ["Checkpoints and previews", ["keep_last_checkpoints", "milestone_steps", "preview_items", "preview_weights", "export_weights"]],
  ],
  restoration: [
    ["Loss (pixel + LPIPS + GAN)", ["loss_l2", "loss_lpips", "loss_gan", "gan_real_label"]],
    ["Critic", ["lr_critic", "critic_weight_decay", "critic_betas", "critic_gradient_clip", "critic_dtype"]],
    ["Generator", ["crop", "lora_init", "betas", "gradient_clip", "ema_enabled", "ema_decay", "num_epochs", "nan_loss_tolerance"]],
    ["Checkpoints and export", ["keep_last_checkpoints", "milestone_steps", "preview_weights", "export_weights", "export_dtype"]],
  ],
};

export function IrisTaskOptions({
  objective,
  configDraft,
  updateConfigDraft,
  configValidity,
  previousRuns = [],
  onCheckDataset,
}) {
  const [check, setCheck] = useState(null);
  const specs = IRIS_TASK_SPECS[objective];
  if (!specs) return null;
  const depth = objective === "depth";
  const bag = configDraft.irisTask ?? {};
  const setBag = (key, value) => updateConfigDraft("irisTask", { ...(configDraft.irisTask ?? {}), [key]: value });
  const emaOff = depth ? bag.ema_enabled !== true : bag.ema_enabled === false;
  const resuming = Boolean(String(configDraft.resumeFromJobId ?? "").trim());
  const summary = check?.report ? irisCheckSummary(check.report) : null;
  const optionContext = buildOptionContext({ target: { kernel: "iris_train" } });
  const prefix = depth ? "training.advanced.iris" : "training.advanced.iris_restore";

  const optionSpecFor = (key) =>
    TRAINING_OPTION_REGISTRY.byId(`${prefix}.${key}`) ??
    TRAINING_OPTION_REGISTRY.require(`training.advanced.iris.${key}`);

  const field = (key, labelOverride) => {
    const spec = specs[key];
    if (!irisTaskOptionInPlay(objective, key, configDraft)) return null;
    const label = labelOverride ?? spec.label;
    const optionSpec = optionSpecFor(key);
    const validationField = `irisTask.${key}`;

    if (spec.kind === "bool") {
      return (
        <GeneratedOptionControl
          binding={{
            className: "training-checkbox-field",
            label,
            onChange: (checked) => setBag(key, checked),
            renderer: "checkbox",
            validationField,
            value: shownBool(bag[key], spec),
          }}
          ctx={optionContext}
          key={key}
          spec={optionSpec}
          validationSummary={configValidity}
        />
      );
    }
    if (spec.kind === "betas" || spec.kind === "size") {
      const names = spec.kind === "size" ? ["height", "width"] : ["1", "2"];
      return (
        <GeneratedOptionControl
          binding={{
            entries: names.map((name) => ({ key: `${key}-${name}`, label: `${label} ${name}`, step: "any" })),
            onChange: (next) => setBag(key, next),
            renderer: "numberPair",
            validationField,
            value: Array.isArray(bag[key]) ? bag[key] : ["", ""],
          }}
          ctx={optionContext}
          customRenderers={TRAINING_CUSTOM_RENDERERS}
          key={key}
          spec={optionSpec}
          validationSummary={configValidity}
        />
      );
    }
    if (spec.kind === "choice") {
      return (
        <GeneratedOptionControl
          binding={{
            label,
            leadingOptions: <option value="">Trainer default</option>,
            onChange: (value) => setBag(key, value),
            options: spec.values.map((value) => ({
              disabled: value === "ema" && emaOff,
              label: value,
              value,
            })),
            renderer: "select",
            validationField,
            value: bag[key] ?? "",
          }}
          ctx={optionContext}
          key={key}
          spec={optionSpec}
          validationSummary={configValidity}
        />
      );
    }
    const text = spec.kind === "ints";
    return (
      <GeneratedOptionControl
        binding={{
          label,
          onChange: (value) => setBag(key, value),
          placeholder: text ? "e.g. 1000, 5000" : undefined,
          renderer: text ? "text" : "number",
          step: text ? undefined : "any",
          validationField,
          value: bag[key] ?? "",
        }}
        ctx={optionContext}
        key={key}
        spec={optionSpec}
        validationSummary={configValidity}
      />
    );
  };

  async function runCheck() {
    setCheck({ loading: true });
    try {
      setCheck({ report: await onCheckDataset() });
    } catch (error) {
      setCheck({ error: errorMessage(error, "Could not check the dataset.") });
    }
  }

  return (
    <section className="training-control-note" aria-label={`Iris ${objective} training`}>
      <strong>{depth ? "Iris depth training" : "Iris restoration training"}</strong>
      <div className="training-advanced-grid">
        {depth ? (
          <GeneratedOptionControl
            binding={{
              label: "Start from",
              onChange: (value) => updateConfigDraft("depthInit", value),
              options: [
                { value: "export", label: "Iris 3B Depth export (fine-tune)" },
                { value: "parent", label: "Generation backbone (paper start)" },
              ],
              renderer: "select",
              validationField: "depthInit",
              value: configDraft.depthInit ?? "export",
            }}
            ctx={optionContext}
            spec={TRAINING_OPTION_REGISTRY.require("training.advanced.depthInit")}
            validationSummary={configValidity}
          />
        ) : (
          field("init", "Start from")
        )}
        {depth ? field("depth_size") : null}
        {depth ? field("invalid_examples") : null}
      </div>
      <p className="training-field-hint">
        {depth
          ? `Export fine-tunes the installed depth model; the backbone start uses its empty prompt (else the generation text encoder, once). Attach each item's depth map in Data Sets → Training extras. ${POLICY_TEXT.reject} ${POLICY_TEXT.skip}`
          : "Parent needs the Iris 3B install. Use clean images or a degraded image on every item (Data Sets → Training extras). A step = generator + critic window."}
      </p>
      <button className="secondary-action" disabled={!onCheckDataset || check?.loading} onClick={runCheck} type="button">
        {check?.loading ? "Checking…" : "Check dataset"}
      </button>
      {check?.error ? <p className="inline-warning">{check.error}</p> : null}
      {summary ? (
        <div aria-label="Dataset check" className="training-field-hint" role="status">
          <p>
            <strong>{summary.state}.</strong> {summary.counts}. {summary.policy}
          </p>
          {summary.configError ? <p className="inline-warning">{summary.configError}</p> : null}
          {summary.problems.map((item) => (
            <p className="inline-warning" key={item.itemId}>
              {item.displayName ?? item.itemId}: {item.reason}
            </p>
          ))}
        </div>
      ) : null}

      <GeneratedOptionDisclosure className="training-iris-options" summary={`Iris ${objective} options`}>
        {GROUPS[objective].map(([title, keys]) => (
          <React.Fragment key={title}>
            <p className="training-field-hint"><strong>{title}</strong></p>
            <div className="training-advanced-grid">{keys.map((key) => field(key))}</div>
          </React.Fragment>
        ))}
        {depth ? null : (
          <GeneratedOptionControl
            binding={{
              className: "training-sample-prompts",
              inputProps: { rows: 3 },
              label: specs.degradation.label,
              onChange: (value) => setBag("degradation", value),
              placeholder: 'Optional JSON for clean-image datasets, e.g. {"use_hflip": true}',
              renderer: "textarea",
              validationField: "irisTask.degradation",
              value: bag.degradation ?? "",
            }}
            ctx={optionContext}
            spec={TRAINING_OPTION_REGISTRY.require("training.advanced.iris_restore.degradation")}
            validationSummary={configValidity}
          />
        )}
        <p className="training-field-hint"><strong>Resume / continue</strong></p>
        <div className="training-advanced-grid">
          <GeneratedOptionControl
            binding={{
              label: "Resume a previous run",
              leadingOptions: <option value="">Start a new run</option>,
              onChange: (value) => updateConfigDraft("resumeFromJobId", value),
              options: previousRuns.map((job) => ({ value: job.id, label: irisRunLabel(job) })),
              renderer: "select",
              validationField: "resumeFromJobId",
              value: configDraft.resumeFromJobId ?? "",
            }}
            ctx={optionContext}
            spec={TRAINING_OPTION_REGISTRY.require("training.advanced.resumeFromJobId")}
            validationSummary={configValidity}
          />
          {field("resume_data_policy")}
          {field("override_lr_on_resume", "Use this form's learning rate on resume")}
          {depth ? (
            <GeneratedOptionControl
              binding={{
                disabled: resuming || configDraft.depthInit === "parent",
                label: "Start from a previous run's weights",
                leadingOptions: <option value="">The selected start</option>,
                onChange: (value) => updateConfigDraft("loadFromJobId", value),
                options: previousRuns.map((job) => ({ value: job.id, label: irisRunLabel(job) })),
                renderer: "select",
                validationField: "loadFromJobId",
                value: configDraft.loadFromJobId ?? "",
              }}
              ctx={optionContext}
              spec={TRAINING_OPTION_REGISTRY.require("training.advanced.loadFromJobId")}
              validationSummary={configValidity}
            />
          ) : null}
        </div>
      </GeneratedOptionDisclosure>
    </section>
  );
}
