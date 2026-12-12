import React from "react";

import { IRIS_CURRICULA_SPECS, curriculaInPlay, irisGlobalBatch, validationRows } from "../../training/irisCurricula.js";
import { shownBool } from "../../training/irisOptions.js";
import { GeneratedOptionControl, GeneratedOptionDisclosure } from "../../optionPanels/GeneratedOptionControl.jsx";
import { TRAINING_OPTION_REGISTRY } from "../../optionPanels/trainingSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";

// Iris-3B curricula, representation alignment, validation and ranks (sc-25689). Every control is
// one `advanced.iris` option the trainer honors (crates/sceneworks-core/src/training/iris/
// curricula.rs); a control the run's own choices make inert is not rendered (irisCurricula.js).
// Empty = trainer default, not sent.

const GROUPS = [
  ["Curriculum", ["stage", "parent_stage", "run_name", "tracking.project", "tracking.tags"]],
  ["Data shapes", ["shape_policy", "aspect_ratio_bucket", "shape_align", "shape_max_ratio", "rope_aspect"]],
  ["Representation alignment (REPA)", ["repa.weight", "repa.variant", "repa.spatial_norm_gamma", "repa.layer", "repa.proj_hidden_dim", "repa.teacher_image_size", "repa.teacher_match_student"]],
  ["Memory", ["activation_checkpointing", "ac_selective_every"]],
  ["Validation, logging and retention", ["val_every_steps", "val_samples", "log_every", "log_block_grad_norms", "save_every_epochs", "preview_at_step_one", "preview_order", "resume_optimizer"]],
  ["Ranks", ["dist.world.world_size", "dist.world.share_device", "dist.world.timeout_secs", "dist.world.rendezvous_timeout_secs", "dist.world.cancel_grace_secs", "dist.strategy", "dist.sharding", "dist.mesh.dp_shard", "dist.mesh.dp_replicate", "dist.param_dtype", "dist.reduce_dtype", "dist.reshard_after_forward", "dist.checkpoint_io", "expected_global_batch", "scale_warmup_by_world", "perf.lazy_sync"]],
];

export function IrisRunMetrics({ metrics }) {
  const rows = validationRows(metrics);
  if (!rows.length) return null;
  return (
    <table className="training-iris-metrics" aria-label="Holdout validation">
      <thead>
        <tr><th>Step</th><th>Val loss</th><th>t0</th><th>t1</th><th>t2</th><th>t3</th></tr>
      </thead>
      <tbody>
        {rows.slice(-8).map((row) => (
          <tr key={row.step}>
            <td>{row.step}</td>
            {[row.loss, ...row.bands].map((value, index) => (
              <td key={index}>{Number.isFinite(value) ? value.toFixed(4) : "–"}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function IrisCurriculaOptions({ configDraft, updateConfigDraft, configValidity, presets = [], onApplyPreset, planCheck, resumeMetrics }) {
  const iris = configDraft.iris ?? {};
  const set = (key, value) => updateConfigDraft("iris", { ...iris, [key]: value });
  const optionContext = buildOptionContext({ target: { kernel: "iris_train" } });

  const field = (key) => {
    if (!curriculaInPlay(key, configDraft)) return null;
    const spec = IRIS_CURRICULA_SPECS[key];
    const optionSpec = TRAINING_OPTION_REGISTRY.require(`training.advanced.iris.${key}`);
    const value = iris[key] ?? "";
    const validationField = `iris.${key}`;

    if (spec.kind === "bool") {
      return (
        <GeneratedOptionControl
          binding={{
            className: "training-checkbox-field",
            label: spec.label,
            onChange: (checked) => set(key, checked),
            renderer: "checkbox",
            validationField,
            value: shownBool(iris[key], spec),
          }}
          ctx={optionContext}
          key={key}
          spec={optionSpec}
          validationSummary={configValidity}
        />
      );
    }
    if (spec.kind === "strings") {
      return (
        <GeneratedOptionControl
          binding={{
            label: spec.label,
            onChange: (raw) => set(key, raw.split(",")),
            placeholder: "comma-separated",
            renderer: "text",
            validationField,
            value: Array.isArray(value) ? value.join(",") : "",
          }}
          ctx={optionContext}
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
            label: spec.label,
            leadingOptions: <option value="">Default</option>,
            onChange: (next) => set(key, next),
            options: spec.values,
            renderer: "select",
            validationField,
            value,
          }}
          ctx={optionContext}
          key={key}
          spec={optionSpec}
          validationSummary={configValidity}
        />
      );
    }
    return (
      <GeneratedOptionControl
        binding={{
          label: spec.label,
          min: spec.min,
          onChange: (next) => set(key, next),
          renderer: spec.kind === "text" ? "text" : "number",
          validationField,
          value,
        }}
        ctx={optionContext}
        key={key}
        spec={optionSpec}
        validationSummary={configValidity}
      />
    );
  };

  const teacher = planCheck?.teacher;
  const refusal = planCheck?.refusal;
  return (
    <GeneratedOptionDisclosure
      ariaLabel="Iris curriculum options"
      className="training-iris-options"
      summary="Curriculum, alignment and ranks"
    >
      {presets.length ? (
        <label>
          Official stage preset
          <select onChange={(event) => onApplyPreset?.(presets.find((preset) => preset.id === event.target.value))} value="">
            <option value="">Apply a stage…</option>
            {presets.map((preset) => (
              <option key={preset.id} value={preset.id}>
                {preset.id}
                {preset.parentStage ? ` (continues ${preset.parentStage})` : ""}
              </option>
            ))}
          </select>
        </label>
      ) : null}
      {GROUPS.map(([title, keys]) => (
        <React.Fragment key={title}>
          <p className="training-field-hint"><strong>{title}</strong></p>
          <div className="training-advanced-grid">{keys.map(field)}</div>
        </React.Fragment>
      ))}
      {Number(iris["repa.weight"]) > 0 && teacher && !teacher.installed ? (
        <p className="inline-warning">REPA needs the DINOv2-B/14 teacher (Apache-2.0): install “Iris REPA Teacher — DINOv2-B/14” in the Model Manager.</p>
      ) : null}
      <p className="training-field-hint" role="status">
        Global batch {irisGlobalBatch(configDraft)} = batch × ranks × accumulation
        {planCheck?.resolved?.dataIdentity ? ` · data identity ${planCheck.resolved.dataIdentity}` : ""}
      </p>
      {refusal ? <p className="inline-warning" role="alert">{refusal.message}</p> : null}
      <IrisRunMetrics metrics={resumeMetrics} />
    </GeneratedOptionDisclosure>
  );
}
