import { TIER_LABELS } from "./labConstants.js";
import { COMPUTE_PRECISION_TIP } from "./LabFields.jsx";
import React from "react";
import { Icon } from "../../components/Icons.jsx";
import { MAX_TAKES } from "../../yue2Lab.js";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { AUDIO_OPTION_REGISTRY } from "../../optionPanels/audioSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";

export function Yue2GenerationSettings({
  identity,
  why,
  update,
  settings,
  tierRows,
  createModelDownloadJob,
  model,
  validationSummary,
}) {
  const optionContext = buildOptionContext({
    model: model ?? { type: "audio", family: "yue2" },
  });

  const items = [
    {
      key: "yue2-model",
      render: () => (
        <label className="settings-field settings-field-model">
          Model
          <select aria-label="YuE2 model" disabled value={identity.id}>
            <option value={identity.id}>
              {identity.name} · {identity.version} · {identity.license || "licence restricted"}
            </option>
          </select>
        </label>
      ),
    },
    {
      id: "yue2.tier",
      skipPredicate: true,
      binding: {
        ariaLabel: "Weight tier",
        className: "settings-field settings-field-tier",
        disabled: Boolean(why("tier")),
        inputProps: { title: why("tier") ?? undefined },
        label: "Weight tier",
        onChange: (value) => update({ tier: value }),
        options: [
          { value: "", label: "Default (BF16 weights)" },
          ...tierRows.map((row) => ({
            value: row.tier,
            label: `${TIER_LABELS[row.tier] ?? row.tier}${row.installed ? "" : " — not installed"}`,
          })),
        ],
        value: settings.tier,
      },
    },
    {
      id: "yue2.computePolicy",
      skipPredicate: true,
      binding: {
        ariaLabel: "Compute precision",
        className: "settings-field",
        disabled: Boolean(why("computePolicy")),
        inputProps: { title: why("computePolicy") ?? undefined },
        labelNode: (
          <span className="yue2-field-label">
            Compute precision
            <span
              aria-label={COMPUTE_PRECISION_TIP}
              className="yue2-field-tip"
              role="img"
              tabIndex={0}
              title={COMPUTE_PRECISION_TIP}
            >
              <Icon.Info size={13} />
            </span>
          </span>
        ),
        onChange: (value) => update({ computePolicy: value }),
        options: [
          { value: "", label: "Choose compute precision" },
          { value: "auto", label: "Auto (BF16 model + FP32 VAE on GPU; FP32 on CPU)" },
          { value: "bf16", label: "BF16 (model + VAE on GPU)" },
          { value: "fp32", label: "FP32 (model + VAE)" },
        ],
        value: settings.computePolicy,
      },
    },
    {
      id: "yue2.decoder",
      skipPredicate: true,
      binding: {
        ariaLabel: "Decoder",
        className: "settings-field",
        disabled: Boolean(why("decoder")),
        inputProps: { title: why("decoder") ?? undefined },
        label: "Decoder",
        onChange: (value) => update({ decoder: value }),
        options: [
          { value: "", label: "Default (standard)" },
          { value: "standard", label: "Standard" },
          { value: "legacy", label: "Legacy (add-on install)" },
        ],
        value: settings.decoder,
      },
    },
    {
      id: "yue2.count",
      skipPredicate: true,
      binding: {
        ariaLabel: "Takes",
        className: "settings-field settings-field-count",
        disabled: Boolean(why("count")),
        inputTitle: why("count") ?? undefined,
        label: "Takes",
        max: MAX_TAKES,
        min: "1",
        onChange: (value) => update({ count: value }),
        value: settings.count,
      },
    },
  ];

  return (
    <div className="settings-bar audio-settings-bar yue2-settings">
      <GeneratedOptionPanel
        className="settings-bar-row"
        context={optionContext}
        items={items}
        registry={AUDIO_OPTION_REGISTRY}
        validationSummary={validationSummary}
      />
      {settings.decoder === "legacy" ? (
        <p className="yue2-muted">
          The legacy decoder is an add-on.{" "}
          <button
            className="audio-link"
            onClick={() =>
              createModelDownloadJob?.(model, {
                variant: settings.tier || undefined,
                choices: { decoder: "legacy" },
              })
            }
            type="button"
          >
            Install the legacy decoder
          </button>
        </p>
      ) : null}
    </div>
  );
}
