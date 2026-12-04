import { SamplingFields, TriStateSelect } from "./LabFields.jsx";
import React from "react";
import { AdvancedSection } from "../../components/AdvancedSection.jsx";
import { MAX_DECODE_TILE_FRAMES, MIN_ATTENTION_CHUNK_ELEMENTS, SAMPLING_TOKEN_DEFAULTS } from "../../yue2Lab.js";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { AUDIO_OPTION_REGISTRY } from "../../optionPanels/audioSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";

export function Yue2AdvancedPanel({
  update,
  settings,
  why,
  validationSummary,
}) {
  const optionContext = buildOptionContext({
    model: { type: "audio", family: "yue2" },
  });

  const coreItems = [
    {
      id: "yue2.seed",
      skipPredicate: true,
      binding: {
        ariaLabel: "Seed",
        disabled: Boolean(why("seed")),
        inputTitle: why("seed") ?? undefined,
        label: "Seed",
        placeholder: "Random",
        step: "1",
        value: settings.seed,
        onChange: (value) => update({ seed: value }),
      },
    },
    {
      id: "yue2.cfgScale",
      skipPredicate: true,
      binding: {
        ariaLabel: "Guidance",
        disabled: Boolean(why("cfgScale")),
        inputTitle: why("cfgScale") ?? undefined,
        label: "Guidance (CFG)",
        placeholder: "Model default",
        step: "0.1",
        value: settings.cfgScale,
        onChange: (value) => update({ cfgScale: value }),
      },
    },
    {
      id: "yue2.steps",
      skipPredicate: true,
      binding: {
        ariaLabel: "ODE steps",
        disabled: Boolean(why("steps")),
        inputTitle: why("steps") ?? undefined,
        label: "Acoustic ODE steps",
        max: "10000",
        min: "1",
        placeholder: "Model default",
        step: "1",
        value: settings.steps,
        onChange: (value) => update({ steps: value }),
      },
    },
    {
      id: "yue2.arMode",
      skipPredicate: true,
      binding: {
        ariaLabel: "AR mode",
        disabled: Boolean(why("arMode")),
        inputProps: { title: why("arMode") ?? undefined },
        label: "AR mode",
        value: settings.arMode,
        onChange: (value) => update({ arMode: value }),
        options: [
          { value: "", label: "Native (default)" },
          { value: "experimentalFp8", label: "Experimental FP8 AR (CUDA sm_89+, bf16 only)" },
        ],
      },
    },
    {
      id: "yue2.offloadPolicy",
      skipPredicate: true,
      binding: {
        ariaLabel: "Offload",
        disabled: Boolean(why("offloadPolicy")),
        inputProps: { title: why("offloadPolicy") ?? undefined },
        label: "Offload",
        value: settings.offloadPolicy,
        onChange: (value) => update({ offloadPolicy: value }),
        options: [
          { value: "", label: "Default (resident)" },
          { value: "resident", label: "Resident" },
          { value: "sequential", label: "Sequential (offload the AR stage)" },
        ],
      },
    },
  ];

  const memoryItems = [
    {
      key: "stage-residency",
      render: () => (
        <TriStateSelect
          label="Stage residency"
          reason={why("memory.acoustic")}
          onChange={(value) => update({ stageResidency: value })}
          value={settings.stageResidency}
        />
      ),
    },
    {
      key: "chunk-attention",
      render: () => (
        <TriStateSelect
          label="Chunked attention"
          reason={why("memory.acoustic")}
          onChange={(value) => update({ chunkAttention: value })}
          value={settings.chunkAttention}
        />
      ),
    },
    {
      id: "yue2.memory.attentionChunkSize",
      skipPredicate: true,
      binding: {
        ariaLabel: "Attention chunk size",
        disabled: settings.chunkAttention !== "on" || Boolean(why("memory.acoustic")),
        inputTitle: why("memory.acoustic") ?? undefined,
        label: "Attention chunk size",
        min: MIN_ATTENTION_CHUNK_ELEMENTS,
        placeholder: `≥ ${MIN_ATTENTION_CHUNK_ELEMENTS} (with chunked attention on)`,
        value: settings.attentionChunkSize,
        onChange: (value) => update({ attentionChunkSize: value }),
      },
    },
    {
      key: "tile-vae-decode",
      render: () => (
        <TriStateSelect
          label="Tiled decode"
          reason={why("memory.decode")}
          onChange={(value) => update({ tileVaeDecode: value })}
          value={settings.tileVaeDecode}
        />
      ),
    },
    {
      id: "yue2.memory.decodeTileEdge",
      skipPredicate: true,
      binding: {
        ariaLabel: "Decode tile",
        disabled: settings.tileVaeDecode !== "on" || Boolean(why("memory.decode")),
        inputTitle: why("memory.decode") ?? undefined,
        label: "Decode tile (frames)",
        max: MAX_DECODE_TILE_FRAMES,
        min: "1",
        placeholder: "1–1024 (with tiled decode on)",
        value: settings.decodeTileEdge,
        onChange: (value) => update({ decodeTileEdge: value }),
      },
    },
  ];

  return (
    <AdvancedSection
      hint="Sampling, guidance, seed, synthesis steps, AR mode, compute precision and memory"
      onToggle={() => update({ advancedOpen: !settings.advancedOpen })}
      open={settings.advancedOpen}
    >
      <GeneratedOptionPanel
        className="yue2-grid"
        context={optionContext}
        items={coreItems}
        registry={AUDIO_OPTION_REGISTRY}
        validationSummary={validationSummary}
      />
      <SamplingFields
        defaults={SAMPLING_TOKEN_DEFAULTS.scoreSampling}
        disabled={settings.planSource !== "sample" || settings.planning === "off"}
        label="Score planning sampling"
        reason={why("scoreSampling")}
        onChange={(value) => update({ scoreSampling: value })}
        value={settings.scoreSampling}
      />
      <SamplingFields
        defaults={SAMPLING_TOKEN_DEFAULTS.semanticSampling}
        label="Semantic sampling"
        reason={why("semanticSampling")}
        onChange={(value) => update({ semanticSampling: value })}
        value={settings.semanticSampling}
      />
      <fieldset className="yue2-fieldset">
        <legend>Memory</legend>
        <GeneratedOptionPanel
          className="yue2-grid"
          context={optionContext}
          items={memoryItems}
          registry={AUDIO_OPTION_REGISTRY}
          validationSummary={validationSummary}
        />
      </fieldset>
    </AdvancedSection>
  );
}
