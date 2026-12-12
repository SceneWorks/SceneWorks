// The image describers that come in tiers, one row each: the web copy of sceneworks-core's
// `TIERED_DESCRIBERS` (tieredDescribers.test.js keeps the two equal). Create Prompt Batch from
// Dataset and "Prompt from image" both offer every row. Refine prompt and the MiniMax-H3-Image
// expander run only QWEN38_DESCRIBER.
//   id, repo   the catalog id, and the request's `model` value on every tier
//   tiers      [`variant`, label], the first is the default; sizes come from the catalog
//   label      the describer's name in Create Prompt Batch from Dataset
//   name       the model's name in the prompt tools' pickers
//   choiceKey  its prefix in those pickers' option values
//   tierHint   optional note under the tier choice
export const QWEN38_DESCRIBER = {
  id: "vision_describe_qwen3_8_27b",
  repo: "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
  tiers: [["q4", "q4"], ["q8", "q8"], ["bf16", "Full precision"]],
  label: "Vision Describer (Qwen3.8-27B)",
  name: "Qwen3.8-27B",
  choiceKey: "qwen38",
  tierHint: "q4 is the fastest tier. Full precision takes about twice as long per image.",
};

export const QWEN4_DESCRIBER = {
  id: "vision_describe_qwen4_35b_a3b",
  repo: "aimeri/Qwen4-35B-A3B-heretic",
  tiers: [["q4", "q4"], ["q8", "q8"], ["bf16", "Full precision"]],
  label: "Vision Describer (Qwen4-35B-A3B)",
  name: "Qwen4-35B-A3B",
  choiceKey: "qwen4",
  tierHint: "Sizes are downloads. Part of each is a lookup table that stays on disk and is read while the model runs, so a slow external drive slows every image.",
};

export const GEMMA4_31B_DESCRIBER = {
  id: "vision_describe_gemma4_31b",
  repo: "huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2",
  tiers: [["q4", "q4"], ["q8", "q8"], ["bf16", "Full precision"]],
  label: "Vision Describer (Gemma 4 31B)",
  name: "Gemma 4 31B",
  choiceKey: "gemma4-31b",
  tierHint: "q4 is the fastest tier. Full precision needs 80+ GB of GPU or unified memory.",
};

export const GEMMA4_26B_A4B_DESCRIBER = {
  id: "vision_describe_gemma4_26b_a4b",
  repo: "huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated",
  tiers: [["q4", "q4"], ["q8", "q8"], ["bf16", "Full precision"]],
  label: "Vision Describer (Gemma 4 26B-A4B)",
  name: "Gemma 4 26B-A4B",
  choiceKey: "gemma4-26b-a4b",
  tierHint: "Mixture-of-experts model (~4B active per token); faster than 31B at every tier.",
};

export const TIERED_DESCRIBERS = [
  QWEN38_DESCRIBER,
  QWEN4_DESCRIBER,
  GEMMA4_31B_DESCRIBER,
  GEMMA4_26B_A4B_DESCRIBER,
];

// The describer's tiers installed on this host; `model` is its catalog entry.
export function installedDescriberTiers(describer, model) {
  return describer.tiers.filter(([tier]) => model?.variants?.some(
    (row) => row.variant === tier && row.installState === "installed" && !row.pendingArtifact,
  ));
}

// A picker's option value for one tier of a describer, and back: `{ describer, tier }`, or null
// for a value that names none of `describers`.
export function describerChoice(describer, tier) {
  return `${describer.choiceKey}:${tier}`;
}

export function parseDescriberChoice(value, describers = TIERED_DESCRIBERS) {
  const [key, tier] = value.split(":");
  const describer = tier && describers.find((entry) => entry.choiceKey === key);
  return describer ? { describer, tier } : null;
}
