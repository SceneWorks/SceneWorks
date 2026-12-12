import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { DESCRIBE_MODELS } from "./components/DatasetPromptBatchDialog.jsx";
import { H3_EXPANDER_DESCRIBER_MODEL_ID } from "./h3ExpanderModelStore.js";
import { describerChoice, parseDescriberChoice, QWEN38_DESCRIBER, TIERED_DESCRIBERS } from "./tieredDescribers.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const core = readFileSync(resolve(HERE, "../../../crates/sceneworks-core/src/dataset_batch_describe.rs"), "utf8");

// The Rust expression `source` as the strings it holds: a literal, a list, or a constant (by name,
// optionally borrowed) holding one.
function rustStrings(source) {
  const constant = source.match(/^&?([A-Z][A-Z0-9_]*)$/)?.[1];
  if (constant) {
    const value = core.match(new RegExp(`const ${constant}: [^=]+=\\s*([^;]+);`))?.[1];
    expect(value, `${constant} must be declared in dataset_batch_describe.rs`).toBeTruthy();
    return rustStrings(value.trim());
  }
  return [...source.matchAll(/"([^"]*)"/g)].map((match) => match[1]);
}

// sceneworks-core's `TIERED_DESCRIBERS`, in order.
function coreDescribers() {
  const table = core.match(/const TIERED_DESCRIBERS: &\[TieredDescriber\] = &\[([^\]]*)\];/)?.[1];
  expect(table, "dataset_batch_describe.rs must declare TIERED_DESCRIBERS").toBeTruthy();
  return [...table.matchAll(/[A-Z][A-Z0-9_]*/g)].map(([row]) => {
    const body = core.match(new RegExp(`const ${row}: TieredDescriber = TieredDescriber \\{([\\s\\S]*?)\\n\\};`))?.[1];
    expect(body, `${row} must be a TieredDescriber`).toBeTruthy();
    const field = (name) => rustStrings(body.match(new RegExp(`\\n\\s+${name}:\\s*(&\\[[^\\]]*\\]|[^,]+),`))[1]);
    return {
      id: field("model_id")[0],
      repo: field("repo")[0],
      tiers: field("tiers"),
      defaultTier: field("default_tier")[0],
    };
  });
}

describe("describers with tiers", () => {
  // h3ExpanderModelStore keeps the id as a literal so the describer table stays out of the first-paint bundle.
  it("the MiniMax-H3 expander names the Qwen3.8 describer by its catalog id", () => {
    expect(H3_EXPANDER_DESCRIBER_MODEL_ID).toBe(QWEN38_DESCRIBER.id);
  });

  it("match sceneworks-core's table", () => {
    expect(TIERED_DESCRIBERS.map(({ id, repo, tiers }) => ({
      id, repo, tiers: tiers.map(([tier]) => tier), defaultTier: tiers[0][0],
    }))).toEqual(coreDescribers());
  });

  it("are all offered by Create Prompt Batch from Dataset", () => {
    expect(DESCRIBE_MODELS.filter((entry) => entry.tiers).map((entry) => entry.id))
      .toEqual(TIERED_DESCRIBERS.map((entry) => entry.id));
  });

  it("round-trip a picker choice and leave the other choices alone", () => {
    for (const describer of TIERED_DESCRIBERS) {
      for (const [tier] of describer.tiers) {
        expect(parseDescriberChoice(describerChoice(describer, tier))).toEqual({ describer, tier });
      }
    }
    expect(describerChoice(QWEN38_DESCRIBER, "q8")).toBe("qwen38:q8");
    for (const other of ["default", "loop", "unknown:q4"]) expect(parseDescriberChoice(other)).toBeNull();
  });
});
