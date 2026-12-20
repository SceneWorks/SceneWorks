// The projected H3 protection options. Native admission remains responsible for the
// actual loaded weights, tensor layout, and sampler schedule.
export const H3_LIGHTING_BLOCKS = [31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 44, 47];

const isObject = (value) => Boolean(value && typeof value === "object" && !Array.isArray(value));
const hasUnknownKey = (object, keys) => Object.keys(object).some((key) => !keys.includes(key));
export const isH3ProjectAssetId = (value) => typeof value === "string" && /^[a-z0-9_-]+$/i.test(value);

export function h3ProtectionDefaults(preset, steps) {
  return {
    front: preset === "gentle" || preset === "strong" ? { frame: "origin", startStep: Math.floor(steps / 2) } : null,
    trailing: preset === "strong" ? { frame: "tail", startStep: 0 } : null,
  };
}

export function resolveH3Protection(raw, { steps, heldPlanes, newPlanes, veda }) {
  if (raw == null) return { protection: null };
  const fail = (error) => ({ error });
  if (!isObject(raw) ||
      hasUnknownKey(raw, ["preset", "scene", "sceneAssetId", "front", "trailing", "contextNoise", "attention"])) {
    return fail("Choose valid scene protection settings.");
  }
  const { preset = "custom", scene = "inherit", sceneAssetId, contextNoise = 0, attention } = raw;
  if (!["custom", "gentle", "strong"].includes(preset) || !["inherit", "replace", "reset"].includes(scene)) {
    return fail("Choose an available protection preset and scene reference.");
  }
  if (scene === "replace" ? !isH3ProjectAssetId(sceneAssetId) : sceneAssetId != null) {
    return fail("Choose a saved take for the replacement scene reference.");
  }
  const defaults = h3ProtectionDefaults(preset, steps);
  const front = raw.front === undefined ? defaults.front : raw.front;
  const trailing = raw.trailing === undefined ? defaults.trailing : raw.trailing;
  for (const anchor of [front, trailing]) {
    if (anchor === null) continue;
    if (!isObject(anchor) || hasUnknownKey(anchor, ["frame", "startStep"]) ||
        !["origin", "tail"].includes(anchor.frame) ||
        !Number.isInteger(anchor.startStep) || anchor.startStep < 0 || anchor.startStep >= steps) {
      return fail(`Each scene anchor must start from step 0 through ${steps - 1}.`);
    }
  }
  if ((front || trailing) && (scene === "reset" || (scene === "inherit" && !heldPlanes))) {
    return fail("Choose an inherited or replacement scene before enabling an anchor.");
  }
  if (scene === "reset" && !newPlanes) return fail("Starting a new scene needs at least one generated video plane.");
  if (!Number.isFinite(contextNoise) || contextNoise < 0 || contextNoise > 1 || (contextNoise > 0 && !heldPlanes)) {
    return fail("Context noise must be between 0 and 1 and needs retained motion above zero.");
  }
  let resolvedAttention = null;
  if (attention != null) {
    if (!isObject(attention) || hasUnknownKey(attention, ["balance", "blocks"]) ||
        !Number.isFinite(attention.balance) || attention.balance < 0) {
      return fail("Set a nonnegative attention balance.");
    }
    const blocks = attention.blocks ?? H3_LIGHTING_BLOCKS;
    if (!Array.isArray(blocks) || (attention.balance !== 1 && !blocks.length) ||
        new Set(blocks).size !== blocks.length || blocks.some((block) => !Number.isInteger(block) || block < 0 || block > 49)) {
      return fail("Choose distinct attention blocks from 0 through 49.");
    }
    if (attention.balance !== 1 && (!(front || trailing) || heldPlanes <= Number(Boolean(front)) || !newPlanes)) {
      return fail("Attention balance needs an active scene anchor and retained motion beyond that anchor.");
    }
    resolvedAttention = { balance: attention.balance, blocks };
  }
  if (veda && (trailing?.startStep > 0 || (resolvedAttention && resolvedAttention.balance !== 1))) {
    return fail("Turn off Veda to use delayed end protection or custom attention balance.");
  }
  return {
    protection: {
      preset,
      scene,
      ...(sceneAssetId != null ? { sceneAssetId } : {}),
      front,
      trailing,
      contextNoise,
      attention: resolvedAttention,
    },
  };
}
