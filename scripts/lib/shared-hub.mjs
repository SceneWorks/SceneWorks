// The shared Hugging Face hub every Mac app proof reads (SW-F366 E2): HF_HUB_CACHE, else the
// Tower models share mounted on both Macs. The product binds a library as HF_HOME/hub, so the hub
// must be a folder named hub; its parent is resolved like a linked HOME was.
import assert from "node:assert/strict";
import { realpath } from "node:fs/promises";
import path from "node:path";

export async function sharedHub(env) {
  const configured = path.resolve(env.HF_HUB_CACHE || "/Volumes/Models/huggingface/hub"); // dev-host: allow-path models mount, E2
  assert.ok(path.basename(configured) === "hub", "the Hugging Face hub must be a folder named hub (the product binds HF_HOME/hub)");
  let weights;
  try { weights = await realpath(path.dirname(configured)); } catch { assert.fail(`Hugging Face hub parent ${path.dirname(configured)} is unreachable; mount the models share or set HF_HUB_CACHE`); }
  return { weights, hub: path.join(weights, "hub") };
}
