import assert from "node:assert/strict";
import test from "node:test";
import { readManifestModels, readPlan } from "../../measure-memory-catalog.mjs";
import { localStageCopies } from "./stage-local-cache.mjs";

test("Wan local staging selects only the exact requested pinned tier files", async () => {
  const plan = await readPlan();
  const models = await readManifestModels();
  assert.deepEqual(localStageCopies([
    "wan_2_2_i2v_14b:bf16:mlx:optimized",
    "wan_2_2_i2v_14b:q4:mlx:optimized",
    "wan_2_2_t2v_14b:q8:mlx:optimized",
  ], plan, models), [
    ["models--SceneWorks--wan2.2-i2v-a14b-mlx/snapshots/c6c786170031eccc3a1fac0f98f1ad4ff988271e", "bf16/*", "q4/*"],
    ["models--SceneWorks--wan2.2-t2v-a14b-mlx/snapshots/991eb255c544bbb2e1f1e07da4355c2f0a5337b7", "q8/*"],
  ]);
  assert.deepEqual(localStageCopies([
    "wan_2_2_i2v_14b:q4:mlx:optimized",
    "wan_2_2_i2v_14b:q4:mlx:optimized",
  ], plan, models), [
    ["models--SceneWorks--wan2.2-i2v-a14b-mlx/snapshots/c6c786170031eccc3a1fac0f98f1ad4ff988271e", "q4/*"],
  ]);
  assert.throws(() => localStageCopies([], plan, models), /explicit MLX anchor keys/);
  assert.throws(() => localStageCopies(["wan_2_2_t2v_14b:q4:candle:resident"], plan, models), /supports MLX/);
});
