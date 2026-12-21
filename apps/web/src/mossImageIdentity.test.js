import { describe, expect, it } from "vitest";
import { isMossImage, isMossImageCatalogEntry, isMossImageReplayId, modelPolicyId } from "./mossImageIdentity.js";
import { buildImageJobRequest } from "./imageJobRequest.js";

describe("MOSS image identity: served ModelSpec metadata vs isolated replay identity", () => {
  const selectedModel = { id: "serenity", policyModel: "moss_image_base" };
  it("uses the bound base for controls while preserving the imported id", () => {
    expect(modelPolicyId(selectedModel)).toBe("moss_image_base");
    expect(isMossImage(selectedModel)).toBe(true);
    expect(isMossImage({ id: "custom", family: "moss-image" })).toBe(false);
    const request = buildImageJobRequest({
      selectedModel, model: "serenity", mode: "text_to_image", promptToSend: "a pine forest",
      resolution: "512x512", width: 512, height: 512, count: 1, seed: "7",
      posePayload: [], referenceAssetIds: [], loras: [], sampler: "default", scheduler: "default",
      mossImage: { acceleration: "off", max_sequence_length: 2048 },
    });
    expect(request.model).toBe("serenity");
    expect(request.advanced.mossImage).toEqual({ acceleration: "off", max_sequence_length: 2048, uncond_skip_start: 0, uncond_skip_stop: 0.5 });
  });

  it("derives live catalog checks from served family/adapter metadata rather than id literals", () => {
    expect(isMossImageCatalogEntry({ id: "future_moss_v2", family: "moss_image", type: "image" })).toBe(true);
    expect(isMossImage({ id: "future_moss_v2", family: "moss_image", type: "image" })).toBe(true);
    expect(isMossImageCatalogEntry({ id: "imported_moss", adapter: "moss_image_sft" })).toBe(true);
    // An object carrying only a historical id without served family/adapter/policyModel is not matched.
    expect(isMossImageCatalogEntry({ id: "moss_image_base" })).toBe(false);
    expect(isMossImage({ id: "moss_image_base" })).toBe(false);
    // Offline recipe replay with bare recorded string ids remains supported.
    expect(isMossImageReplayId("moss_image_base")).toBe(true);
    expect(isMossImageReplayId("moss_image_sft")).toBe(true);
    expect(isMossImage("moss_image_sft")).toBe(true);
    expect(isMossImage("z_image_turbo")).toBe(false);
  });

  it.each(["crop", "pad"])("preserves %s in MOSS edits identified by selectedModel metadata", (fitMode) => {
    const unseenMoss = { id: "moss_image_nextgen", family: "moss_image", type: "image" };
    const request = buildImageJobRequest({
      selectedModel: unseenMoss,
      model: unseenMoss.id,
      mode: "edit_image",
      promptToSend: "change the sky to twilight",
      resolution: "512x512",
      width: 512,
      height: 512,
      count: 1,
      seed: "11",
      posePayload: [],
      sourceAssetId: "ref_1",
      referenceAssetIds: ["ref_1"],
      fitMode,
      loras: [{ id: "some_lora", weight: 1 }],
      sampler: "default",
      scheduler: "default",
      mossImageEdit: { reference_max_edge: 1024, use_kv_cache: true },
      mossImage: { max_sequence_length: 4096, training_shift: 1 },
    });
    expect(request.model).toBe("moss_image_nextgen");
    expect(request.sourceAssetId).toBeUndefined();
    expect(request.referenceAssetIds).toEqual(["ref_1"]);
    expect(request.fitMode).toBe(fitMode);
    expect(request.loras).toEqual([]);
    expect(request.advanced.mossImageEdit).toEqual({ reference_max_edge: 1024, use_kv_cache: true });
  });
});
