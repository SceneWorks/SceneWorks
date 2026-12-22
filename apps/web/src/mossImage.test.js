import { describe, expect, it } from "vitest";
import { buildImageJobRequest } from "./imageJobRequest.js";
import { mossBaseDefaults, mossDefaults, mossWireOptions, mossPresetWithOrdinarySettings } from "./mossImage.js";
import { mossAccelerationAvailable, mossComponentState } from "./mossImageComponents.js";
import { mossAccelerationChoices, mossAccelerationDeclared, mossSamplingModel } from "./mossImageStudio.js";
import { schedulerOptionsFromModel } from "./samplerOptions.js";
import { mossSeededRecipeReplay } from "./mossImageReplay.js";
import { recipeToStudioPatch } from "./screens/imageStudio/recipeToStudioPatch.js";
import candidate from "./testUtils/catalogBaseline/candidate-catalog.json";
const state = (more = {}) => ({ model: "moss_image_sft", mode: "text_to_image", promptToSend: '日本語 <tag> {"items": [{"yxyx": [0,0,1,1]}]}', resolution: "1024x1024", width: 1024, height: 1024, count: 2, seed: "42", posePayload: [], referenceAssetIds: [], loras: [], sampler: "default", scheduler: "default", schedulerShift: 5, supportsSchedulerShift: true, guidanceOverride: 3, stepsOverride: 50, guidanceMethod: "cfg", negativePrompt: "", flashAttn: true, ...more });
// SW-7032: the 8-step control is offered by the served catalog fact (the package the checkbox selects
// is a declared conditional purpose of the entry), never by a model-id literal.
describe("MOSS 8-step acceleration availability", () => {
  const purposes = (id) => {
    const entry = candidate.models.find((model) => model.id === id);
    return Object.fromEntries((entry.conditionalComponents ?? []).flatMap((component) =>
      (component.requiredFor ?? []).map((purpose) => [purpose, { installState: "missing" }])));
  };
  it("follows the declared package, not the checkpoint id", () => {
    expect(mossAccelerationAvailable({ id: "moss_image_sft", conditionalPurposes: purposes("moss_image_sft") })).toBe(true);
    expect(mossAccelerationAvailable({ id: "moss_image_base", conditionalPurposes: {} })).toBe(false);
    expect(mossAccelerationAvailable({ id: "moss_image_sft" })).toBe(false);
    expect(mossAccelerationAvailable({ id: "imported_moss", conditionalPurposes: { moss_turbo8_bf16: {} } })).toBe(true);
  });
  it("offers Base both 8-step packages and keeps 4-step on SFT", () => {
    const choices = (id) => mossAccelerationChoices({ id, conditionalPurposes: purposes(id) }).map(({ value }) => value);
    expect(choices("moss_image_base")).toEqual(["turbo8_bf16", "dmd2_bf16"]);
    expect(choices("moss_image_sft")).toEqual(["turbo8_bf16", "dmd2_bf16", "turbo4_bf16"]);
  });
  it("adds DMD2's own schedule to the scheduler menu only while DMD2 is on", () => {
    const model = { id: "serenity", family: "moss_image", limits: { schedulers: ["moss_training_grid", "simple"] } };
    expect(mossSamplingModel(model, { acceleration: "dmd2_bf16" }).limits.schedulers).toEqual(["default", "moss_training_grid", "simple"]);
    expect(mossSamplingModel(model, { acceleration: "turbo8_bf16" })).toBe(model);
  });
  it("adds DMD2's schedule to the backend menus an imported checkpoint carries", () => {
    const menu = { samplers: ["euler", "lcm"], schedulers: ["moss_training_grid", "simple"] };
    const model = { id: "serenity", family: "moss-image", policyModel: "moss_image_base", limits: menu, mlx: { limits: menu }, candle: { limits: menu } };
    const dmd2 = mossSamplingModel(model, { acceleration: "dmd2_bf16" });
    for (const backend of ["mlx", "candle"]) {
      expect(schedulerOptionsFromModel(dmd2, backend)).toContain("default");
      expect(schedulerOptionsFromModel(model, backend)).not.toContain("default");
    }
  });
  it("offers only the precisions the checkpoint declares a package for", () => {
    const imported = { conditionalPurposes: { moss_turbo8_bf16: {}, moss_dmd2_bf16: {} } };
    expect(["turbo8_bf16", "turbo8_fp32", "full_fp32"].filter((value) => mossAccelerationDeclared(imported, value))).toEqual(["turbo8_bf16"]);
    const sft = { conditionalPurposes: purposes("moss_image_sft") };
    expect(["turbo4_bf16", "turbo4_fp32", "turbo8_fp32", "full_fp32"].every((value) => mossAccelerationDeclared(sft, value))).toBe(true);
  });
});
describe("MOSS product transport", () => {
 it("preserves exact multilingual/tag/JSON prompt and explicit OFF for normal/batch", () => { const input=state(), normal=buildImageJobRequest(input); expect(buildImageJobRequest({...input})).toEqual(normal); expect(normal.prompt).toBe(input.promptToSend); expect(normal.advanced.mossImage).toEqual(mossBaseDefaults()); expect(normal.advanced.steps).toBe(50); });
 it.each(["unmerged_bf16", "full_fp32"])("transports %s without incompatible hidden controls", (acceleration) => { const result=buildImageJobRequest(state({mossImage:{acceleration,uncond_skip_layers:[],training_shift:1,slg:{layers:[22],scale:1,start:0,stop:1}},mossDmdSteps:6})); expect(result.advanced.mossImage).toEqual({acceleration,max_sequence_length:4096}); expect(result.advanced.steps).toBe(6); for(const key of ["sampler","scheduler","guidanceScale","schedulerShift","guidanceMethod"]) expect(result.advanced).not.toHaveProperty(key); });
 it.each(["turbo4_bf16", "turbo4_fp32", "turbo8_bf16", "turbo8_fp32"].flatMap(acceleration => ["euler", "er_sde"].flatMap(sampler => ["moss_training_grid", "simple", "beta", "normal", "sgm_uniform"].map(scheduler => [acceleration, sampler, scheduler]))))("transports experimental %s %s/%s choices", (acceleration, sampler, scheduler) => {
  const steps = acceleration.startsWith("turbo4_") ? 4 : 8;
  const result = buildImageJobRequest(state({ mossImage: { acceleration }, mossDmdSteps: steps, sampler, scheduler }));
  expect(result.advanced).toMatchObject({ steps, sampler, scheduler, mossImage: { acceleration } });
  for (const key of ["guidanceScale", "schedulerShift", "guidanceMethod"]) expect(result.advanced).not.toHaveProperty(key);
 });
 it("sends DMD2 with its own schedule or a chosen one", () => {
  const sent=(scheduler)=>buildImageJobRequest(state({mossImage:{acceleration:"dmd2_bf16"},mossDmdSteps:8,sampler:"lcm",scheduler})).advanced;
  expect(sent("default")).toMatchObject({steps:8,sampler:"lcm",mossImage:{acceleration:"dmd2_bf16"}});
  expect(sent("default")).not.toHaveProperty("scheduler");
  expect(sent("simple")).toMatchObject({sampler:"lcm",scheduler:"simple"});
  for(const key of ["guidanceScale","schedulerShift","guidanceMethod"]) expect(sent("simple")).not.toHaveProperty(key);
 });
 // ComfyUI's MOSS template and the Serenity recipe skip layer 22 from the unconditional pass for 0-0.5.
 it("defaults fresh state's unconditional skip to the first half and keeps a chosen or omitted window", () => {
  expect(mossWireOptions(mossDefaults())).toMatchObject({uncond_skip_start:0,uncond_skip_stop:0.5});
  // A restored setting saved before the window existed keeps that omission (SLG's window, else the run).
  const restored = mossWireOptions({acceleration:"off",uncond_skip_layers:[22]});
  expect(restored).not.toHaveProperty("uncond_skip_start");
  expect(restored).not.toHaveProperty("uncond_skip_stop");
  expect(mossWireOptions({acceleration:"turbo8_bf16",uncond_skip_start:0.1,uncond_skip_stop:0.9})).toMatchObject({uncond_skip_start:0.1,uncond_skip_stop:0.9});
  for (const acceleration of ["unmerged_bf16","full_fp32"]) {
   const wire = mossWireOptions({acceleration,uncond_skip_start:0.1,uncond_skip_stop:0.9});
   expect(wire).not.toHaveProperty("uncond_skip_start");
   expect(wire).not.toHaveProperty("uncond_skip_stop");
  }
 });
 // A preset's top-level steps, Guidance and Schedule shift are what Preset Manager edits and what an
 // accelerated render used; a flow preset also keeps its active options and negative prompt.
 it("applies an accelerated preset from its edited top-level values and active options", () => {
  const ordinary = { options: { acceleration: "off", training_shift: 2, slg: { layers: [22], scale: 2, start: 0, stop: 0.5 } }, steps: 40, guidanceScale: 3, negativePrompt: "ordinary negative", schedulerShift: 6 };
  const preset = (acceleration, extra = {}) => mossPresetWithOrdinarySettings({ id: "p", defaults: { mossImage: { acceleration, max_sequence_length: 2048 }, steps: 12, guidanceScale: 6, schedulerShift: 7, negativePrompt: "bad ugly blurry", mossOrdinarySettings: ordinary, ...extra } }).defaults;
  for (const acceleration of ["turbo8_bf16", "turbo4_bf16", "dmd2_bf16"]) {
   expect(preset(acceleration)).toMatchObject({ mossDmdSteps: 12, mossAccelGuidance: 6, mossAccelShift: 7, negativePrompt: "bad ugly blurry", mossImage: { acceleration, max_sequence_length: 2048 }, steps: 40, guidanceScale: 3, schedulerShift: 6 });
   expect(preset(acceleration).mossImage).not.toHaveProperty("slg");
   expect(preset(acceleration).mossImage).not.toHaveProperty("training_shift");
  }
  // A stale copy saved beside the edited top-level values never wins.
  expect(preset("turbo8_bf16", { mossAccelGuidance: 4, mossAccelShift: 3, mossDmdSteps: 8 })).toMatchObject({ mossDmdSteps: 12, mossAccelGuidance: 6, mossAccelShift: 7 });
  const dmd = preset("unmerged_bf16", { guidanceScale: undefined, schedulerShift: undefined, steps: 6 });
  expect(dmd).toMatchObject({ mossDmdSteps: 6, negativePrompt: "ordinary negative", mossImage: { acceleration: "unmerged_bf16", training_shift: 2 } });
  expect(dmd).not.toHaveProperty("mossAccelGuidance");
  // An API-authored flow preset without ordinary settings still fills the accelerated controls.
  expect(mossPresetWithOrdinarySettings({ defaults: { mossImage: { acceleration: "turbo8_bf16" }, steps: 10, guidanceScale: 4 } }).defaults).toMatchObject({ mossDmdSteps: 10, mossAccelGuidance: 4, mossAccelShift: null });
 });
 it("preserves [] versus null and never derives acceleration from installed assets", () => { expect(mossWireOptions({uncond_skip_layers:[]}).uncond_skip_layers).toEqual([]); expect(mossWireOptions({uncond_skip_layers:null}).uncond_skip_layers).toBeNull(); expect(mossComponentState({}, {acceleration:"off"}).ready).toBe(true); expect(mossComponentState({}, {acceleration:"full_fp32"}).ready).toBe(false); });
 it("keeps CFG0 negative and exact empty/null layer selections in normal and batch payloads", () => {
  for(const layers of [[],null]) { const input=state({guidanceOverride:0,negativePrompt:"unconditional 日本語",mossImage:{acceleration:"off",uncond_skip_layers:layers,slg:{layers:[],scale:0.5,start:0,stop:1}}});
   const result=buildImageJobRequest(input); expect(result.negativePrompt).toBe(input.negativePrompt); expect(result.advanced.guidanceScale).toBe(0); expect(result.advanced.mossImage.uncond_skip_layers).toEqual(layers); expect(result.advanced.mossImage.slg.layers).toEqual([]); expect(buildImageJobRequest({...input,promptToSend:"batch row"}).advanced).toEqual(result.advanced);
  }
 });
 it("sends an INT8 attention opt-in for text-to-image, and nothing when it is off", () => { const lossyAttention={int8:{}}; expect(buildImageJobRequest(state({lossyAttention})).advanced.lossyAttention).toEqual(lossyAttention); expect(buildImageJobRequest(state()).advanced).not.toHaveProperty("lossyAttention"); });
 it("never emits stale MOSS options for another model", () => { expect(buildImageJobRequest(state({model:"iris_3b",mossImage:{acceleration:"full_fp32"}})).advanced).not.toHaveProperty("mossImage"); });
 it("keeps the integrated FLUX3 and MOSS transports independent without dropping reference or nullable-axis intent", () => {
  const layout={version:1,boxes:[{id:"remove",desc:"vase",from:"ref_image_0",reference_id:"slot-a",src_bbox:[0,0,0.5,0.5],tgt_bbox:null}]};
  const flux=buildImageJobRequest(state({model:"flux3_klein",selectedModel:{id:"flux3_klein",family:"flux3",type:"image"},mode:"edit_image",multiReference:true,supportsImg2img:false,width:null,height:1024,referenceAssetIds:["same-asset","same-asset"],flux3ReferenceIds:["slot-a","slot-b"],flux3Layout:layout,mossImage:{acceleration:"full_fp32"}}));
  expect(flux.referenceAssetIds).toEqual(["same-asset","same-asset"]);expect(flux.advanced.flux3_reference_ids).toEqual(["slot-a","slot-b"]);expect(flux.advanced.flux3_layout).toEqual(layout);expect(flux).not.toHaveProperty("width");expect(flux.height).toBe(1024);expect(flux.advanced).not.toHaveProperty("mossImage");expect(flux.advanced).not.toHaveProperty("img2imgStrength");
  const moss=buildImageJobRequest(state({mossImage:{acceleration:"full_fp32"},mossDmdSteps:6,flux3Layout:layout,flux3ReferenceIds:["slot-a","slot-b"]}));
  expect(moss.advanced.mossImage.acceleration).toBe("full_fp32");expect(moss.advanced.steps).toBe(6);expect(moss.advanced).not.toHaveProperty("flux3_layout");expect(moss.advanced).not.toHaveProperty("flux3_reference_ids");
 });
 it.each([0, 100])("uses saved batch base %i when Keep seed selects a nonfirst MOSS image", (base) => {
  const recipe={model:"moss_image_sft",prompt:"cat",seed:base,normalizedSettings:{count:2},rawAdapterSettings:{promptBatch:["cat","dog"]}};
  const asset={recipe:{prompt:"dog",seed:base+2},generationSet:{recipe}};
  const replay=mossSeededRecipeReplay(asset,recipe,asset.recipe.seed);
  expect(recipe.seed).toBe(base);expect(asset.recipe.seed).toBe(base+2);
  expect(replay.recipe).toBe(recipe);
  expect(recipe.rawAdapterSettings.promptBatch.flatMap(prompt=>Array.from({length:2},()=>prompt)).map((prompt,index)=>[prompt,replay.replaySeed+index]))
   .toEqual([["cat",base],["cat",base+1],["dog",base+2],["dog",base+3]]);
 });
 it("replays only the selected image when its original batch base was not saved", () => {
  const recipe={model:"moss_image_sft",prompt:"dog",seed:102,normalizedSettings:{count:2},rawAdapterSettings:{promptBatch:["cat","dog"],styleId:"paint",stylePrompt:"cat"}};
  const replay=mossSeededRecipeReplay({recipe},recipe,102);
  expect(replay).toMatchObject({replaySeed:102,recipe:{prompt:"dog",normalizedSettings:{count:1},rawAdapterSettings:{}}});
  expect(recipe.rawAdapterSettings.promptBatch).toEqual(["cat","dog"]);
  expect(mossSeededRecipeReplay({recipe},recipe,null)).toEqual({recipe,replaySeed:null});
 });
 it("replays only a later image of an appearance-composed batch when its base seed was not saved", () => {
  const rawAdapterSettings={promptBatch:["cat, noir","dog, noir"],styleId:"paint",stylePrompt:"cat",appearance:{looks:["noir"]},
   appearancePrompt:"cat",appearanceNegativePrompt:"blur",appearancePromptBatch:["cat","dog"]};
  const recipe={model:"moss_image_sft",mode:"text_to_image",prompt:"dog, noir",negativePrompt:"blur, color",seed:102,normalizedSettings:{count:2},rawAdapterSettings};
  const before=structuredClone(recipe);
  const replay=mossSeededRecipeReplay({recipe},recipe,102);
  const {values,flags}=recipeToStudioPatch({id:"launch",view:"Image",...replay},{model:"moss_image_sft",recipeMode:(item)=>item.mode});
  expect(values).toMatchObject({prompt:"dog, noir",negativePrompt:"blur, color",seed:"102",count:1,batchMode:false,styleId:null});
  expect(values).not.toHaveProperty("batchPromptsText");
  expect(flags.clearGeneralStack).toBe(true);
  expect(recipe).toEqual(before);
 });
 it("keeps the batch base seed for a finetune using its selected base policy", () => {
  const recipe={model:"serenity",prompt:"second row",seed:10,normalizedSettings:{count:2},rawAdapterSettings:{promptBatch:["first row","second row"]}};
  const asset={recipe:{prompt:"second row",seed:12},generationSet:{recipe}};
  const replay=mossSeededRecipeReplay(asset,recipe,12,{id:"serenity",policyModel:"moss_image_base"});
  expect(replay.replaySeed).toBe(10);
  expect(replay.recipe.model).toBe("serenity");
  expect(replay.recipe.rawAdapterSettings.promptBatch).toEqual(["first row","second row"]);
 });
});
