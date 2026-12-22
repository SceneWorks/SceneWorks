import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import React, { act } from "react";
import JSON5 from "json5";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, setInput, setSelect, setFileInput, unmountRoot } from "../testUtils/dom.js";

vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path) =>
      path === "/api/v1/host-capabilities"
        ? { memoryGb: 128, memoryKind: "unified", platform: "macos" }
        : {},
    ),
  };
});

import { AppContext } from "../context/AppContext.js";
import { configure, verifyReplayForm, labelledSelect } from '../testUtils/imageControls.js';
import { terminalBrowserDom } from '../testUtils/terminalBrowserDom.js';
import { ImageStudio } from "./ImageStudio.jsx";
import { openSettingsTab } from "./imageStudio/studioTestUtils.js";
import { apiFetch } from "../api.js";
import { CREATE_JOB_DEFINITIONS, makeCreateJob } from "../createJob.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const MANIFEST_PATH = resolve(HERE, "../../../../config/manifests/builtin.models.jsonc");
const manifestModels = JSON5.parse(readFileSync(MANIFEST_PATH, "utf8")).models;
const projectedModels = JSON.parse(readFileSync(resolve(HERE, "../testUtils/catalogBaseline/candidate-catalog.json"), "utf8")).models;
// Rust's real worker -> ProjectStore regression verifies this persisted recipe projection.
const BATCH_RECIPE = JSON.parse(readFileSync(resolve(HERE, "../../../../tests/fixtures/moss-batch-recipe.json"), "utf8"));
const installed = (id) => ({
  ...(id === "moss_image_sft" ? projectedModels.find((model) => model.id === id) : manifestModels.find((model) => model.id === id)),
  installState: "installed",
  usable: true,
  ...(id.startsWith("moss_image_") ? { capabilities: ["text_to_image", "edit_image"] } : {}),
});

const TURBO = { ...installed("moss_image_sft"), conditionalPurposes: { moss_dmd_unmerged_bf16: { installState: "installed" }, moss_dmd_full_fp32: { installState: "missing" }, moss_turbo4_bf16: { installState: "installed" }, moss_turbo4_fp32: { installState: "installed" }, moss_turbo8_bf16: { installState: "installed" }, moss_turbo8_fp32: { installState: "installed" } } };
const BASE = installed("moss_image_base");
const REWRITE_T2I = installed("qwen_image_2_1_pe_t2i");
const REWRITE_I2I = installed("qwen_image_2_1_pe_i2i");
const REFS = Array.from({ length: 11 }, (_, index) => ({
  id: `ref-${index}`,
  projectId: "project_1",
  type: "image",
  displayName: `Ref ${index}`,
  status: {},
}));

function baseContext(overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "My Project" },
    assets: REFS,
    characters: [],
    createImageJob: vi.fn(async () => ({ id: "job-1" })),
    downloadConditionalComponents: vi.fn(async () => ({ jobs: [] })),
    createPreset: vi.fn(async (payload) => ({ id: payload.id })),
    refinePrompt: vi.fn(),
    qwenRewritePrompt: vi.fn(async () => ({ refinedPrompt: "a long descriptive prompt" })),
    deleteAsset: vi.fn(),
    purgeAsset: vi.fn(),
    gpuOptions: [],
    imageModels: [TURBO, BASE],
    models: [TURBO, REWRITE_T2I, REWRITE_I2I],
    importAsset: vi.fn(),
    recentImageAssets: [],
    studioLaunch: null,
    imageLocalJobs: [],
    loras: [],
    jobAction: vi.fn(),
    rememberLocalGenerationJob: vi.fn(),
    setActiveView: vi.fn(),
    setPreviewAsset: vi.fn(),
    presets: [],
    requestedGpu: "",
    selectedAsset: null,
    setRequestedGpu: vi.fn(),
    updateAssetStatus: vi.fn(),
    ...overrides,
  };
}

const field = (container, labelText) => {
  const label = [...container.querySelectorAll("label")].find((node) =>
    node.textContent.trim().startsWith(labelText),
  );
  return label?.querySelector("input, select, textarea");
};
const buttonWithText = (text) =>
  [...document.body.querySelectorAll("button")].find((button) => button.textContent.includes(text));
const generateButton = () =>
  [...document.body.querySelectorAll("button")].find((button) => button.textContent.startsWith("Generate"));

describe("MOSS Image Studio", () => {
 let container, root;
 beforeEach(() => { global.IS_REACT_ACT_ENVIRONMENT = true; localStorage.clear(); ({root,container}=mountRoot()); });
 afterEach(async () => { await unmountRoot(root,container); vi.clearAllMocks(); });
 async function render(ctx=baseContext()) { await act(async () => root.render(<AppContext.Provider value={ctx}><ImageStudio /></AppContext.Provider>)); return ctx; }
 async function advanced() { await openSettingsTab("Sampling"); }
 // One settings tab is open at a time: open the tab that holds a control before reading it.
 const TAB={"Acceleration":"Model","Model":"Model","Variations":"Model","Upscale":"Upscale & finish"};
 for(const label of ["Sampler","Scheduler","Guidance","Schedule shift","Steps","Negative prompt","Unconditional skip layers","Unconditional skip start","Unconditional skip stop","SLG scale","SLG start","SLG stop","SLG layers","Context limit","Training shift","Acceleration precision","Seed"]) TAB[label]="Sampling";
 async function f(label) { await openSettingsTab(TAB[label]); return field(container,label); }
 async function toggleAcceleration() {
  const select = await f("Acceleration");
  await act(async () => setSelect(select, select.value === "off" ? "turbo8_bf16" : "off"));
 }
 // Open the tab first: a tab switch inside the same act() has not rendered the control yet.
 async function pick(label, value) { const select = await f(label); await act(async () => setSelect(select, value)); }
 // The original data-space sampler is a Sampler choice inside 8-step, not the 8-step default.
 async function selectOriginalEightStep() {
  await toggleAcceleration();
  await pick("Sampler", "default");
 }
 async function styleEl(find) { await openSettingsTab("Style"); return find(); }
 async function modelEl(find) { await openSettingsTab("Model"); return find(); }
 it("exposes SFT-only default-OFF and resets on manual model switch",async()=>{
  await render(); expect((await f("Acceleration"))?.value).toBe("off");
  await toggleAcceleration(); expect((await f("Acceleration")).value).toBe("turbo8_bf16");
  await openSettingsTab(TAB["Model"]);await act(async()=>setSelect(field(container,"Model"),BASE.id)); expect((await f("Acceleration"))).toBeUndefined();
  await openSettingsTab(TAB["Model"]);await act(async()=>setSelect(field(container,"Model"),TURBO.id)); expect((await f("Acceleration")).value).toBe("off");
 });
 it("gives an imported Base fine-tune every control Base has, with Euler / Simple and both 8-step LoRAs", async () => {
  const purposes={moss_turbo8_bf16:{installState:"installed"},moss_dmd2_bf16:{installState:"installed"}};
  // Projected as the API projects an import: the `moss-image` family spelling engine routing matches,
  // and each backend lane carrying the provider's sampler menus, which the studio reads first.
  const lane=(backend)=>({...BASE[backend],limits:{...BASE[backend]?.limits,samplers:BASE.limits.samplers,schedulers:BASE.limits.schedulers}});
  const model={...BASE,id:"moss_serenity",name:"MOSS Serenity",family:"moss-image",policyModel:BASE.id,conditionalPurposes:purposes,mlx:lane("mlx"),candle:lane("candle")};
  const ctx=await render(baseContext({imageModels:[model],models:[model]}));
  await pick("Scheduler","simple");
  expect(await f("Unconditional skip layers")).toBeTruthy();
  const toggle=[...container.querySelectorAll("label")].find((node)=>node.textContent.trim().startsWith("Skip-layer guidance"));
  expect(toggle).toBeTruthy();
  expect([...(await f("Acceleration")).options].map((option)=>option.value)).toEqual(["off","turbo8_bf16","dmd2_bf16"]);
  await pick("Acceleration","dmd2_bf16");
  expect((await f("Sampler")).value).toBe("lcm");
  expect((await f("Scheduler")).value).toBe("default");
  expect([...(await f("Scheduler")).options].map((option)=>option.value)).toContain("default");
  expect((await f("Steps")).value).toBe("8");
  // Imported weights have no full-precision package, so there is no precision to choose.
  expect(await f("Acceleration precision")).toBeUndefined();
  await click(generateButton());
  const own=ctx.createImageJob.mock.calls.at(-1)[0].advanced;
  expect(own).toMatchObject({steps:8,sampler:"lcm",mossImage:{acceleration:"dmd2_bf16"}});
  expect(own).not.toHaveProperty("scheduler");
  await pick("Acceleration","turbo8_bf16");
  expect((await f("Sampler")).value).toBe("euler");
  expect(await f("Acceleration precision")).toBeUndefined();
  await pick("Scheduler","simple");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({sampler:"euler",scheduler:"simple",mossImage:{acceleration:"turbo8_bf16"}});
  await pick("Acceleration","off");
  expect((await f("Sampler")).value).toBe("euler");
  expect((await f("Scheduler")).value).toBe("simple");
 });
 it("submits ER-SDE/Beta and preserves choices across acceleration", async () => {
  const ctx = await render();
  const sampler = await f("Sampler");
  expect(sampler.value).toBe("euler");
  // Simple is the MOSS default schedule; the training grid stays in the menu.
  expect((await f("Scheduler")).value).toBe("simple");
  await act(async () => setSelect(sampler, "er_sde"));
  const scheduler = await f("Scheduler");
  expect([...scheduler.options].map(option => option.value)).not.toContain("karras");
  expect([...scheduler.options].map(option => option.value)).not.toContain("exponential");
  await act(async () => setSelect(scheduler, "beta"));
  await toggleAcceleration();
  expect((await f("Sampler")).value).toBe("euler");
  expect((await f("Scheduler")).value).toBe("simple");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({steps:8,sampler:"euler",scheduler:"simple",mossImage:{acceleration:"turbo8_bf16"}});
  await toggleAcceleration();
  expect((await f("Sampler")).value).toBe("er_sde");
  expect((await f("Scheduler")).value).toBe("beta");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({sampler:"er_sde",scheduler:"beta",mossImage:{acceleration:"off"}});
 });
 it("starts new 8-step selections from Euler at both precisions and downloads only their LoRA package", async () => {
  const model = {...TURBO, conditionalPurposes:{...TURBO.conditionalPurposes,moss_turbo8_bf16:{installState:"missing"}}};
  const ctx = await render(baseContext({imageModels:[model],models:[model]}));
  await toggleAcceleration();
  await click(buttonWithText("Download acceleration components"));
  expect(ctx.downloadConditionalComponents).toHaveBeenLastCalledWith("moss_image_sft", "moss_turbo8_bf16");
  expect((await f("Steps")).value).toBe("8");
  expect((await f("Guidance")).value).toBe("");
  expect((await f("Guidance")).placeholder).toBe("1");
  expect((await f("Sampler")).value).toBe("euler");
  const precision = await f("Acceleration precision");
  expect([...precision.options].map((option) => option.value)).toEqual(["turbo8_bf16", "turbo8_fp32"]);
  await act(async () => setSelect(precision, "turbo8_fp32"));
  await click(generateButton());
  const sent = ctx.createImageJob.mock.calls.at(-1)[0].advanced;
  expect(sent).toMatchObject({steps:8,sampler:"euler",scheduler:"simple",mossImage:{acceleration:"turbo8_fp32"}});
  expect(sent).not.toHaveProperty("guidanceScale");
 });
 // The 8-step, 4-step and DMD2 LoRAs run the flow sampler: their CFG 1 and shift are defaults the user
 // can change, never a lock. CFG brings the negative prompt with it, and SLG and skipped layers ride along.
 it.each(["turbo8_bf16", "turbo4_bf16", "dmd2_bf16"])("keeps every sampling control adjustable in %s", async (acceleration) => {
  const model = {...TURBO, conditionalPurposes:{...TURBO.conditionalPurposes,moss_dmd2_bf16:{installState:"installed"}}};
  const ctx = await render(baseContext({imageModels:[model],models:[model]}));
  await pick("Acceleration", acceleration);
  for (const label of ["Steps", "Guidance", "Schedule shift"]) expect((await f(label)).disabled).toBe(false);
  expect((await f("Schedule shift")).placeholder).toBe(acceleration === "dmd2_bf16" ? "4.481689" : "5");
  await act(async () => setInput(field(container, "Steps"), "12"));
  await act(async () => setInput(field(container, "Guidance"), "4"));
  await act(async () => setInput(field(container, "Schedule shift"), "3"));
  await act(async () => setInput(field(container, "Unconditional skip layers"), "[22]"));
  expect(field(container, "Unconditional skip stop").value).toBe("0.5");
  await act(async () => setInput(field(container, "Unconditional skip stop"), "0.3"));
  const slg = [...container.querySelectorAll("label.checkline")].find((label) => label.textContent === "Skip-layer guidance").querySelector("input");
  expect(slg.disabled).toBe(false);
  await click(slg);
  await act(async () => setInput(field(container, "Negative prompt"), "blurry"));
  await click(generateButton());
  const body = ctx.createImageJob.mock.calls.at(-1)[0];
  expect(body.negativePrompt).toBe("blurry");
  expect(body.advanced).toMatchObject({steps:12,guidanceScale:4,schedulerShift:3,mossImage:{acceleration,uncond_skip_layers:[22],uncond_skip_start:0,uncond_skip_stop:0.3,slg:{layers:[22],scale:1,start:0,stop:1}}});
 });
 // The original DMD sampler only has its trained 1-8 step codes; a longer flow count comes back to 8.
 it("brings a turbo8 count above eight back to eight for the original DMD sampler", async () => {
  const ctx = await render();
  await pick("Acceleration", "turbo8_bf16");
  await advanced();
  await act(async () => setInput(await f("Steps"), "12"));
  await act(async () => setSelect(await f("Sampler"), "default"));
  expect((await f("Steps")).value).toBe("8");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({steps:8,mossImage:{acceleration:"unmerged_bf16"}});
  await act(async () => setSelect(await f("Sampler"), "euler"));
  await act(async () => setInput(await f("Steps"), "6"));
  await act(async () => setSelect(await f("Sampler"), "default"));
  expect((await f("Steps")).value).toBe("6");
 });
 it("starts 8-step from Euler when switching from a 4-step ER-SDE setup", async () => {
  await render();
  await pick("Acceleration", "turbo4_bf16");
  await pick("Sampler", "er_sde");
  await pick("Acceleration", "turbo8_bf16");
  expect((await f("Sampler")).value).toBe("euler");
  expect((await f("Steps")).value).toBe("8");
  await pick("Acceleration", "turbo4_bf16");
  expect((await f("Sampler")).value).toBe("er_sde");
  expect((await f("Steps")).value).toBe("4");
 });
 it("keeps the original 8-step sampler selectable and labels its size limit", async () => {
  const ctx = await render();
  await toggleAcceleration();
  const sampler = await f("Sampler");
  expect([...sampler.options].map((option) => [option.value, option.textContent])).toEqual([["euler", "Euler"], ["lcm", "LCM"], ["er_sde", "ER-SDE"], ["default", "Original 8-step · up to 2 MP"]]);
  expect(container.textContent).not.toContain("Above about 2 MP");
  await act(async () => setSelect(sampler, "default"));
  expect(container.textContent).toContain("Above about 2 MP");
  await click(generateButton());
  const sent = ctx.createImageJob.mock.calls.at(-1)[0].advanced;
  expect(sent).toMatchObject({steps:8,mossImage:{acceleration:"unmerged_bf16"}});
  expect(sent).not.toHaveProperty("sampler");
  expect(sent).not.toHaveProperty("scheduler");
 });
 it.each(["unmerged_bf16", "full_fp32"])("replays a saved %s recipe and preset on exactly that sampler", async (acceleration) => {
  const model = {...TURBO, conditionalPurposes:{...TURBO.conditionalPurposes,moss_dmd_full_fp32:{installState:"installed"}}};
  const recipe = {mode:"text_to_image",model:TURBO.id,prompt:"a sign",loras:[],normalizedSettings:{count:1},rawAdapterSettings:{steps:8,guidanceScale:0,mossImage:{acceleration}}};
  const base = baseContext({imageModels:[model],models:[model]});
  const expectOriginal = async (ctx) => {
   expect((await f("Sampler")).value).toBe("default");
   expect((await f("Acceleration precision")).value).toBe(acceleration);
   await click(generateButton());
   const sent = ctx.createImageJob.mock.calls.at(-1)[0].advanced;
   expect(sent).toMatchObject({steps:8,mossImage:{acceleration}});
   expect(sent).not.toHaveProperty("sampler");
   expect(sent).not.toHaveProperty("scheduler");
  };
  await expectOriginal(await render({...base,studioLaunch:{id:`old-${acceleration}`,view:"Image",recipe}}));
  // A preset saved before this default changed: its sampler is the inactive ordinary one.
  const preset = {id:"old-eight",name:"Old eight",scope:"project",workflow:"text_to_image",modes:["text_to_image","character_image"],model:TURBO.id,loras:[],
   defaults:{mode:"text_to_image",prompt:"a sign",steps:8,sampler:"euler",scheduler:"moss_training_grid",mossDmdSteps:8,mossImage:{acceleration,max_sequence_length:4096},
    mossOrdinarySettings:{options:{acceleration:"off",max_sequence_length:4096},steps:"",guidanceScale:"",negativePrompt:"",schedulerShift:null}}};
  await render({...base,studioLaunch:{id:"back-to-off",view:"Image",recipe:{...recipe,rawAdapterSettings:{}}},presets:[preset]});
  expect((await f("Acceleration")).value).toBe("off");
  await click(await styleEl(() => buttonWithText("Old eight")));
  await expectOriginal(base);
 });
 it("selects 4-step turbo, submits its package mode, and restores ordinary sampling", async () => {
  const ctx = await render();
  const acceleration = await f("Acceleration");
  expect([...acceleration.options].map((option) => option.textContent)).toEqual(["Off", "8-step", "4-step"]);
  await act(async () => setSelect(acceleration, "turbo4_bf16"));
  expect((await f("Steps")).value).toBe("4");
  expect((await f("Guidance")).placeholder).toBe("1");
  expect((await f("Sampler")).disabled).toBe(false);
  expect((await f("Scheduler")).disabled).toBe(false);
  await act(async () => setSelect(await f("Sampler"), "er_sde"));
  await act(async () => setSelect(await f("Scheduler"), "beta"));
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls[0][0].advanced).toMatchObject({ steps: 4, sampler: "er_sde", scheduler: "beta", mossImage: { acceleration: "turbo4_bf16" } });
  // Full precision is the same distillation: it keeps the step count and the sampling choices.
  await act(async () => setInput(await f("Steps"), "6"));
  const precision = await f("Acceleration precision");
  expect([...precision.options].map((option) => option.value)).toEqual(["turbo4_bf16", "turbo4_fp32"]);
  await act(async () => setSelect(precision, "turbo4_fp32"));
  expect((await f("Acceleration")).value).toBe("turbo4_bf16");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({ steps: 6, sampler: "er_sde", scheduler: "beta", mossImage: { acceleration: "turbo4_fp32" } });
  const restored = await f("Acceleration");
  await act(async () => setSelect(restored, "off"));
  expect((await f("Guidance")).disabled).toBe(false);
 });
 it("asks for only the selected 4-step precision's package", async () => {
  const model = { ...TURBO, conditionalPurposes: { ...TURBO.conditionalPurposes, moss_turbo4_bf16: { installState: "missing" } } };
  const ctx = await render(baseContext({ imageModels: [model], models: [model] }));
  await act(async () => setSelect(await f("Acceleration"), "turbo4_bf16"));
  expect(container.textContent).toContain("4-step package: missing");
  await click([...container.querySelectorAll("button")].find((button) => button.textContent === "Download acceleration components"));
  expect(ctx.downloadConditionalComponents).toHaveBeenLastCalledWith("moss_image_sft", "moss_turbo4_bf16");
  const precision = await f("Acceleration precision");
  await act(async () => setSelect(precision, "turbo4_fp32"));
  await openSettingsTab("Model");
  expect(container.textContent).not.toContain("4-step package");
 });
 it("keeps eight-step selectors enabled and submits their choices at both precisions", async () => {
  const ctx = await render();
  await selectOriginalEightStep();
  expect((await f("Sampler")).disabled).toBe(false);
  expect((await f("Scheduler")).disabled).toBe(false);
  expect((await f("Sampler")).value).toBe("default");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({steps:8,mossImage:{acceleration:"unmerged_bf16"}});
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced.sampler).toBeUndefined();
  await act(async () => setSelect(await f("Sampler"), "er_sde"));
  await act(async () => setSelect(await f("Scheduler"), "beta"));
  expect((await f("Acceleration")).value).toBe("turbo8_bf16");
  expect((await f("Guidance")).placeholder).toBe("1");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({steps:8,sampler:"er_sde",scheduler:"beta",mossImage:{acceleration:"turbo8_bf16"}});
  await act(async () => setInput(await f("Steps"), "6"));
  await pick("Acceleration precision", "turbo8_fp32");
  expect((await f("Steps")).value).toBe("6");
  expect((await f("Sampler")).disabled).toBe(false);
  expect((await f("Scheduler")).value).toBe("beta");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({steps:6,sampler:"er_sde",scheduler:"beta",mossImage:{acceleration:"turbo8_fp32"}});
  await act(async () => setSelect(await f("Sampler"), "default"));
  expect((await f("Sampler")).value).toBe("default");
  expect((await f("Steps")).value).toBe("6");
 });
 it("replays eight-step flow recipes and lets scheduler selection opt into Euler", async () => {
  const recipe={mode:"text_to_image",model:TURBO.id,prompt:"a sign",loras:[],normalizedSettings:{count:1},rawAdapterSettings:{steps:7,sampler:"er_sde",scheduler:"normal",mossImage:{acceleration:"turbo8_bf16"}}};
  const ctx=await render(baseContext({studioLaunch:{id:"eight-flow",view:"Image",recipe}}));
  expect((await f("Sampler")).value).toBe("er_sde");
  expect((await f("Scheduler")).value).toBe("normal");
  expect((await f("Steps")).value).toBe("7");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({steps:7,sampler:"er_sde",scheduler:"normal",mossImage:{acceleration:"turbo8_bf16"}});
  await act(async () => setSelect(await f("Sampler"), "default"));
  await act(async () => setSelect(await f("Scheduler"), "simple"));
  expect((await f("Sampler")).value).toBe("euler");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({steps:7,sampler:"euler",scheduler:"simple",mossImage:{acceleration:"turbo8_bf16"}});
 });
 it.each([["unmerged_bf16", "turbo8_bf16"], ["full_fp32", "turbo8_fp32"]])("keeps PAG live and validated in %s and its flow sampler", async (precision, acceleration) => {
  const available = {...TURBO, conditionalPurposes:{...TURBO.conditionalPurposes,moss_dmd_full_fp32:{installState:"installed"}}};
  const ctx = await render(baseContext({imageModels:[available],models:[available]}));
  await selectOriginalEightStep();
  const precisionPicker = await f("Acceleration precision");
  await act(async () => setSelect(precisionPicker, precision));
  await act(async () => setInput(field(container, "PAG scale"), "-1"));
  await click(generateButton());
  expect(ctx.createImageJob).not.toHaveBeenCalled();
  await act(async () => setSelect(await f("Sampler"), "er_sde"));
  await act(async () => setSelect(await f("Scheduler"), "beta"));
  expect(field(container, "PAG scale").value).toBe("-1");
  await click(generateButton());
  expect(ctx.createImageJob).not.toHaveBeenCalled();
  await act(async () => setInput(field(container, "PAG scale"), "1.5"));
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({sampler:"er_sde",scheduler:"beta",pag:{scale:1.5},mossImage:{acceleration}});
  await act(async () => setSelect(await f("Sampler"), "default"));
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({pag:{scale:1.5},mossImage:{acceleration:precision}});
 });
 it("keeps edit guidance and PAG editable and submitted after four-step turbo", async () => {
  const editable = {...TURBO, conditionalPurposes: {...TURBO.conditionalPurposes, moss_image_edit: {installState: "installed"}}};
  const ctx = await render(baseContext({imageModels:[editable],models:[editable]}));
  await act(async () => setSelect(await f("Acceleration"), "turbo4_bf16"));
  expect((await f("Guidance")).placeholder).toBe("1");
  expect(field(container, "PAG scale")).toBeTruthy();
  await openSettingsTab("Model");
  await click([...container.querySelectorAll(".mode-tabs button")].find(button => button.textContent === "Edit"));
  expect((await f("Guidance")).disabled).toBe(false);
  expect((await f("Guidance")).value).toBe("4");
  await act(async () => setInput(field(container, "Guidance"), "4.5"));
  expect(field(container, "Guidance").value).toBe("4.5");
  expect(field(container, "PAG scale")).toBeTruthy();
  await act(async () => setInput(field(container, "PAG scale"), "1.5"));
  await click(buttonWithText("Add reference image"));
  await click(buttonWithText("Select image"));
  const dialog = document.body.querySelector('[role="dialog"]');
  await click(dialog.querySelector('small[title="ref-0"]').closest('[role="option"]'));
  await click([...dialog.querySelectorAll("button")].find(button => button.textContent === "Use Selection"));
  expect((await f("Guidance")).value).toBe("4.5");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({guidanceScale:4.5,pag:{scale:1.5}});
 });
 // An API-authored DMD2 edit records no sampler; the engine ran DMD2's LCM, so replay must too.
 it("replays an API-authored DMD2 edit on LCM", async () => {
  const model = {...TURBO, conditionalPurposes:{...TURBO.conditionalPurposes,moss_dmd2_bf16:{installState:"installed"},moss_image_edit:{installState:"installed"}}};
  const recipe = {mode:"edit_image",model:model.id,prompt:"make it blue",normalizedSettings:{width:512,height:512,count:1},rawAdapterSettings:{referenceAssetIds:["ref-0"],steps:8,mossImage:{acceleration:"dmd2_bf16"}}};
  const ctx = await render(baseContext({imageModels:[model],models:[model],studioLaunch:{id:"dmd2-edit-replay",view:"Image",recipe}}));
  expect((await f("Acceleration")).value).toBe("dmd2_bf16");
  expect((await f("Sampler")).value).toBe("lcm");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({steps:8,sampler:"lcm",mossImage:{acceleration:"dmd2_bf16"}});
 });
 // Edit and text to image each keep their own accelerated steps, CFG and shift across a mode switch.
 it("keeps text-to-image accelerated settings apart from an accelerated edit's", async () => {
  const editable = {...TURBO, conditionalPurposes: {...TURBO.conditionalPurposes, moss_image_edit: {installState: "installed"}}};
  const ctx = await render(baseContext({imageModels:[editable],models:[editable]}));
  const modeTab = (name) => [...container.querySelectorAll(".mode-tabs button")].find(button => button.textContent === name);
  await pick("Acceleration", "turbo8_bf16");expect((await f("Steps")).value).toBe("8");
  await act(async () => setInput(field(container, "Steps"), "12"));
  await act(async () => setInput(field(container, "Guidance"), "2"));
  await act(async () => setInput(field(container, "Schedule shift"), "3"));
  await openSettingsTab("Model");await click(modeTab("Edit"));
  expect((await f("Acceleration")).value).toBe("off");
  await pick("Acceleration", "turbo8_bf16");
  expect((await f("Steps")).value).toBe("8");expect(field(container, "Guidance").value).toBe("");
  await act(async () => setInput(field(container, "Steps"), "6"));
  await act(async () => setInput(field(container, "Guidance"), "4"));
  await act(async () => setInput(field(container, "Schedule shift"), "2"));
  await openSettingsTab("Model");await click(modeTab("Text"));
  expect((await f("Acceleration")).value).toBe("turbo8_bf16");
  expect((await f("Steps")).value).toBe("12");expect(field(container, "Guidance").value).toBe("2");expect(field(container, "Schedule shift").value).toBe("3");
  await click(generateButton());
  expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({steps:12,guidanceScale:2,schedulerShift:3,mossImage:{acceleration:"turbo8_bf16"}});
 });
 it("keeps 8-step CFG apart from ordinary CFG, disables only DMD's absent controls, and restores ordinary settings on OFF",async()=>{
  await render(); await advanced(); await openSettingsTab(TAB["Guidance"]);await act(async()=>setInput(field(container,"Guidance"),"4.5"));
  await toggleAcceleration(); expect((await f("Guidance")).disabled).toBe(false); expect((await f("Guidance")).value).toBe(""); expect((await f("Schedule shift")).disabled).toBe(false); expect((await f("Steps")).value).toBe("8");
  await act(async()=>setInput(field(container,"Guidance"),"2.5"));
  await pick("Sampler", "default"); expect((await f("Guidance")).disabled).toBe(true); expect((await f("Schedule shift")).disabled).toBe(true);
  await pick("Sampler", "euler"); expect((await f("Guidance")).value).toBe("2.5");
  await toggleAcceleration(); expect((await f("Guidance")).disabled).toBe(false); expect((await f("Guidance")).value).toBe("4.5");
 });
 it("reopens a saved ON recipe, preserves ordinary choices, and treats old recipes as OFF",async()=>{
  const recipe={mode:"text_to_image",model:TURBO.id,prompt:"日本語 <tag> {\"items\":[]}",negativePrompt:"",loras:[],normalizedSettings:{width:1024,height:1024,count:1},rawAdapterSettings:{steps:6,mossImage:{acceleration:"unmerged_bf16",max_sequence_length:2048},mossOrdinarySettings:{options:{acceleration:"off",uncond_skip_layers:[]},steps:70,guidanceScale:4.5,negativePrompt:"ordinary negative",schedulerShift:6}}};
  const ctx=baseContext({studioLaunch:{id:"recipe-on",view:"Image",recipe}});await render(ctx);await advanced();expect((await f("Acceleration")).value).toBe("turbo8_bf16");expect((await f("Sampler")).value).toBe("default");expect((await f("Steps")).value).toBe("6");
  await toggleAcceleration();expect((await f("Guidance")).value).toBe("4.5");expect((await f("Steps")).value).toBe("70");
  await render({...ctx,studioLaunch:{id:"old-recipe",view:"Image",recipe:{...recipe,rawAdapterSettings:{}}}});expect((await f("Acceleration")).value).toBe("off");
 });
 // The recipe an accelerated render really records: the engine's resolved guidance, and no
 // `mossOrdinarySettings` (the worker's typed wire does not carry that Studio-only object).
 it.each([["unmerged_bf16",0,8],["full_fp32",0,8],["turbo4_fp32",1,4]])("does not turn the resolved %s guidance (%s) into an ordinary choice",async(acceleration,guidanceScale,steps)=>{
  const recipe={mode:"text_to_image",model:TURBO.id,prompt:"a red apple",negativePrompt:"",loras:[],normalizedSettings:{width:1024,height:1024,count:1},rawAdapterSettings:{steps,numInferenceSteps:steps,guidanceScale,mossImage:{acceleration,max_sequence_length:4096,slg:null,training_shift:null,uncond_skip_layers:null}}};
  const ctx=baseContext({studioLaunch:{id:`recorded-${acceleration}`,view:"Image",recipe}});await render(ctx);
  expect((await f("Acceleration")).value).not.toBe("off");
  await act(async()=>setSelect(await f("Acceleration"),"off"));
  expect((await f("Guidance")).value).toBe("");
  await click(generateButton());
  const sent=ctx.createImageJob.mock.calls.at(-1)[0].advanced;
  expect(sent.mossImage.acceleration).toBe("off");expect(sent).not.toHaveProperty("guidanceScale");
 });
 it("warns that ordinary guidance 0 ignores the prompt",async()=>{
  await render();const warned=()=>container.textContent.includes("Guidance 0 ignores the prompt");
  await f("Guidance");expect(warned()).toBe(false);
  await act(async()=>setInput(field(container,"Guidance"),"0"));expect(warned()).toBe(true);
  await act(async()=>setInput(field(container,"Guidance"),"1"));expect(warned()).toBe(false);
 });
 it("retains CFG0 negative input and transports empty layer lists through Generate and saved presets",async()=>{
  const ctx=await render(baseContext({studioLaunch:{id:"ordinary",view:"Image",recipe:{mode:"text_to_image",model:TURBO.id,prompt:"a red apple",loras:[],normalizedSettings:{},rawAdapterSettings:{}}}}));await advanced();await openSettingsTab(TAB["Guidance"]);await act(async()=>setInput(field(container,"Guidance"),"0"));
  const negative=(await f("Negative prompt"));expect(negative.disabled).toBe(false);
  await act(async()=>{const setter=Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype,"value").set;setter.call(negative,"unconditional 日本語");negative.dispatchEvent(new window.Event("input",{bubbles:true}));});
  await openSettingsTab(TAB["Unconditional skip layers"]);await act(async()=>{const input=field(container,"Unconditional skip layers");setInput(input,"[]");input.dispatchEvent(new window.FocusEvent("focusout",{bubbles:true}));});
  await click(generateButton());expect(ctx.createImageJob).toHaveBeenCalledTimes(1);expect(ctx.createImageJob.mock.calls[0][0]).toMatchObject({negativePrompt:"unconditional 日本語",advanced:{guidanceScale:0,mossImage:{uncond_skip_layers:[]}}});
  await openSettingsTab("Style");await act(async()=>setInput(container.querySelector('input[aria-label="Preset name"]'),"Moss ordinary"));await click((await styleEl(()=>buttonWithText("Save as preset"))));await click([...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")].find(b=>b.textContent.includes("This project")));
  expect(ctx.createPreset.mock.calls[0][0].defaults.mossImage.uncond_skip_layers).toEqual([]);
 });
 it("submits arbitrary native CFG and SLG precision from a saved recipe without HTML step rounding",async()=>{
  const options={acceleration:"off",uncond_skip_layers:[],slg:{layers:[],scale:0.375,start:0.123,stop:0.777}};
  const ctx=await render(baseContext({studioLaunch:{id:"precision",view:"Image",recipe:{mode:"text_to_image",model:TURBO.id,prompt:"a cup",loras:[],normalizedSettings:{},rawAdapterSettings:{mossImage:options,guidanceScale:1.234}}}}));await advanced();
  expect((await f("Guidance")).checkValidity()).toBe(true);expect((await f("SLG scale")).checkValidity()).toBe(true);expect((await f("SLG start")).checkValidity()).toBe(true);
  await click(generateButton());expect(ctx.createImageJob.mock.calls[0][0].advanced).toMatchObject({guidanceScale:1.234,mossImage:options});
 });
 it.each(["Unconditional skip layers", "SLG layers"])("Enter submits focused %s edits without requiring blur",async(label)=>{
  const options={acceleration:"off",uncond_skip_layers:[22],slg:{layers:[22],scale:1,start:0,stop:1}};
  const ctx=await render(baseContext({studioLaunch:{id:"focused-layers",view:"Image",recipe:{mode:"text_to_image",model:TURBO.id,prompt:"a cup",loras:[],normalizedSettings:{count:1},rawAdapterSettings:{mossImage:options}}}}));await advanced();
  const input=await f(label);input.focus();
  await act(async()=>setInput(input,"["));expect(document.activeElement).toBe(input);expect(input.value).toBe("[");
  await act(async()=>setInput(input,"[]"));expect(document.activeElement).toBe(input);
  // jsdom does not implement the browser's implicit Enter submission; deliver
  // that default form action while the edited input stays focused, without blur.
  await act(async()=>{input.dispatchEvent(new window.KeyboardEvent("keydown",{key:"Enter",bubbles:true}));input.form.requestSubmit();});
  expect(document.activeElement).toBe(input);expect(ctx.createImageJob).toHaveBeenCalledTimes(1);
  const sent=ctx.createImageJob.mock.calls[0][0].advanced.mossImage;
  expect(label==="SLG layers"?sent.slg.layers:sent.uncond_skip_layers).toEqual([]);
 });
 it("keeps a decimal in progress instead of turning it into 0",async()=>{
  const options={acceleration:"off",slg:{layers:[22],scale:1,start:0,stop:1}};
  const ctx=await render(baseContext({studioLaunch:{id:"slg-stop",view:"Image",recipe:{mode:"text_to_image",model:TURBO.id,prompt:"a cup",loras:[],normalizedSettings:{count:1},rawAdapterSettings:{mossImage:options}}}}));await advanced();
  // Browsers report "" while the box holds ".".
  const stop=await f("SLG stop");await act(async()=>setInput(stop,""));expect(stop.value).toBe("");
  await act(async()=>setInput(stop,".5"));expect(stop.value).toBe(".5");
  await act(async()=>setInput(await f("SLG scale"),"2"));
  await click(generateButton());expect(ctx.createImageJob.mock.calls[0][0].advanced.mossImage.slg).toEqual({layers:[22],scale:2,start:0,stop:0.5});
 });
 it("persists acceleration choice across a studio remount",async()=>{
  await render();await pick("Sampler", "er_sde");await toggleAcceleration();await unmountRoot(root,container);({root,container}=mountRoot());await render();expect((await f("Acceleration")).value).toBe("turbo8_bf16");expect((await f("Sampler")).value).toBe("euler");
  await toggleAcceleration();expect((await f("Sampler")).value).toBe("er_sde");
 });
 // A recipe saved before the skip window existed skipped its layers on SLG's window or the whole run;
 // replay keeps that, while a fresh Studio sends the 0-0.5 default.
 it("replays an older CFG recipe without adding a skip window, and defaults fresh state to 0-0.5",async()=>{
  const fresh=await render();await advanced();expect((await f("Unconditional skip stop")).value).toBe("0.5");
  await click(generateButton());expect(fresh.createImageJob.mock.calls.at(-1)[0].advanced.mossImage).toMatchObject({uncond_skip_start:0,uncond_skip_stop:0.5});
  const recipe={mode:"text_to_image",model:TURBO.id,prompt:"a cup",negativePrompt:"blurry",loras:[],normalizedSettings:{count:1},rawAdapterSettings:{mossImage:{acceleration:"off",max_sequence_length:4096,uncond_skip_layers:[22]},steps:30,guidanceScale:4}};
  const ctx=await render(baseContext({studioLaunch:{id:"old-cfg",view:"Image",recipe}}));await advanced();
  expect((await f("Unconditional skip stop")).value).toBe("");expect((await f("Unconditional skip stop")).placeholder).toBe("1");
  await click(generateButton());const replayed=ctx.createImageJob.mock.calls.at(-1)[0].advanced.mossImage;
  expect(replayed).toMatchObject({uncond_skip_layers:[22]});expect(replayed).not.toHaveProperty("uncond_skip_start");expect(replayed).not.toHaveProperty("uncond_skip_stop");
 });
 // NAG needs CFG off. Ordinary Guidance 1 with NAG on stays valid after choosing a flow acceleration,
 // whose blank accelerated Guidance is its CFG-1 default (MOSS's ordinary default is 3).
 it.each(["turbo8_bf16","dmd2_bf16"])("keeps a CFG-off NAG setup valid after choosing %s",async(acceleration)=>{
  const model={...TURBO,conditionalPurposes:{...TURBO.conditionalPurposes,moss_dmd2_bf16:{installState:"installed"}}};
  const ctx=await render(baseContext({imageModels:[model],models:[model]}));await advanced();
  await act(async()=>setInput(await f("Guidance"),"1"));
  const nag=container.querySelector('[role="group"][aria-label="Normalized Attention Guidance"] input[type="checkbox"]');await click(nag);
  await act(async()=>setInput(field(container,"NAG negative prompt"),"watermark"));
  await pick("Acceleration",acceleration);await advanced();
  expect((await f("Guidance")).value).toBe("");
  expect(container.textContent).not.toContain("NAG requires CFG off");
  await click(generateButton());expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({mossImage:{acceleration},nag:{negativePrompt:"watermark"}});
 });
 // Preset Manager edits a saved preset's top-level Guidance, Schedule shift and steps; applying the
 // edited preset must run those, not values copied when it was saved.
 it("applies a flow preset's Preset Manager edits to its accelerated controls",async()=>{
  const ctx=await render();await pick("Acceleration","turbo8_bf16");await advanced();
  await act(async()=>setInput(await f("Guidance"),"4"));await act(async()=>setInput(await f("Schedule shift"),"3"));
  await openSettingsTab("Style");await act(async()=>setInput(container.querySelector('input[aria-label="Preset name"]'),"Turbo cfg"));await click((await styleEl(()=>buttonWithText("Save as preset"))));await click([...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")].find(b=>b.textContent.includes("This project")));
  const saved=ctx.createPreset.mock.calls[0][0];
  expect(saved.defaults).toMatchObject({guidanceScale:4,schedulerShift:3,steps:8});
  expect(saved.defaults).not.toHaveProperty("mossAccelGuidance");
  const edited={...saved,defaults:{...saved.defaults,guidanceScale:6,schedulerShift:7,steps:12}};
  await render({...ctx,presets:[edited]});await click((await styleEl(()=>buttonWithText("Turbo cfg"))));
  expect((await f("Guidance")).value).toBe("6");expect((await f("Schedule shift")).value).toBe("7");expect((await f("Steps")).value).toBe("12");
  await click(generateButton());expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({steps:12,guidanceScale:6,schedulerShift:7,mossImage:{acceleration:"turbo8_bf16"}});
 });
 it("saves, selects and deselects a DMD preset without losing authored ordinary controls",async()=>{
  const options={acceleration:"off",max_sequence_length:1536,training_shift:2,uncond_skip_layers:[],slg:{layers:[],scale:0.375,start:0.123,stop:0.777}};
  const recipe={mode:"text_to_image",model:TURBO.id,prompt:"a cup",negativePrompt:"saved negative",loras:[],normalizedSettings:{count:2},rawAdapterSettings:{mossImage:options,steps:70,guidanceScale:4.5,schedulerShift:6,sampler:"er_sde",scheduler:"beta"}};
  const ctx=await render(baseContext({studioLaunch:{id:"saved-authored",view:"Image",recipe}}));await advanced();await toggleAcceleration();
  await openSettingsTab("Style");await act(async()=>setInput(container.querySelector('input[aria-label="Preset name"]'),"Moss authored"));await click((await styleEl(()=>buttonWithText("Save as preset"))));await click([...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")].find(b=>b.textContent.includes("This project")));
  const preset=ctx.createPreset.mock.calls[0][0];
  await render({...ctx,presets:[preset]});await click((await styleEl(()=>container.querySelector(".preset-chips button"))));
  const previous={...recipe,negativePrompt:"previous negative",rawAdapterSettings:{mossImage:{acceleration:"off",max_sequence_length:512,uncond_skip_layers:[3]},steps:60,guidanceScale:2,schedulerShift:4}};
  await render({...ctx,presets:[preset],studioLaunch:{id:"previous-authored",view:"Image",recipe:previous}});
  await click((await styleEl(()=>buttonWithText("Moss authored"))));expect((await f("Acceleration")).value).toBe("turbo8_bf16");expect((await f("Sampler")).value).toBe("euler");expect((await f("Context limit")).value).toBe("1536");expect((await f("Training shift")).value).toBe("2");expect((await f("Unconditional skip layers")).value).toBe("[]");expect((await f("SLG layers")).value).toBe("[]");
  await click((await styleEl(()=>container.querySelector(".preset-chips button"))));expect((await f("Acceleration")).value).toBe("off");expect((await f("Context limit")).value).toBe("512");expect((await f("Steps")).value).toBe("60");expect((await f("Guidance")).value).toBe("2");expect((await f("Schedule shift")).value).toBe("4");expect((await f("Negative prompt")).value).toBe("previous negative");expect((await f("Unconditional skip layers")).value).toBe("[3]");
  await click((await styleEl(()=>buttonWithText("Moss authored"))));await toggleAcceleration();expect((await f("Sampler")).value).toBe("er_sde");expect((await f("Scheduler")).value).toBe("beta");expect((await f("Steps")).value).toBe("70");expect((await f("Guidance")).value).toBe("4.5");expect((await f("Schedule shift")).value).toBe("6");expect((await f("Negative prompt")).value).toBe("saved negative");
  await click(generateButton());expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced.mossImage).toEqual(options);
  await openSettingsTab(TAB["Model"]);await act(async()=>setSelect(field(container,"Model"),BASE.id));
  await render({...ctx,presets:[preset],studioLaunch:{id:"cross-model-preset",view:"Image",presetId:preset.id,presetModel:TURBO.id,presetMode:"text_to_image"}});
  expect((await f("Model")).value).toBe(TURBO.id);expect((await f("Acceleration")).value).toBe("turbo8_bf16");expect((await f("Context limit")).value).toBe("1536");
  await click(generateButton());expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced).toMatchObject({steps:8,sampler:"euler",scheduler:"simple",mossImage:{acceleration:"turbo8_bf16",max_sequence_length:1536}});
  await openSettingsTab(TAB["Model"]);await act(async()=>setSelect(field(container,"Model"),BASE.id));await openSettingsTab(TAB["Model"]);await act(async()=>setSelect(field(container,"Model"),TURBO.id));expect((await f("Acceleration")).value).toBe("off");
  await render({...ctx,presets:[preset],studioLaunch:{id:"recipe-after-preset",view:"Image",recipe:previous}});expect((await f("Acceleration")).value).toBe("off");expect((await f("Context limit")).value).toBe("512");expect((await f("Steps")).value).toBe("60");
 });
 it.each([2,6])("replays a persisted two-image-per-prompt recipe and splits %i prompts without multiplying variations",async(size)=>{
  const ctx=await render(baseContext({studioLaunch:{id:"worker-batch",view:"Image",recipe:BATCH_RECIPE}}));
  expect((await f("Variations")).value).toBe("2");
  const prompts=size===2?BATCH_RECIPE.rawAdapterSettings.promptBatch:Array.from({length:size},(_,i)=>`prompt ${i}`);
  if(size>2) await act(async()=>{const input=container.querySelector('textarea[aria-label="Batch prompts"]');Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype,"value").set.call(input,prompts.join("\n"));input.dispatchEvent(new window.Event("input",{bubbles:true}));});
  await click(buttonWithText("Run batch"));if(container.querySelector(".batch-confirm .prompt-cta")) await click(container.querySelector(".batch-confirm .prompt-cta"));
  await vi.waitFor(()=>expect(ctx.createImageJob).toHaveBeenCalledTimes(size===2?1:2));
  const jobs=ctx.createImageJob.mock.calls.map(([job])=>job);expect(jobs.map(job=>job.count)).toEqual(size===2?[2]:[2,2]);expect(jobs.flatMap(job=>job.prompts)).toEqual(prompts);expect(jobs.map(job=>job.count*job.prompts.length)).toEqual(size===2?[4]:[8,4]);
 });
 it("leaves a previously opened batch when replaying one selected image",async()=>{
  const ctx=await render(baseContext({studioLaunch:{id:"whole-batch",view:"Image",recipe:BATCH_RECIPE}}));
  expect(container.querySelector('textarea[aria-label="Batch prompts"]')).not.toBeNull();
  const recipe={...BATCH_RECIPE,prompt:"dog",normalizedSettings:{...BATCH_RECIPE.normalizedSettings,count:1},rawAdapterSettings:{mossImage:{acceleration:"off"}}};
  await render({...ctx,studioLaunch:{id:"selected-image",view:"Image",recipe,replaySeed:102}});
  expect(container.querySelector('textarea[aria-label="Batch prompts"]')).toBeNull();
  await click(generateButton());expect(ctx.createImageJob.mock.calls[0][0]).toMatchObject({prompt:"dog",count:1,seed:102});
  expect(ctx.createImageJob.mock.calls[0][0].prompts).toBeUndefined();
 });
 it("gates optional precision packages and reports download errors",async()=>{
  const ctx = await render(); await selectOriginalEightStep(); await advanced(); await openSettingsTab(TAB["Acceleration precision"]);await act(async()=>setSelect(field(container,"Acceleration precision"),"full_fp32"));
  expect(generateButton().disabled).toBe(true); ctx.downloadConditionalComponents.mockRejectedValueOnce(new Error("component acquisition failed")); await click((await modelEl(()=>buttonWithText("Download acceleration components")))); expect(container.textContent).toContain("component acquisition failed");
  expect(ctx.downloadConditionalComponents).toHaveBeenLastCalledWith("moss_image_sft", "moss_dmd_full_fp32");
 });
 it.each(["cancelled", "error"])("ignores a late %s component reply after switching models", async (outcome) => {
  let resolve, reject;
  const pending = new Promise((done, fail) => { resolve = done; reject = fail; });
  const ctx = await render(); await selectOriginalEightStep(); await advanced();
  await openSettingsTab(TAB["Acceleration precision"]);await act(async () => setSelect(field(container,"Acceleration precision"),"full_fp32"));
  ctx.downloadConditionalComponents.mockReturnValueOnce(pending);
  await click((await modelEl(()=>buttonWithText("Download acceleration components"))));
  expect((await modelEl(()=>buttonWithText("Download acceleration components"))).disabled).toBe(true);
  await openSettingsTab(TAB["Model"]);await act(async () => setSelect(field(container,"Model"),BASE.id));
  await act(async () => { if (outcome === "error") reject(new Error("late download failure")); else resolve(null); });
  expect((await f("Model")).value).toBe(BASE.id);
  expect(container.textContent).not.toContain("late download failure");
  expect(container.textContent).not.toContain("Cannot read properties");
 });
 it.each(["moss_image_base", "moss_image_sft"])("hydrates %s edit controls and exact repeated ordered slots through normal and native prompt-batch replay", async(model)=>{
  const editable = {...installed(model), conditionalPurposes:{moss_image_edit:{installState:"installed"}}};
  const recipe={mode:"edit_image",model,prompt:"make image 2 blue",negativePrompt:"blur",normalizedSettings:{width:512,height:768,count:1},rawAdapterSettings:{referenceAssetIds:["ref-0","ref-1","ref-0","ref-2"],mossImageEdit:{reference_max_edge:1024,use_kv_cache:false},steps:41,guidanceScale:4.5,schedulerShift:6,mossImageEditExecutionReport:{forged:true}}};
  const ctx=await render(baseContext({imageModels:[editable],models:[editable],studioLaunch:{id:"edit-replay",view:"Image",recipe}}));
  await advanced(); expect(field(container,"Reference maximum edge").value).toBe("1024"); expect(field(container,"Cache reference K/V").checked).toBe(false);
  // The model declares no acceleration package; edit's own flow controls are all live.
  expect((await f("Acceleration"))).toBeUndefined(); expect((await f("Unconditional skip layers")).placeholder).toBe("[] (edit default); [22] skips");
  expect((await f("Sampler")).value).toBe("euler"); expect((await f("Sampler")).disabled).toBe(false);
  expect((await f("Scheduler")).value).toBe("moss_training_grid"); expect((await f("Scheduler")).disabled).toBe(false);
  expect((await f("Steps")).value).toBe("41"); expect(generateButton().disabled).toBe(false);
  await click(generateButton()); const normal=ctx.createImageJob.mock.calls.at(-1)[0];
  expect(normal.referenceAssetIds).toEqual(recipe.rawAdapterSettings.referenceAssetIds); expect(normal.sourceAssetId).toBeUndefined();expect(normal.referenceAssetId).toBeUndefined();
  expect(normal.advanced).toMatchObject({mossImageEdit:recipe.rawAdapterSettings.mossImageEdit,steps:41,guidanceScale:4.5,schedulerShift:6});expect(normal.advanced.mossImageEditExecutionReport).toBeUndefined();
  // The author's Euler on the training grid is the engine's own edit path, so the request leaves it out.
  expect(normal.advanced).not.toHaveProperty("sampler"); expect(normal.advanced).not.toHaveProperty("scheduler");
  await render({...ctx,studioLaunch:{id:"edit-batch",view:"Image",recipe:{...recipe,rawAdapterSettings:{...recipe.rawAdapterSettings,promptBatch:["one","two"]}}}});
  expect(container.querySelector('select[aria-label="Batch dataset"]')).toBeNull();
  await click(generateButton());
  await vi.waitFor(()=>expect(ctx.createImageJob.mock.calls.length).toBeGreaterThan(1));
  const batch=ctx.createImageJob.mock.calls.at(-1)[0];expect(batch.referenceAssetIds).toEqual(normal.referenceAssetIds);expect(batch.advanced.mossImageEdit).toEqual(normal.advanced.mossImageEdit);expect(batch.prompts).toEqual(["one","two"]);
 });
 // Edit takes every flow control text to image does. The author's Euler on the training grid, 30 steps,
 // CFG 4 and shift 5 are defaults; only DMD's fixed step codes have no edit sampler.
 // An accelerated edit preset restores through the same top-level steps, Guidance and Schedule
 // shift as a text-to-image one, and keeps its active edit options (skipped layers and window).
 // A cleared Steps box runs the LoRA default, so the preset records that default, never steps 0.
 it.each([["turbo4_bf16",4],["turbo8_bf16",8],["dmd2_bf16",8]])("saves a %s edit preset with Steps cleared",async(acceleration,steps)=>{
  const model = {...TURBO, conditionalPurposes:{...TURBO.conditionalPurposes,moss_dmd2_bf16:{installState:"installed"},moss_image_edit:{installState:"installed"}}};
  const recipe = {mode:"edit_image",model:model.id,prompt:"make it blue",normalizedSettings:{width:512,height:512,count:1},rawAdapterSettings:{referenceAssetIds:["ref-0"]}};
  const ctx = await render(baseContext({imageModels:[model],models:[model],studioLaunch:{id:`cleared-${acceleration}`,view:"Image",recipe}}));
  await pick("Acceleration",acceleration);expect((await f("Steps")).value).toBe(String(steps));
  await act(async()=>setInput(field(container,"Steps"),""));
  await openSettingsTab("Style");await act(async()=>setInput(container.querySelector('input[aria-label="Preset name"]'),"Cleared"));await click((await styleEl(()=>buttonWithText("Save as preset"))));await click([...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")].find(b=>b.textContent.includes("This project")));
  expect(ctx.createPreset.mock.calls[0][0].defaults).toMatchObject({steps,mossImage:{acceleration}});
 });
 it("saves and applies an accelerated edit preset with its Preset Manager edits",async()=>{
  const model = {...TURBO, conditionalPurposes:{...TURBO.conditionalPurposes,moss_image_edit:{installState:"installed"}}};
  const recipe = {mode:"edit_image",model:model.id,prompt:"make it blue",normalizedSettings:{width:512,height:512,count:1},rawAdapterSettings:{referenceAssetIds:["ref-0"]}};
  const ctx = await render(baseContext({imageModels:[model],models:[model],studioLaunch:{id:"edit-preset",view:"Image",recipe}}));
  await pick("Acceleration","turbo8_bf16");expect((await f("Steps")).value).toBe("8");
  await act(async()=>setInput(field(container,"Guidance"),"4"));await act(async()=>setInput(field(container,"Schedule shift"),"3"));
  await act(async()=>setInput(field(container,"Unconditional skip layers"),"[22]"));
  await act(async()=>setInput(field(container,"Unconditional skip start"),"0"));await act(async()=>setInput(field(container,"Unconditional skip stop"),"0.5"));
  await openSettingsTab("Style");await act(async()=>setInput(container.querySelector('input[aria-label="Preset name"]'),"Turbo edit"));await click((await styleEl(()=>buttonWithText("Save as preset"))));await click([...container.querySelectorAll(".save-preset-scope-picker .compact-selector-item")].find(b=>b.textContent.includes("This project")));
  const saved=ctx.createPreset.mock.calls[0][0];
  expect(saved.defaults).toMatchObject({mode:"edit_image",guidanceScale:4,schedulerShift:3,steps:8,mossImage:{acceleration:"turbo8_bf16",uncond_skip_layers:[22],uncond_skip_start:0,uncond_skip_stop:0.5}});
  expect(saved.defaults).not.toHaveProperty("mossDmdSteps");
  const edited={...saved,defaults:{...saved.defaults,guidanceScale:6,schedulerShift:7,steps:12}};
  await render({...ctx,presets:[edited],studioLaunch:{id:"edit-preset-again",view:"Image",recipe}});await click((await styleEl(()=>buttonWithText("Turbo edit"))));
  expect((await f("Acceleration")).value).toBe("turbo8_bf16");
  expect((await f("Guidance")).value).toBe("6");expect((await f("Schedule shift")).value).toBe("7");expect((await f("Steps")).value).toBe("12");
  expect((await f("Unconditional skip layers")).value).toBe("[22]");
  await click(generateButton());const body=ctx.createImageJob.mock.calls.at(-1)[0];
  expect(body.mode).toBe("edit_image");
  expect(body.advanced).toMatchObject({steps:12,guidanceScale:6,schedulerShift:7,mossImage:{acceleration:"turbo8_bf16",uncond_skip_layers:[22],uncond_skip_start:0,uncond_skip_stop:0.5}});
 });
 it.each(["turbo8_bf16", "turbo4_bf16", "dmd2_bf16"])("edits with %s and keeps every sampling control adjustable", async (acceleration) => {
  const model = {...TURBO, conditionalPurposes:{...TURBO.conditionalPurposes,moss_dmd2_bf16:{installState:"installed"},moss_image_edit:{installState:"installed"}}};
  const recipe = {mode:"edit_image",model:model.id,prompt:"make it blue",normalizedSettings:{width:512,height:512,count:1},rawAdapterSettings:{referenceAssetIds:["ref-0"]}};
  const ctx = await render(baseContext({imageModels:[model],models:[model],studioLaunch:{id:`edit-${acceleration}`,view:"Image",recipe}}));
  expect((await f("Acceleration")).value).toBe("off");
  await pick("Acceleration", acceleration);
  expect((await f("Steps")).value).toBe(acceleration === "turbo4_bf16" ? "4" : "8");
  // The original 8-step sampler cannot edit, so an edit's 8-step menus list the flow samplers only.
  expect([...(await f("Sampler")).options].map((option) => option.textContent)).not.toContain("Original 8-step · up to 2 MP");
  for (const label of ["Steps", "Guidance", "Schedule shift", "Sampler", "Scheduler", "Unconditional skip layers"]) expect((await f(label)).disabled).toBe(false);
  await act(async () => setInput(field(container, "Steps"), "12"));
  await act(async () => setInput(field(container, "Guidance"), "4"));
  await act(async () => setInput(field(container, "Schedule shift"), "3"));
  await act(async () => setInput(field(container, "Unconditional skip layers"), "[22]"));
  await click([...container.querySelectorAll("label.checkline")].find((label) => label.textContent === "Skip-layer guidance").querySelector("input"));
  await act(async () => setInput(field(container, "Unconditional skip start"), "0.1"));
  await act(async () => setInput(field(container, "Unconditional skip stop"), "0.5"));
  await pick("Sampler", "er_sde");
  await pick("Scheduler", "simple");
  await click(generateButton());
  const body = ctx.createImageJob.mock.calls.at(-1)[0];
  expect(body.mode).toBe("edit_image");
  expect(body.advanced).toMatchObject({steps:12,guidanceScale:4,schedulerShift:3,sampler:"er_sde",scheduler:"simple",mossImage:{acceleration,uncond_skip_layers:[22],uncond_skip_start:0.1,uncond_skip_stop:0.5,slg:{layers:[22],scale:1,start:0,stop:1}}});
  // Turning an 8-step or DMD2 LoRA off returns to the edit author's sampling, as in text to image;
  // the 4-step LoRA samples like ordinary MOSS, so its sampler choice stays.
  await pick("Acceleration", "off");
  const fourStep = acceleration === "turbo4_bf16";
  expect((await f("Sampler")).value).toBe(fourStep ? "er_sde" : "euler");
  expect((await f("Scheduler")).value).toBe(fourStep ? "simple" : "moss_training_grid");
  await click(generateButton());
  const off = ctx.createImageJob.mock.calls.at(-1)[0].advanced;
  expect(off).toMatchObject({steps:30,guidanceScale:4,schedulerShift:5,mossImage:{acceleration:"off"}});
  if (fourStep) expect(off).toMatchObject({sampler:"er_sde",scheduler:"simple"});
  else expect(off).not.toHaveProperty("sampler");
 });
 it("asks for the acceleration package an edit needs beside the edit adapter", async () => {
  const model = {...TURBO, conditionalPurposes:{...TURBO.conditionalPurposes,moss_turbo8_bf16:{installState:"missing"},moss_image_edit:{installState:"installed"}}};
  const recipe = {mode:"edit_image",model:model.id,prompt:"make it blue",normalizedSettings:{width:512,height:512,count:1},rawAdapterSettings:{referenceAssetIds:["ref-0"]}};
  const ctx = await render(baseContext({imageModels:[model],models:[model],studioLaunch:{id:"edit-missing-turbo8",view:"Image",recipe}}));
  expect(generateButton().disabled).toBe(false);
  await pick("Acceleration", "turbo8_bf16");
  expect(generateButton().disabled).toBe(true);
  await click((await modelEl(()=>buttonWithText("Download acceleration components"))));
  expect(ctx.downloadConditionalComponents).toHaveBeenLastCalledWith("moss_image_sft", "moss_turbo8_bf16");
 });
 it("restores and submits a full advanced B2 count2 latent request with exact tensor identities and nullable seed",async()=>{
  const editable={...BASE,conditionalPurposes:{moss_image_edit:{installState:"installed"}}};
  const tensor=(id,shape,sha)=>({id,projectId:"project_1",type:"tensor",status:{},tensor:{dtype:"float32",shape,byteLength:shape.reduce((a,b)=>a*b,1)*4,sha256:sha.repeat(64)}});
  const positive=tensor("positive",[2,2,4096],"a"),noise=tensor("noise",[4,128,32,32],"b");const ref=(asset)=>({assetId:asset.id,sha256:asset.tensor.sha256,metadata:asset.tensor});
  const native={positive:{values:ref(positive)},noise:ref(noise),negativePrompts:["blur","text"],output:"latents"};
  const recipe={model:"moss_image_base",mode:"edit_image",prompt:"",negativePrompt:"",seed:null,normalizedSettings:{width:512,height:512,count:2},rawAdapterSettings:{referenceAssetIds:["ref-0"],mossImage:{max_sequence_length:2,training_shift:2.5},mossImageAdvanced:native,mossImageSampleIndex:3}};
  const ctx=await render(baseContext({imageModels:[editable],models:[editable],assets:[...REFS,positive,noise],studioLaunch:{id:"advanced-replay",view:"Image",recipe,replaySeed:999}}));
  await advanced();expect(container.textContent).toContain("execution seed is null");expect(field(container,"Native output").value).toBe("latents");expect(generateButton().disabled).toBe(false);
  await click(generateButton());expect(ctx.createImageJob).toHaveBeenCalledTimes(1);const body=ctx.createImageJob.mock.calls[0][0];expect(body).toMatchObject({prompt:"",count:2,seed:null,width:512,height:512,referenceAssetIds:["ref-0"]});expect(body.advanced.mossImageAdvanced).toEqual(native);expect(body.advanced.mossImage.training_shift).toBe(2.5);expect(body.advanced.mossImageSampleIndex).toBeUndefined();
  await render({...ctx,assets:[...REFS,positive]});expect(generateButton().disabled).toBe(true);expect(container.textContent).toContain("exact noise tensor is missing");
 });
 it("keeps missing reference identities visible and blocks replay instead of reusing the output",async()=>{
  const model={...BASE,conditionalPurposes:{moss_image_edit:{installState:"installed"}}};
  const ctx=await render(baseContext({imageModels:[model],studioLaunch:{id:"missing-edit",view:"Image",recipe:{mode:"edit_image",model:BASE.id,prompt:"edit",rawAdapterSettings:{referenceAssetIds:["deleted-ref"],mossImageEdit:{reference_max_edge:512,use_kv_cache:true}}}}}));
  expect(generateButton().disabled).toBe(true);expect(container.textContent).toContain("Missing reference: deleted-ref");expect(container.textContent).toContain("missing from this project");expect(ctx.createImageJob).not.toHaveBeenCalled();
 });
 it.each(["images", "latents"])("submits the full text batch from a row-two %s recipe and refuses only latent inline upscale",async(output)=>{
  const editable={...BASE,conditionalPurposes:{moss_image_edit:{installState:"installed"}}};
  const native={output,negativePrompts:["blur","text"]};
  const recipe={model:BASE.id,mode:"edit_image",prompt:"second row",negativePrompt:"",seed:72,normalizedSettings:{width:512,height:512,count:2},rawAdapterSettings:{promptBatch:["first row","second row"],referenceAssetIds:["ref-0","ref-1"],mossImageAdvanced:native,mossImageSampleIndex:2,mossImageEditExecutionReport:{base:{samples:[{seed:70},{seed:71},{seed:72},{seed:73}]}}}};
  const ctx=await render(baseContext({imageModels:[editable],models:[editable],studioLaunch:{id:`row-two-${output}`,view:"Image",recipe,replaySeed:70}}));
  expect(generateButton().disabled).toBe(false);
  await click(generateButton());
  expect(ctx.createImageJob).toHaveBeenCalledTimes(1);
  expect(ctx.createImageJob.mock.calls[0][0]).toMatchObject({prompt:"first row",prompts:["first row","second row"],count:2,seed:70,referenceAssetIds:["ref-0","ref-1"],advanced:{mossImageAdvanced:native}});
  expect(ctx.createImageJob.mock.calls[0][0].advanced.mossImageSampleIndex).toBeUndefined();
  await advanced();
  await click((await f("Upscale")));
  if(output==="latents") {
    expect(generateButton().disabled).toBe(true);
    expect(container.textContent).toContain("Disable upscale or select images output");
    expect(ctx.createImageJob).toHaveBeenCalledTimes(1);
    await click((await f("Upscale")));
    expect(generateButton().disabled).toBe(false);
  } else {
    expect(container.textContent).not.toContain("latent output cannot use inline upscale");
  }
 });

 it("submits styled native batches consistently and replays effective rows without a second Style fold",async()=>{
  const model={...BASE,conditionalPurposes:{moss_image_edit:{installState:"installed"}}};
  const recipe={model:BASE.id,mode:"edit_image",prompt:"  first row  ",normalizedSettings:{width:512,height:512,count:2},rawAdapterSettings:{referenceAssetIds:["ref-0"],promptBatch:["  first row  ","second row"],mossImageAdvanced:{output:"images"},styleId:"ghibli-style",stylePrompt:"  first row  "}};
  const ctx=await render(baseContext({imageModels:[model],models:[model],studioLaunch:{id:"styled-batch",view:"Image",recipe}}));
  expect(generateButton().disabled).toBe(false);await click(generateButton());
  const first=ctx.createImageJob.mock.calls[0][0];expect(first.prompt).toBe(first.prompts[0]);expect(first.prompts).toHaveLength(2);
  for(const row of first.prompts)expect(row).toContain("Style:");
  expect(first.advanced.promptBatch).toEqual(first.prompts);expect(first.advanced.styleId).toBe("ghibli-style");expect(first.advanced).not.toHaveProperty("stylePrompt");
  await render({...ctx,studioLaunch:{id:"styled-batch-replay",view:"Image",recipe:{...recipe,prompt:first.prompt,rawAdapterSettings:{...first.advanced,referenceAssetIds:first.referenceAssetIds}}}});
  expect(generateButton().disabled).toBe(false);await click(generateButton());expect(ctx.createImageJob.mock.calls[1][0].prompts).toEqual(first.prompts);
 });
 it("blocks an already-selected Style with positive tensors and accepts an empty carrier after clearing it",async()=>{
  const model={...BASE,conditionalPurposes:{moss_image_edit:{installState:"installed"}}},positive={id:"positive-style",type:"tensor",projectId:"project_1",tensor:{dtype:"float32",shape:[1,2,4096],byteLength:32768,sha256:"a".repeat(64)}};
  const raw={referenceAssetIds:["ref-0"],mossImage:{max_sequence_length:2},mossImageAdvanced:{positive:{values:{assetId:positive.id,sha256:positive.tensor.sha256,metadata:positive.tensor}}},styleId:"ghibli-style",stylePrompt:""};
  const recipe={model:BASE.id,mode:"edit_image",prompt:"",normalizedSettings:{width:512,height:512,count:1},rawAdapterSettings:raw};
  const ctx=await render(baseContext({imageModels:[model],models:[model],assets:[...REFS,positive],studioLaunch:{id:"positive-style",view:"Image",recipe}}));
  expect(generateButton().disabled).toBe(true);expect(container.textContent).toContain("Clear the selected Style or prompt preset");expect(ctx.createImageJob).not.toHaveBeenCalled();
  const cleared={...raw};delete cleared.styleId;delete cleared.stylePrompt;
  await render({...ctx,studioLaunch:{id:"positive-no-style",view:"Image",recipe:{...recipe,rawAdapterSettings:cleared}}});
  expect(generateButton().disabled).toBe(false);await click(generateButton());expect(ctx.createImageJob.mock.calls[0][0].prompt).toBe("");
 });

 it("production terminal configures actual Full controls, repeated slots, shrink and submits exact request",async()=>{
  const model={...BASE,conditionalPurposes:{moss_image_edit:{installState:"installed"}}},ctx=await render(baseContext({imageModels:[model],models:[model],studioLaunch:{id:"terminal-full",view:"Image",recipe:{model:model.id,mode:"edit_image",prompt:"initial",rawAdapterSettings:{referenceAssetIds:["ref-0"]}}}}));
  const page=terminalBrowserDom(document.body),expected={model:model.id,mode:"edit_image",prompt:"change image two",negativePrompt:"",referenceAssetIds:["ref-0","ref-1","ref-0","ref-2"],width:512,height:768,count:1,seed:173,advanced:{steps:3,guidanceScale:4,schedulerShift:5,mossImage:{training_shift:1,max_sequence_length:4096},mossImageEdit:{reference_max_edge:512,use_kv_cache:true}}};
  await configure(page,expected,'full',[]);expect(await page.getByRole('group',{name:/^Ordered MOSS references/}).getByLabel('Image 1',{exact:true}).count()).toBe(0);expect(await page.getByLabel('Native output',{exact:true}).count()).toBe(0);await verifyReplayForm(page,expected,[]);await click(generateButton());let body=ctx.createImageJob.mock.calls.at(-1)[0];expect(body.referenceAssetIds).toEqual(expected.referenceAssetIds);expect(body).toMatchObject({prompt:expected.prompt,width:512,height:768,seed:173,count:1});expect(body.advanced).toMatchObject(expected.advanced);
  expected.referenceAssetIds=["ref-2"];await configure(page,expected,'full',[]);await click(generateButton());body=ctx.createImageJob.mock.calls.at(-1)[0];expect(body.referenceAssetIds).toEqual(["ref-2"]);
 });

 it("production terminal configures native tensor roles, nullable seed, batch strings and output",async()=>{
  const model={...BASE,conditionalPurposes:{moss_image_edit:{installState:"installed"}}};
  const tensor=(id,shape,sha)=>({id,projectId:"project_1",type:"tensor",tensor:{dtype:"float32",shape,byteLength:shape.reduce((a,b)=>a*b,1)*4,sha256:sha.repeat(64)}});
  const positive=tensor("positive-terminal",[1,2,4096],"a"),noise=tensor("noise-terminal",[1,128,32,32],"b"),negative=tensor("negative-terminal",[1,2,4096],"c"),mask={...tensor("mask-terminal",[1,2],"d"),tensor:{dtype:"uint8",shape:[1,2],byteLength:2,sha256:"d".repeat(64)}},ref=asset=>({assetId:asset.id,sha256:asset.tensor.sha256,metadata:asset.tensor});
  const ctx=await render(baseContext({imageModels:[model],models:[model],assets:[...REFS,positive,negative,mask,noise],macCapabilities:{features:{imageUpscaleSeedvr2:{supported:true}}},studioLaunch:{id:"terminal-tensors",view:"Image",recipe:{model:model.id,mode:"edit_image",prompt:"initial",rawAdapterSettings:{referenceAssetIds:["ref-0"]}}}}));
  const page=terminalBrowserDom(document.body),expected={model:model.id,prompt:"",referenceAssetIds:["ref-0"],width:512,height:512,count:1,seed:null,advanced:{steps:3,guidanceScale:4,schedulerShift:5,mossImage:{training_shift:1,max_sequence_length:2},mossImageEdit:{reference_max_edge:512,use_kv_cache:false},mossImageAdvanced:{output:"latents",positive:{values:ref(positive),mask:ref(mask)},negative:{values:ref(negative),mask:ref(mask)},noise:ref(noise)}}};
  await configure(page,expected,'full',[]);await verifyReplayForm(page,expected,[]);await click(generateButton());expect(ctx.createImageJob.mock.calls.at(-1)[0].advanced.mossImageAdvanced).toMatchObject(expected.advanced.mossImageAdvanced);
  await page.getByLabel('Upscale',{exact:true}).setChecked(true);
  for(const engine of ['real-esrgan','seedvr2']){expect(await page.getByLabel('Engine',{exact:true}).count()).toBe(0);await labelledSelect(page,'Engine').selectOption(engine);expect(generateButton().disabled).toBe(true);expect(container.textContent).toContain('latent output cannot use inline upscale');}
  expect(ctx.createImageJob).toHaveBeenCalledTimes(1);await page.getByLabel('Upscale',{exact:true}).setChecked(false);
  delete expected.advanced.mossImageAdvanced;expected.prompt="first";expected.prompts=["first","second"];expected.seed=173;expected.advanced.mossImage.max_sequence_length=4096;expected.advanced.mossImageAdvanced={output:"images",negativePrompts:["bad first","bad second"]};
  await configure(page,expected,'full',[]);await verifyReplayForm(page,expected,[]);await click(generateButton());expect(ctx.createImageJob.mock.calls.at(-1)[0].prompts).toEqual(expected.prompts);
 });

 // CI_IMPACT: one CPU-only mounted-form regression; no model execution or new CI lane.
 it("posts the water-bottle edit through the shared Assets/Upload picker and production creator", async () => {
  const expected = JSON.parse(readFileSync(resolve(HERE, "../../../../tests/fixtures/water-bottle-edit-request.json"), "utf8"));
  const photo = readFileSync(resolve(HERE, "../../../../tests/fixtures/images/water-bottle.png"));
  expect(createHash("sha256").update(photo).digest("hex")).toBe("c6ec194e6d7e04a2893449e530cf51d064c6adfd9847f0b028921b21e1c1bcb5");
  const bottle = { id: "water-bottle", projectId: "project_1", type: "image", displayName: "water-bottle.png", file: { path: "assets/water-bottle.png" }, status: {} };
  const replacement = { ...bottle, id: "water-bottle-upload", file: { path: "assets/water-bottle-upload.png" } };
  const model = { ...installed(expected.model), conditionalPurposes: { moss_image_edit: { installState: "installed" } } };
  const setError = vi.fn();
  const originalApi = apiFetch.getMockImplementation();
  apiFetch.mockImplementation(async (path, ...args) => path === "/api/v1/image/jobs" ? { id: "bottle-job", status: "queued" } : originalApi(path, ...args));
  const posts = () => apiFetch.mock.calls.filter(([path, , options]) => path === "/api/v1/image/jobs" && options?.method === "POST").map(([, , options]) => JSON.parse(options.body));
  const createImageJob = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image, token: "test-token", project: { id: "project_1", name: "My Project" }, requestedGpu: "auto", setJobs: vi.fn(), setError });
  let ctx = baseContext({ imageModels: [model], models: [model], assets: [bottle], createImageJob,
   studioLaunch: { id: "bottle-form", view: "Image", replaySeed: expected.seed, recipe: { model: expected.model, mode: expected.mode, prompt: expected.prompt, seed: expected.seed, normalizedSettings: { width: expected.width, height: expected.height, count: expected.count }, rawAdapterSettings: { ...expected.advanced, referenceAssetIds: [] } } },
   importAsset: vi.fn(async () => { ctx = { ...ctx, assets: [bottle, replacement] }; await render(ctx); return replacement; }),
  });
  const pickerDialog = () => document.body.querySelector('[role="dialog"]');
  const button = (scope, name) => [...scope.querySelectorAll("button")].find((node) => node.textContent === name);
  try {
   await render(ctx);
   expect(generateButton().disabled).toBe(true);
   await click(generateButton());
   expect(posts()).toEqual([]);
   await click(button(container, "Add reference image"));
   expect(generateButton().disabled).toBe(true);
   await click(button(container, "Select image"));
   await click(pickerDialog().querySelector('small[title="water-bottle"]').closest('[role="option"]'));
   await click(button(pickerDialog(), "Use Selection"));
   expect(generateButton().disabled).toBe(false);
   await click(generateButton());
   expect(posts()).toHaveLength(1);
   expect(posts()[0]).toMatchObject({ ...expected, projectId: "project_1", projectName: "My Project", requestedGpu: "auto" });
   expect(posts()[0]).not.toHaveProperty("sourceAssetId");
   expect(posts()[0]).not.toHaveProperty("referenceAssetId");

   await click(container.querySelector('.asset-picker-field button[aria-haspopup="dialog"]'));
   await click(button(pickerDialog(), "File Upload"));
   const file = new File([photo], "water-bottle.png", { type: "image/png" });
   await act(async () => setFileInput(pickerDialog().querySelector('input[type="file"]'), [file]));
   expect(ctx.importAsset).toHaveBeenCalledWith(file, { select: false, throwOnError: true });
   expect(file.size).toBe(photo.length);
   expect(pickerDialog()).toBeNull();
   expect(generateButton().disabled).toBe(false);
   await click(generateButton());
   expect(posts()).toHaveLength(2);
   expect(posts()[1]).toMatchObject({ ...expected, referenceAssetIds: [replacement.id] });
   expect(posts()[1].referenceAssetIds).not.toContain(bottle.id);

   await click(button(container, "Remove image 1"));
   expect(generateButton().disabled).toBe(true);
   await click(generateButton());
   expect(posts()).toHaveLength(2);
   expect(setError).not.toHaveBeenCalledWith(expect.stringMatching(/.+/));
  } finally {
   apiFetch.mockImplementation(originalApi);
  }
 });

});
