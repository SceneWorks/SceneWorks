// SW-F408 — SenseNova-U1 8B Infographic V3 is Document Studio's default interleave model. The page
// prefers it over list order, a saved draft naming a retired (or no longer offered) model falls back
// to it, and with nothing installed the download offer lists it first.
import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mountRoot, settle, unmountRoot } from "../testUtils/dom.js";
import { withAppContext } from "../main.testSupport.jsx";
import { DEFAULT_DOCUMENT_MODEL_ID } from "../modelEligibility.js";
import { DocumentStudio } from "./DocumentStudio.jsx";

const V3 = DEFAULT_DOCUMENT_MODEL_ID;
const DRAFT_KEY = "sceneworks-page-draft:Document:project-1";
const interleave = (id, name, extra = {}) => ({
  id,
  name,
  type: "image",
  capabilities: ["text_to_image", "interleave"],
  ...extra,
});
const OTHER = interleave("other_interleave", "Other Interleave");
const V3_MODEL = interleave(V3, "SenseNova-U1 8B Infographic V3");
const V3_FAST = interleave(`${V3}_fast`, "SenseNova-U1 8B Infographic V3 Fast");

const context = ({ imageModels = [], models = [], createInterleaveJob = vi.fn() } = {}) => ({
  activeProject: { id: "project-1", name: "Noir" },
  assets: [],
  createInterleaveJob,
  createModelDownloadJob: vi.fn(),
  documentLocalJobs: [],
  gpuOptions: ["auto"],
  imageModels,
  jobAction: () => {},
  models,
  rememberLocalGenerationJob: vi.fn(),
  requestedGpu: "auto",
  setActiveView: vi.fn(),
  setRequestedGpu: () => {},
});

const modelOptionValues = (container) =>
  [...container.querySelectorAll("select option")].map((option) => option.value);
const modelSelect = (container) =>
  [...container.querySelectorAll("select")].find((select) =>
    [...select.options].some((option) => option.value === V3 || option.value === OTHER.id));

describe("Document Studio default model (SW-F408)", () => {
  let container;
  let root;
  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    window.sessionStorage.clear();
    ({ container, root } = mountRoot());
  });
  afterEach(async () => {
    await unmountRoot(root, container);
    window.sessionStorage.clear();
  });

  async function render(ctx) {
    await act(async () => root.render(withAppContext(context(ctx), <DocumentStudio />)));
    await settle();
  }

  it("defaults to Infographic V3 even when another interleave model is listed first", async () => {
    await render({ imageModels: [OTHER, V3_FAST, V3_MODEL] });
    expect(modelSelect(container).value).toBe(V3);
    expect(JSON.parse(window.sessionStorage.getItem(DRAFT_KEY)).model).toBe(V3);
  });

  it("falls back to V3 when a saved draft names a retired model", async () => {
    window.sessionStorage.setItem(DRAFT_KEY, JSON.stringify({ model: "sensenova_u1_8b", prompt: "A tea guide" }));
    await render({ imageModels: [OTHER, V3_MODEL] });
    expect(modelOptionValues(container)).not.toContain("sensenova_u1_8b");
    expect(modelSelect(container).value).toBe(V3);
    expect(JSON.parse(window.sessionStorage.getItem(DRAFT_KEY)).model).toBe(V3);
  });

  it("keeps a saved pick that is still offered", async () => {
    window.sessionStorage.setItem(DRAFT_KEY, JSON.stringify({ model: OTHER.id }));
    await render({ imageModels: [OTHER, V3_MODEL] });
    expect(modelSelect(container).value).toBe(OTHER.id);
  });

  it("offers Infographic V3 first when no interleave model is installed", async () => {
    await render({
      imageModels: [],
      models: [
        { ...OTHER, installState: "missing", downloadable: true },
        { ...V3_FAST, installState: "missing", downloadable: true },
        { ...V3_MODEL, installState: "missing", downloadable: true },
      ],
    });
    expect(container.textContent).toContain("Document Studio needs an interleave-capable model");
    const offers = [...container.querySelectorAll(".model-availability-offer")].map((offer) => offer.textContent);
    expect(offers.length).toBe(3);
    expect(offers[0]).toContain("SenseNova-U1 8B Infographic V3");
    expect(offers[0]).not.toContain("Fast");
  });
});
