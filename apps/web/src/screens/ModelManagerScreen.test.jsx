import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, setSelect } from "../testUtils/dom.js";
import { servedCatalogFacts, servedGuidance } from "../testUtils/servedCatalogFacts.js";

// Existing terms-bound server store; localStorage alone is deliberately insufficient.
const { serverAcks } = vi.hoisted(() => ({ serverAcks: new Set() }));
vi.mock("../api/yue2.js", () => ({
  getLicenseAcknowledgment: vi.fn(async (id) => ({ modelId: id, acknowledged: serverAcks.has(id), termsSha256: "current" })),
  putLicenseAcknowledgment: vi.fn(async (id) => { serverAcks.add(id); return { modelId: id, acknowledged: true }; }),
  deleteLicenseAcknowledgment: vi.fn(async (id) => { serverAcks.delete(id); return { modelId: id, acknowledged: false }; }),
}));
beforeEach(() => serverAcks.clear());

// sc-12068: model / LoRA / tier deletes confirm through the shared desktop-safe appConfirm
// dialog rather than the raw window.confirm, which silently no-ops inside the Tauri WebView.
// Mock it so tests control the user's choice and assert the guard fired. resetModules in the
// per-describe beforeEach re-imports the screen fresh; this static mock still intercepts it.
const { appConfirmMock } = vi.hoisted(() => ({ appConfirmMock: vi.fn(async () => true) }));
vi.mock("../appConfirm.jsx", () => ({
  appConfirm: appConfirmMock,
  useConfirm: () => appConfirmMock,
  ConfirmHost: () => null,
}));

// The delete handlers await appConfirm (a Promise) before calling the delete action, so the
// action runs a microtask after the click. Flush those microtasks before asserting.
async function flushConfirm() {
  await act(async () => {
    for (let i = 0; i < 4; i += 1) {
      await Promise.resolve();
    }
  });
}

// The screen is a tabbed interface (epic 10309): Image / Video / Utility / LoRAs tabs,
// each showing only its own models, plus a transient Search Results tab. A model card
// or the LoRA import form is only in the DOM while its tab is active, so tests select
// the relevant tab first. The tab button's text also carries a trailing count badge, so
// match by substring.
async function selectTab(container, label) {
  const tab = [...container.querySelectorAll('[role="tab"]')].find((button) => button.textContent.includes(label));
  await click(tab);
}

// ModelManagerScreen reads `window.__TAURI__` at module load (via ../credentials.js)
// to pick the keychain transport, so we set the Tauri bridge and re-import the
// module fresh in each test. Credentials are served by the mocked `list_credentials`
// command. AppContext is imported from the same fresh graph so the provider matches.
const GATED_MODEL = {
  id: "flux_dev",
  name: "FLUX.1 [dev]",
  type: "image",
  family: "flux",
  installState: "missing",
  downloadable: true,
  gated: true,
  credentialHost: "huggingface.co",
  licenseUrl: "https://huggingface.co/black-forest-labs/FLUX.1-dev",
  ui: { description: "Gated FLUX model." },
};

// A gated model re-hosted on the SceneWorks HF org: access is requested at the
// download repo, but the license terms live on the original source repo (sc-5999).
const REHOSTED_GATED_MODEL = {
  id: "ideogram_4",
  name: "Ideogram 4",
  type: "image",
  family: "ideogram",
  installState: "missing",
  downloadable: true,
  gated: true,
  credentialHost: "huggingface.co",
  licenseUrl: "https://huggingface.co/ideogram-ai/ideogram-4-fp8",
  downloads: [{ provider: "huggingface", repo: "SceneWorks/ideogram-4-mlx", files: ["q4/*"] }],
  ui: { description: "Gated re-hosted model." },
};

const PLAIN_MODEL = {
  id: "z_image_turbo",
  name: "Z-Image-Turbo",
  type: "image",
  family: "z-image",
  installState: "missing",
  downloadable: true,
  ui: { description: "Open model." },
};

// SD3.5 Large is gated on the stabilityai/* repo with the Stability AI Community
// License (sc-7872). It must surface the HF repo link + license-ack gate exactly
// like FLUX.2-dev, driven entirely off the manifest `gated`/`credentialHost`/
// `licenseUrl` fields — no per-model code.
const SD3_5_MODEL = {
  id: "sd3_5_large",
  name: "Stable Diffusion 3.5 Large",
  type: "image",
  family: "sd3.5",
  installState: "missing",
  downloadable: true,
  gated: true,
  credentialHost: "huggingface.co",
  licenseUrl: "https://huggingface.co/stabilityai/stable-diffusion-3.5-large",
  downloads: [
    { provider: "huggingface", repo: "stabilityai/stable-diffusion-3.5-large", files: ["transformer/*"] },
  ],
  ui: { description: "Gated SD3.5 Large model." },
};

// MiniMax-H3 (sc-17227): the first model that needs a LICENCE ACKNOWLEDGMENT WITHOUT a Hugging
// Face credential. `MiniMaxAI/MiniMax-H3` is a PUBLIC repo — there is no token to add and no
// access to request — but the MiniMax H3 Community License is non-transferable (§II) and binds
// the user directly, and §V.2 obliges SceneWorks to notify each user that its use restrictions
// apply before providing access. So: `requiresLicenseAcknowledgment` WITHOUT `gated`, plus the
// `licenseNotice` prose that is the notification, plus the §IV.2 `ui.attribution` string.
const MINIMAX_H3_LICENSE_NOTICE =
  "The MiniMax H3 Community License grants a NON-TRANSFERABLE licence (§II). Its Applicable " +
  "Territory (§V.4) excludes the European Union, the United Kingdom, the Republic of Korea and " +
  "the United States of America, and Exhibit A item 12 requires you to disclose that content is " +
  "machine-generated when you publish it.";
const LICENSE_ACK_ONLY_MODEL = {
  id: "minimax_h3",
  name: "MiniMax-H3",
  type: "video",
  family: "minimax-h3",
  installState: "missing",
  downloadable: true,
  requiresLicenseAcknowledgment: true,
  licenseUrl: "https://huggingface.co/MiniMaxAI/MiniMax-H3",
  licenseNotice: MINIMAX_H3_LICENSE_NOTICE,
  downloads: [{ provider: "huggingface", repo: "SceneWorks/minimax-h3-mlx", files: ["q4/transformer/*"] }],
  ui: { attribution: "Powered by MiniMax H3", description: "Joint video + audio generation." },
};

// sc-24108: the same licence shape, but INSTALLED. `licenseGateApplies` is
// `requiresLicenseAcknowledgment && downloadOnOffer`, so once every byte is on disk the gate box
// stops rendering — which used to take the restriction off every surface in the app with it. This
// fixture is the regression: nothing left to download, and the terms must still be readable.
const QWEN_2_1_LICENSE_NOTICE =
  "Qwen-Image 2.1's weights are governed by the Qwen RESEARCH LICENSE AGREEMENT. §1(i) and §2(a) " +
  "grant rights FOR NON-COMMERCIAL PURPOSES ONLY, where Non-Commercial means research or " +
  "evaluation purposes only; §2(b) requires a separate commercial licence from Hangzhou Tongyi " +
  "Laboratory.";
const INSTALLED_LICENSED_MODEL = {
  id: "qwen_image_2_1",
  name: "Qwen Image 2.1",
  type: "image",
  family: "qwen-image-2-1",
  installState: "installed",
  installed: true,
  downloadable: true,
  updateAvailable: false,
  requiresLicenseAcknowledgment: true,
  nonCommercial: true,
  licenseUrl:
    "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/790c92633540aa0cb11d9abf19eb46d861714758/LICENSE",
  licenseNotice: QWEN_2_1_LICENSE_NOTICE,
  downloads: [{ provider: "huggingface", repo: "Qwen/Qwen-Image-2.1", files: [] }],
  ui: { description: "Qwen-Image 2.1 text-to-image target (research licence)." },
};

// The shape MiniMax-H3 ACTUALLY ships in (sc-17227): a quant matrix. A tiered model renders the
// per-tier download panel INSTEAD of the single Download button, so proving the single-variant
// button is blocked proves nothing about the path a real H3 user takes. Declaration is not
// reachability — this fixture puts the acknowledgment gate on the tier panel.
const LICENSE_ACK_TIERED_MODEL = {
  ...LICENSE_ACK_ONLY_MODEL,
  memoryGuidance: servedCatalogFacts("minimax_h3").memoryGuidance,
  hasVariantMatrix: true,
  variants: [
    { variant: "bf16", installed: false, installState: "missing", cacheState: "missing", downloadSizeBytes: 75120439132 },
    { variant: "q8", installed: false, installState: "missing", cacheState: "missing", downloadSizeBytes: 37560219566 },
    { variant: "q4", installed: false, installState: "missing", cacheState: "missing", downloadSizeBytes: 18780109783 },
  ],
};

// sc-17227 review BLOCKER 2 — the PARTIALLY-installed quant matrix, which is where the first fix
// left an unrecoverable dead end. `install_state_for` (apps/rust-api/src/models.rs) marks a matrix
// model `installed` when ANY tier is present, so a user who installed q4 and left q8/bf16 for
// later reports `installState: "installed"` with no update pending — while the tier panel is still
// offering the two missing tiers. The predicate `!installed || updateAvailable` therefore rendered
// no notice and no checkbox on a card whose download controls were live, and the choke point then
// refused the click with "accept the license on the MiniMax-H3 card". Reachable on every desktop
// relaunch, where the stored acknowledgment does not survive.
const LICENSE_ACK_PARTIAL_MATRIX_MODEL = {
  ...LICENSE_ACK_TIERED_MODEL,
  installState: "installed",
  variants: [
    { variant: "bf16", installed: false, installState: "missing", cacheState: "missing", downloadSizeBytes: 75120439132 },
    { variant: "q8", installed: false, installState: "missing", cacheState: "missing", downloadSizeBytes: 37560219566 },
    { variant: "q4", installed: true, installState: "installed", cacheState: "complete", downloadSizeBytes: 18780109783 },
  ],
};

// A quant-matrix model whose q8 tier is TORN (sc-13383): its files are partly present, so the API
// reports installState "missing" + cacheState "incomplete" with the missing weights named. The
// complete q4/bf16 siblings keep the MODEL installed, so only the q8 tier row offers repair.
const TORN_TIER_MODEL = {
  id: "z_image_turbo",
  name: "Z-Image-Turbo",
  type: "image",
  family: "z-image",
  installState: "installed",
  downloadable: true,
  hasVariantMatrix: true,
  variants: [
    { variant: "bf16", installed: true, installState: "installed", cacheState: "complete", downloadSizeBytes: 20538406851 },
    {
      variant: "q8",
      installed: false,
      installState: "missing",
      cacheState: "incomplete",
      downloadSizeBytes: 10998523666,
      missingRequiredFiles: ["q8/transformer/config.json", "q8/transformer/<weights>", "q8/vae/<weights>"],
    },
    { variant: "q4", installed: true, installState: "installed", cacheState: "complete", downloadSizeBytes: 5909406487 },
  ],
  ui: { description: "Open model." },
};

describe("ModelManagerScreen gated-model notice", () => {
  let container;
  let root;
  let invoke;
  let credentials;
  let setActiveView;
  let createModelDownloadJob;
  let ModelManagerScreen;
  let AppContext;

  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    credentials = [];
    setActiveView = vi.fn();
    createModelDownloadJob = vi.fn();
    try {
      window.localStorage.clear();
    } catch {
      // ignore — jsdom localStorage is always available
    }
    invoke = vi.fn(async (command) => {
      switch (command) {
        case "get_gpu_info":
          return { platform: "windows", devices: [] };
        case "list_credentials":
          return credentials;
        default:
          return null;
      }
    });
    window.__TAURI__ = { core: { invoke } };
    vi.resetModules();
    ({ AppContext } = await import("../context/AppContext.js"));
    ({ ModelManagerScreen } = await import("./ModelManagerScreen.jsx"));
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    delete window.__TAURI__;
    vi.restoreAllMocks();
  });

  async function render(models) {
    const value = {
      activeProject: null,
      jobs: [],
      loras: [],
      models,
      presets: [],
      jobAction: () => {},
      setActiveView,
      deleteLora: () => {},
      deleteModel: () => {},
      createModelDownloadJob,
      createModelConvertJob: () => {},
      createLoraImportJob: () => {},
      createModelImportJob: () => {},
    };
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ModelManagerScreen />
        </AppContext.Provider>,
      );
    });
    // Flush the gated-credential and GPU-info effect promises.
    await act(async () => {});
  }

  it("shows a gated notice with a Settings link when no credential is saved", async () => {
    await render([GATED_MODEL]);
    expect(invoke).toHaveBeenCalledWith("list_credentials", undefined);
    expect(container.textContent).toContain("Gated download");
    expect(container.textContent).toContain("huggingface.co");

    const settingsButton = [...container.querySelectorAll(".model-gated-actions button")].find(
      (button) => button.textContent === "Add token in Settings",
    );
    expect(settingsButton).toBeTruthy();
    await click(settingsButton);
    expect(setActiveView).toHaveBeenCalledWith("Settings");

    // licenseUrl is the gated repo itself (no separate re-host), so a single
    // request-access link points there — no duplicate "Review license" link.
    const links = [...container.querySelectorAll(".model-gated-actions a")];
    expect(links).toHaveLength(1);
    expect(links[0].textContent).toBe("Request access on Hugging Face");
    expect(links[0].getAttribute("href")).toBe(
      "https://huggingface.co/black-forest-labs/FLUX.1-dev",
    );
  });

  it("links the re-hosted repo for access plus the source license when they differ (sc-5999)", async () => {
    await render([REHOSTED_GATED_MODEL]);
    const links = [...container.querySelectorAll(".model-gated-actions a")];
    const access = links.find((anchor) => anchor.textContent === "Request access on Hugging Face");
    const license = links.find((anchor) => anchor.textContent === "Review license");
    expect(access?.getAttribute("href")).toBe("https://huggingface.co/SceneWorks/ideogram-4-mlx");
    expect(license?.getAttribute("href")).toBe("https://huggingface.co/ideogram-ai/ideogram-4-fp8");
  });

  it("softens the notice once a matching credential is present", async () => {
    credentials = [{ host: "huggingface.co", label: "Hugging Face", scheme: "bearer", present: true }];
    await render([GATED_MODEL]);
    // A saved token still requires requesting access on the repo, so the softened
    // notice nudges that step rather than implying the download is unblocked.
    expect(container.textContent).toContain("request access on the model page");
    expect(container.textContent).not.toContain("Add token in Settings");
  });

  it("renders no gated notice for a non-gated model", async () => {
    await render([PLAIN_MODEL]);
    // The keychain IS read on every catalog now — the import panel's Civitai / Hugging Face
    // sources are offered whether or not the catalog holds a gated model (sc-20650). What must
    // stay absent is the CARD's credential UI.
    expect(container.textContent).not.toContain("Gated download");
    expect(container.querySelector(".model-gated-notice")).toBeNull();
  });

  // sc-7872: the SD3.5 gated entries surface the stabilityai HF repo link on the
  // card exactly like FLUX.2-dev, driven off the manifest fields with no per-model
  // code. The license URL equals the access repo, so a single request-access link.
  it("surfaces the stabilityai HF repo link on the SD3.5 model card (sc-7872)", async () => {
    await render([SD3_5_MODEL]);
    expect(container.textContent).toContain("Gated download");
    const links = [...container.querySelectorAll(".model-gated-actions a")];
    expect(links).toHaveLength(1);
    expect(links[0].textContent).toBe("Request access on Hugging Face");
    expect(links[0].getAttribute("href")).toBe(
      "https://huggingface.co/stabilityai/stable-diffusion-3.5-large",
    );
  });

  // sc-7872: the in-app license-acknowledgment gate blocks the download until the
  // user checks the box. Applies generically to every gated model (FLUX.2-dev +
  // SD3.5). The download button is disabled until then.
  it("blocks the gated download until the license is acknowledged (sc-7872)", async () => {
    await render([SD3_5_MODEL]);
    const downloadButton = [...container.querySelectorAll(".model-card-footer-actions button")].find(
      (button) => button.textContent.startsWith("Download"),
    );
    expect(downloadButton).toBeTruthy();
    expect(downloadButton.disabled).toBe(true);

    // Clicking while blocked does not queue a download.
    await click(downloadButton);
    expect(createModelDownloadJob).not.toHaveBeenCalled();

    // Acknowledge the license → button enables and the download queues.
    const ackCheckbox = container.querySelector(".model-license-ack input");
    expect(ackCheckbox).toBeTruthy();
    await act(async () => {
      // Drive the checkbox through React's value tracker (a bare `.checked =`
      // assignment is pre-recorded by React and the onChange is skipped).
      Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "checked").set.call(
        ackCheckbox,
        true,
      );
      ackCheckbox.dispatchEvent(new window.Event("click", { bubbles: true }));
    });
    expect(downloadButton.disabled).toBe(false);
    await click(downloadButton);
    expect(createModelDownloadJob).toHaveBeenCalledWith(
      expect.objectContaining({ id: "sd3_5_large" }),
    );
  });

  // sc-7872: the ack persists to localStorage, so a returning user keeps a prior
  // accept and the download is unblocked on first render.
  it("seeds the license-ack from the server so a prior accept stays unblocked (sc-7872)", async () => {
    serverAcks.add("sd3_5_large");
    await render([SD3_5_MODEL]);
    const ackCheckbox = container.querySelector(".model-license-ack input");
    expect(ackCheckbox.checked).toBe(true);
    const downloadButton = [...container.querySelectorAll(".model-card-footer-actions button")].find(
      (button) => button.textContent.startsWith("Download"),
    );
    expect(downloadButton.disabled).toBe(false);
  });

  // sc-7873 (Fix B): the catalog arrives asynchronously, so the screen may mount with an empty
  // `models` list before the gated model loads. The once-only useState initializer would then miss
  // a returning user's persisted ack; a `useEffect([models])` re-seeds from the server when the
  // catalog updates. Render empty first (initializer sees no gated model), then re-render with the
  // SD3.5 model after the ack is persisted → the download must be unblocked without a manual check.
  it("re-seeds the license-ack from the server when the catalog loads late (sc-7873)", async () => {
    serverAcks.add("sd3_5_large");
    // Initial mount with an empty catalog (initializer records nothing).
    await render([]);
    // Catalog resolves asynchronously, bringing in the gated SD3.5 model.
    await render([SD3_5_MODEL]);
    const ackCheckbox = container.querySelector(".model-license-ack input");
    expect(ackCheckbox).toBeTruthy();
    expect(ackCheckbox.checked).toBe(true);
    const downloadButton = [...container.querySelectorAll(".model-card-footer-actions button")].find(
      (button) => button.textContent.startsWith("Download"),
    );
    expect(downloadButton.disabled).toBe(false);
  });

  // sc-7872: a non-gated model has no ack gate — its download stays enabled.
  it("does not gate a non-gated model's download on any acknowledgment (sc-7872)", async () => {
    await render([PLAIN_MODEL]);
    expect(container.querySelector(".model-license-ack")).toBeNull();
    const downloadButton = [...container.querySelectorAll(".model-card-footer-actions button")].find(
      (button) => button.textContent.startsWith("Download"),
    );
    expect(downloadButton.disabled).toBe(false);
  });

  // sc-17227: the acknowledgment gate is decoupled from the HF credential. A model that declares
  // `requiresLicenseAcknowledgment` WITHOUT `gated` raises the gate and shows NO credential UI —
  // no keychain lookup, no "Add token in Settings", no "Request access on Hugging Face" — because
  // its repo is public and there is nothing to add or request. Before the decoupling this model
  // either got no gate at all (`gated` absent) or demanded a credential that does not exist.
  it("gates a public-repo model on the license alone, with no credential UI (sc-17227)", async () => {
    await render([LICENSE_ACK_ONLY_MODEL]);
    await selectTab(container, "Video Models");
    expect(container.querySelector(".model-gated-notice")).toBeTruthy();
    // The credential half is entirely absent FROM THE CARD. (The keychain read itself is no longer
    // keyed on the catalog holding a gated model: the import panel's Civitai / Hugging Face sources
    // need it on every catalog — sc-20650. The card must still show none of it.)
    expect(container.textContent).not.toContain("Gated download");
    expect(container.textContent).not.toContain("Add token in Settings");
    expect(container.textContent).not.toContain("Request access on Hugging Face");
    expect(container.textContent).toContain("License acknowledgment required");
    // The licence half is present: the "Review license" link and the acknowledgment checkbox.
    const links = [...container.querySelectorAll(".model-gated-actions a")];
    expect(links).toHaveLength(1);
    expect(links[0].textContent).toBe("Review license");
    expect(links[0].getAttribute("href")).toBe("https://huggingface.co/MiniMaxAI/MiniMax-H3");
    expect(container.querySelector(".model-license-ack input")).toBeTruthy();
  });

  // sc-17227: the load-bearing half of the decoupling. The download must stay BLOCKED until the
  // box is checked, exactly as for a credential-gated model — decoupling must not soften the gate.
  it("blocks a license-acknowledgment download until the box is checked (sc-17227)", async () => {
    await render([LICENSE_ACK_ONLY_MODEL]);
    await selectTab(container, "Video Models");
    const downloadButton = [...container.querySelectorAll(".model-card-footer-actions button")].find(
      (button) => button.textContent.startsWith("Download"),
    );
    expect(downloadButton).toBeTruthy();
    expect(downloadButton.disabled).toBe(true);
    expect(downloadButton.getAttribute("title")).toBe("Accept the license above before downloading.");

    // Clicking while blocked queues nothing.
    await click(downloadButton);
    expect(createModelDownloadJob).not.toHaveBeenCalled();

    // Accepting unblocks it, and only then does the download queue.
    const ackCheckbox = container.querySelector(".model-license-ack input");
    await act(async () => {
      Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "checked").set.call(
        ackCheckbox,
        true,
      );
      ackCheckbox.dispatchEvent(new window.Event("click", { bubbles: true }));
    });
    expect(downloadButton.disabled).toBe(false);
    await click(downloadButton);
    expect(createModelDownloadJob).toHaveBeenCalledWith(
      expect.objectContaining({ id: "minimax_h3" }),
    );
  });

  // sc-17227: MiniMax H3 Community License §V.2 requires notifying each user that the §V /
  // Exhibit A restrictions apply BEFORE providing access. A bare "accept the license" checkbox
  // does not do that, so the manifest's `licenseNotice` renders inside the gate box.
  it("shows the manifest license notice inside the gate (sc-17227)", async () => {
    await render([LICENSE_ACK_ONLY_MODEL]);
    await selectTab(container, "Video Models");
    const terms = container.querySelector(".model-gated-notice .model-license-terms");
    expect(terms).toBeTruthy();
    expect(terms.textContent).toBe(MINIMAX_H3_LICENSE_NOTICE);
    // The specific restrictions, not a generic "read the license" line.
    expect(terms.textContent).toContain("NON-TRANSFERABLE");
    expect(terms.textContent).toContain("United States of America");
    expect(terms.textContent).toContain("machine-generated");
  });

  // sc-24108: the acceptance criterion is "shown before download AND in model details". The gate
  // above is only the first half — it is keyed on `downloadOnOffer`, so an INSTALLED model renders
  // no gate, and before this the licence disappeared from the app entirely at that point. The
  // persistent summary is the second half: same notice, no checkbox, nothing blocked.
  it("keeps the licence readable on an INSTALLED model, outside the gate (sc-24108)", async () => {
    await render([INSTALLED_LICENSED_MODEL]);
    await selectTab(container, "Image Models");

    // Precondition — the gate is genuinely gone, so this is not the gate under another name.
    expect(container.querySelector(".model-gated-notice")).toBeNull();
    expect(container.querySelector(".model-license-ack")).toBeNull();

    const summary = container.querySelector(".model-license-summary");
    expect(summary).toBeTruthy();
    // The licence NAME, resolved from the bundled-licence corpus rather than invented.
    expect(summary.textContent).toContain("Qwen RESEARCH LICENSE AGREEMENT");
    expect(summary.textContent).toContain("Non-commercial");
    // A link to the full text.
    const link = summary.querySelector("a");
    expect(link.getAttribute("href")).toBe(INSTALLED_LICENSED_MODEL.licenseUrl);
    // The full notice, present in the DOM but behind a DEFAULT-COLLAPSED disclosure.
    const disclosure = summary.querySelector("details");
    expect(disclosure).toBeTruthy();
    expect(disclosure.open).toBe(false);
    expect(disclosure.querySelector(".model-license-terms").textContent).toBe(
      QWEN_2_1_LICENSE_NOTICE,
    );
    expect(disclosure.textContent).toContain("NON-COMMERCIAL PURPOSES ONLY");
  });

  // sc-24108: and it is a SUMMARY, not a second gate — the same several paragraphs must not print
  // twice while the pre-download gate is still on screen.
  it("does not duplicate the notice while the pre-download gate is showing (sc-24108)", async () => {
    await render([{ ...INSTALLED_LICENSED_MODEL, installState: "missing", installed: false }]);
    await selectTab(container, "Image Models");
    expect(container.querySelector(".model-gated-notice")).toBeTruthy();
    expect(container.querySelector(".model-license-summary")).toBeNull();
    expect(container.querySelectorAll(".model-license-terms")).toHaveLength(1);
  });

  // sc-17227: MiniMax H3 Community License §IV.2 — "You shall prominently display 'MiniMax H3' on
  // the user interface". `ui.attribution` renders as its own line on the card, not folded into the
  // description prose, and carries the exact string with a space (not the hyphenated repo name).
  it("renders the license-required UI attribution on the model card (sc-17227)", async () => {
    await render([LICENSE_ACK_ONLY_MODEL]);
    await selectTab(container, "Video Models");
    const attribution = container.querySelector(".model-card-attribution");
    expect(attribution).toBeTruthy();
    expect(attribution.textContent).toBe("Powered by MiniMax H3");
    expect(attribution.textContent).toContain("MiniMax H3");
    // A model that declares no attribution renders no such line — this is per-model, not global.
    await render([PLAIN_MODEL]);
    expect(container.querySelector(".model-card-attribution")).toBeNull();
  });

  // sc-17227: the server hydration paths used to key on `gated`, so a returning user's accept
  // would never re-seed for an acknowledgment-only model and the gate would re-block every visit.
  it("seeds and re-seeds the ack for an acknowledgment-only model (sc-17227)", async () => {
    serverAcks.add("minimax_h3");
    // Mount with an empty catalog first so the once-only useState initializer sees nothing; the
    // catalog then resolves, which is the `useEffect([models])` re-seed path (sc-7873).
    await render([]);
    await render([LICENSE_ACK_ONLY_MODEL]);
    await selectTab(container, "Video Models");
    const ackCheckbox = container.querySelector(".model-license-ack input");
    expect(ackCheckbox).toBeTruthy();
    expect(ackCheckbox.checked).toBe(true);
    const downloadButton = [...container.querySelectorAll(".model-card-footer-actions button")].find(
      (button) => button.textContent.startsWith("Download"),
    );
    expect(downloadButton.disabled).toBe(false);
  });

  // sc-17227: the tier-panel path. MiniMax-H3 is a quant-matrix model, so a real user never sees
  // the single Download button — they see the per-tier panel. Every tier checkbox and the panel's
  // download button must stay disabled until the licence is accepted, and only then may a tier
  // install. Without this, the gate would be provably right on a path H3 does not take.
  it("blocks every tier of a license-acknowledgment quant matrix until accepted (sc-17227)", async () => {
    await render([LICENSE_ACK_TIERED_MODEL]);
    await selectTab(container, "Video Models");
    const tierCheckboxes = [...container.querySelectorAll(".model-tier-select input")];
    expect(tierCheckboxes).toHaveLength(3);
    for (const box of tierCheckboxes) {
      expect(box.disabled, "tier checkbox is disabled while unacknowledged").toBe(true);
    }
    const tierDownload = container.querySelector(".model-tier-actions button");
    expect(tierDownload).toBeTruthy();
    expect(tierDownload.disabled).toBe(true);
    expect(tierDownload.getAttribute("title")).toBe("Accept the license above before downloading.");
    await click(tierDownload);
    expect(createModelDownloadJob).not.toHaveBeenCalled();

    // Accept → the tiers become selectable and the suggested tier can install.
    const ackCheckbox = container.querySelector(".model-license-ack input");
    await act(async () => {
      Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "checked").set.call(
        ackCheckbox,
        true,
      );
      ackCheckbox.dispatchEvent(new window.Event("click", { bubbles: true }));
    });
    for (const box of [...container.querySelectorAll(".model-tier-select input")]) {
      expect(box.disabled).toBe(false);
    }
    const unblocked = container.querySelector(".model-tier-actions button");
    expect(unblocked.disabled).toBe(false);
    await click(unblocked);
    expect(createModelDownloadJob).toHaveBeenCalledWith(
      expect.objectContaining({ id: "minimax_h3" }),
      expect.objectContaining({ variant: expect.any(String) }),
    );
  });

  // sc-17227: an INSTALLED model shows no gate — the acknowledgment is a pre-download step, and
  // re-blocking an installed model would strand it. Same rule the credential gate already follows.
  it("shows no license gate once an acknowledgment-only model is installed (sc-17227)", async () => {
    await render([{ ...LICENSE_ACK_ONLY_MODEL, installState: "installed" }]);
    await selectTab(container, "Video Models");
    expect(container.querySelector(".model-gated-notice")).toBeNull();
    expect(container.querySelector(".model-license-ack")).toBeNull();
  });

  // SW-7370: the API refuses to run MiniMax-H3-Image without an accepted license, so a complete
  // install from a shared cache must still offer it, and stop once it is accepted.
  it("offers the license of an installed model the API gates at run", async () => {
    await render([
      {
        ...LICENSE_ACK_ONLY_MODEL,
        id: "minimax_h3_image",
        name: "MiniMax-H3-Image",
        family: "minimax-h3-image",
        installState: "installed",
      },
    ]);
    await selectTab(container, "Video Models");
    expect(container.querySelector(".model-gated-notice").textContent).toContain("accept before using them");
    await click(container.querySelector(".model-license-ack input"));
    await act(async () => {});
    expect(serverAcks.has("minimax_h3_image")).toBe(true);
    expect(container.querySelector(".model-gated-notice")).toBeNull();
  });

  // sc-17227 review BLOCKER 2 — a model-level "installed" that still has tiers to fetch. The card
  // must render the gate, because the tier panel below it is still offering downloads. Without
  // this the acknowledgment was UNREACHABLE: no checkbox to tick, live tier controls, and a choke
  // point that refused the click by telling the user to tick a checkbox that was not there.
  it("raises the gate on a partially-installed quant matrix (sc-17227)", async () => {
    await render([LICENSE_ACK_PARTIAL_MATRIX_MODEL]);
    await selectTab(container, "Video Models");

    // The notice and the acknowledgment checkbox are on the card — the recovery the dead end
    // removed.
    expect(container.querySelector(".model-gated-notice")).toBeTruthy();
    const ackCheckbox = container.querySelector(".model-license-ack input");
    expect(ackCheckbox, "the acknowledgment checkbox must be reachable").toBeTruthy();
    expect(ackCheckbox.checked).toBe(false);

    // And every control that could start a download is blocked. bf16/q8 are blocked BY THE GATE
    // (they were selectable before this fix); q4 is disabled because it is already installed, which
    // is a different reason and must not be read as gate coverage.
    const tierRows = [...container.querySelectorAll(".model-tier-row")];
    expect(tierRows).toHaveLength(3);
    const tierState = tierRows.map((row) => ({
      installed: row.querySelector(".status-badge").textContent === "installed",
      disabled: row.querySelector(".model-tier-select input").disabled,
    }));
    expect(tierState).toEqual([
      { installed: false, disabled: true },
      { installed: false, disabled: true },
      { installed: true, disabled: true },
    ]);
    const tierDownload = container.querySelector(".model-tier-actions button");
    expect(tierDownload.disabled).toBe(true);
    expect(tierDownload.getAttribute("title")).toBe("Accept the license above before downloading.");
    await click(tierDownload);
    expect(createModelDownloadJob).not.toHaveBeenCalled();

    // Accepting on this very card recovers the flow: the two missing tiers become selectable while
    // the installed one stays disabled, and a tier can then install.
    await act(async () => {
      Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "checked").set.call(
        ackCheckbox,
        true,
      );
      ackCheckbox.dispatchEvent(new window.Event("click", { bubbles: true }));
    });
    expect(
      [...container.querySelectorAll(".model-tier-select input")].map((box) => box.disabled),
    ).toEqual([false, false, true]);
    // Tier rows are ordered bf16 → q8 → q4, so the first checkbox is the bf16 tier. Toggling it
    // needs the native `checked` setter: a dispatched MouseEvent runs no activation behavior in
    // jsdom, so React's onChange would read the unchanged value.
    const bf16 = container.querySelector(".model-tier-select input");
    await act(async () => {
      Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "checked").set.call(
        bf16,
        true,
      );
      bf16.dispatchEvent(new window.Event("click", { bubbles: true }));
    });
    const unblocked = container.querySelector(".model-tier-actions button");
    expect(unblocked.disabled).toBe(false);
    await click(unblocked);
    expect(createModelDownloadJob).toHaveBeenCalledWith(
      expect.objectContaining({ id: "minimax_h3" }),
      expect.objectContaining({ variant: "bf16" }),
    );
  });

  // sc-17227 review BLOCKER 2, the other half: a FULLY-installed matrix has nothing left to
  // download, so it shows no gate. This is what stops the fix above from degenerating into
  // "always show the notice", which would re-block finished installs with a pre-download step.
  it("shows no gate on a fully-installed quant matrix (sc-17227)", async () => {
    await render([
      {
        ...LICENSE_ACK_PARTIAL_MATRIX_MODEL,
        variants: LICENSE_ACK_PARTIAL_MATRIX_MODEL.variants.map((variant) => ({
          ...variant,
          installed: true,
          installState: "installed",
          cacheState: "complete",
        })),
      },
    ]);
    await selectTab(container, "Video Models");
    expect(container.querySelector(".model-tier-row")).toBeTruthy();
    expect(container.querySelector(".model-gated-notice")).toBeNull();
    expect(container.querySelector(".model-license-ack")).toBeNull();
  });

  // sc-17227 BLOCKER 1, Update-button surface. The convert-at-install "Update" control is a
  // DOWNLOAD (`handleUpdateModel` → `onDownloadModel`) and it was the one download control the
  // gate did not cover, because the gate keyed on `!installed` alone. A `breaking_update` with
  // stale files present reports exactly the shape below — `installState: "missing"` with
  // `updateAvailable: true` — so the notice rendered but this button stayed live next to it.
  it("blocks the convert-at-install Update button until the license is accepted (sc-17227)", async () => {
    await render([
      {
        ...LICENSE_ACK_ONLY_MODEL,
        installState: "missing",
        updateAvailable: true,
        mlxConversionState: "converted",
      },
    ]);
    await selectTab(container, "Video Models");
    const updateButton = [...container.querySelectorAll(".mlx-status button")].find(
      (button) => button.textContent === "Update",
    );
    expect(updateButton, "the MLX Update button").toBeTruthy();
    expect(updateButton.disabled).toBe(true);
    expect(updateButton.getAttribute("title")).toBe("Accept the license above before downloading.");
    await click(updateButton);
    expect(createModelDownloadJob).not.toHaveBeenCalled();

    const ackCheckbox = container.querySelector(".model-license-ack input");
    await act(async () => {
      Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "checked").set.call(
        ackCheckbox,
        true,
      );
      ackCheckbox.dispatchEvent(new window.Event("click", { bubbles: true }));
    });
    expect(updateButton.disabled).toBe(false);
    await click(updateButton);
    expect(createModelDownloadJob).toHaveBeenCalledWith(
      expect.objectContaining({ id: "minimax_h3" }),
    );
  });

  // sc-17227: the gate follows the DOWNLOAD, not the install state. An installed model offering an
  // update is about to fetch new weights under the same licence, so the notice must come back —
  // otherwise the choke point would refuse the Update with no surface on which to re-accept, which
  // is reachable in practice because desktop localStorage does not survive a relaunch.
  it("re-raises the gate on an installed model when an update is offered (sc-17227)", async () => {
    await render([
      {
        ...LICENSE_ACK_ONLY_MODEL,
        installState: "installed",
        updateAvailable: true,
        mlxConversionState: "converted",
      },
    ]);
    await selectTab(container, "Video Models");
    expect(container.querySelector(".model-gated-notice")).toBeTruthy();
    expect(container.querySelector(".model-license-ack input")).toBeTruthy();
    const updateButton = [...container.querySelectorAll(".mlx-status button")].find(
      (button) => button.textContent === "Update",
    );
    expect(updateButton.disabled).toBe(true);
  });

  // F-209: first paint cannot authorize from a cached browser flag. Even when
  // a server record exists, hydration must complete before controls unblock.
  it("requires server hydration before authorizing even the first paint", async () => {
    serverAcks.add("minimax_h3");
    const { renderToString } = await import("react-dom/server");
    const markup = renderToString(
      <AppContext.Provider
        value={{
          activeProject: null,
          jobs: [],
          loras: [],
          // Typed `image` purely so the card lands on the default tab: there is no click to
          // switch tabs in a string render. The gate reads no model type.
          models: [{ ...LICENSE_ACK_ONLY_MODEL, type: "image" }],
          presets: [],
          jobAction: () => {},
          setActiveView,
          deleteLora: () => {},
          deleteModel: () => {},
          createModelDownloadJob,
          createModelConvertJob: () => {},
          createLoraImportJob: () => {},
          createModelImportJob: () => {},
        }}
      >
        <ModelManagerScreen />
      </AppContext.Provider>,
    );
    // A server record cannot authorize before hydration has completed.
    expect(markup).toContain('class="model-license-ack"');
    expect(markup).not.toMatch(/model-license-ack[^]*?checked=""/);
    expect(markup).toContain("Accept the license above before downloading.");
  });

  it("offers a one-click Fix on a torn tier that repairs by re-downloading it (sc-13383)", async () => {
    await render([TORN_TIER_MODEL]);
    const tierRows = [...container.querySelectorAll(".model-tier-row")];
    const q8Row = tierRows.find((row) => row.textContent.includes("Q8"));
    expect(q8Row, "q8 tier row renders").toBeTruthy();
    // The torn tier reads incomplete (not the false "installed" it used to show).
    expect(q8Row.querySelector(".status-badge.incomplete")).toBeTruthy();
    const fixButton = [...q8Row.querySelectorAll("button")].find((button) => button.textContent === "Fix");
    expect(fixButton, "torn tier renders a Fix button").toBeTruthy();
    expect(fixButton.disabled).toBe(false);
    // A COMPLETE sibling tier (q4) must NOT show Fix — only the torn one does.
    const q4Row = tierRows.find((row) => row.textContent.includes("Q4"));
    expect([...q4Row.querySelectorAll("button")].some((button) => button.textContent === "Fix")).toBe(false);
    // One click repairs by queuing a download of exactly the q8 tier.
    await click(fixButton);
    expect(createModelDownloadJob).toHaveBeenCalledWith(
      expect.objectContaining({ id: "z_image_turbo" }),
      { variant: "q8" },
    );
  });

  it("updates the installed tier that is missing an optional component", async () => {
    await render([{
      ...TORN_TIER_MODEL,
      installState: "installed",
      cacheState: "complete",
      updateAvailable: true,
      variants: TORN_TIER_MODEL.variants.map((tier) => ({
        ...tier, installed: true, installState: "installed", cacheState: "complete",
        updateAvailable: tier.variant === "q4",
      })),
    }]);
    const update = [...container.querySelectorAll(".model-card-footer button")]
      .find((button) => button.textContent === "Update");
    expect(update?.disabled).toBe(false);
    await click(update);
    expect(createModelDownloadJob).toHaveBeenCalledWith(
      expect.objectContaining({ id: TORN_TIER_MODEL.id }),
      { variant: "q4" },
    );
  });

  it("repairs MiniMax-H3 bf16's missing encoder while q4 remains installed", async () => {
    const model = {
      ...TORN_TIER_MODEL,
      id: "minimax_h3",
      name: "MiniMax-H3",
      family: "minimax-h3",
      cacheState: "incomplete",
      repairAvailable: true,
      variants: [
        {
          variant: "bf16",
          installed: false,
          installState: "missing",
          cacheState: "incomplete",
          missingRequiredFiles: ["MiniMaxAI/MiniMax-H3/text_encoder/config.json"],
        },
        { variant: "q8", installed: false, installState: "missing", cacheState: "missing" },
        { variant: "q4", installed: true, installState: "installed", cacheState: "complete" },
      ],
    };
    await render([model]);
    const rows = [...container.querySelectorAll(".model-tier-row")];
    const bf16 = rows[0]; // Tier order is bf16, q8, q4.
    expect(bf16.querySelector(".status-badge").textContent).toBe("incomplete");
    const fix = [...bf16.querySelectorAll("button")].find((button) => button.textContent === "Fix");
    expect(fix.title).toContain("text_encoder/config.json");
    expect(fix.disabled).toBe(false);
    await click(fix);
    expect(createModelDownloadJob).toHaveBeenCalledWith(expect.objectContaining({ id: "minimax_h3" }), { variant: "bf16" });
    createModelDownloadJob.mockClear();
    await click(container.querySelector(".model-card-primary"));
    expect(createModelDownloadJob).toHaveBeenCalledWith(expect.objectContaining({ id: "minimax_h3" }), { variant: "bf16" });
    for (const tier of ["Q4", "Q8"]) {
      const row = rows.find((candidate) => candidate.textContent.includes(tier));
      expect([...row.querySelectorAll("button")].some((button) => button.textContent === "Fix")).toBe(false);
    }
  });
});

const WAN_MOE_MODEL = {
  id: "wan_2_2_t2v_14b",
  name: "Wan 2.2 T2V A14B",
  type: "video",
  family: "wan-video",
  capabilities: ["text_to_video"],
  loraCompatibility: { sizeClass: "14b" },
  installState: "ready",
  ui: { description: "Wan A14B MoE video model." },
};

const LTX_MODELS = [
  {
    id: "ltx_2_3",
    name: "LTX-2.3",
    type: "video",
    family: "ltx-video",
    loraCompatibility: { families: ["ltx-video"] },
    installState: "ready",
  },
  {
    id: "ltx_2_5",
    name: "LTX-2.5",
    type: "video",
    family: "ltx-video",
    loraCompatibility: { families: ["ltx-video"] },
    installState: "ready",
  },
];

function setNativeValue(element, value) {
  const proto = element.tagName === "SELECT" ? window.HTMLSelectElement.prototype : window.HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(proto, "value").set.call(element, value);
}

describe("ModelManagerScreen Wan A14B MoE LoRA import (sc-1991)", () => {
  let container;
  let root;
  let createLoraImportJob;
  let ModelManagerScreen;
  let AppContext;

  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    createLoraImportJob = vi.fn(async () => ({ payload: { loraId: "wan_moe", manifestEntry: { family: "wan-video" } } }));
    window.__TAURI__ = { core: { invoke: vi.fn(async () => null) } };
    vi.resetModules();
    ({ AppContext } = await import("../context/AppContext.js"));
    ({ ModelManagerScreen } = await import("./ModelManagerScreen.jsx"));
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    delete window.__TAURI__;
    vi.restoreAllMocks();
  });

  async function render(models = [WAN_MOE_MODEL]) {
    const value = {
      activeProject: null,
      jobs: [],
      loras: [],
      models,
      presets: [],
      jobAction: () => {},
      setActiveView: () => {},
      deleteLora: () => {},
      deleteModel: () => {},
      createModelDownloadJob: () => {},
      createModelConvertJob: () => {},
      createLoraImportJob,
      createModelImportJob: () => {},
    };
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ModelManagerScreen />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
    // The Import LoRA form lives on the LoRAs tab.
    await selectTab(container, "LoRAs");
  }

  // Both the model and LoRA import forms share the .lora-import-panel class, so
  // scope queries to the LoRA form by its aria-label.
  function loraForm() {
    return container.querySelector('form[aria-label="Import LoRA"]');
  }

  function labelStartingWith(prefix) {
    return [...loraForm().querySelectorAll("label")].find((label) =>
      label.textContent.trim().startsWith(prefix),
    );
  }

  async function change(element, val) {
    await act(async () => {
      setNativeValue(element, val);
      // Dispatch a single event so React's value tracker doesn't pre-record the new
      // value and then skip onChange: "change" for <select>, "input" for inputs.
      element.dispatchEvent(
        new window.Event(element.tagName === "SELECT" ? "change" : "input", { bubbles: true }),
      );
    });
  }

  async function selectFamily(family) {
    const familySelect = labelStartingWith("Family").querySelector("select");
    await change(familySelect, family);
  }

  async function selectWanVideoFamily() {
    await selectFamily("wan-video");
  }

  it("defaults the LoRA import to Upload mode", async () => {
    await render();
    // Most LoRAs are a file the user already downloaded (e.g. from civit.ai), so the
    // form opens on Upload: the file input is shown and Source URL is not.
    expect(labelStartingWith("LoRA File")).toBeTruthy();
    expect(labelStartingWith("Source URL")).toBeUndefined();
  });

  it("reveals the base-model selector only after the wan-video family is chosen", async () => {
    await render();
    expect(labelStartingWith("Base model")).toBeUndefined();
    await selectWanVideoFamily();
    const baseModelLabel = labelStartingWith("Base model");
    expect(baseModelLabel).toBeTruthy();
    expect(baseModelLabel.textContent).toContain("Wan 2.2 T2V A14B");
  });

  it("surfaces the low-noise slot and a warning for an A14B upload missing its second half", async () => {
    await render();
    await selectWanVideoFamily();
    await change(labelStartingWith("Base model").querySelector("select"), "wan_2_2_t2v_14b");
    // Switch from URL to Upload mode.
    const uploadButton = [...loraForm().querySelectorAll("button")].find(
      (button) => button.textContent === "Upload",
    );
    await act(async () => {
      uploadButton.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    });
    expect(labelStartingWith("Low-noise expert")).toBeTruthy();
    expect(container.textContent).toContain("two-expert model");
  });

  it("threads the chosen base model into the import request", async () => {
    await render();
    await selectWanVideoFamily();
    await change(labelStartingWith("Base model").querySelector("select"), "wan_2_2_t2v_14b");
    await act(async () => {
      [...loraForm().querySelectorAll("button")].find((button) => button.textContent === "URL").click();
    });
    await change(labelStartingWith("Source URL").querySelector("input"), "https://example.com/wan-moe.safetensors");
    const form = container.querySelector('form[aria-label="Import LoRA"]');
    await act(async () => {
      form.dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
    });
    expect(createLoraImportJob).toHaveBeenCalledTimes(1);
    const payload = createLoraImportJob.mock.calls[0][0];
    expect(payload.family).toBe("wan-video");
    expect(payload.baseModel).toBe("wan_2_2_t2v_14b");
  });

  it("requires and submits an LTX-family base without exposing Wan's paired-file slot", async () => {
    await render([WAN_MOE_MODEL, ...LTX_MODELS]);
    await selectFamily("ltx-video");

    const baseModelLabel = labelStartingWith("Base model");
    const baseSelect = baseModelLabel.querySelector("select");
    expect([...baseSelect.options].map((option) => option.value)).toEqual([
      "",
      "ltx_2_3",
      "ltx_2_5",
    ]);
    expect(baseModelLabel.textContent).not.toContain("Wan 2.2");
    expect(labelStartingWith("Low-noise expert")).toBeUndefined();

    await act(async () => {
      [...loraForm().querySelectorAll("button")].find((button) => button.textContent === "URL").click();
    });
    await change(
      labelStartingWith("Source URL").querySelector("input"),
      "https://example.com/ltx-style.safetensors",
    );
    const queue = [...loraForm().querySelectorAll("button")].find(
      (button) => button.textContent === "Queue Import",
    );
    expect(queue.disabled).toBe(true);

    await change(baseSelect, "ltx_2_5");
    expect(queue.disabled).toBe(false);
    await act(async () => {
      loraForm().dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
    });

    const payload = createLoraImportJob.mock.calls.at(-1)[0];
    expect(payload).toMatchObject({ family: "ltx-video", baseModel: "ltx_2_5" });
    expect(payload.secondaryFile).toBeUndefined();
  });

  // Distilled variants whose model `family` differs from their LoRA-compatibility
  // set (FLUX.2 [klein]: family "flux2-klein" but accepts "flux2" LoRAs) must offer
  // the compatibility family in the dropdown — the import validator + generation
  // matcher both key off loraCompatibility.families, so offering "flux2-klein"
  // would let the user pick a family the backend rejects ("Unsupported LoRA family").
  it("offers the LoRA-compatibility family, not the model identity, for distilled variants", async () => {
    const value = {
      activeProject: null,
      jobs: [],
      loras: [],
      models: [
        {
          id: "flux2_klein_9b",
          name: "FLUX.2 [klein] 9B",
          type: "image",
          family: "flux2-klein",
          loraCompatibility: { families: ["flux2"] },
          installState: "ready",
          ui: { description: "Distilled FLUX.2 variant." },
        },
      ],
      presets: [],
      jobAction: () => {},
      setActiveView: () => {},
      deleteLora: () => {},
      deleteModel: () => {},
      createModelDownloadJob: () => {},
      createModelConvertJob: () => {},
      createLoraImportJob,
      createModelImportJob: () => {},
    };
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ModelManagerScreen />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
    await selectTab(container, "LoRAs");
    const familyOptions = [...labelStartingWith("Family").querySelectorAll("option")].map((option) => option.value);
    expect(familyOptions).toContain("flux2");
    expect(familyOptions).not.toContain("flux2-klein");
  });
});

describe("ModelManagerScreen type-grouped layout", () => {
  let container;
  let root;
  let ModelManagerScreen;
  let AppContext;

  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.__TAURI__ = { core: { invoke: vi.fn(async () => null) } };
    vi.resetModules();
    ({ AppContext } = await import("../context/AppContext.js"));
    ({ ModelManagerScreen } = await import("./ModelManagerScreen.jsx"));
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    delete window.__TAURI__;
    vi.restoreAllMocks();
  });

  async function render({
    models = [],
    loras = [],
    jobs = [],
    createModelDownloadJob = () => {},
    createLoraDownloadJob = () => {},
    updateLora,
    promoteLora,
  } = {}) {
    const value = {
      activeProject: null,
      jobs,
      loras,
      models,
      updateLora,
      promoteLora,
      presets: [],
      workersById: new Map(),
      visibleWorkers: [],
      jobAction: () => {},
      setActiveView: () => {},
      deleteLora: () => {},
      deleteModel: () => {},
      createModelDownloadJob,
      createLoraDownloadJob,
      createModelConvertJob: () => {},
      createLoraImportJob: () => {},
      createModelImportJob: () => {},
    };
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ModelManagerScreen />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  const MODELS = [
    { id: "z_image_turbo", name: "Z-Image-Turbo", type: "image", family: "z-image", capabilities: ["text_to_image"], installState: "missing" },
    { id: "wan_t2v", name: "Wan T2V", type: "video", family: "wan-video", capabilities: ["text_to_video"], installState: "missing" },
    { id: "real_esrgan", name: "Real-ESRGAN", type: "utility", family: "real-esrgan", capabilities: [], installState: "missing" },
    { id: "starvector_1b", name: "StarVector-1B", type: "vector", family: "starvector", capabilities: ["image_to_svg"], installState: "missing", cacheState: "missing", downloadable: true },
    { id: "starvector_8b", name: "StarVector-8B", type: "vector", family: "starvector", capabilities: ["image_to_svg"], installState: "missing", cacheState: "missing", downloadable: true },
  ];

  function tabLabels() {
    return [...container.querySelectorAll('[role="tab"]')].map((tab) => tab.textContent);
  }

  it("renders a tab per model type in fixed order, each scoped to its own type", async () => {
    await render({ models: MODELS });
    // Seven fixed tabs; the model tabs carry a total-count badge (Audio, LoRAs and RefMods are 0 here).
    expect(tabLabels()).toEqual(["Image Models1", "Video Models1", "Audio Models0", "Vector Models2", "Utility Models1", "LoRAs0", "RefMods0"]);
    // The default (Image) tab shows only its own type's card.
    expect(container.querySelectorAll(".model-card").length).toBe(1);
    expect(container.textContent).toContain("Z-Image-Turbo");
    expect(container.textContent).not.toContain("Wan T2V");
    // Switching tabs scopes the cards to that type.
    await selectTab(container, "Video Models");
    expect(container.textContent).toContain("Wan T2V");
    expect(container.textContent).not.toContain("Z-Image-Turbo");
    await selectTab(container, "Utility Models");
    expect(container.textContent).toContain("Real-ESRGAN");
    await selectTab(container, "Vector Models");
    expect(container.textContent).toContain("StarVector-1B");
    expect(container.textContent).toContain("StarVector-8B");
    expect(container.textContent).toContain("Image to SVG");
    expect(container.textContent).not.toContain("Text to SVG");
    expect(container.textContent).toContain("Download");
  });

  it("exposes the same Add model workflow on image and video tabs, not the LoRA tab", async () => {
    await render({ models: [...MODELS, LICENSE_ACK_ONLY_MODEL] });
    expect(container.querySelectorAll(".checkpoint-import")).toHaveLength(1);
    await selectTab(container, "Video Models");
    expect(container.querySelectorAll(".checkpoint-import")).toHaveLength(1);
    expect(container.querySelector(".checkpoint-import-heading").textContent).toBe("Add a model");
    await selectTab(container, "LoRAs");
    expect(container.querySelector(".checkpoint-import")).toBeNull();
  });

  it("always shows all seven tabs, with a zero count and empty state for an unpopulated type", async () => {
    await render({ models: [MODELS[0]] });
    expect(tabLabels()).toEqual(["Image Models1", "Video Models0", "Audio Models0", "Vector Models0", "Utility Models0", "LoRAs0", "RefMods0"]);
    await selectTab(container, "Video Models");
    expect(container.querySelector(".models-empty")).toBeTruthy();
    expect(container.textContent).toContain("No models match your search.");
  });

  it("shows a Recommended band over an 'All {type} models' section when a recommended model exists", async () => {
    await render({
      models: [
        { id: "z_image_turbo", name: "Z-Image-Turbo", type: "image", family: "z-image", capabilities: ["text_to_image"], installState: "missing", recommended: true },
        { id: "flux_dev", name: "FLUX.1 [dev]", type: "image", family: "flux", capabilities: ["text_to_image"], installState: "missing" },
      ],
    });
    // Recommended picks now render flush inside the work-panel (page-frame
    // standard) as .models-recommended, above the "All models" catalog on canvas.
    const band = container.querySelector(".models-recommended");
    expect(band).toBeTruthy();
    expect(band.textContent).toContain("Recommended");
    expect(band.querySelectorAll(".model-card").length).toBe(1);
    expect(band.textContent).toContain("Z-Image-Turbo");
    // The recommended card carries the ★ chip.
    expect(band.querySelector(".model-card-rec-chip")).toBeTruthy();
    // The non-recommended model sits under an "All image models" section.
    const section = [...container.querySelectorAll(".models-section")].find((s) => s.textContent.includes("All image models"));
    expect(section).toBeTruthy();
    expect(section.querySelectorAll(".model-card").length).toBe(1);
    expect(section.textContent).toContain("FLUX.1 [dev]");
    // No collapsible <details> — every model is an always-open card.
    expect(container.querySelector("details")).toBeNull();
  });

  it("shows a single '{Type} models' section (no Recommended band) when nothing is recommended", async () => {
    await render({ models: [MODELS[0]] }); // fixture has no recommended flag
    // The Recommended band is its own container (.models-recommended, per the sibling test);
    // assert on that rather than .models-accent-band, since the Image tab now also carries the
    // base-checkpoint "Import model" accent-band (sc-14069) which is unrelated to recommendations.
    expect(container.querySelector(".models-recommended")).toBeNull();
    const section = container.querySelector(".models-section");
    expect(section.textContent).toContain("Image models");
    expect(section.querySelectorAll(".model-card").length).toBe(1);
  });

  it("describes live capabilities as chips and suppresses the retired style mode", async () => {
    // A stale imported/catalog record may still carry this legacy token. The Model Manager must
    // never turn it back into a visible affordance after Image Studio retired the mode.
    await render({ models: [{ ...MODELS[0], capabilities: ["text_to_image", "style_variations"] }] });
    const chips = [...container.querySelectorAll(".model-capabilities .chip")].map((c) => c.textContent);
    expect(chips).toEqual(["Text to Image"]);
  });

  // sc-8445: Krea Realtime is the first catalog model to advertise all three video generation
  // capabilities on one card, and `video_to_video` had no CAPABILITY_LABELS row — so its third
  // chip fell to the humanized fallback and read "video to video" beside two title-cased siblings.
  // Asserting the whole array (not just the new entry) keeps the three reading as one set.
  it("title-cases the video_to_video chip alongside its siblings", async () => {
    await render({
      models: [
        {
          id: "krea_realtime_14b",
          name: "Krea Realtime 14B",
          type: "video",
          family: "krea-realtime",
          capabilities: ["text_to_video", "image_to_video", "video_to_video"],
          installState: "missing",
        },
      ],
    });
    await selectTab(container, "Video Models");
    const chips = [...container.querySelectorAll(".model-capabilities .chip")].map((c) => c.textContent);
    expect(chips).toEqual(["Text to Video", "Image to Video", "Video to Video"]);
  });

  it("offers a Fix action when a cached model is incomplete", async () => {
    const createModelDownloadJob = vi.fn();
    await render({
      createModelDownloadJob,
      models: [
        {
          ...MODELS[0],
          cacheState: "incomplete",
          repairAvailable: true,
          missingRequiredFiles: ["vae/config.json"],
          downloadable: true,
        },
      ],
    });
    expect(container.textContent).toContain("incomplete");
    expect(container.textContent).toContain("vae/config.json");
    const fixButton = [...container.querySelectorAll(".model-card-footer-actions button")].find(
      (button) => button.textContent === "Fix",
    );
    expect(fixButton).toBeTruthy();
    await click(fixButton);
    expect(createModelDownloadJob).toHaveBeenCalledWith(
      expect.objectContaining({ id: "z_image_turbo" }),
    );
  });

  it("offers a Fix action when an installed model has an incomplete cache", async () => {
    const createModelDownloadJob = vi.fn();
    await render({
      createModelDownloadJob,
      models: [
        {
          ...MODELS[0],
          installState: "installed",
          cacheState: "incomplete",
          repairAvailable: true,
          missingRequiredFiles: ["model_index.json"],
          downloadable: true,
        },
      ],
    });
    const fixButton = [...container.querySelectorAll(".model-card-footer-actions button")].find(
      (button) => button.textContent === "Fix",
    );
    expect(fixButton).toBeTruthy();
    expect(fixButton.disabled).toBe(false);
    await click(fixButton);
    expect(createModelDownloadJob).toHaveBeenCalledWith(
      expect.objectContaining({ id: "z_image_turbo" }),
    );
  });

  // sc-25684 (E4): the three Iris-3B TASK installs share one upstream repo but are three catalog
  // entries with their own closures. Each card reports its OWN state off the API row — the
  // generation card is incomplete when only its Qwen3-VL text encoder is missing and its Fix
  // re-fetches the generation entry; the depth card stays installed (it needs no encoder); the
  // restoration card is a plain Download — and all three resolve to the one Apache-2.0 Iris licence
  // component the About → Licenses screen lists.
  it("reports each Iris task install on its own card and repairs only the incomplete one (sc-25684)", async () => {
    const createModelDownloadJob = vi.fn();
    await render({
      createModelDownloadJob,
      models: [
        {
          id: "iris_3b",
          name: "Iris 3B",
          type: "image",
          family: "iris",
          capabilities: ["text_to_image"],
          installState: "missing",
          cacheState: "incomplete",
          repairAvailable: true,
          missingRequiredFiles: ["Qwen/Qwen3-VL-4B-Instruct@ebb281e/config.json"],
          downloadable: true,
        },
        {
          id: "iris_3b_depth",
          name: "Iris 3B Depth",
          type: "utility",
          family: "iris",
          capabilities: [],
          installState: "installed",
          cacheState: "complete",
          downloadable: true,
        },
        {
          id: "iris_3b_restore",
          name: "Iris 3B Restoration",
          type: "utility",
          family: "iris",
          capabilities: [],
          installState: "missing",
          cacheState: "missing",
          downloadable: true,
        },
      ],
    });
    const card = (name) =>
      [...container.querySelectorAll(".model-card")].find(
        (candidate) => candidate.querySelector(".model-card-title")?.textContent.includes(name),
      );
    const buttons = (element) => [...element.querySelectorAll("button")].map((button) => button.textContent);

    const generation = card("Iris 3B");
    expect(generation.textContent).toContain("incomplete");
    expect(generation.textContent).toContain("Qwen3-VL-4B-Instruct");
    const fix = [...generation.querySelectorAll("button")].find((button) => button.textContent === "Fix");
    expect(fix, "the generation card offers a repair").toBeTruthy();
    await click(fix);
    expect(createModelDownloadJob).toHaveBeenCalledTimes(1);
    expect(createModelDownloadJob).toHaveBeenCalledWith(expect.objectContaining({ id: "iris_3b" }));

    await selectTab(container, "Utility Models");
    const depth = card("Iris 3B Depth");
    const restore = card("Iris 3B Restoration");
    expect(depth.querySelector(".model-card-status").textContent).toContain("installed");
    expect(buttons(depth)).not.toContain("Fix");
    expect(restore.querySelector(".model-card-status").textContent).toContain("missing");
    expect(buttons(restore)).not.toContain("Fix");

    const { licenseComponentForModel } = await import("../data/bundledLicenses.js");
    const components = ["iris_3b", "iris_3b_depth", "iris_3b_restore"].map((id) => licenseComponentForModel(id));
    expect(new Set(components.map((component) => component?.id))).toEqual(new Set(["iris-3b"]));
    expect(components[0].license).toBe("Apache-2.0");
  });

  // On the LoRAs tab, User LoRAs are grouped by family into `.models-subsection`s
  // (h4 heading); the Built-In / User scope sections are `.models-section`s (h3).
  function userFamilyHeadings() {
    return [...container.querySelectorAll(".models-subsection .models-section-heading h4")].map((h) => h.textContent);
  }
  function scopeHeadings() {
    return [...container.querySelectorAll(".models-section > .models-section-heading h3")].map((h) => h.textContent);
  }
  function builtinSection() {
    return [...container.querySelectorAll(".models-section")].find(
      (group) => group.querySelector("h3")?.textContent === "Built-In LoRAs",
    );
  }

  it("confirms promotion and reports failures without removing the project LoRA", async () => {
    const lora = { id: "project-style", name: "Project Style", scope: "project", family: "flux", installState: "installed" };
    const promoteLora = vi.fn().mockRejectedValueOnce(new Error("A global LoRA already uses this ID"));
    await render({ loras: [lora], promoteLora });
    await selectTab(container, "LoRAs");
    const button = [...container.querySelectorAll("button")].find((entry) => entry.textContent === "Promote to global");
    appConfirmMock.mockResolvedValueOnce(false);
    await click(button);
    await flushConfirm();
    expect(promoteLora).not.toHaveBeenCalled();
    appConfirmMock.mockResolvedValue(true);
    await click(button);
    await flushConfirm();
    expect(appConfirmMock).toHaveBeenLastCalledWith(expect.objectContaining({ confirmLabel: "Promote to global" }));
    expect(promoteLora).toHaveBeenCalledWith(lora);
    expect(container.textContent).toContain("A global LoRA already uses this ID");
    expect(container.textContent).toContain("Project Style");
    promoteLora.mockResolvedValueOnce({ ...lora, scope: "global" });
    await click(button);
    await flushConfirm();
    expect(container.textContent).toContain("LoRA promoted to global");
  });

  it("groups user LoRAs by family with a heading per family", async () => {
    await render({
      models: MODELS,
      loras: [
        { id: "a", name: "Flux A", family: "flux", installState: "installed" },
        { id: "b", name: "Flux B", family: "flux", installState: "installed" },
        { id: "c", name: "Wan C", family: "wan-video", installState: "installed" },
      ],
    });
    await selectTab(container, "LoRAs");
    expect(userFamilyHeadings()).toEqual(["flux", "wan-video"]);
    const groups = container.querySelectorAll(".models-subsection");
    expect(groups[0].querySelectorAll(".lora-row").length).toBe(2);
    expect(groups[1].querySelectorAll(".lora-row").length).toBe(1);
  });

  it("buckets family-less user LoRAs under a trailing 'Other / compatible' group", async () => {
    await render({
      models: MODELS,
      loras: [
        { id: "a", name: "Flux A", family: "flux", scope: "global", installState: "installed" },
        { id: "x", name: "Loose", scope: "global", installState: "installed" },
      ],
    });
    await selectTab(container, "LoRAs");
    expect(userFamilyHeadings()).toEqual(["flux", "Other / compatible"]);
  });

  // sc-24163 (epic 24107 E10): a stored LoRA whose family could not be resolved is assigned one
  // in place — the row offers "Choose family", the editor lists the catalog's LoRA families, and
  // Save sends `family`; once assigned, the matching model's picker offers it and the other does not.
  it("lets the user choose the family of an unresolved LoRA, which the matching picker then offers", async () => {
    const { loraMatchesModel } = await import("../presetUtils.js");
    const qwen21 = { id: "qwen_image_2_1", name: "Qwen Image 2.1", type: "image", family: "qwen-image-2-1", loraCompatibility: { families: ["qwen-image-2-1"] }, capabilities: ["text_to_image"], installState: "installed" };
    const qwen2512 = { id: "qwen_image", name: "Qwen Image", type: "image", family: "qwen-image", loraCompatibility: { families: ["qwen-image"] }, capabilities: ["text_to_image"], installState: "installed" };
    const unresolved = { id: "mystery", name: "Mystery", scope: "global", installState: "installed" };
    const updateLora = vi.fn(async (lora, updates) => ({ ...lora, ...updates }));
    await render({
      models: [qwen21, qwen2512],
      loras: [unresolved, { id: "known", name: "Known", family: "qwen-image", scope: "global", installState: "installed" }],
      updateLora,
    });
    await selectTab(container, "LoRAs");
    const rowFor = (name) => [...container.querySelectorAll(".lora-row")].find((row) => row.textContent.includes(name));
    const buttonIn = (row, text) => [...row.querySelectorAll("button")].find((node) => node.textContent.trim() === text);
    // A resolved LoRA keeps the plain Edit, and its editor has no family control.
    expect(buttonIn(rowFor("Known"), "Choose family")).toBeUndefined();
    await click(buttonIn(rowFor("Known"), "Edit"));
    expect(rowFor("Known").textContent).not.toContain("Unresolved family");
    await click(buttonIn(rowFor("Known"), "Cancel"));

    expect(loraMatchesModel(unresolved, qwen21)).toBe(false);
    await click(buttonIn(rowFor("Mystery"), "Choose family"));
    const select = [...rowFor("Mystery").querySelectorAll("label")]
      .find((label) => label.textContent.startsWith("Unresolved family — choose"))
      ?.querySelector("select");
    expect([...select.options].map((option) => option.value)).toEqual(["", "qwen-image", "qwen-image-2-1"]);
    await act(async () => setSelect(select, "qwen-image-2-1"));
    await click(buttonIn(rowFor("Mystery"), "Save"));

    expect(updateLora).toHaveBeenCalledTimes(1);
    expect(updateLora.mock.calls[0][0]).toMatchObject({ id: "mystery" });
    expect(updateLora.mock.calls[0][1]).toEqual({ triggerWords: [], notes: "", family: "qwen-image-2-1" });
    const assigned = await updateLora.mock.results[0].value;
    expect(loraMatchesModel(assigned, qwen21)).toBe(true);
    expect(loraMatchesModel(assigned, qwen2512)).toBe(false);
  });

  // sc-24163 (round 2): an external (ComfyUI-folder) row has no manifest to write the family to —
  // the API refuses it — so it never offers the chooser; it says to import a copy instead.
  it("points an unresolved external LoRA at importing a copy instead of offering the chooser", async () => {
    const updateLora = vi.fn();
    await render({
      models: [{ id: "qwen_image_2_1", name: "Qwen Image 2.1", type: "image", family: "qwen-image-2-1", loraCompatibility: { families: ["qwen-image-2-1"] }, capabilities: ["text_to_image"], installState: "installed" }],
      loras: [{ id: "external_mystery", name: "Comfy Mystery", scope: "external", installState: "installed" }],
      updateLora,
    });
    await selectTab(container, "LoRAs");
    const row = [...container.querySelectorAll(".lora-row")].find((node) => node.textContent.includes("Comfy Mystery"));
    expect(row.textContent).toContain("Import a copy to choose its family.");
    expect([...row.querySelectorAll("button")].some((node) => node.textContent.trim() === "Choose family")).toBe(false);
    const edit = [...row.querySelectorAll("button")].find((node) => node.textContent.trim() === "Edit");
    if (edit) {
      await click(edit);
      expect(row.textContent).not.toContain("Unresolved family");
    }
  });

  it("separates built-in LoRAs from user LoRAs into their own sections", async () => {
    await render({
      models: MODELS,
      loras: [
        { id: "ltx_ic", name: "LTX IC", family: "ltx-video", scope: "builtin", installState: "missing" },
        { id: "u1", name: "My LoRA", family: "flux", scope: "global", installState: "installed" },
      ],
    });
    await selectTab(container, "LoRAs");
    expect(scopeHeadings()).toEqual(["Built-In LoRAs", "User LoRAs"]);
    const builtin = builtinSection();
    expect(builtin.querySelectorAll(".lora-row").length).toBe(1);
    expect(builtin.textContent).toContain("LTX IC");
    expect(builtin.textContent).not.toContain("My LoRA");
    // The user LoRA is family-grouped inside the User section only.
    expect(userFamilyHeadings()).toEqual(["flux"]);
  });

  it("offers a Download button on a built-in HF LoRA and queues a download", async () => {
    const createLoraDownloadJob = vi.fn();
    await render({
      models: MODELS,
      createLoraDownloadJob,
      loras: [
        {
          id: "ltx_ic",
          name: "LTX IC",
          family: "ltx-video",
          scope: "builtin",
          installState: "missing",
          source: { provider: "huggingface", repo: "Lightricks/LTX-2.3-IC", file: "ic.safetensors" },
        },
      ],
    });
    await selectTab(container, "LoRAs");
    const downloadButton = [...builtinSection().querySelectorAll(".lora-row-actions button")].find(
      (button) => button.textContent === "Download",
    );
    expect(downloadButton).toBeTruthy();
    await click(downloadButton);
    expect(createLoraDownloadJob).toHaveBeenCalledWith(expect.objectContaining({ id: "ltx_ic" }));
  });

  it("shows and runs the update action for an installed stale built-in LoRA", async () => {
    const createLoraDownloadJob = vi.fn();
    await render({
      models: MODELS,
      createLoraDownloadJob,
      loras: [
        {
          id: "krea2_identity_edit",
          name: "Krea identity edit",
          family: "krea_2",
          scope: "builtin",
          installState: "installed",
          updateAvailable: true,
          source: { provider: "huggingface", repo: "SceneWorks/krea-edit", file: "v1.2.safetensors" },
        },
      ],
    });
    await selectTab(container, "LoRAs");
    expect(builtinSection().textContent).toContain("update available");
    const updateButton = [...builtinSection().querySelectorAll(".lora-row-actions button")].find(
      (button) => button.textContent === "Update",
    );
    expect(updateButton).toBeTruthy();
    await click(updateButton);
    expect(createLoraDownloadJob).toHaveBeenCalledWith(
      expect.objectContaining({ id: "krea2_identity_edit", updateAvailable: true }),
    );
  });

  it("shows progress and disables the button while a built-in LoRA download runs", async () => {
    await render({
      models: MODELS,
      loras: [
        {
          id: "ltx_ic",
          name: "LTX IC",
          family: "ltx-video",
          scope: "builtin",
          installState: "missing",
          source: { provider: "huggingface", repo: "r", file: "f" },
        },
      ],
      jobs: [{ id: "j1", type: "lora_download", status: "downloading", progress: 0.4, payload: { loraId: "ltx_ic" } }],
    });
    await selectTab(container, "LoRAs");
    const actionButton = builtinSection().querySelector(".lora-row-actions button");
    expect(actionButton.disabled).toBe(true);
    expect(actionButton.textContent).toBe("downloading");
    expect(builtinSection().querySelector(".lora-row-progress")).toBeTruthy();
  });

  it("does not offer Download on a built-in LoRA without a Hugging Face source", async () => {
    await render({
      models: MODELS,
      createLoraDownloadJob: vi.fn(),
      loras: [
        {
          id: "local_builtin",
          name: "Local Builtin",
          family: "z-image",
          scope: "builtin",
          installState: "missing",
          source: { provider: "local", path: "loras/x.safetensors" },
        },
      ],
    });
    await selectTab(container, "LoRAs");
    const downloadButton = [...builtinSection().querySelectorAll(".lora-row-actions button")].find(
      (button) => button.textContent === "Download",
    );
    expect(downloadButton).toBeUndefined();
  });
});

// epic 4484 stories 9/10: a remote browser (no Tauri) can't call get_gpu_info, so it
// reads the host's memory from GET /api/v1/host-capabilities and gates MLX models with
// it exactly as the desktop does with the Tauri probe.
describe("ModelManagerScreen remote memory gating (REST)", () => {
  let container;
  let root;
  let apiFetch;
  let ModelManagerScreen;
  let AppContext;

  const HEAVY_MLX_MODEL = {
    id: "big_mlx",
    name: "Big MLX",
    type: "image",
    family: "flux",
    installState: "installed",
    mlxConversionState: "needs_conversion",
    mlx: { minMemoryGb: 64 },
    // The API serves the lane's entry floor (SW-7032).
    memoryGuidance: servedGuidance({}, { mlx: { blanketGb: 64, entryFloorGb: 64 } }),
    ui: { description: "Heavy MLX model." },
  };

  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    delete window.__TAURI__;
    apiFetch = vi.fn(async (path) => {
      if (path === "/api/v1/host-capabilities") {
        return { platform: "macos", memoryKind: "unified", memoryGb: 16 };
      }
      return [];
    });
    vi.resetModules();
    vi.doMock("../api.js", () => ({
      apiFetch,
      isAbortError: () => false,
      API_BASE_URL: "",
      eventUrl: () => "",
    }));
    ({ AppContext } = await import("../context/AppContext.js"));
    ({ ModelManagerScreen } = await import("./ModelManagerScreen.jsx"));
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.doUnmock("../api.js");
    vi.restoreAllMocks();
  });

  async function render(models) {
    const value = {
      activeProject: null,
      jobs: [],
      loras: [],
      models,
      macCapabilities: { macGatingActive: true },
      presets: [],
      jobAction: () => {},
      setActiveView: () => {},
      deleteLora: () => {},
      deleteModel: () => {},
      createModelDownloadJob: () => {},
      createModelConvertJob: () => {},
      createLoraImportJob: () => {},
      createModelImportJob: () => {},
    };
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ModelManagerScreen />
        </AppContext.Provider>,
      );
    });
    // Flush the host-capabilities effect promise.
    await act(async () => {});
  }

  it("reads host memory over REST and warns when the model needs more than the host has", async () => {
    await render([HEAVY_MLX_MODEL]);
    expect(apiFetch).toHaveBeenCalledWith("/api/v1/host-capabilities", expect.anything());
    // 64 GB required vs 16 GB host → the insufficient-memory warning is shown, proving
    // the REST signal drives gating just like the desktop Tauri probe.
    expect(container.textContent).toContain("needs ≥ 64 GB");
    expect(container.textContent).toContain("Needs ≥ 64 GB unified memory");
    expect(container.textContent).toContain("~16 GB");
  });
});

// sc-8509 (epic 8506): the Models page renders a per-tier download panel for a quant-matrix model,
// with a RAM-based suggested default and multi-tier install. These tests drive the host memory over
// the REST host-capabilities signal (same seam as the gating tests above) so the suggestion is
// deterministic.
describe("ModelManagerScreen quant-tier download panel (sc-8509)", () => {
  let container;
  let root;
  let apiFetch;
  let createModelDownloadJob;
  let deleteModelVariant;
  let hostMemoryGb;
  let hostPlatform;
  let ModelManagerScreen;
  let AppContext;

  const GB = 1024 * 1024 * 1024;

  // A quant-matrix model in the sc-8508 /models shape: hasVariantMatrix + a per-tier variants[]
  // carrying variant / installState / downloadSizeBytes / footprint. Tiers are sized so the RAM
  // suggestion lands on q4 at 32 GB (budget 28.8 GB: q4 estimated peak 18 GB fits; q8/bf16 overflow)
  // and on bf16 at 512 GB (budget 460.8 GB: bf16 estimated peak 38 GB fits).
  function matrixModel({ installed = [], pending = [], notDeletable = [] } = {}) {
    // diskGb (on-disk footprint, req #1 — this is what the row must render) is deliberately distinct
    // from downloadGb (compressed download) so the assertions prove the displayed size comes from
    // footprint.diskSizeBytes, not downloadSizeBytes. The RAM suggestion keys off diskGb.
    const tiers = [
      { variant: "q4", diskGb: 4, downloadGb: 3 }, // est 18 GB
      { variant: "q8", diskGb: 18, downloadGb: 15 }, // est 32 GB > 28.8 → excluded at 32 GB
      { variant: "bf16", diskGb: 24, downloadGb: 20 }, // est 38 GB > 28.8 → excluded at 32 GB
    ];
    return {
      id: "z_image_turbo",
      name: "Z-Image-Turbo",
      type: "image",
      family: "z-image",
      downloadable: true,
      installState: installed.length ? "installed" : "missing",
      hasVariantMatrix: true,
      variants: tiers.map((tier) => ({
        variant: tier.variant,
        // sc-24112: `pending` is the API's third install state for a declared-but-unpublished
        // tier, and `tierDeletable: false` is how it reports a tier the per-tier delete cannot
        // reclaim on its own (a whole-repo row with no `files` scope).
        installState: pending.includes(tier.variant)
          ? "pending"
          : installed.includes(tier.variant)
            ? "installed"
            : "missing",
        cacheState: installed.includes(tier.variant) ? "complete" : "missing",
        pendingArtifact: pending.includes(tier.variant),
        tierDeletable:
          !pending.includes(tier.variant) && !notDeletable.includes(tier.variant),
        downloadSizeBytes: tier.downloadGb * GB,
        footprint: { diskSizeBytes: tier.diskGb * GB, residentMemoryBytes: null, peakMemoryBytes: null },
      })),
      // What the API serves for these footprints (SW-7032): each MLX tier's estimated peak (disk +
      // the 14 GiB transient) over the 0.9 unified budget; no Candle evidence, so no Candle bound.
      memoryGuidance: servedGuidance({
        mlx: { bf16: (24 + 14) / 0.9, q8: (18 + 14) / 0.9, q4: (4 + 14) / 0.9 },
        candle: { bf16: null, q8: null, q4: null },
      }),
      ui: { description: "Matrix model." },
    };
  }

  // A plain single-variant model — its download UX must be unchanged (single Download button, no
  // tier panel).
  const SINGLE_MODEL = {
    id: "real_esrgan",
    name: "Real-ESRGAN",
    type: "utility",
    family: "real-esrgan",
    downloadable: true,
    installState: "missing",
    hasVariantMatrix: false,
    variants: [{ variant: "default", installState: "missing" }],
    downloadSizeLabel: "64 MB",
    ui: { description: "Single-variant model." },
  };

  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    delete window.__TAURI__;
    hostMemoryGb = 32;
    hostPlatform = "macos";
    createModelDownloadJob = vi.fn(async () => ({ id: "job", payload: {} }));
    deleteModelVariant = vi.fn(async () => ({ reclaimedBytes: 1, reclaimedLabel: "18.0 GB" }));
    apiFetch = vi.fn(async (path) => {
      if (path === "/api/v1/host-capabilities") {
        return {
          platform: hostPlatform,
          memoryKind: hostPlatform === "macos" ? "unified" : "dedicated",
          memoryGb: hostMemoryGb,
        };
      }
      return [];
    });
    vi.resetModules();
    vi.doMock("../api.js", () => ({
      apiFetch,
      isAbortError: () => false,
      API_BASE_URL: "",
      eventUrl: () => "",
    }));
    ({ AppContext } = await import("../context/AppContext.js"));
    ({ ModelManagerScreen } = await import("./ModelManagerScreen.jsx"));
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.doUnmock("../api.js");
    vi.restoreAllMocks();
  });

  async function render(models) {
    const value = {
      activeProject: null,
      jobs: [],
      loras: [],
      models,
      macCapabilities: { macGatingActive: hostPlatform === "macos" },
      presets: [],
      jobAction: () => {},
      setActiveView: () => {},
      deleteLora: () => {},
      deleteModel: () => {},
      deleteModelVariant,
      createModelDownloadJob,
      createModelConvertJob: () => {},
      createLoraImportJob: () => {},
      createModelImportJob: () => {},
    };
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ModelManagerScreen />
        </AppContext.Provider>,
      );
    });
    // Flush the host-capabilities effect promise so the memory signal resolves.
    await act(async () => {});
  }

  function tierRows() {
    return [...container.querySelectorAll(".model-tier-row")];
  }

  // CI_IMPACT: two catalog-only DOM states, above/below the same measured budget; no compute.
  it.each([[8, true], [5.3, false]])("shows SDXL Q4 optimized fit honestly on a %s GiB host", async (memory, fits) => {
    hostPlatform = "windows";
    hostMemoryGb = memory;
    await render([{ ...matrixModel(), id: "sdxl", name: "SDXL",
      candle: { measured: false, minMemoryGb: 12, vramGbByTier: { q4: 12, q8: 16, bf16: 24 } },
      memoryGuidance: servedCatalogFacts("sdxl").memoryGuidance,
    }]);
    const q4 = tierRows().find((row) => row.querySelector(".model-tier-label").textContent.includes("Q4"));
    expect(q4.textContent).toContain("Q4 optimized ~5.4 GiB");
    expect(q4.textContent.includes("can fit with optimizations")).toBe(fits);
    expect(Boolean(q4.querySelector(".model-tier-memory-warning"))).toBe(!fits);
    expect(q4.querySelector('[title*="Measured CUDA peaks"]').title).toContain("resident 9.32 GiB");
  });

  it("uses Candle tier evidence for a dedicated-VRAM host", async () => {
    hostPlatform = "windows";
    hostMemoryGb = 12;
    const model = {
      ...matrixModel(),
      candle: { vramGbByTier: { q4: 6, q8: 10, bf16: 20 } },
      // Each served Candle bound is the tier's peak plus the 2 GB allocator slack.
      memoryGuidance: servedGuidance({
        mlx: { bf16: (24 + 14) / 0.9, q8: (18 + 14) / 0.9, q4: (4 + 14) / 0.9 },
        candle: { bf16: 22, q8: 12, q4: 8 },
      }),
    };
    await render([model]);
    const suggested = tierRows().find((row) =>
      row.querySelector(".model-tier-suggested-badge"),
    );
    expect(suggested?.textContent).toContain("Q8");
  });

  it("renders a per-tier panel with each tier's size + install state for a matrix model", async () => {
    await render([matrixModel({ installed: ["q8"] })]);
    const rows = tierRows();
    // Three declared quant tiers, highest-fidelity first (bf16, q8, q4).
    expect(rows.length).toBe(3);
    const labels = rows.map((row) => row.querySelector(".model-tier-label").textContent);
    expect(labels[0]).toContain("bf16");
    expect(labels[2]).toContain("Q4");
    // Sizes render the ON-DISK footprint (req #1: footprint.diskSizeBytes), not the smaller
    // compressed downloadSizeBytes. bf16 disk = 24 GiB (download 20 GiB), q4 disk = 4 GiB (download 3 GiB).
    expect(container.textContent).toContain("24.0 GiB");
    expect(container.textContent).toContain("4.0 GiB");
    expect(container.textContent).not.toContain("20.0 GiB");
    expect(container.textContent).not.toContain("3.0 GiB");
    // The installed tier reports installed; the others report not installed.
    const q8Row = rows.find((row) => row.querySelector(".model-tier-label").textContent.includes("Q8"));
    expect(q8Row.querySelector(".status-badge").textContent).toBe("installed");
  });

  it("keeps every complete SCAIL-2 package tier visible and installed in Model Manager", async () => {
    const scail = {
      ...matrixModel({ installed: ["q4", "q8", "bf16"] }),
      id: "scail2_14b",
      name: "SCAIL-2",
      type: "video",
      family: "scail2",
    };
    await render([scail]);
    await selectTab(container, "Video Models");

    const rows = tierRows();
    expect(rows.map((row) => row.querySelector(".model-tier-label").textContent)).toEqual([
      expect.stringContaining("bf16"),
      expect.stringContaining("Q8"),
      expect.stringContaining("Q4"),
    ]);
    expect(rows.map((row) => row.querySelector(".status-badge").textContent)).toEqual([
      "installed",
      "installed",
      "installed",
    ]);
  });

  // sc-12279 (issue #850): a TORN tier — some of its files cached, some not — used to render as "not
  // installed", indistinguishable from one that was never downloaded. It will fail at load, and the
  // model-level Fix button is suppressed whenever a complete sibling tier exists (sc-9907), so this row
  // is the only place the user can be told. It must say "incomplete" and stay selectable for repair.
  it("marks a torn tier incomplete rather than not installed, and keeps it selectable to repair", async () => {
    const model = matrixModel({ installed: ["bf16"] });
    const q8 = model.variants.find((variant) => variant.variant === "q8");
    q8.cacheState = "incomplete";
    q8.missingRequiredFiles = ["q8/tokenizer/*"];
    await render([model]);
    const rows = tierRows();
    const q8Row = rows.find((row) => row.querySelector(".model-tier-label").textContent.includes("Q8"));
    expect(q8Row.querySelector(".status-badge").textContent).toBe("incomplete");
    expect(q8Row.querySelector(".status-badge").title).toContain("q8/tokenizer/*");
    // Still repairable: the checkbox is enabled, so the user can re-select the tier and download it.
    expect(q8Row.querySelector("input[type=checkbox]").disabled).toBe(false);
    // The complete sibling and the absent tier keep their existing wording.
    const bf16Row = rows.find((row) => row.querySelector(".model-tier-label").textContent.includes("bf16"));
    expect(bf16Row.querySelector(".status-badge").textContent).toBe("installed");
    const q4Row = rows.find((row) => row.querySelector(".model-tier-label").textContent.includes("Q4"));
    expect(q4Row.querySelector(".status-badge").textContent).toBe("not installed");
  });

  it("highlights q4 as the suggested tier on a 32 GB host", async () => {
    hostMemoryGb = 32;
    await render([matrixModel()]);
    const suggested = container.querySelector(".model-tier-row.suggested");
    expect(suggested).toBeTruthy();
    expect(suggested.querySelector(".model-tier-label").textContent).toContain("Q4");
    expect(suggested.textContent).toContain("Suggested");
  });

  it("highlights bf16 as the suggested tier on a 512 GB Studio", async () => {
    hostMemoryGb = 512;
    await render([matrixModel()]);
    const suggested = container.querySelector(".model-tier-row.suggested");
    expect(suggested.querySelector(".model-tier-label").textContent).toContain("bf16");
  });

  it("preselects the suggested tier and installs it with the right variant", async () => {
    hostMemoryGb = 32; // → q4 suggested + preselected
    await render([matrixModel()]);
    const downloadButton = [...container.querySelectorAll(".model-tier-actions button")][0];
    expect(downloadButton.disabled).toBe(false);
    expect(downloadButton.textContent).toContain("Q4");
    await click(downloadButton);
    expect(createModelDownloadJob).toHaveBeenCalledTimes(1);
    expect(createModelDownloadJob).toHaveBeenCalledWith(
      expect.objectContaining({ id: "z_image_turbo" }),
      { variant: "q4" },
    );
  });

  it("installs multiple selected tiers, one job per tier with the correct variant (A/B)", async () => {
    hostMemoryGb = 512; // bf16 suggested + preselected
    await render([matrixModel()]);
    // Also select q4 → two selected tiers.
    const q4Checkbox = tierRows()
      .find((row) => row.querySelector(".model-tier-label").textContent.includes("Q4"))
      .querySelector("input");
    await click(q4Checkbox);
    const downloadButton = [...container.querySelectorAll(".model-tier-actions button")][0];
    expect(downloadButton.textContent).toContain("2 tiers");
    await click(downloadButton);
    expect(createModelDownloadJob).toHaveBeenCalledTimes(2);
    const variants = createModelDownloadJob.mock.calls.map((call) => call[1].variant).sort();
    expect(variants).toEqual(["bf16", "q4"]);
  });

  it("keeps every tier installable regardless of RAM (never withhold)", async () => {
    hostMemoryGb = 8; // tiny host — nothing "fits", but every uninstalled tier stays selectable
    await render([matrixModel()]);
    const checkboxes = tierRows().map((row) => row.querySelector("input"));
    // No tier is installed → all three checkboxes are enabled.
    expect(checkboxes.every((box) => box.disabled === false)).toBe(true);
    // Select bf16 (the heaviest) and confirm it can still be queued despite not fitting.
    const bf16Row = tierRows().find((row) => row.querySelector(".model-tier-label").textContent.includes("bf16"));
    await click(bf16Row.querySelector("input"));
    const downloadButton = [...container.querySelectorAll(".model-tier-actions button")][0];
    await click(downloadButton);
    const variants = createModelDownloadJob.mock.calls.map((call) => call[1].variant);
    expect(variants).toContain("bf16");
  });

  // sc-12024: an installed tier gets a Delete control that reclaims only that tier's disk; a
  // not-installed tier has none. Clicking it (after the confirm) calls deleteModelVariant with the
  // tier key, so the backend removes just that tier's files/blobs and leaves the rest installed.
  it("shows a per-tier delete on installed tiers only, and deletes that tier", async () => {
    appConfirmMock.mockReset();
    appConfirmMock.mockResolvedValue(true);
    await render([matrixModel({ installed: ["q8"] })]);
    const rowFor = (label) =>
      tierRows().find((row) => row.querySelector(".model-tier-label").textContent.includes(label));
    // Only the installed q8 tier exposes a delete control.
    expect(rowFor("Q8").querySelector(".model-tier-delete")).toBeTruthy();
    expect(rowFor("Q4").querySelector(".model-tier-delete")).toBeNull();
    expect(rowFor("bf16").querySelector(".model-tier-delete")).toBeNull();
    await click(rowFor("Q8").querySelector(".model-tier-delete"));
    await flushConfirm();
    // sc-12068: the per-tier delete confirms through the desktop-safe appConfirm dialog.
    expect(appConfirmMock).toHaveBeenCalledWith(expect.objectContaining({ tone: "danger" }));
    expect(deleteModelVariant).toHaveBeenCalledTimes(1);
    expect(deleteModelVariant).toHaveBeenCalledWith(
      expect.objectContaining({ id: "z_image_turbo" }),
      "q8",
    );
  });

  // sc-24112: a DECLARED-but-unpublished tier (`pendingArtifact`). The catalog advertises it so the
  // tier axis is real before the bytes exist — the memory ladder, the fit gates and this panel are
  // all built against it — but its artifact is not on the Hub yet and its revision is the null-SHA
  // placeholder. The API refuses the download with the reason, so the row must NOT offer a
  // checkbox that would queue a fetch that cannot resolve; it says why instead.
  it("offers no download for a tier whose artifact is not published yet", async () => {
    await render([
      matrixModel({
        installed: ["bf16"],
        pending: ["q4", "q8"],
      }),
    ]);
    const rowFor = (label) =>
      tierRows().find((row) => row.querySelector(".model-tier-label").textContent.includes(label));
    for (const label of ["Q4", "Q8"]) {
      const row = rowFor(label);
      expect(row.querySelector("input").disabled).toBe(true);
      expect(row.querySelector(".status-badge").textContent).toBe("not published yet");
      // …and nothing to reclaim, because nothing was ever fetched.
      expect(row.querySelector(".model-tier-delete")).toBeNull();
    }
    // The published tier is unaffected: still listed, still selectable-as-installed.
    expect(rowFor("bf16").querySelector(".status-badge").textContent).toBe("installed");
  });

  // sc-22999 / sc-23000: a locally DERIVED tier (YuE2 q8 / q4, `derivationPending`) IS installable —
  // its download fetches the original and the worker derives the tier — so, unlike an unpublished
  // artifact, its row stays selectable and its download is queued for exactly that tier.
  it("offers a derivation-pending tier for install, labelled as derived here", async () => {
    const base = matrixModel({ installed: ["bf16"] });
    const model = {
      ...base,
      variants: base.variants.map((variant) =>
        variant.variant === "bf16"
          ? variant
          : { ...variant, installState: "derivationPending", derivationPending: true },
      ),
    };
    await render([model]);
    const q4 = tierRows().find((row) => row.querySelector(".model-tier-label").textContent.includes("Q4"));
    expect(q4.querySelector(".status-badge").textContent).toBe("derived on this machine");
    const box = q4.querySelector("input");
    expect(box.disabled).toBe(false);
    if (!box.checked) {
      await click(box);
    }
    const download = [...container.querySelectorAll("button")].find((button) =>
      button.textContent.startsWith("Download Q4"),
    );
    expect(download?.disabled).toBe(false);
    await click(download);
    expect(createModelDownloadJob).toHaveBeenCalledWith(expect.objectContaining({ id: "z_image_turbo" }), { variant: "q4" });
  });

  // sc-24112: the per-tier delete is offered only for a tier the API can actually reclaim ALONE.
  // A whole-repo tier (`files: []` — `qwen_image_2_1`'s bf16 IS the upstream snapshot) is the model
  // rather than a slice of it, and `DELETE /models/:id/variants/:variant` refuses it with "delete
  // the whole model instead". Before this story every variant row carried a file glob and the API's
  // own comment assumed it always would, so the button was offered unconditionally on an installed
  // tier — which would now render a Delete that always errors.
  it("hides the per-tier delete on an installed tier the API cannot reclaim alone", async () => {
    await render([
      matrixModel({ installed: ["bf16", "q8"], notDeletable: ["bf16"] }),
    ]);
    const rowFor = (label) =>
      tierRows().find((row) => row.querySelector(".model-tier-label").textContent.includes(label));
    expect(rowFor("bf16").querySelector(".status-badge").textContent).toBe("installed");
    expect(rowFor("bf16").querySelector(".model-tier-delete")).toBeNull();
    // A scoped sibling still reclaims normally, so this is a per-row fact and not the control
    // being switched off.
    expect(rowFor("Q8").querySelector(".model-tier-delete")).toBeTruthy();
  });

  // sc-12025: convert-at-install models (mlxTiers, e.g. Anima) render no download panel, so they get
  // a compact installed-tiers list with per-tier delete instead — reusing the same deleteModelVariant.
  it("shows an installed-tiers delete list for a convert-at-install (mlxTiers) model", async () => {
    appConfirmMock.mockReset();
    appConfirmMock.mockResolvedValue(true);
    const convertModel = {
      id: "anima_base",
      name: "Anima",
      type: "image",
      family: "anima",
      downloadable: true,
      installState: "installed",
      hasVariantMatrix: false,
      mlxTiers: ["bf16", "q8", "q4"],
      mlxConvertedPath: "/data/models/mlx/anima_base",
      variants: [{ variant: "default", installState: "installed" }],
      ui: { description: "Convert-at-install model." },
    };
    await render([convertModel]);
    // One row per installed convert tier (fidelity order), each with a delete control.
    const rows = tierRows();
    const labels = rows.map((row) => row.querySelector(".model-tier-label").textContent);
    expect(labels).toHaveLength(3);
    expect(labels[0]).toContain("bf16");
    expect(labels[1]).toContain("Q8");
    expect(labels[2]).toContain("Q4");
    const q4Row = rows.find((row) => row.querySelector(".model-tier-label").textContent.includes("Q4"));
    await click(q4Row.querySelector(".model-tier-delete"));
    await flushConfirm();
    expect(appConfirmMock).toHaveBeenCalledWith(expect.objectContaining({ tone: "danger" }));
    expect(deleteModelVariant).toHaveBeenCalledWith(
      expect.objectContaining({ id: "anima_base" }),
      "q4",
    );
  });

  it("leaves a single-variant model's download UX unchanged (no tier panel)", async () => {
    await render([SINGLE_MODEL]);
    await selectTab(container, "Utility Models"); // SINGLE_MODEL is a utility model
    expect(container.querySelector(".model-tier-panel")).toBeNull();
    const downloadButton = [...container.querySelectorAll(".model-card-footer-actions button")].find((button) =>
      button.textContent.startsWith("Download"),
    );
    expect(downloadButton).toBeTruthy();
    await click(downloadButton);
    // Single-variant download sends NO variant option (back-compat).
    expect(createModelDownloadJob).toHaveBeenCalledWith(expect.objectContaining({ id: "real_esrgan" }));
    const secondArg = createModelDownloadJob.mock.calls[0][1];
    expect(secondArg).toBeUndefined();
  });
});

// epic 10285: a convert-at-install model whose source checkpoint has been bumped surfaces an
// "Update" affordance that re-downloads the new source (the effect then chains the re-convert).
describe("ModelManagerScreen convert-at-install Update button", () => {
  let container;
  let root;
  let createModelDownloadJob;
  let createModelConvertJob;
  let ModelManagerScreen;
  let AppContext;

  const convertModel = (overrides) => ({
    id: "ltx_2_3_eros",
    name: "LTX-2.3 10Eros",
    type: "video",
    family: "ltx-video",
    installState: "installed",
    mlxInstallState: "installed",
    mlxConversionState: "converted",
    downloadable: true,
    ui: { description: "Convert-at-install video model." },
    ...overrides,
  });

  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    createModelDownloadJob = vi.fn(async () => ({ id: "dl-job-1" }));
    createModelConvertJob = vi.fn(async () => ({ id: "cv-job-1" }));
    window.__TAURI__ = {
      core: { invoke: vi.fn(async () => ({ platform: "windows", devices: [] })) },
    };
    vi.resetModules();
    ({ AppContext } = await import("../context/AppContext.js"));
    ({ ModelManagerScreen } = await import("./ModelManagerScreen.jsx"));
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    delete window.__TAURI__;
    vi.restoreAllMocks();
  });

  async function render(models, jobs = []) {
    const value = {
      activeProject: null,
      jobs,
      loras: [],
      models,
      presets: [],
      jobAction: () => {},
      setActiveView: vi.fn(),
      deleteLora: () => {},
      deleteModel: () => {},
      createModelDownloadJob,
      createModelConvertJob,
      createLoraImportJob: () => {},
      createModelImportJob: () => {},
    };
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ModelManagerScreen />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  const mlxButtons = () => [...container.querySelectorAll(".mlx-status button")];

  it("shows an Update button when updateAvailable, and clicking it re-downloads the source", async () => {
    await render([convertModel({ updateAvailable: true })]);
    await selectTab(container, "Video Models"); // convertModel is a video model
    const updateButton = mlxButtons().find((button) => button.textContent === "Update");
    expect(updateButton).toBeTruthy();
    // The stale converted state does NOT also render the disabled "Converted" button.
    expect(mlxButtons().some((button) => button.textContent === "Converted")).toBe(false);
    await click(updateButton);
    expect(createModelDownloadJob).toHaveBeenCalledWith(expect.objectContaining({ id: "ltx_2_3_eros" }));
  });

  it("shows the normal converted state (no Update button) when up to date", async () => {
    await render([convertModel({ updateAvailable: false })]);
    await selectTab(container, "Video Models"); // convertModel is a video model
    expect(mlxButtons().some((button) => button.textContent === "Update")).toBe(false);
    expect(mlxButtons().some((button) => button.textContent === "Converted")).toBe(true);
    expect(createModelDownloadJob).not.toHaveBeenCalled();
  });

  // sc-20529: the conversion block is no longer macOS-only. `apply_mac_and_mlx_fields` emits
  // `mlxConversionState` on Windows/Linux for a convert-at-install model whose converter has a real
  // candle twin (`flux2_klein_9b_true_v2`), where the candle converter writes a diffusers dir for
  // CUDA — so every string this block renders must name the ACTION, not the macOS backend.
  // Mutation witness: restore any of "Convert to MLX" / "MLX ready" / "convert it to MLX" /
  // "Converted to MLX and ready." / the "MLX" badge and this goes red.
  it("keeps the conversion block's copy device-neutral", async () => {
    for (const state of ["ready", "needs_source", "needs_conversion", "converted"]) {
      await render([convertModel({ mlxConversionState: state, updateAvailable: false })]);
      await selectTab(container, "Video Models"); // convertModel is a video model
      const block = container.querySelector(".mlx-status");
      expect(block, `${state}: the conversion block must render`).toBeTruthy();
      expect(
        block.textContent.includes("MLX"),
        `${state}: conversion copy must not name MLX — this block renders on Windows/Linux too (got ${JSON.stringify(block.textContent)})`,
      ).toBe(false);
    }
  });

  // sc-24216: a marked conversion that fails the engine's pin contract arrives as needs_conversion
  // + `mlxConversionProblem`. The card must say the files are damaged, keep the engine's reason
  // behind a collapsed Details, and offer "Convert again" — which queues the convert.
  it("surfaces a damaged conversion with its reason and a Convert again action", async () => {
    await render([
      convertModel({
        installState: "missing",
        mlxInstallState: "missing",
        mlxConversionState: "needs_conversion",
        mlxConversionProblem: "unsupported: supra2: bundle file denoiser.safetensors does not match its manifest",
        updateAvailable: false,
      }),
    ]);
    await selectTab(container, "Video Models");
    const block = container.querySelector(".mlx-status");
    expect(block.textContent).toContain("converted files are damaged or incomplete");
    const details = block.querySelector("details.model-conversion-problem");
    expect(details).toBeTruthy();
    expect(details.open).toBe(false);
    expect(details.textContent).toContain("does not match its manifest");
    const convert = mlxButtons().find((button) => button.textContent === "Convert again");
    expect(convert).toBeTruthy();
    expect(convert.disabled).toBe(false);
    await click(convert);
    expect(createModelConvertJob).toHaveBeenCalled();
  });

  // sc-24216: "Retry Conversion" is never offered without the reason the last conversion failed.
  it("shows the failed conversion's error next to Retry Conversion", async () => {
    await render(
      [convertModel({ installState: "missing", mlxInstallState: "missing", mlxConversionState: "needs_conversion", updateAvailable: false })],
      [
        {
          id: "cv-failed",
          type: "model_convert",
          status: "failed",
          payload: { modelId: "ltx_2_3_eros" },
          error: "Flan-T5-Base text encoder failed verification: sha256 mismatch",
          createdAt: "2026-10-20T00:00:00Z",
        },
      ],
    );
    await selectTab(container, "Video Models");
    const block = container.querySelector(".mlx-status");
    expect(block.textContent).toContain("Conversion failed: Flan-T5-Base text encoder failed verification");
    expect(mlxButtons().some((button) => button.textContent === "Retry Conversion")).toBe(true);
  });

  it("shows and runs the update action for a usable stale non-converted model", async () => {
    await render([
      convertModel({
        id: "stale_image",
        type: "image",
        updateAvailable: true,
        mlxConversionState: undefined,
        mlxInstallState: undefined,
        mlx: undefined,
      }),
    ]);
    await selectTab(container, "Image Models");
    const card = [...container.querySelectorAll(".model-card")].find((item) =>
      item.textContent.includes("LTX-2.3 10Eros"),
    );
    expect(card?.textContent).toContain("update available");
    expect(card?.textContent).toContain("installed version remains usable");
    const updateButton = [...card.querySelectorAll("button")].find((button) => button.textContent === "Update");
    await click(updateButton);
    expect(createModelDownloadJob).toHaveBeenCalledWith(expect.objectContaining({ id: "stale_image" }));
  });
});

// sc-12068: the whole-model and whole-LoRA delete buttons confirm through the desktop-safe
// appConfirm dialog (danger tone) before invoking the delete action, so a misclick can't
// silently remove installed weights and the guard actually renders on the Tauri desktop.
describe("ModelManagerScreen model & LoRA delete confirms (sc-12068)", () => {
  let container;
  let root;
  let deleteModel;
  let deleteLora;
  let ModelManagerScreen;
  let AppContext;

  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.__TAURI__ = { core: { invoke: vi.fn(async () => null) } };
    deleteModel = vi.fn(async () => ({ removedManifestEntry: true }));
    deleteLora = vi.fn(async () => ({ removedManifestEntry: true }));
    vi.resetModules();
    ({ AppContext } = await import("../context/AppContext.js"));
    ({ ModelManagerScreen } = await import("./ModelManagerScreen.jsx"));
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    delete window.__TAURI__;
    vi.restoreAllMocks();
  });

  async function render({ models = [], loras = [] } = {}) {
    const value = {
      activeProject: null,
      jobs: [],
      loras,
      models,
      presets: [],
      workersById: new Map(),
      visibleWorkers: [],
      jobAction: () => {},
      setActiveView: () => {},
      deleteLora,
      deleteModel,
      createModelDownloadJob: () => {},
      createLoraDownloadJob: () => {},
      createModelConvertJob: () => {},
      createLoraImportJob: () => {},
      createModelImportJob: () => {},
    };
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ModelManagerScreen />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  const installedModel = {
    id: "z_image_turbo",
    name: "Z-Image-Turbo",
    type: "image",
    family: "z-image",
    catalogScope: "builtin",
    capabilities: ["text_to_image"],
    installState: "installed",
    removable: true,
  };

  const modelDeleteButton = () =>
    [...container.querySelectorAll(".model-card .danger-action")].find((button) => button.textContent === "Delete");

  it("renders complete and partial cleanup tombstones as delete-only cards", async () => {
    for (const [installState, cacheState] of [
      ["installed", "complete"],
      ["missing", "incomplete"],
    ]) {
      await render({
        models: [{
          id: "ltx_2_3_eros",
          name: "LTX-2.3 10Eros",
          type: "video",
          family: "ltx-video",
          installState,
          cacheState,
          platformCleanupOnly: true,
          downloadable: false,
          removable: true,
        }],
      });
      await selectTab(container, "Video Models");
      const card = container.querySelector(".model-card");
      expect(card?.textContent).toContain("no longer available on this platform");
      expect(modelDeleteButton()).toBeTruthy();
      expect([...card.querySelectorAll("button")].map((button) => button.textContent)).toEqual(["Delete"]);
    }
  });

  it("shows a retired user checkpoint with only its cleanup action", async () => {
    await render({
      models: [{
        id: "customer_mage_checkpoint",
        name: "Customer Mage Checkpoint",
        type: "image",
        family: "mage-flow",
        installState: "installed",
        cacheState: "complete",
        platformCleanupOnly: true,
        retiredCleanupOnly: true,
        usable: false,
        downloadable: false,
        removable: true,
      }],
    });
    await selectTab(container, "Image Models");
    const card = container.querySelector(".model-card");
    expect(card?.textContent).toContain("This model is retired.");
    expect([...card.querySelectorAll("button")].map((button) => button.textContent)).toEqual(["Delete"]);
  });

  it("confirms a model delete via appConfirm (danger) and removes it when accepted", async () => {
    appConfirmMock.mockReset();
    appConfirmMock.mockResolvedValue(true);
    await render({ models: [installedModel] });

    const button = modelDeleteButton();
    expect(button).toBeTruthy();
    await click(button);
    await flushConfirm();

    expect(appConfirmMock).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Delete model?",
        tone: "danger",
        message: expect.stringContaining(
          "Deleting removes a user overlay or SceneWorks-owned local files when present",
        ),
      }),
    );
    expect(deleteModel).toHaveBeenCalledWith(expect.objectContaining({ id: "z_image_turbo" }));
  });

  it("does not delete a model when the confirm is declined", async () => {
    appConfirmMock.mockReset();
    appConfirmMock.mockResolvedValue(false);
    await render({ models: [installedModel] });

    await click(modelDeleteButton());
    await flushConfirm();

    expect(appConfirmMock).toHaveBeenCalledTimes(1);
    expect(deleteModel).not.toHaveBeenCalled();
  });

  it("confirms a LoRA delete via appConfirm (danger) and removes it when accepted", async () => {
    appConfirmMock.mockReset();
    appConfirmMock.mockResolvedValue(true);
    await render({
      loras: [{ id: "my_lora", name: "My LoRA", scope: "global", family: "flux", removable: true }],
    });
    await selectTab(container, "LoRAs");

    const button = [...container.querySelectorAll(".lora-row-actions .danger-action")].find(
      (candidate) => candidate.textContent === "Delete",
    );
    expect(button).toBeTruthy();
    await click(button);
    await flushConfirm();

    expect(appConfirmMock).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Delete LoRA?", tone: "danger" }),
    );
    expect(deleteLora).toHaveBeenCalledWith(expect.objectContaining({ id: "my_lora" }));
  });
});

// sc-13406 (epic 13400 B1): the Models library gains an Audio Models tab alongside
// Image / Video / Utility. Audio-type cards render the shared install/convert/tier UX
// (the card renderer is type-agnostic) plus audio-specific capability chips derived from
// the manifest `audio` sub-block — voice count, languages, edit modes, multi-speaker —
// with a chip shown ONLY when its underlying field is present (capability-driven).
describe("ModelManagerScreen Audio Models tab + capability chips (sc-13406)", () => {
  let container;
  let root;
  let ModelManagerScreen;
  let AppContext;

  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.__TAURI__ = { core: { invoke: vi.fn(async () => null) } };
    vi.resetModules();
    ({ AppContext } = await import("../context/AppContext.js"));
    ({ ModelManagerScreen } = await import("./ModelManagerScreen.jsx"));
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    delete window.__TAURI__;
    vi.restoreAllMocks();
  });

  async function render(models) {
    const value = {
      activeProject: null,
      jobs: [],
      loras: [],
      models,
      presets: [],
      workersById: new Map(),
      visibleWorkers: [],
      jobAction: () => {},
      setActiveView: () => {},
      deleteLora: () => {},
      deleteModel: () => {},
      createModelDownloadJob: () => {},
      createLoraDownloadJob: () => {},
      createModelConvertJob: () => {},
      createLoraImportJob: () => {},
      createModelImportJob: () => {},
    };
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ModelManagerScreen />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  // Fixtures mirror the seeded `type:"audio"` catalog entries' `audio` sub-block shape.
  // Kokoro (speech): a voice bank + two languages, no edit modes, single-speaker.
  const KOKORO = {
    id: "kokoro_82m",
    name: "Kokoro 82M (Speech)",
    type: "audio",
    family: "kokoro",
    installState: "missing",
    recommended: true,
    audio: {
      voices: [
        { id: "af_alloy", label: "Alloy", language: "en-US" },
        { id: "af_aoede", label: "Aoede", language: "en-US" },
        { id: "bf_alice", label: "Alice", language: "en-GB" },
      ],
      languages: ["en-US", "en-GB"],
      sampleRates: [24000],
      maxDurationSecs: 30,
      supportsMultiSpeaker: false,
    },
    ui: { description: "Recommended speech model." },
  };

  // ACE-Step (music): edit modes + many languages, NO voice bank.
  const ACE_STEP = {
    id: "ace_step_v15_turbo",
    name: "ACE-Step v1.5 XL Turbo (Music)",
    type: "audio",
    family: "ace-step",
    installState: "missing",
    audio: {
      languages: ["en", "zh", "ja", "ko", "fr", "de", "es", "it", "pt", "ru"],
      sampleRates: [48000],
      maxDurationSecs: 600,
      editModes: ["inpaint", "repaint", "extend"],
      conditioning: ["AudioEdit"],
      supportsMultiSpeaker: false,
    },
    ui: { description: "Text-to-music model with audio editing." },
  };

  // OpenVoice V2 (voice clone): a conditioning-only model. It takes a reference audio
  // clip and exposes NONE of the chip-bearing fields — no voice bank, no languages, no
  // edit modes, no multi-speaker flag. This mirrors the real zero-chip seeded shape
  // (OpenVoice V2 / Chatterbox-VE), which carries only `conditioning`.
  const OPENVOICE = {
    id: "openvoice_v2",
    name: "OpenVoice V2 (Voice Clone)",
    type: "audio",
    family: "openvoice",
    installState: "missing",
    audio: {
      sampleRates: [24000],
      maxDurationSecs: 30,
      conditioning: ["ReferenceAudio"],
    },
    ui: { description: "Voice-clone model conditioned on a reference clip." },
  };

  const IMAGE_MODEL = {
    id: "z_image_turbo",
    name: "Z-Image-Turbo",
    type: "image",
    family: "z-image",
    capabilities: ["text_to_image"],
    installState: "missing",
  };

  function cardFor(name) {
    return [...container.querySelectorAll(".model-card")].find((card) => card.textContent.includes(name));
  }
  function audioChipsFor(name) {
    return [...(cardFor(name)?.querySelectorAll(".model-audio-capabilities .chip") ?? [])].map((chip) =>
      chip.textContent,
    );
  }

  it("registers an Audio Models tab with a per-type count that lists only audio models", async () => {
    await render([IMAGE_MODEL, KOKORO, ACE_STEP, OPENVOICE]);
    const tabLabels = [...container.querySelectorAll('[role="tab"]')].map((tab) => tab.textContent);
    // Fixed order: Image, Video, Audio, Vector, Utility, LoRAs, RefMods. Audio carries a total-of-3 badge.
    expect(tabLabels).toEqual(["Image Models1", "Video Models0", "Audio Models3", "Vector Models0", "Utility Models0", "LoRAs0", "RefMods0"]);
    // Default (Image) tab shows only the image card, not the audio ones.
    expect(container.textContent).toContain("Z-Image-Turbo");
    expect(cardFor("Kokoro 82M (Speech)")).toBeUndefined();
    // Switch to Audio → all three audio models render, and the image model does not.
    await selectTab(container, "Audio Models");
    expect(cardFor("Kokoro 82M (Speech)")).toBeTruthy();
    expect(cardFor("ACE-Step v1.5 XL Turbo (Music)")).toBeTruthy();
    expect(cardFor("OpenVoice V2 (Voice Clone)")).toBeTruthy();
    expect(cardFor("Z-Image-Turbo")).toBeUndefined();
  });

  it("surfaces the recommended audio model in the Recommended band on the Audio tab", async () => {
    await render([KOKORO, ACE_STEP]);
    await selectTab(container, "Audio Models");
    const band = container.querySelector(".models-recommended");
    expect(band).toBeTruthy();
    expect(band.textContent).toContain("Recommended");
    // Only the recommended Kokoro floats into the band; ACE-Step sits below it.
    expect(band.querySelectorAll(".model-card").length).toBe(1);
    expect(band.textContent).toContain("Kokoro 82M (Speech)");
    expect(band.querySelector(".model-card-rec-chip")).toBeTruthy();
  });

  it("derives voice-count + languages chips for a speech model, and no others", async () => {
    await render([KOKORO]);
    await selectTab(container, "Audio Models");
    const chips = audioChipsFor("Kokoro 82M (Speech)");
    // voices.length (3) → "3 voices"; languages joined → "en-US, en-GB".
    expect(chips).toContain("3 voices");
    expect(chips).toContain("en-US, en-GB");
    // Discriminating: no edit-modes chip and no multi-speaker chip (those fields absent/false).
    expect(chips.some((chip) => chip.startsWith("Edit:"))).toBe(false);
    expect(chips).not.toContain("Multi-speaker");
  });

  it("derives an edit-modes chip for a music model and shows NO voice chip", async () => {
    await render([ACE_STEP]);
    await selectTab(container, "Audio Models");
    const chips = audioChipsFor("ACE-Step v1.5 XL Turbo (Music)");
    expect(chips).toContain("Edit: inpaint, repaint, extend");
    // No voice bank → no voice-count chip (discriminating vs the speech model).
    expect(chips.some((chip) => /voice/.test(chip))).toBe(false);
    // 10 languages collapse to a single capped pill (first 4 + overflow count).
    expect(chips).toContain("en, zh, ja, ko +6");
  });

  it("shows a Multi-speaker chip only when supportsMultiSpeaker is true", async () => {
    const multi = {
      ...KOKORO,
      id: "multi_speaker_tts",
      name: "Multi Speaker TTS",
      recommended: false,
      audio: { ...KOKORO.audio, supportsMultiSpeaker: true },
    };
    await render([KOKORO, multi]);
    await selectTab(container, "Audio Models");
    // The single-speaker Kokoro fixture never shows the chip…
    expect(audioChipsFor("Kokoro 82M (Speech)")).not.toContain("Multi-speaker");
    // …while the multi-speaker model does.
    expect(audioChipsFor("Multi Speaker TTS")).toContain("Multi-speaker");
  });

  it("renders no audio capability chips for a conditioning-only model with none of the chip fields", async () => {
    await render([OPENVOICE]);
    await selectTab(container, "Audio Models");
    // OpenVoice V2 carries only `conditioning` (+ sampleRates) → no voice/language/edit/multi-speaker chips at all.
    expect(cardFor("OpenVoice V2 (Voice Clone)")).toBeTruthy();
    expect(audioChipsFor("OpenVoice V2 (Voice Clone)")).toEqual([]);
    expect(cardFor("OpenVoice V2 (Voice Clone)").querySelector(".model-audio-capabilities")).toBeNull();
  });
});

// sc-14057: the LoRA row's meta line reports what the adapter FILE declared in its
// safetensors `__metadata__` at import — network type, rank, alpha — and reports nothing it
// was not told. A great many third-party adapters declare no rank/alpha, and showing an
// inferred value (e.g. alpha defaulted to rank) would misstate the file.
describe("ModelManagerScreen LoRA declared adapter metadata (sc-14057)", () => {
  let container;
  let root;
  let ModelManagerScreen;
  let AppContext;

  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.__TAURI__ = { core: { invoke: vi.fn(async () => null) } };
    vi.resetModules();
    ({ AppContext } = await import("../context/AppContext.js"));
    ({ ModelManagerScreen } = await import("./ModelManagerScreen.jsx"));
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    delete window.__TAURI__;
    vi.restoreAllMocks();
  });

  async function render(loras) {
    const value = {
      activeProject: null,
      jobs: [],
      loras,
      models: [],
      presets: [],
      workersById: new Map(),
      visibleWorkers: [],
      jobAction: () => {},
      setActiveView: () => {},
      createModelDownloadJob: () => {},
      createLoraDownloadJob: () => {},
      createModelConvertJob: () => {},
      createLoraImportJob: () => {},
      createModelImportJob: () => {},
    };
    await act(async () => {
      root.render(
        <AppContext.Provider value={value}>
          <ModelManagerScreen />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  const metaFor = (name) =>
    [...container.querySelectorAll(".lora-row, article")]
      .find((row) => row.querySelector("strong")?.textContent === name)
      ?.querySelector("small")?.textContent ?? "";

  it("shows the declared network type, rank and alpha for a saved adapter from the retired Mage-Flow family", async () => {
    await render([
      {
        id: "mage_flow_my_style",
        name: "My Mage Style",
        scope: "global",
        family: "mage-flow",
        networkType: "lokr",
        rank: 16,
        alpha: 32,
      },
    ]);
    await selectTab(container, "LoRAs");
    const meta = metaFor("My Mage Style");
    expect(meta).toContain("mage-flow");
    expect(meta).toContain("lokr");
    expect(meta).toContain("rank 16");
    expect(meta).toContain("alpha 32");
  });

  it("omits rank/alpha entirely when the file declared none", async () => {
    await render([
      { id: "bare_lora", name: "Bare LoRA", scope: "global", family: "mage-flow" },
    ]);
    await selectTab(container, "LoRAs");
    const meta = metaFor("Bare LoRA");
    expect(meta).toContain("mage-flow");
    expect(meta).not.toContain("rank");
    expect(meta).not.toContain("alpha");
  });

  it("keeps a declared alpha of 0 (a legitimate scale-0 adapter), not treating it as absent", async () => {
    await render([
      { id: "zero_alpha", name: "Zero Alpha", scope: "global", family: "mage-flow", rank: 8, alpha: 0 },
    ]);
    await selectTab(container, "LoRAs");
    expect(metaFor("Zero Alpha")).toContain("alpha 0");
  });
});
