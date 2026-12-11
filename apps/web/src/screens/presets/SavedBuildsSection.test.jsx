import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { appConfirm } from "../../appConfirm.jsx";
import { changeField, withAppContext } from "../../main.testSupport.jsx";
import { click, mountRoot, settle, unmountRoot } from "../../testUtils/dom.js";
import { PresetManagerScreen } from "../PresetManagerScreen.jsx";
import { PromptBuilderScreen } from "../promptBuilder/PromptBuilderScreen.jsx";

// SW-7477 (E20): saved Prompt Builder builds are listed in the Preset Manager, where they are
// renamed and deleted, and the screen's search, scope and type controls apply to them.
vi.mock("../../appConfirm.jsx", () => {
  const appConfirm = vi.fn(() => Promise.resolve(true));
  return { appConfirm, useConfirm: () => appConfirm, ConfirmHost: () => null };
});

const build = (variant, picks) => ({
  version: 1,
  variant,
  selections: { "subject-age": picks },
  edits: {},
  roulette: { variantPinned: false, categoryStates: {}, pinnedOptions: {} },
});

const NAME_TAKEN = "Another saved build already has this name (letter case is ignored); choose a different name";

let root;
let container;
let builds;
let calls;

function stubServer() {
  builds = [
    { id: "hero", name: "Hero", scope: "global", updatedAt: "2026-12-01T00:00:00Z", build: build("woman", ["young-adult"]) },
    { id: "villain", name: "Villain", scope: "global", updatedAt: "2026-12-05T00:00:00Z", build: build("man", ["elderly", "x"]) },
  ];
  calls = [];
  const json = (status, payload) => new Response(JSON.stringify(payload), { status, headers: { "Content-Type": "application/json" } });
  vi.stubGlobal("fetch", vi.fn(async (url, init = {}) => {
    const { pathname } = new URL(String(url), "http://localhost");
    const method = init.method ?? "GET";
    const body = init.body ? JSON.parse(init.body) : null;
    calls.push({ method, pathname, body });
    const id = decodeURIComponent(pathname.split("/").at(-1));
    if (pathname === "/api/v1/prompt-builds" && method === "POST") {
      const entry = { id: `build_${builds.length + 1}`, name: body.name, scope: "global", updatedAt: "2026-12-09T00:00:00Z", build: body.build };
      builds = [...builds, entry];
      return json(201, entry);
    }
    if (pathname === "/api/v1/prompt-builds") return json(200, builds);
    const entry = builds.find((item) => item.id === id);
    if (method === "PATCH" && builds.some((item) => item.id !== id && item.name.toLowerCase() === body.name.trim().toLowerCase())) {
      return json(400, { detail: NAME_TAKEN });
    }
    if (method === "PATCH") {
      Object.assign(entry, body);
      return json(200, entry);
    }
    if (method === "DELETE") {
      builds = builds.filter((item) => item.id !== id);
      return json(200, { ...entry, archived: true });
    }
    return json(404, { detail: "not stubbed" });
  }));
}

const context = () => ({
  activeProject: { id: "project-1", name: "Noir" },
  imageModels: [{ id: "z_image_turbo", name: "Z-Image", type: "image", capabilities: ["text_to_image"] }],
  videoModels: [],
  loras: [],
  presets,
  createPreset: vi.fn(),
  updatePreset: vi.fn(),
  duplicatePreset: vi.fn(),
  deletePreset: vi.fn(),
  sendPresetToStudio: vi.fn(),
  setActiveView: vi.fn(),
});

const presets = [
  { id: "cinematic", name: "Cinematic Portrait", scope: "global", workflow: "text_to_image", model: "z_image_turbo" },
  { id: "noir", name: "Noir Project", scope: "project", workflow: "text_to_image", model: "z_image_turbo" },
];

beforeEach(async () => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  appConfirm.mockClear();
  appConfirm.mockResolvedValue(true);
  stubServer();
  ({ root, container } = mountRoot());
  await act(async () => {
    root.render(withAppContext(context(), <PresetManagerScreen />));
  });
  await settle();
});

afterEach(async () => {
  await unmountRoot(root, container);
  vi.unstubAllGlobals();
});

const savedSection = () => container.querySelector("section.saved-builds");
const savedNames = () => [...(savedSection()?.querySelectorAll(".preset-card strong") ?? [])].map((node) => node.textContent);
const presetNames = () => [...container.querySelectorAll("section.preset-results:not(.saved-builds) .preset-card strong")].map((node) => node.textContent);
const byLabel = (label) => container.querySelector(`button[aria-label="${label}"]`);

describe("Preset Manager saved builds (SW-7477)", () => {
  it("lists saved builds beside the presets, with the type, scope, search and sort controls applied", async () => {
    expect(savedNames()).toEqual(["Villain", "Hero"]);
    expect(savedSection().textContent).toContain("Woman · 1 pick");
    expect(savedSection().textContent).toContain("Man · 2 picks");
    expect(presetNames()).toEqual(expect.arrayContaining(["Cinematic Portrait", "Noir Project"]));

    await changeField(container.querySelector("select[aria-label='Sort presets']"), "name");
    expect(savedNames()).toEqual(["Hero", "Villain"]);

    await changeField(container.querySelector("select[aria-label='Type']"), "savedBuilds");
    expect(presetNames()).toEqual([]);
    expect(container.textContent).not.toContain("No presets match these filters.");
    expect(savedNames()).toEqual(["Hero", "Villain"]);
    // The presets header ("N presets · N global") gives way to the saved builds' own count, which
    // then carries the sort menu.
    expect(container.textContent).not.toMatch(/\d+ presets? ·/);
    expect(container.querySelector("select[aria-label='Sort presets']")).toBeNull();
    expect(savedSection().querySelector(".preset-results-count").textContent).toBe("2 saved builds");
    await changeField(savedSection().querySelector("select[aria-label='Sort saved builds']"), "updated");
    expect(savedNames()).toEqual(["Villain", "Hero"]);
    await changeField(savedSection().querySelector("select[aria-label='Sort saved builds']"), "name");

    await changeField(container.querySelector("input[type=search]"), "vill");
    expect(savedNames()).toEqual(["Villain"]);
    await changeField(container.querySelector("input[type=search]"), "");

    await changeField(container.querySelector("select[aria-label='Type']"), "general");
    expect(savedSection()).toBeNull();
    await changeField(container.querySelector("select[aria-label='Type']"), "all");
    await click([...container.querySelectorAll("button")].find((button) => button.textContent === "This project"));
    expect(savedSection()).toBeNull();
    expect(presetNames()).toEqual(["Noir Project"]);
  });

  it("renames a saved build", async () => {
    await click(byLabel("Rename Hero"));
    const input = container.querySelector('input[aria-label="New name for Hero"]');
    await changeField(input, "  Hero in denim ");
    await act(async () => {
      input.form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await settle();
    expect(calls.at(-1)).toEqual({ method: "PATCH", pathname: "/api/v1/prompt-builds/hero", body: { name: "Hero in denim" } });
    expect(savedNames()).toContain("Hero in denim");
    expect(savedSection().textContent).toContain('Renamed to "Hero in denim".');
    // The form closed: focus is back on the build's Rename button.
    expect(document.activeElement).toBe(byLabel("Rename Hero in denim"));
  });

  it("shows a refused rename in the form as an alert, and Esc returns focus to Rename", async () => {
    await click(byLabel("Rename Hero"));
    const input = container.querySelector('input[aria-label="New name for Hero"]');
    expect(document.activeElement).toBe(input);
    await changeField(input, "villain");
    await act(async () => {
      input.form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await settle();
    const alert = input.form.querySelector('[role="alert"]');
    expect(alert.textContent).toBe(NAME_TAKEN);
    expect(input.getAttribute("aria-invalid")).toBe("true");
    expect(input.getAttribute("aria-describedby")).toBe(alert.id);
    expect(savedNames()).toEqual(["Villain"]);

    await act(async () => {
      input.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    expect(container.querySelector('input[aria-label="New name for Hero"]')).toBeNull();
    expect(savedNames()).toEqual(["Villain", "Hero"]);
    expect(document.activeElement).toBe(byLabel("Rename Hero"));
  });

  it("deletes a saved build after confirming, and keeps it when the user says no", async () => {
    appConfirm.mockResolvedValueOnce(false);
    await click(byLabel("Delete Villain"));
    await settle();
    expect(calls.some((call) => call.method === "DELETE")).toBe(false);
    expect(savedNames()).toContain("Villain");

    await click(byLabel("Delete Villain"));
    await settle();
    expect(appConfirm).toHaveBeenLastCalledWith(expect.objectContaining({ title: "Delete this saved build?", tone: "danger" }));
    expect(calls.at(-1)).toMatchObject({ method: "DELETE", pathname: "/api/v1/prompt-builds/villain" });
    expect(savedNames()).toEqual(["Hero"]);
    expect(savedSection().textContent).toContain('Deleted "Villain".');
  });

  it("shows a build saved in the Prompt Builder opened over it, without remounting or fetching the list again", async () => {
    // As in App: the builder is rendered beside the current page, so the Preset Manager stays mounted.
    await unmountRoot(root, container);
    ({ root, container } = mountRoot());
    const value = context();
    let setLaunch;
    function Page() {
      const [launch, setPageLaunch] = React.useState(null);
      setLaunch = setPageLaunch;
      return withAppContext(value, (
        <>
          <PresetManagerScreen />
          {launch ? <PromptBuilderScreen launch={launch} onClose={() => setPageLaunch(null)} /> : null}
        </>
      ));
    }
    await act(async () => {
      root.render(<Page />);
    });
    await settle();
    const managerSection = savedSection();
    const listFetches = () => calls.filter((call) => call.method === "GET" && call.pathname === "/api/v1/prompt-builds").length;
    const fetchesBefore = listFetches();
    expect(savedNames()).toEqual(["Villain", "Hero"]);

    await act(async () => {
      setLaunch({ studio: "image", studioLabel: "Image Studio", shell: "advanced", onReturn: vi.fn() });
    });
    await settle();
    const builder = document.querySelector('.prompt-builder[role="dialog"]');
    await click([...builder.querySelectorAll("button")].find((button) => button.textContent.trim() === "Save build"));
    const dialog = document.querySelector(".prompt-builder-builds-dialog");
    await changeField(dialog.querySelector("input"), "Night shoot");
    await act(async () => {
      dialog.querySelector("form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await settle();
    await click([...builder.querySelectorAll("button")].find((button) => button.textContent.trim() === "Exit"));
    await settle();

    expect(document.querySelector('.prompt-builder[role="dialog"]')).toBeNull();
    expect(savedSection()).toBe(managerSection);
    expect(savedNames()).toEqual(["Night shoot", "Villain", "Hero"]);
    expect(calls.some((call) => call.method === "POST" && call.pathname === "/api/v1/prompt-builds")).toBe(true);
    expect(listFetches()).toBe(fetchesBefore);
  });
});
