import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
vi.mock("../api.js", async (original) => ({ ...await original(), apiFetch: vi.fn(async () => ({})) }));
import { currentCandidate } from "../testUtils/catalogBaseline/candidate.js";
import { change, click, mount, submissionButton } from "../testUtils/catalogBaseline/harness.jsx";
import {
  chainedDenoisePassesDefaults,
  chainedDenoisePassesFromRecipe,
  resolveChainedDenoisePasses,
  supportsChainedDenoisePasses,
} from "./imageStudio/samplingControls.js";

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  vi.spyOn(Date, "now").mockReturnValue(1794000000000);
  vi.spyOn(Math, "random").mockReturnValue(0.25);
  vi.stubGlobal("fetch", vi.fn(() => { throw new Error("Studio surface tests must not fetch or execute a model"); }));
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const checkboxByLabel = (container, text) =>
  [...container.querySelectorAll('input[type="checkbox"]')].find((node) =>
    node.closest("label")?.textContent.includes(text),
  );

describe("SW-7048 · Chained denoise passes generated controls & shared contract", () => {
  it("exposes chained_denoise_passes only on participating routes and never emits on non-participating routes", async () => {
    const catalog = currentCandidate();
    const imageModels = catalog.models.filter((model) => model.type === "image");
    const participatingIds = imageModels
      .filter((model) => model.features?.chained_denoise_passes === true)
      .map((model) => model.id);

    for (const id of ["flux_dev", "flux_schnell", "sdxl", "z_image_turbo"]) {
      expect(participatingIds).toContain(id);
    }

    for (const modelId of ["flux3_klein", "ideogram_4"]) {
      const model = imageModels.find((entry) => entry.id === modelId);
      expect(model).toBeTruthy();
      expect(supportsChainedDenoisePasses(model)).toBe(false);

      const mounted = await mount(catalog, {
        platform: "linux",
        studio: "image",
        model: modelId,
        mode: "text_to_image",
      });
      try {
        expect(checkboxByLabel(mounted.container, "Chained denoise passes")).toBeUndefined();
        const submit = submissionButton(mounted.container, "image");
        if (submit && !submit.disabled) {
          await click(submit);
          expect(mounted.calls[0]?.payload?.advanced).not.toHaveProperty("chainedDenoisePasses");
        }
      } finally {
        await mounted.close();
      }
    }
  });

  it("omits advanced.chainedDenoisePasses when disabled and submits versioned passes with decimal u64 seed when enabled", async () => {
    const catalog = currentCandidate();
    const mounted = await mount(catalog, {
      platform: "linux",
      studio: "image",
      model: "flux_dev",
      mode: "text_to_image",
    });
    try {
      const toggle = checkboxByLabel(mounted.container, "Chained denoise passes");
      expect(toggle).toBeTruthy();
      expect(toggle.checked).toBe(false);

      // 1. Disabled by default: submitting omits advanced.chainedDenoisePasses completely.
      const submit = submissionButton(mounted.container, "image");
      expect(submit?.disabled).toBe(false);
      await click(submit);
      expect(mounted.calls).toHaveLength(1);
      expect(mounted.calls[0].payload.advanced).not.toHaveProperty("chainedDenoisePasses");

      // 2. Enable Chained denoise passes: renders pass editor with 2 default passes.
      await click(toggle);
      expect(toggle.checked).toBe(true);
      const editor = mounted.container.querySelector('[data-testid="chained-denoise-passes-editor"]');
      expect(editor).toBeTruthy();

      // Edit Pass 1 steps and explicit u64::MAX seed inside its collapsed disclosure.
      const pass1Steps = mounted.container.querySelector('input[aria-label="Pass 1 steps"]');
      const pass1Seed = mounted.container.querySelector('input[aria-label="Pass 1 explicit seed"]');
      expect(pass1Steps).toBeTruthy();
      expect(pass1Seed).toBeTruthy();
      await change(pass1Steps, "10");
      await change(pass1Seed, "18446744073709551615");

      // Configure Pass 2 steps, denoise & transition.
      const pass2Steps = mounted.container.querySelector('input[aria-label="Pass 2 steps"]');
      const pass2Denoise = mounted.container.querySelector('input[aria-label="Pass 2 denoise"]');
      const pass2Transition = mounted.container.querySelector('select[aria-label="Pass 2 transition"]');
      expect(pass2Steps && pass2Denoise && pass2Transition).toBeTruthy();
      await change(pass2Steps, "6");
      await change(pass2Denoise, "0.45");
      await change(pass2Transition, "renoise");

      await click(submit);
      expect(mounted.calls).toHaveLength(2);
      expect(mounted.calls[1].payload.advanced.chainedDenoisePasses).toEqual({
        version: 1,
        passes: [
          {
            pass_role: "user_pass_0",
            steps: 10,
            denoise: 1,
            transition: { kind: "start" },
            history: "reset",
            seed_policy: { kind: "explicit", seed: "18446744073709551615" },
          },
          {
            pass_role: "user_pass_1",
            steps: 6,
            denoise: 0.45,
            transition: { kind: "renoise" },
            estimate_source: "endpoint_evaluation",
            history: "reset",
          },
        ],
      });

      // 3. Invalid explicit seed blocks submission with an error readout.
      await change(pass1Seed, "not-a-seed");
      const status = mounted.container.querySelector('[data-testid="chained-denoise-passes-status"]');
      expect(status?.textContent).toContain("explicit seed");
      await click(submit);
      expect(mounted.calls).toHaveLength(2);
    } finally {
      await mounted.close();
    }
  });

  it("round-trips recipe state and preserves decimal u64 explicit seed strings", () => {
    const defaults = chainedDenoisePassesDefaults();
    expect(defaults.enabled).toBe(false);
    const wire = {
      version: 1,
      passes: [
        {
          pass_role: "pass_0",
          steps: 12,
          denoise: 1,
          transition: { kind: "start" },
          history: "reset",
          seed_policy: { kind: "explicit", seed: "18446744073709551615" },
        },
        {
          pass_role: "pass_1",
          steps: 5,
          denoise: 0.4,
          transition: { kind: "continue" },
          history: "reset",
        },
      ],
    };
    const hydrated = chainedDenoisePassesFromRecipe(wire);
    expect(hydrated.enabled).toBe(true);
    expect(hydrated.passes[0].explicit_seed).toBe("18446744073709551615");

    const resolved = resolveChainedDenoisePasses({
      supported: true,
      options: hydrated,
    });
    expect(resolved.error).toBeNull();
    expect(resolved.block).toEqual(wire);
  });

  it("handles removePass(0), history reset on transition switch, structured transition round-trip, and u64::MAX seed bound", async () => {
    // 1. Explicit seed > u64::MAX is rejected.
    const overSeed = resolveChainedDenoisePasses({
      supported: true,
      options: {
        version: 1,
        enabled: true,
        passes: [
          {
            pass_role: "pass_0",
            steps: "8",
            denoise: "1",
            transition: "start",
            history: "reset",
            explicit_seed: "18446744073709551616",
          },
        ],
      },
    });
    expect(overSeed.block).toBeNull();
    expect(overSeed.error).toContain("u64::MAX");

    // 2. Structured transitions and opaque/advanced pass fields survive recipe round-trip verbatim.
    const complexWire = {
      version: 1,
      passes: [
        {
          pass_role: "base",
          steps: 10,
          sampler: "euler",
          scheduler: "simple",
          denoise: 1,
          guidance: 3.5,
          guidance_operator: "cfg_rescale",
          adapters: [{ adapter: 0, weight: 0.75 }],
          target_streams: ["video"],
          legacy_pass_seed: true,
          transition: { kind: "start" },
          history: "reset",
          seed_policy: { kind: "legacy_pass_seed" },
        },
        {
          pass_role: "upsample",
          steps: 6,
          denoise: 0.5,
          transition: { kind: "latent_resample", spatial_factor: [2, 2], temporal_factor: 1 },
          estimate_source: "previous_evaluation",
          history: "reset",
        },
        {
          pass_role: "pixel_refine",
          steps: 4,
          denoise: 0.35,
          transition: { kind: "pixel_round_trip", width: 1536, height: 1536 },
          estimate_source: "endpoint_evaluation",
          history: "reset",
        },
        {
          pass_role: "route_custom",
          steps: 4,
          denoise: 0.25,
          transition: { kind: "route_supplied", route_key: "custom_handoff" },
          history: "reset",
        },
      ],
    };
    const hydratedComplex = chainedDenoisePassesFromRecipe(complexWire);
    const resolvedComplex = resolveChainedDenoisePasses({
      supported: true,
      options: hydratedComplex,
    });
    expect(resolvedComplex.error).toBeNull();
    expect(resolvedComplex.block).toEqual(complexWire);

    // 3. UI: removePass(0) normalizes the new pass 0 to transition="start", history="reset",
    //    and switching transition from "continue" -> "renoise" resets history to "reset".
    const catalog = currentCandidate();
    const mounted = await mount(catalog, {
      platform: "linux",
      studio: "image",
      model: "flux_dev",
      mode: "text_to_image",
    });
    try {
      const toggle = checkboxByLabel(mounted.container, "Chained denoise passes");
      await click(toggle);
      // Switch Pass 2 to "continue", then remove Pass 1 (index 0): the remaining pass becomes Pass 1
      // and MUST be normalized to transition="start", history="reset" so submission succeeds!
      const pass2Transition = mounted.container.querySelector('select[aria-label="Pass 2 transition"]');
      await change(pass2Transition, "continue");
      const removePass1 = mounted.container.querySelector('button[aria-label="Remove pass 1"]');
      expect(removePass1).toBeTruthy();
      await click(removePass1);

      const submit = submissionButton(mounted.container, "image");
      await click(submit);
      expect(mounted.calls).toHaveLength(1);
      expect(mounted.calls[0].payload.advanced.chainedDenoisePasses.passes).toHaveLength(1);
      expect(mounted.calls[0].payload.advanced.chainedDenoisePasses.passes[0].transition).toEqual({
        kind: "start",
      });
      expect(mounted.calls[0].payload.advanced.chainedDenoisePasses.passes[0].history).toBe("reset");

      // Add a second pass, switch it to continue then back to renoise -> history resets cleanly.
      const addPassBtn = [...mounted.container.querySelectorAll("button")].find(
        (btn) => btn.textContent.trim() === "Add pass",
      );
      expect(addPassBtn).toBeTruthy();
      await click(addPassBtn);
      const nextPass2Transition = mounted.container.querySelector(
        'select[aria-label="Pass 2 transition"]',
      );
      await change(nextPass2Transition, "continue");
      await change(nextPass2Transition, "renoise");
      await click(submit);
      expect(mounted.calls).toHaveLength(2);
      expect(mounted.calls[1].payload.advanced.chainedDenoisePasses.passes[1]).toMatchObject({
        transition: { kind: "renoise" },
        history: "reset",
      });
    } finally {
      await mounted.close();
    }
  });

  it("validates Low Res Start against first chained pass steps during Studio submission", async () => {
    const catalog = currentCandidate();
    const mounted = await mount(catalog, {
      platform: "linux",
      studio: "image",
      model: "flux_dev",
      mode: "text_to_image",
    });
    try {
      // Set request-level steps to 4, pass 1 steps to 16, and Low Res Start K to 8.
      // Because Low Res Start targets pass 1 (16 steps), Studio must allow submission.
      const stepsLabel = [...mounted.container.querySelectorAll("label")].find((el) =>
        /^Steps\b/i.test(el.textContent.trim()),
      );
      const stepsInput = stepsLabel?.querySelector("input");
      expect(stepsInput).toBeTruthy();
      await change(stepsInput, "4");

      const chainToggle = checkboxByLabel(mounted.container, "Chained denoise passes");
      await click(chainToggle);
      const pass1Steps = mounted.container.querySelector('input[aria-label="Pass 1 steps"]');
      expect(pass1Steps).toBeTruthy();
      await change(pass1Steps, "16");

      const lowResToggle = checkboxByLabel(mounted.container, "Low-res start");
      await click(lowResToggle);
      const lowResK = mounted.container.querySelector('input[aria-label="Low-res steps (K)"]');
      expect(lowResK).toBeTruthy();
      await change(lowResK, "8");

      const submit = submissionButton(mounted.container, "image");
      expect(submit.disabled).toBe(false);
      await click(submit);
      expect(mounted.calls).toHaveLength(1);
      expect(mounted.calls[0].payload.advanced.steps).toBe(4);
      expect(mounted.calls[0].payload.advanced.lowResStart).toEqual({
        version: 1,
        k: 8,
        scale: 0.5,
      });
      expect(mounted.calls[0].payload.advanced.chainedDenoisePasses.passes[0].steps).toBe(16);
    } finally {
      await mounted.close();
    }
  });
});
