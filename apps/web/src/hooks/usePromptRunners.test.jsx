import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import { usePromptRunners } from "./usePromptRunners.js";
import { useStructuredPrompt } from "../screens/imageStudio/useStructuredPrompt.js";
import { pollJobToCompletion } from "../pollJob.js";

vi.mock("../pollJob.js", () => ({ pollJobToCompletion: vi.fn(async () => " A scene description ") }));

describe("prompt option transport", () => {
  let root;
  let container;
  afterEach(() => {
    act(() => root?.unmount());
    container?.remove();
    vi.clearAllMocks();
  });

  it.each([
    ["the Vision Captioner", [], { model: "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated", variant: undefined }, "vision_caption_qwen3vl_8b"],
    ["Loop", ["q8"], { model: "sensenova/SenseNova-Loop-9B", variant: "q8" }, "vision_sensenova_loop_9b"],
    ["Qwen3.8", [undefined, [], { model: "huihui-ai/Huihui-Qwen3.8-27B-abliterated", variant: "q4" }],
      { model: "huihui-ai/Huihui-Qwen3.8-27B-abliterated", variant: "q4" }, "vision_describe_qwen3_8_27b"],
    ["Qwen4", [undefined, [], { model: "aimeri/Qwen4-35B-A3B-heretic", variant: "bf16" }],
      { model: "aimeri/Qwen4-35B-A3B-heretic", variant: "bf16" }, "vision_describe_qwen4_35b_a3b"],
    ["Gemma 4 31B", [undefined, [], { model: "huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2", variant: "q4" }],
      { model: "huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2", variant: "q4" }, "vision_describe_gemma4_31b"],
    ["Gemma 4 26B-A4B", [undefined, [], { model: "huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated", variant: "q8" }],
      { model: "huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated", variant: "q8" }, "vision_describe_gemma4_26b_a4b"],
  ])("writes Ideogram's caption with %s and records it", async (_name, args, source, backend) => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    pollJobToCompletion.mockResolvedValueOnce(JSON.stringify({
      high_level_description: "A fox", compositional_deconstruction: { background: "snow", elements: [] },
    }));
    const setMagicPromptBackend = vi.fn();
    let callbacks;
    function Harness() {
      const { imageCaption } = usePromptRunners({ token: "test-token" });
      callbacks = useStructuredPrompt({ imageCaption, activeProject: { id: "project-1" }, setMagicPromptBackend });
      return null;
    }
    await act(async () => root.render(<Harness />));
    await callbacks.onImageCaption("ref-1", ...args);
    expect(pollJobToCompletion).toHaveBeenLastCalledWith(expect.objectContaining({
      body: expect.objectContaining({ task: "image_caption", sourceAssetId: "ref-1", ...source }),
      // A large describer loads and writes for minutes: limited by lack of progress, not by the total.
      restartDeadlineOnProgress: true, cancelOnExit: true,
    }));
    expect(setMagicPromptBackend).toHaveBeenCalledWith(backend);
  });

  it.each([undefined, "q8"])("carries exclusions from the reference callback to the API, tier %s", async (variant) => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    let callbacks;
    let runners;
    function Harness() {
      runners = usePromptRunners({ token: "test-token" });
      callbacks = useStructuredPrompt({ imageDescribe: runners.imageDescribe,
        activeProject: { id: "project-1" }, selectedModel: { captionStyle: "tags" },
        setMagicPromptBackend: vi.fn() });
      return null;
    }
    await act(async () => root.render(<Harness />));
    const promptExclusions = ["identifyingCharacteristics", "clothingAndAccessories", "colorMode", "style", "textAndWatermarks"];
    const result = await callbacks.onImageDescribe(["ref-1", "ref-2"], variant, promptExclusions);
    expect(result).toBe("A scene description");
    expect(pollJobToCompletion).toHaveBeenLastCalledWith(expect.objectContaining({
      body: expect.objectContaining({ task: "image_describe", sourceAssetIds: ["ref-1", "ref-2"],
        projectId: "project-1", captionStyle: "tags", promptExclusions,
        ...(variant ? { variant, model: "sensenova/SenseNova-Loop-9B" } : {}),
      }),
    }));
    await runners.refinePrompt({ prompt: "a scene", workflow: "image", promptExclusions });
    expect(pollJobToCompletion).toHaveBeenLastCalledWith(expect.objectContaining({
      body: expect.objectContaining({ prompt: "a scene", promptExclusions }),
    }));
    await callbacks.onImageDescribe("ref-1", undefined, promptExclusions,
      { model: "huihui-ai/Huihui-Qwen3.8-27B-abliterated", variant: "bf16" });
    expect(pollJobToCompletion).toHaveBeenLastCalledWith(expect.objectContaining({
      body: expect.objectContaining({ task: "image_describe", promptExclusions,
        model: "huihui-ai/Huihui-Qwen3.8-27B-abliterated", variant: "bf16" }),
      // Minutes of work on this model: limited by lack of progress, and canceled when given up on.
      restartDeadlineOnProgress: true, cancelOnExit: true,
    }));
    await callbacks.onImageDescribe("ref-1");
    expect(pollJobToCompletion.mock.calls.at(-1)[0].body.promptExclusions).toBeUndefined();
  });
});
