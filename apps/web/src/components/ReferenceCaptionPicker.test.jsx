import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import ReferenceCaptionPicker from "./ReferenceCaptionPicker.jsx";
import { TIERED_DESCRIBERS } from "../tieredDescribers.js";

// Shared reference-image → prompt picker (epic 8203, sc-8208). These cover the prose/tags "describe"
// surface; the Ideogram JSON surface is covered through StructuredPromptBuilder's reference tests.

function click(el) {
  el.dispatchEvent(new MouseEvent("click", { bubbles: true }));
}

describe("ReferenceCaptionPicker", () => {
  let container;
  let root;

  async function clickAndSettle(el) {
    await act(async () => {
      click(el);
      await new Promise((r) => setTimeout(r, 0));
    });
  }

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.clearAllMocks();
  });

  const buttonByText = (text) =>
    [...document.body.querySelectorAll("button")].find((b) => b.textContent.trim() === text);

  const refAsset = {
    id: "ref-1",
    type: "image",
    projectId: "proj-1",
    file: { path: "uploads/ref.png", mimeType: "image/png" },
  };

  const refAsset2 = {
    id: "ref-2",
    type: "image",
    projectId: "proj-1",
    file: { path: "uploads/ref2.png", mimeType: "image/png" },
  };

  async function selectReference() {
    await clickAndSettle(buttonByText("Select reference image"));
    const card = document.body.querySelector(".asset-picker-card");
    await clickAndSettle(card);
    await clickAndSettle(buttonByText("Use Selection"));
  }

  // Add one extra image to the mood board (the extras picker excludes the primary, so ref-2 is the only
  // card shown). Multi-select mode: click the card to toggle it, then confirm.
  async function addMoodBoardExtra() {
    await clickAndSettle(buttonByText("Add mood-board images"));
    const card = document.body.querySelector(".asset-picker-card");
    await clickAndSettle(card);
    await clickAndSettle(buttonByText("Use Selection"));
  }

  async function mount(props = {}) {
    await act(async () =>
      root.render(
        <ReferenceCaptionPicker
          onCaption={props.onCaption}
          onApply={props.onApply ?? (() => {})}
          referenceAssets={props.referenceAssets ?? [refAsset]}
          projectId="proj-1"
          buttonLabel="✨ Describe image"
          busyLabel="Describing…"
          {...props}
        />,
      ),
    );
  }

  it("keeps the describe button disabled until a reference is selected", async () => {
    await mount({ onCaption: vi.fn(async () => "a fox") });
    expect(buttonByText("✨ Describe image").disabled).toBe(true);
    await selectReference();
    expect(buttonByText("✨ Describe image").disabled).toBe(false);
  });

  it("passes multiple optional exclusions with the selected reference", async () => {
    const onCaption = vi.fn(async () => "A carefully posed subject in a room");
    await mount({ onCaption, showPromptOptions: true });
    await selectReference();
    const options = [...container.querySelectorAll('input[type="checkbox"]')];
    expect(options).toHaveLength(5);
    expect(options.every((option) => !option.checked)).toBe(true);
    for (const option of options) await clickAndSettle(option);
    await clickAndSettle(buttonByText("✨ Describe image"));
    expect(onCaption).toHaveBeenCalledWith("ref-1", undefined,
      ["identifyingCharacteristics", "clothingAndAccessories", "colorMode", "style", "textAndWatermarks"]);
  });

  it.each(TIERED_DESCRIBERS.flatMap((describer) => describer.tiers.map(([tier]) => [describer.name, tier, describer])))(
    "describes with the installed %s %s tier when the 8B is missing", async (_name, tier, describer) => {
    const onCaption = vi.fn(async () => "A posed subject on a bed");
    await mount({ onCaption, showPromptOptions: true, visionCaptionReady: false,
      models: [{ id: describer.id, variants: [{ variant: tier, installState: "installed" }] }] });
    expect(container.querySelector("select").value).toBe("default");
    await act(async () => {
      const select = container.querySelector("select"); select.value = `${describer.choiceKey}:${tier}`;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await selectReference();
    await clickAndSettle(container.querySelector('input[type="checkbox"]'));
    await clickAndSettle(buttonByText("✨ Describe image"));
    expect(onCaption).toHaveBeenCalledWith("ref-1", undefined, ["identifyingCharacteristics"],
      { model: describer.repo, variant: tier });
  });

  it("offers the installed tiers without prompt options too, as Ideogram's caption shows it", async () => {
    const onCaption = vi.fn(async () => ({ caption: true }));
    await mount({ onCaption, models: TIERED_DESCRIBERS.map((describer) => (
      { id: describer.id, variants: describer.tiers.map(([variant]) => ({ variant, installState: variant === "q8" ? "installed" : "missing" })) })) });
    const select = container.querySelector("select");
    expect([...select.options].map((option) => [option.value, option.textContent])).toEqual([
      ["default", "Vision Captioner (Qwen3-VL-8B)"],
      ["qwen38:q8", "Qwen3.8-27B — q8"],
      ["qwen4:q8", "Qwen4-35B-A3B — q8"],
      ["gemma4-31b:q8", "Gemma 4 31B — q8"],
      ["gemma4-26b-a4b:q8", "Gemma 4 26B-A4B — q8"],
    ]);
    expect(select.value).toBe("default");
    await act(async () => {
      select.value = "qwen4:q8"; select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await selectReference();
    await clickAndSettle(buttonByText("✨ Describe image"));
    expect(onCaption).toHaveBeenCalledWith("ref-1", undefined, [],
      { model: "aimeri/Qwen4-35B-A3B-heretic", variant: "q8" });
  });

  it("uses the selected Loop tier and keeps ordered mood-board references", async () => {
    const onCaption = vi.fn(async () => "fox, snow, daylight");
    const onApply = vi.fn();
    await mount({ onCaption, onApply, visionCaptionReady: false, referenceAssets: [refAsset, refAsset2],
      loopModel: { id: "vision_sensenova_loop_9b", name: "SenseNova-Loop-9B",
        variants: [{ variant: "q8", installState: "installed" }] } });
    await act(async () => {
      const select = container.querySelector("select");
      select.value = "loop";
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await selectReference();
    await addMoodBoardExtra();
    await clickAndSettle(buttonByText("✨ Describe image"));
    expect(onCaption).toHaveBeenCalledWith(["ref-1", "ref-2"], "q8");
    expect(onApply).toHaveBeenCalledWith("fox, snow, daylight");
  });

  it("runs the caption for the picked asset and applies the result", async () => {
    const onCaption = vi.fn(async () => "a red fox in snow, cinematic photograph");
    const onApply = vi.fn();
    await mount({ onCaption, onApply });
    await selectReference();
    await clickAndSettle(buttonByText("✨ Describe image"));

    expect(onCaption).toHaveBeenCalledWith("ref-1");
    expect(onApply).toHaveBeenCalledWith("a red fox in snow, cinematic photograph");
  });

  it("shows the empty message and does not apply when the result is falsy", async () => {
    const onApply = vi.fn();
    await mount({
      onCaption: vi.fn(async () => ""),
      onApply,
      emptyMessage: "No usable description.",
    });
    await selectReference();
    await clickAndSettle(buttonByText("✨ Describe image"));

    expect(onApply).not.toHaveBeenCalled();
    expect(document.body.querySelector(".structured-error")?.textContent).toContain(
      "No usable description.",
    );
  });

  it("surfaces a thrown error from the caption call", async () => {
    await mount({
      onCaption: vi.fn(async () => {
        throw new Error("describe blew up");
      }),
    });
    await selectReference();
    await clickAndSettle(buttonByText("✨ Describe image"));

    expect(document.body.querySelector(".structured-error")?.textContent).toContain("describe blew up");
  });

  // ── epic 8588 / sc-8595: multi-image "mood board" ──

  it("does not render the mood-board picker unless showMoodBoard is set", async () => {
    await mount({ onCaption: vi.fn(async () => "x"), referenceAssets: [refAsset, refAsset2] });
    await selectReference();
    // Additive: the default consumers (describe/Ideogram that don't opt in) never see the gallery.
    expect(buttonByText("Add mood-board images")).toBeFalsy();
  });

  it("sends the full ordered array to onCaption when a mood board is assembled", async () => {
    const onCaption = vi.fn(async () => "a shared cinematic mood");
    const onApply = vi.fn();
    await mount({
      onCaption,
      onApply,
      showMoodBoard: true,
      referenceAssets: [refAsset, refAsset2],
    });
    await selectReference(); // primary → ref-1
    await addMoodBoardExtra(); // extra → ref-2
    await clickAndSettle(buttonByText("✨ Describe image"));

    expect(onCaption).toHaveBeenCalledWith(["ref-1", "ref-2"]);
    expect(onApply).toHaveBeenCalledWith("a shared cinematic mood");
  });

  it("still sends a plain id string when showMoodBoard is on but no extras are added", async () => {
    const onCaption = vi.fn(async () => "x");
    await mount({
      onCaption,
      showMoodBoard: true,
      referenceAssets: [refAsset, refAsset2],
    });
    await selectReference();
    await clickAndSettle(buttonByText("✨ Describe image"));

    // A lone reference collapses to the scalar string — the unchanged single-image contract.
    expect(onCaption).toHaveBeenCalledWith("ref-1");
  });

  it("never renders an img2img strength slider — that lives in a separate tile now (sc-10195)", async () => {
    // The picker is describe + mood board only; img2img reference-guidance moved to its own prompt-tool
    // tile, so this component no longer carries the strength slider regardless of props.
    await mount({
      onCaption: vi.fn(async () => "x"),
      showMoodBoard: true,
      referenceAssets: [refAsset, refAsset2],
    });
    await selectReference();
    expect(document.body.querySelector(".img2img-strength")).toBeFalsy();
    await addMoodBoardExtra();
    expect(document.body.querySelector(".img2img-strength")).toBeFalsy();
  });

  it("gates behind the download offer (no picker/button) when the captioner is missing", async () => {
    const onDownloadModel = vi.fn();
    const offer = { id: "vision_caption_qwen3vl_8b", name: "Vision Captioner", downloadSizeLabel: "18 GB" };
    await mount({
      onCaption: vi.fn(async () => "x"),
      visionCaptionReady: false,
      visionCaptionOffers: [offer],
      onDownloadModel,
    });

    expect(buttonByText("✨ Describe image")).toBeFalsy();
    expect(buttonByText("Select reference image")).toBeFalsy();
    expect(document.body.querySelector(".model-availability-gate")).toBeTruthy();
    const download = buttonByText("Download");
    expect(download).toBeTruthy();
    await clickAndSettle(download);
    expect(onDownloadModel).toHaveBeenCalledWith(offer);
  });
});
