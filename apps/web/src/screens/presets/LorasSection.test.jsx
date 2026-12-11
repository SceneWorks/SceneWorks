// SW-7503 — the preset editor's empty LoRA state links to the Models help section on importing one.
import React, { act } from "react";
import { afterEach, beforeEach, expect, it } from "vitest";
import { mountRoot, unmountRoot } from "../../testUtils/dom.js";
import { LorasSection } from "./LorasSection.jsx";

let root, container;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
});
afterEach(async () => { await unmountRoot(root, container); });

it("links the empty LoRA state to the Import LoRA help section", async () => {
  await act(async () => {
    root.render(
      <LorasSection
        addableLoras={[]}
        editable
        form={{ loras: [] }}
        loraEmptyMessage="No compatible LoRAs installed."
        loras={[]}
        onOpenModels={() => {}}
        renderSectionHead={() => null}
        showLoraEmptyState
        showLoraPicker={false}
      />,
    );
  });
  const link = container.querySelector(".empty-panel a.help-link");
  expect(link.textContent).toBe("How to add a LoRA");
  expect(link.getAttribute("href")).toBe("#help/models/import-lora");
});
