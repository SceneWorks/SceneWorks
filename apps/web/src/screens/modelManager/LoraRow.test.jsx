import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { describe, expect, it, vi } from "vitest";
import { LoraRow } from "./LoraRow.jsx";

describe("LoRA global promotion", () => {
  it("offers promotion for installed project LoRAs and prevents duplicate actions while promoting", async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    const container = document.createElement("div");
    const root = createRoot(container);
    const onPromoteLora = vi.fn();
    const lora = { id: "mine", name: "Mine", scope: "project", installState: "installed" };
    const props = { lora, loraHasResolvableFamily: () => true, onPromoteLora, onDeleteLora: vi.fn() };
    try {
      await act(async () => root.render(<LoraRow {...props} />));
      const button = [...container.querySelectorAll("button")].find((entry) => entry.textContent === "Promote to global");
      await act(async () => button.click());
      expect(onPromoteLora).toHaveBeenCalledWith(lora);
      await act(async () => root.render(<LoraRow {...props} promoting />));
      expect([...container.querySelectorAll("button")].every((entry) => entry.disabled)).toBe(true);
      for (const scope of ["global", "builtin", "external"]) {
        await act(async () => root.render(<LoraRow {...props} lora={{ ...lora, scope }} />));
        expect(container.textContent).not.toContain("Promote to global");
      }
      await act(async () => root.render(<LoraRow {...props} lora={{ ...lora, installState: "missing" }} />));
      expect([...container.querySelectorAll("button")].find((entry) => entry.textContent === "Promote to global").disabled).toBe(true);
    } finally {
      await act(async () => root.unmount());
    }
  });
});
