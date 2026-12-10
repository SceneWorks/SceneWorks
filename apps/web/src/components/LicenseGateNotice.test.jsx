// SW-7503 — the licence gate links to the Models help section on license acknowledgment, on both
// the Models card and the Setup Wizard.
import React, { act } from "react";
import { afterEach, beforeEach, expect, it } from "vitest";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";
import { LicenseGateNotice } from "./LicenseGateNotice.jsx";

let root, container;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
});
afterEach(async () => { await unmountRoot(root, container); });

it.each(["card", "onboarding"])("links the %s notice to the license acknowledgment help section", async (variant) => {
  await act(async () => {
    root.render(<LicenseGateNotice acknowledged={false} onAcknowledgeChange={() => {}} variant={variant} />);
  });
  const link = container.querySelector(".model-gated-notice a.help-link");
  expect(link.textContent).toBe("Why models ask for this");
  expect(link.getAttribute("href")).toBe("#help/models/license-acknowledgment");
});
