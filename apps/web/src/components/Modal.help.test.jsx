// SW-7502: a dialog's own help button, since Modal's backdrop covers the top-bar help icon.
import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { HelpActionsContext } from "../help/helpActions.js";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { Modal } from "./Modal.jsx";

let root, container;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
});
afterEach(() => unmountRoot(root, container));

const helpButton = () => document.body.querySelector('[role="dialog"] button[aria-label="Help for this dialog"]');

it("opens Help with no target from the dialog, and stays last in the Tab order", async () => {
  const actions = { open: vi.fn(), reports: new Set() };
  const onClose = vi.fn();
  await act(async () => root.render(
    <HelpActionsContext.Provider value={actions}>
      <Modal label="Example" onClose={onClose}><button type="button">Inside</button></Modal>
    </HelpActionsContext.Provider>,
  ));
  const buttons = [...document.body.querySelectorAll('[role="dialog"] button')];
  expect(buttons.at(-1)).toBe(helpButton());
  expect(helpButton().className).toBe("modal-help");
  await click(helpButton());
  expect(actions.open).toHaveBeenCalledWith();
  expect(onClose).not.toHaveBeenCalled();
});

it("has no help button with help={false} or outside a shell", async () => {
  const actions = { open: vi.fn(), reports: new Set() };
  await act(async () => root.render(
    <HelpActionsContext.Provider value={actions}>
      <Modal help={false} label="Confirm" onClose={() => {}}><p>Sure?</p></Modal>
    </HelpActionsContext.Provider>,
  ));
  expect(helpButton()).toBeNull();
  await act(async () => root.render(<Modal label="Bare" onClose={() => {}}><p>Body</p></Modal>));
  expect(helpButton()).toBeNull();
});
