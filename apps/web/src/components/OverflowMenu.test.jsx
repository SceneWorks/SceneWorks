import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { openMenu } from "../testUtils/refMods.js";
import { OverflowMenu } from "./OverflowMenu.jsx";

let container;
let root;
beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  ({ container, root } = mountRoot());
});
afterEach(async () => {
  await unmountRoot(root, container);
});

const key = (name) =>
  act(async () => document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key: name, bubbles: true, cancelable: true })));

it("opens on its first item, moves with the arrows past disabled items, and runs the chosen one", async () => {
  const rename = vi.fn();
  const remove = vi.fn();
  await act(async () =>
    root.render(
      <OverflowMenu
        items={[
          { label: "Rename", onSelect: rename },
          { label: "Export", disabled: true, onSelect: vi.fn() },
          false,
          { label: "Delete", danger: true, onSelect: remove },
        ]}
        name="More actions for Ada"
      />,
    ),
  );
  expect(container.querySelector('[role="menu"]'), "closed until asked").toBeNull();
  const items = await openMenu(container, "More actions for Ada");
  expect([...items.keys()]).toEqual(["Rename", "Export", "Delete"]);
  expect(document.activeElement).toBe(items.get("Rename"));
  await key("ArrowDown");
  expect(document.activeElement).toBe(items.get("Delete"));
  await key("ArrowDown");
  expect(document.activeElement).toBe(items.get("Rename"));
  await click(items.get("Delete"));
  expect(remove).toHaveBeenCalledTimes(1);
  expect(rename).not.toHaveBeenCalled();
  expect(container.querySelector('[role="menu"]')).toBeNull();
  expect(document.activeElement.getAttribute("aria-label")).toBe("More actions for Ada");
});

it("closes on Escape without closing the dialog around it", async () => {
  const onDialogKey = vi.fn();
  await act(async () =>
    root.render(
      <div onKeyDown={onDialogKey}>
        <OverflowMenu items={[{ label: "Rename", onSelect: vi.fn() }]} />
      </div>,
    ),
  );
  await openMenu(container, "More");
  await key("Escape");
  expect(container.querySelector('[role="menu"]')).toBeNull();
  expect(onDialogKey).not.toHaveBeenCalled();
});
