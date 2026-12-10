// SW-7492 (E8, E15) — the help search box: ARIA combobox/listbox, keyboard and mouse choice.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { HelpSearch } from "./HelpSearch.jsx";
import { searchHelp } from "./helpSearch.js";
import { mountRoot, setInput, settle, unmountRoot } from "../testUtils/dom.js";

const TOPICS = [
  { id: "models", title: "Models", summary: "Download models.", keywords: ["models"], body: "Intro.\n\n## Quant tier\n\nThe **Quant tier** picks precision.\n" },
  { id: "glossary", title: "Glossary", summary: "Terms.", keywords: ["terms"], body: "Intro.\n\n## Tier\n\nA quant tier trades memory for quality.\n" },
];

let root, container, onChoose, load;
beforeEach(async () => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  onChoose = vi.fn();
  load = vi.fn(async () => (query) => searchHelp(TOPICS, query));
  await act(async () => root.render(<HelpSearch load={load} onChoose={onChoose} />));
});
afterEach(() => unmountRoot(root, container));

const input = () => container.querySelector('[role="combobox"]');
const listbox = () => container.querySelector('[role="listbox"]');
const options = () => [...container.querySelectorAll('[role="option"]')];
const type = async (value) => {
  await act(async () => { input().focus(); setInput(input(), value); });
  await settle();
};
const key = (name) => act(async () => { input().dispatchEvent(new window.KeyboardEvent("keydown", { key: name, bubbles: true, cancelable: true })); });

it("is a labelled combobox that controls a listbox of results", async () => {
  expect(input().getAttribute("aria-label")).toBe("Search help");
  expect(input().getAttribute("aria-autocomplete")).toBe("list");
  expect(input().getAttribute("aria-expanded")).toBe("false");
  expect(input().getAttribute("aria-controls")).toBe(listbox().id);
  expect(listbox().hidden).toBe(true);

  await type("quant tier");
  expect(input().getAttribute("aria-expanded")).toBe("true");
  expect(listbox().hidden).toBe(false);
  expect(options().map((option) => option.querySelector(".help-search-result-title").textContent)).toEqual(["ModelsQuant tier", "GlossaryTier"]);
  expect(options()[0].querySelector("mark").textContent).toBe("Quant");
  expect(container.querySelector("[aria-live]").textContent).toBe("2 results");
});

it("moves through results with the arrow keys and opens one with Enter", async () => {
  await type("quant tier"); // Models, then Glossary (see above)
  expect(input().hasAttribute("aria-activedescendant")).toBe(false);
  await key("ArrowDown");
  expect(input().getAttribute("aria-activedescendant")).toBe(options()[0].id);
  expect(options()[0].getAttribute("aria-selected")).toBe("true");
  await key("ArrowDown");
  expect(input().getAttribute("aria-activedescendant")).toBe(options()[1].id);
  await key("ArrowDown");
  expect(input().getAttribute("aria-activedescendant")).toBe(options()[0].id);
  await key("ArrowUp");
  expect(options()[1].getAttribute("aria-selected")).toBe("true");
  await key("Enter");
  expect(onChoose).toHaveBeenCalledWith("glossary", "tier");
  expect(input().value).toBe("");
  expect(input().getAttribute("aria-expanded")).toBe("false");
});

it("opens the first result on Enter when none is highlighted", async () => {
  await type("quant");
  await key("Enter");
  expect(onChoose).toHaveBeenCalledWith("models", "quant-tier");
});

it("closes the list with Escape, then clears the box", async () => {
  await type("tier");
  await key("Escape");
  expect(input().getAttribute("aria-expanded")).toBe("false");
  expect(input().value).toBe("tier");
  await key("Escape");
  expect(input().value).toBe("");
  expect(onChoose).not.toHaveBeenCalled();
});

it("opens a result by mouse and says when nothing matches", async () => {
  await type("glossary");
  await act(async () => options()[0].dispatchEvent(new window.MouseEvent("click", { bubbles: true })));
  expect(onChoose).toHaveBeenCalledWith("glossary", null);
  await type("zzzz");
  expect(input().getAttribute("aria-expanded")).toBe("false");
  expect(container.querySelector(".help-search-empty").textContent).toBe("No help topics match “zzzz”.");
  expect(container.querySelector("[aria-live]").textContent).toBe("No results");
});

it("leaves Enter to an input method that is composing", async () => {
  await type("quant");
  await act(async () => {
    input().dispatchEvent(new window.KeyboardEvent("keydown", { key: "Enter", isComposing: true, bubbles: true, cancelable: true }));
    input().dispatchEvent(new window.KeyboardEvent("keydown", { key: "Enter", keyCode: 229, bubbles: true, cancelable: true }));
  });
  expect(onChoose).not.toHaveBeenCalled();
  expect(input().getAttribute("aria-expanded")).toBe("true");
  await key("Enter");
  expect(onChoose).toHaveBeenCalledWith("models", "quant-tier");
});

// SW-F404: the corpus loads on first use, once; a failed load says so and retries.
it("loads search when the box is first focused, says it is loading, and loads only once", async () => {
  let finish;
  load.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
  expect(load).not.toHaveBeenCalled();
  await act(async () => { input().focus(); setInput(input(), "quant"); });
  expect(load).toHaveBeenCalledTimes(1);
  expect(container.querySelector(".help-search-empty").textContent).toBe("Loading search…");
  expect(input().getAttribute("aria-expanded")).toBe("false");
  await act(async () => finish((query) => searchHelp(TOPICS, query)));
  await settle();
  expect(options()[0].querySelector(".help-search-result-title").textContent).toBe("ModelsQuant tier");
  await type("tier");
  expect(load).toHaveBeenCalledTimes(1);
});

it("says when search could not be loaded and tries again", async () => {
  load.mockImplementationOnce(async () => { throw new Error("chunk failed"); });
  await type("quant");
  const alert = container.querySelector('.help-search-empty[role="alert"]');
  expect(alert.textContent).toBe("Search could not be loaded. Try again");
  expect(options()).toEqual([]);
  await act(async () => alert.querySelector("button").dispatchEvent(new window.MouseEvent("click", { bubbles: true })));
  await settle();
  expect(load).toHaveBeenCalledTimes(2);
  expect(options()[0].querySelector(".help-search-result-title").textContent).toBe("ModelsQuant tier");
});

it("drops the loaded search when its load function changes (a hot reload), and loads only on use", async () => {
  await type("quant");
  expect(options()).toHaveLength(2);
  // Re-rendering with the same load keeps the engine: no second load.
  await act(async () => root.render(<HelpSearch load={load} onChoose={onChoose} />));
  expect(load).toHaveBeenCalledTimes(1);
  expect(options()).toHaveLength(2);

  const reloaded = vi.fn(async () => (query) => searchHelp(TOPICS.slice(1), query));
  await act(async () => root.render(<HelpSearch load={reloaded} onChoose={onChoose} />));
  expect(reloaded).not.toHaveBeenCalled();
  expect(options()).toEqual([]);
  expect(container.querySelector(".help-search-empty").textContent).toBe("Loading search…");
  await type("quant tier");
  expect(reloaded).toHaveBeenCalledTimes(1);
  expect(options().map((option) => option.querySelector(".help-search-result-title").textContent)).toEqual(["GlossaryTier"]);
  expect(load).toHaveBeenCalledTimes(1);
});

it("keeps focus in the box when the list itself (its scrollbar) or a result is pressed", async () => {
  await type("tier");
  const press = (element) => element.dispatchEvent(new window.MouseEvent("mousedown", { bubbles: true, cancelable: true }));
  // dispatchEvent returns false when the default (moving focus out of the box) was prevented.
  expect(press(listbox())).toBe(false);
  expect(press(options()[0])).toBe(false);
  expect(input().getAttribute("aria-expanded")).toBe("true");
});
