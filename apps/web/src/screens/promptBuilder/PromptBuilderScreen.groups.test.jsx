import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AppStaticContext } from "../../context/AppContext.js";
import { click, mountRoot, unmountRoot } from "../../testUtils/dom.js";
import { resolvePromptBuilderCatalog } from "./catalog.js";
import { PromptBuilderScreen } from "./PromptBuilderScreen.jsx";

// SW-7480: options may carry a display group (outfit types, Indoor and Outdoor settings). The tile
// grid shows a subheading wherever the group changes, so a long single-select category stays
// scannable.
const option = (id, title, group) => ({ id, title, ...(group ? { group } : {}), phrase: title.toLowerCase(), tag: id });
const catalog = resolvePromptBuilderCatalog({
  schemaVersion: 1,
  steps: [
    {
      id: "environment",
      title: "Environment",
      categories: [
        {
          id: "setting",
          title: "Setting",
          selection: "single",
          options: [
            option("kitchen", "Kitchen", "Indoor"),
            option("library", "Library", "Indoor"),
            option("beach", "Beach", "Outdoor"),
          ],
        },
        { id: "weather", title: "Weather", selection: "single", options: [option("rain", "Rain"), option("snow", "Snow")] },
      ],
    },
  ],
}, { styleGroups: [], appearanceEntries: [] });

let root;
let container;

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
});

afterEach(async () => {
  await unmountRoot(root, container);
});

async function renderBuilder() {
  await act(async () => {
    root.render(
      <AppStaticContext.Provider value={{}}>
        <PromptBuilderScreen catalog={catalog} launch={{ onReturn() {} }} onClose={() => {}} />
      </AppStaticContext.Provider>,
    );
  });
  return document.querySelector(".prompt-builder");
}

const tileGroup = (scope, title) => [...scope.querySelectorAll('.prompt-builder-tiles[role="group"]')]
  .find((group) => scope.querySelector(`#${group.getAttribute("aria-labelledby")}`).textContent === title);

describe("Prompt Builder option display groups (SW-7480)", () => {
  it("shows a subheading in the tile grid wherever the group changes, and none for an ungrouped category", async () => {
    const builder = await renderBuilder();
    const setting = tileGroup(builder, "Setting");
    // Headings and tiles in order: each group's heading comes before its tiles.
    const sequence = [...setting.children].map((node) => (node.tagName === "H4" ? `# ${node.textContent}` : node.textContent.trim()));
    expect(sequence).toEqual(["# Indoor", "Kitchen", "Library", "# Outdoor", "Beach"]);
    expect([...setting.querySelectorAll("h4")].every((heading) => heading.classList.contains("prompt-builder-option-group"))).toBe(true);
    expect(tileGroup(builder, "Weather").querySelector("h4")).toBeNull();
    // The subheadings are not buttons; tiles stay the only controls in the group.
    expect(setting.querySelectorAll("button")).toHaveLength(3);
    await click([...setting.querySelectorAll("button")].find((button) => button.textContent.trim() === "Beach"));
    expect([...setting.querySelectorAll("button")].find((button) => button.textContent.trim() === "Beach").getAttribute("aria-pressed")).toBe("true");
  });

  it("finds tiles by group name in search and keeps the group subheadings in the results", async () => {
    const builder = await renderBuilder();
    const box = builder.querySelector('input[type="search"]');
    await act(async () => {
      Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(box, "outdoor");
      box.dispatchEvent(new Event("input", { bubbles: true }));
    });
    const results = builder.querySelector('[role="region"][aria-label="Search results"]');
    expect([...results.querySelectorAll(".prompt-builder-tile")].map((tile) => tile.textContent.trim())).toEqual(["Beach"]);
    expect([...results.querySelectorAll("h4")].map((heading) => heading.textContent)).toEqual(["Outdoor"]);
  });
});
