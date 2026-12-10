// SW-F404 — topic bodies load on demand: the topic index renders at once, the body shows a
// loading state, focus and scrolling wait for the section heading, and a failed load says so
// and retries. The topic index is mocked so each body's load is under the test's control.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { mountRoot, settle, unmountRoot } from "../testUtils/dom.js";

const loads = vi.hoisted(() => ({ alpha: [], beta: [], gamma: [] }));
vi.mock("virtual:help-topics", () => {
  const topic = (id, title, order) => ({
    id, title, kind: "page", summary: `About ${title}.`, keywords: [id], related: [], appliesTo: [],
    group: "pages", order, path: `pages/${id}.md`, headings: [{ level: 2, text: "Details", anchor: "details" }], anchors: ["details"],
  });
  // Each call hands the test a deferred load to settle.
  const deferred = (id) => () => new Promise((resolve, reject) => loads[id].push({ resolve, reject }));
  return {
    topics: [topic("alpha", "Alpha", 1), topic("beta", "Beta", 2), topic("gamma", "Gamma", 3)],
    contexts: {},
    bodies: { alpha: deferred("alpha"), beta: deferred("beta"), gamma: deferred("gamma") },
    searchShards: [],
  };
});
vi.mock("virtual:prompt-guides", () => ({ promptGuides: [] }));

const { HelpScreen } = await import("./HelpScreen.jsx");

let root, container;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
});
afterEach(async () => {
  await unmountRoot(root, container);
  window.history.replaceState(null, "", "/");
});

const help = (topic, anchor = null, request = 1) => ({ topic, anchor, context: null, origin: null, request, showTopic: vi.fn(), settle: vi.fn() });
const render = (state) => act(async () => root.render(<HelpScreen help={state} />));
const body = (text) => `Intro for ${text}.\n\n## Details\n\nMore about ${text}.\n`;

it("shows the topic at once, loads its body, then moves focus to the section", async () => {
  await render(help("alpha", "details"));
  expect(container.querySelector(".help-topic-title").textContent).toBe("Alpha");
  expect(container.querySelector('.help-topic-load[role="status"]').textContent).toBe("Loading topic…");
  expect(container.querySelector(".help-related, .markdown-body")).toBeNull();
  expect(document.activeElement).toBe(document.body);
  expect(window.location.hash).toBe("#help/alpha/details");

  await act(async () => loads.alpha[0].resolve({ body: body("alpha") }));
  await settle();
  expect(container.querySelector(".help-topic-load")).toBeNull();
  expect(container.querySelector(".markdown-body").textContent).toContain("More about alpha.");
  expect(document.activeElement.id).toBe("help-details");

  // A loaded body is kept: reopening the topic renders it with no second load.
  await render(help(null, null, 2));
  await render(help("alpha", null, 3));
  expect(loads.alpha).toHaveLength(1);
  expect(container.querySelector(".markdown-body").textContent).toContain("More about alpha.");
  expect(document.activeElement.classList.contains("help-topic-title")).toBe(true);
});

it("says when a body could not be loaded and loads it again on Try again", async () => {
  await render(help("beta", "details"));
  await act(async () => loads.beta[0].reject(new Error("chunk failed")));
  await settle();
  const alert = container.querySelector('.help-topic-load[role="alert"]');
  expect(alert.textContent).toContain("This topic could not be loaded.");
  // Focus does not wait on a failed load: it settles on the title.
  expect(document.activeElement.classList.contains("help-topic-title")).toBe(true);

  await act(async () => alert.querySelector("button").dispatchEvent(new window.MouseEvent("click", { bubbles: true })));
  expect(loads.beta).toHaveLength(2);
  expect(container.querySelector('.help-topic-load[role="status"]')).not.toBeNull();
  await act(async () => loads.beta[1].resolve({ body: body("beta") }));
  await settle();
  expect(container.querySelector(".markdown-body").textContent).toContain("More about beta.");
  expect(document.activeElement.id).toBe("help-details");
});

it("leaves focus where the user moved it while the body was loading", async () => {
  await render(help("gamma", "details"));
  const search = container.querySelector('.help-search [role="combobox"]');
  await act(async () => search.focus());
  await act(async () => loads.gamma[0].resolve({ body: body("gamma") }));
  await settle();
  expect(container.querySelector(".markdown-body").textContent).toContain("More about gamma.");
  expect(document.activeElement).toBe(search);
});
