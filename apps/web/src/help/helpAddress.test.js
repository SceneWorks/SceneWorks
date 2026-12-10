// SW-7492 (E11) — reading and clearing Help's browser address.

import { afterEach, expect, it } from "vitest";
import { clearHelpAddress, readHelpAddress } from "./helpAddress.js";
import { helpHref } from "./helpContext.js";

afterEach(() => window.history.replaceState(null, "", "/"));

it("reads Help home, a topic and a section, and nothing else", () => {
  expect(readHelpAddress("#help")).toEqual({ topic: null, anchor: null });
  expect(readHelpAddress("#help/queue")).toEqual({ topic: "queue", anchor: null });
  expect(readHelpAddress("#help/queue/job-cards")).toEqual({ topic: "queue", anchor: "job-cards" });
  expect(readHelpAddress("#help/queue/job-cards/")).toEqual({ topic: "queue", anchor: "job-cards" });
  for (const hash of ["", "#", "#helpx", "#help/a/b/c", "#settings", "#help/%E0%A4%A"]) expect(readHelpAddress(hash), hash).toBeNull();
});

it("round-trips the addresses links and the Help screen write, including non-ASCII anchors", () => {
  for (const [topic, anchor] of [[null, null], ["queue", null], ["queue", "job-cards"], ["glossary", "café"]]) {
    window.history.replaceState(null, "", helpHref(topic, anchor));
    expect(readHelpAddress(window.location.hash)).toEqual({ topic, anchor });
  }
});

it("drops only a help address from the current entry, keeping the path and query and adding no entry", () => {
  window.history.replaceState(null, "", "/app?x=1#help/queue");
  const entries = window.history.length;
  clearHelpAddress();
  expect(window.location.href).toBe(`${window.location.origin}/app?x=1`);
  expect(window.history.length).toBe(entries);
  window.history.replaceState(null, "", "/app#other");
  clearHelpAddress();
  expect(window.location.hash).toBe("#other");
});
