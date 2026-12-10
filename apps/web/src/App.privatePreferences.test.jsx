import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { resetAccessTokenForTests } from "./accessToken.js";
import { buttonInside, changeField, FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";
import { resetNavigationPreferenceQueueForTests } from "./uiPreferences.js";
import { writeWorkflowEmbedNoticeSeen } from "./workflowEmbed.js";

// PR #3658 security review: the public preferences read paints the shell before sign-in, so it
// carries no workspace prompt. The Simple and Advanced studio settings come from the token-gated
// private read once the access gate admits this client, and no studio writes over the server's
// copy before that read lands.
const PUBLIC_PATH = "/api/v1/ui-preferences";
const PRIVATE_PATH = "/api/v1/ui-preferences/private";
const ADVANCED_PROMPT = "a private advanced prompt";
const SIMPLE_PROMPT = "a private simple prompt";
const STORED = {
  simpleStudio: { "project-1": { image: { prompt: SIMPLE_PROMPT } } },
  advancedStudio: { "project-1": { image: { prompt: ADVANCED_PROMPT, model: "z_image_turbo" } } },
  promptBuilderSessions: {},
};

let root;
let container;
let requests;
let releasePrivateRead;

function stubServer({ authRequired, simpleUi, holdPrivateRead = false }) {
  requests = [];
  const privateRead = holdPrivateRead ? new Promise((resolve) => { releasePrivateRead = resolve; }) : null;
  vi.stubGlobal("fetch", vi.fn(async (url, options = {}) => {
    const path = new URL(url).pathname;
    const token = new Headers(options.headers ?? {}).get("X-SceneWorks-Token") ?? "";
    const method = options.method ?? "GET";
    requests.push({ path, method, token, body: options.body ? JSON.parse(options.body) : null });
    if (path.endsWith("/health")) return response({ status: "ok", authRequired });
    if (path.endsWith("/access")) return response({ authRequired });
    if (path.endsWith("/auth/verify")) return response({ ok: true });
    if (path.endsWith("/files/ticket")) return response({ ticket: "media-ticket", expiresInSeconds: 300 });
    if (path === PRIVATE_PATH) {
      if (authRequired && token !== "remote-token") {
        return { ok: false, status: 401, json: async () => ({ detail: "SceneWorks access token required", authRequired: true }) };
      }
      await privateRead;
      return response(STORED);
    }
    // The public read, as the server sends it: shell fields and the last view, no studio settings.
    if (path === PUBLIC_PATH) return response(method === "PUT" ? {} : { simpleUi, activeView: "Image" });
    if (path.endsWith("/projects")) return response([{ id: "project-1", name: "Noir" }]);
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    if (path.endsWith("/models")) return response([{ id: "z_image_turbo", name: "Z-Image", type: "image", family: "z-image" }]);
    return response([]);
  }));
}

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  resetAccessTokenForTests();
  window.innerWidth = 1440;
  writeWorkflowEmbedNoticeSeen(true);
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
});

afterEach(async () => {
  resetAccessTokenForTests();
  unmountRoot(root, container);
  // An unmounting studio flushes its last write; let it drain against this test's server.
  await resetNavigationPreferenceQueueForTests();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const advancedPrompt = () => container.querySelector('textarea[aria-label="Prompt"]');
const simplePrompt = () => container.querySelector("#su-image-prompt");
const studioWrites = () => requests.filter((request) => request.method === "PUT" && (request.body?.simpleStudio || request.body?.advancedStudio));
const privateReads = () => requests.filter((request) => request.path === PRIVATE_PATH);

async function waitForPrompt(shell, value) {
  const field = shell === "simple" ? simplePrompt : advancedPrompt;
  await vi.waitFor(() => expect(field()?.value).toBe(value));
}

// Every write that reached the server after the restore still carries the stored prompt.
function expectNoWriteDroppedThePrompt(shell) {
  for (const { body } of studioWrites()) {
    const map = shell === "simple" ? body.simpleStudio : body.advancedStudio;
    if (map) expect(map["project-1"]?.image?.prompt).toBe(shell === "simple" ? SIMPLE_PROMPT : ADVANCED_PROMPT);
  }
}

describe.each([
  ["advanced", false],
  ["simple", true],
])("%s workspace settings behind the access gate", (shell, simpleUi) => {
  it("shows and writes no workspace prompt before sign-in, then restores it after sign-in", async () => {
    stubServer({ authRequired: true, simpleUi });
    await act(async () => root.render(<App />));
    await settle({ lazy: true });
    expect(document.body.querySelector("#token")).not.toBeNull();
    expect(requests.some((request) => request.path === PUBLIC_PATH && request.method === "GET")).toBe(true);
    expect(privateReads()).toEqual([]);
    expect(document.body.textContent).not.toContain(ADVANCED_PROMPT);
    expect(document.body.textContent).not.toContain(SIMPLE_PROMPT);
    expect(studioWrites()).toEqual([]);

    await changeField(document.body.querySelector("#token"), "remote-token");
    await click(buttonInside(document.body, "Unlock"));
    await settle({ lazy: true });
    await waitForPrompt(shell, shell === "simple" ? SIMPLE_PROMPT : ADVANCED_PROMPT);
    expect(privateReads().length).toBeGreaterThan(0);
    expect(privateReads().every((request) => request.token === "remote-token")).toBe(true);
    expectNoWriteDroppedThePrompt(shell);
  });

  it("restores without a token when none is configured", async () => {
    stubServer({ authRequired: false, simpleUi });
    await act(async () => root.render(<App />));
    await settle({ lazy: true });
    await waitForPrompt(shell, shell === "simple" ? SIMPLE_PROMPT : ADVANCED_PROMPT);
    expect(privateReads().length).toBeGreaterThan(0);
    expectNoWriteDroppedThePrompt(shell);
  });

  it("writes nothing over the server's copy until the private read lands", async () => {
    stubServer({ authRequired: false, simpleUi, holdPrivateRead: true });
    await act(async () => root.render(<App />));
    await settle({ lazy: true });
    // The public read has settled, so the shell is up; the studio settings are still unknown.
    expect(privateReads().length).toBeGreaterThan(0);
    await act(async () => new Promise((resolve) => setTimeout(resolve, 600)));
    expect(studioWrites()).toEqual([]);

    await act(async () => releasePrivateRead());
    await settle({ lazy: true });
    await waitForPrompt(shell, shell === "simple" ? SIMPLE_PROMPT : ADVANCED_PROMPT);
    expectNoWriteDroppedThePrompt(shell);
  });
});
