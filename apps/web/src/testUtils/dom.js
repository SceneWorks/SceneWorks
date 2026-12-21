// Shared jsdom test helpers for the React studio/component suites (sc-8937).
//
// These were re-declared near-identically across a dozen *.test.jsx files. The
// dispatch helpers below are the byte-for-byte canonical forms those files used;
// centralizing them keeps a test-technique fix a one-file edit instead of a
// dozen-file sweep. Files whose local helper diverges (e.g. a synchronous `click`
// that runs inside the caller's own `act`) intentionally keep their own copy.
import { act } from "react";
import { createRoot } from "react-dom/client";
import { waitForLazyScreenImports } from "../components/LazyScreen.jsx";
import { helpLoads } from "../help/helpLoads.js";
import { waitForLazyWork } from "../lazyWork.js";

// Dispatch a bubbling click and flush the resulting React work inside `act`.
// Matches the `async function click(element)` form the studio suites shared.
export async function click(element) {
  await act(async () => {
    element.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  });
  // Navigation can resolve a route-level dynamic import after the click
  // commit. Flush that tracked import in a second act so callers observe the
  // mounted screen, not only its Suspense fallback.
  await flushLazyImports();
}

// Flush tracked lazy imports, and Help's on-demand loads (help/helpLoads.js). React renders
// what an act loaded only when the act ends, and that render may start a Help load (the Help
// screen, then its topic body), so repeat while one is in flight.
async function flushLazyImports() {
  do {
    await act(async () => {
      await waitForLazyScreenImports();
      while (helpLoads.size) {
        await Promise.allSettled([...helpLoads]);
        await waitForLazyScreenImports();
      }
    });
  } while (helpLoads.size);
}

// Opens the OverflowMenu called `menu` (its aria-label, else its text) and returns its items by
// text. Scoped to that menu — it renders beside its button — so another open menu's items never mix
// in. Items include on/off (menuitemcheckbox) entries.
export async function openMenu(root, menu) {
  const button = [...root.querySelectorAll('button[aria-haspopup="menu"]')].find(
    (node) => (node.getAttribute("aria-label") ?? node.textContent.trim()) === menu,
  );
  if (button.getAttribute("aria-expanded") !== "true") await click(button);
  return new Map([...button.parentElement.querySelectorAll('[role^="menuitem"]')].map((item) => [item.textContent, item]));
}

export async function chooseMenuItem(root, menu, item) {
  await click((await openMenu(root, menu)).get(item));
}

// Set a controlled <input> value through the native setter (bypassing React's
// value-tracking) and fire the `input` event React listens for. Synchronous —
// callers wrap in `act` when they need the update flushed before asserting.
export function setInput(element, value) {
  const proto = element instanceof window.HTMLTextAreaElement ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value").set;
  setter.call(element, value);
  element.dispatchEvent(new window.Event("input", { bubbles: true }));
}

// Set a controlled <select> value through the native setter and fire `change`.
export function setSelect(element, value) {
  const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, "value").set;
  setter.call(element, value);
  element.dispatchEvent(new window.Event("change", { bubbles: true }));
}

// Attach a FileList to a file <input> and fire `change` so upload handlers run.
export function setFileInput(element, files) {
  Object.defineProperty(element, "files", {
    configurable: true,
    value: files,
  });
  element.dispatchEvent(new window.Event("change", { bubbles: true }));
}

// Create a detached container mounted on document.body plus a React root for it,
// the create half of the shared beforeEach scaffolding. Returns both so the test
// can render into `root` and query `container`.
export function mountRoot() {
  const container = document.createElement("div");
  document.body.appendChild(container);
  const root = createRoot(container);
  return { container, root };
}

// Tear a mountRoot() pair down, the cleanup half of the shared afterEach: unmount
// inside `act` (so effect cleanups run) and detach the container from the DOM. Then wait for
// lazily loaded actions still running (lazyWork.js), unmount's own included (a Batch Roulette
// run cancels its jobs on unmount): they finish against this test's stubs, which callers remove
// after this, and never after the test environment is gone.
export async function unmountRoot(root, container) {
  await act(async () => root.unmount());
  container.remove();
  await act(async () => waitForLazyWork());
}

// Preserve the caller's bounded flush contract. Timer-driven controls opt into a
// delay; App-shell callers additionally wait for the shared lazy-route boundary.
export async function settle({ microtasks = 6, lazy = false, delayMs = 0 } = {}) {
  await act(async () => {
    for (let index = 0; index < microtasks; index += 1) await Promise.resolve();
    if (delayMs) await new Promise((resolve) => setTimeout(resolve, delayMs));
    if (lazy) {
      await waitForLazyScreenImports();
      for (let index = 0; index < microtasks; index += 1) await Promise.resolve();
    }
  });
  if (lazy) await flushLazyImports();
}

export const settleLazyImports = () => settle({ lazy: true });

// Image Studio's ratio + megapixel size picker (aspectResolution.js): the derived "WxH" it reads
// out, and a driver that picks a ratio and/or commits a typed megapixel value the way a user does
// (type, then Enter). Either argument may be omitted to leave that control alone.
export function imageSize(container) {
  const text = container.querySelector('[aria-label="Output size"] strong')?.textContent;
  return text ? text.replace(" × ", "x") : undefined;
}

export async function setImageSize(container, { ratio, megapixels } = {}) {
  const picker = container.querySelector(".aspect-picker");
  if (ratio !== undefined) {
    await act(async () => setSelect(picker.querySelector("select"), ratio));
  }
  if (megapixels !== undefined) {
    const input = picker.querySelector('input[aria-label="Megapixels"]');
    await act(async () => setInput(input, String(megapixels)));
    await act(async () => {
      input.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    });
  }
}
