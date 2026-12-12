import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Dlss5Setup } from "./Dlss5Setup.jsx";

const READY = { supported: true, folder: "D:/tools/dlss5", ready: true, message: "Ready on GPU 0." };
const UNSET = { supported: true, folder: null, ready: false, message: "" };
const worker = (...capabilities) => ({ status: "idle", capabilities: ["gpu", ...capabilities] });

describe("DLSS 5 setup", () => {
  let container;
  let root;
  let invoke;
  let answers;
  let restartWorker;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    answers = { get_dlss5_status: UNSET };
    invoke = vi.fn(async (command) => {
      if (answers[command] instanceof Error) throw answers[command];
      return answers[command];
    });
    window.__TAURI__ = { core: { invoke } };
    restartWorker = vi.fn();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    delete window.__TAURI__;
  });

  const render = (visibleWorkers, restarts = 0) =>
    act(async () =>
      root.render(
        <Dlss5Setup restarts={restarts} restartWorker={restartWorker} visibleWorkers={visibleWorkers} />,
      ),
    );
  const button = (label) =>
    [...container.querySelectorAll("button")].find((item) => item.textContent.trim() === label);
  const press = (label) => act(async () => button(label).click());

  it("shows nothing where DLSS 5 can't run", async () => {
    answers.get_dlss5_status = { supported: false, folder: null, ready: false, message: "" };
    await render([worker()]);
    expect(container.textContent).toBe("");
  });

  it("lets the shell pick the folder and then asks for a worker restart", async () => {
    await render([worker()]);
    expect(button("Check")).toBeUndefined();
    answers.choose_dlss5_folder = READY;
    await press("Choose…");
    // No path goes from the page to the shell.
    expect(invoke).toHaveBeenCalledWith("choose_dlss5_folder", undefined);
    expect(container.textContent).toContain(READY.folder);
    expect(container.textContent).toContain("Ready on GPU 0.");
    await press("Restart worker");
    expect(restartWorker).toHaveBeenCalledOnce();

    await render([worker("image_dlss5")]);
    expect(button("Restart worker")).toBeUndefined();
  });

  it("reports the exact problem the check found", async () => {
    answers.get_dlss5_status = READY;
    await render([worker("image_dlss5")]);
    answers.check_dlss5 = { ...READY, ready: false, message: "NVIDIA driver 610.00 is too old." };
    await press("Check");
    expect(container.querySelector('[role="alert"]').textContent).toBe("NVIDIA driver 610.00 is too old.");
    answers.check_dlss5 = new Error("The settings file is corrupt.");
    await press("Check");
    expect(container.querySelector('[role="alert"]').textContent).toBe("The settings file is corrupt.");
  });

  it("asks for a restart after one working folder is swapped for another", async () => {
    answers.get_dlss5_status = READY;
    await render([worker("image_dlss5")]);
    expect(button("Restart worker")).toBeUndefined();
    answers.choose_dlss5_folder = { ...READY, folder: "D:/tools/other", workerOutdated: true };
    await press("Choose…");
    expect(container.textContent).toContain("D:/tools/other");
    expect(button("Restart worker")).toBeTruthy();
    // The new worker can register before the old one is seen to leave.
    answers.get_dlss5_status = { ...READY, folder: "D:/tools/other" };
    await render([worker("image_dlss5")], 1);
    expect(button("Restart worker")).toBeUndefined();
  });

  it("asks for a restart after the folder is cleared, until the worker stops offering it", async () => {
    answers.get_dlss5_status = READY;
    await render([worker("image_dlss5")]);
    answers.clear_dlss5_folder = { ...UNSET, workerOutdated: true };
    answers.get_dlss5_status = UNSET;
    await press("Clear");
    expect(container.textContent).toContain("Not set");
    expect(button("Restart worker")).toBeTruthy();
    // Nothing to restart while the worker is away.
    await render([]);
    expect(button("Restart worker")).toBeUndefined();
    await render([worker()]);
    expect(button("Restart worker")).toBeUndefined();
  });
});
