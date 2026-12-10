// SW-7505 — wherever a user meets memory admission or the memory target, a link opens the
// memory-admission concept topic at the section that explains that state.

import React, { act } from "react";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AppContext } from "../context/AppContext.js";
import { NO_WORKER_CONNECTED } from "../deviceSummary.js";
import { waitForLazyScreenImports } from "../components/LazyScreen.jsx";
import { isMemoryFailure } from "../components/MemoryRefusalHelp.jsx";
import { WorkerProgressCard } from "../components/WorkerProgressCard.jsx";
import { DeviceTab } from "../screens/settings/DeviceTab.jsx";
import { SimpleJobCard } from "../simple/SimpleJobCard.jsx";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";
import { findHelpTargets } from "./helpSourceChecks.js";

const SRC = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const REFUSED = "#help/memory-admission/if-a-job-is-refused";

// Real refusal wordings from the worker's admission and load checks.
const MEMORY_MESSAGES = [
  "z_image (q8) refused at run admission in run (resident): needs 30000000000 B (27.94 GiB) but only 20000000000 B (18.63 GiB) is available after 2147483648 B (2.00 GiB) reserve",
  "SenseNova-U1 q8 needs 41.0 GB of unified memory including headroom, but this Mac has 32.0 GB",
  "MLX unified-memory budget is unavailable; refusing an unbounded request",
  "the device ran out of memory",
  "language model refused the request: request_resource_exhausted",
];
const OTHER_MESSAGES = ["download ended early", "Prompt is empty.", "Worker stopped while the job was running."];

describe("memory admission links (SW-7505)", () => {
  let root, container;
  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    ({ root, container } = mountRoot());
  });
  afterEach(() => unmountRoot(root, container));
  const hrefs = () => [...container.querySelectorAll("a.help-link")].map((link) => link.getAttribute("href"));

  it("recognises memory refusals and out-of-memory failures, and nothing else", () => {
    for (const message of MEMORY_MESSAGES) expect(isMemoryFailure(message), message).toBe(true);
    for (const message of OTHER_MESSAGES) expect(isMemoryFailure(message), message).toBe(false);
  });

  it("links a failed Advanced job card refused for memory, and no other failure", async () => {
    const context = { visibleWorkers: [], workersById: new Map() };
    const card = (error) => (
      <AppContext.Provider value={context}>
        <WorkerProgressCard job={{ id: "job-1", type: "image_generate", status: "failed", error, payload: {} }} />
      </AppContext.Provider>
    );
    await act(async () => root.render(card(MEMORY_MESSAGES[0])));
    await act(async () => waitForLazyScreenImports());
    expect(hrefs()).toContain(REFUSED);
    await act(async () => root.render(card(OTHER_MESSAGES[0])));
    expect(hrefs()).not.toContain(REFUSED);
  });

  it("links a failed Simple job card refused for memory, and no other failure", async () => {
    const card = (error) => <SimpleJobCard job={{ id: "job-1", type: "image_generate", status: "failed", error, payload: {} }} />;
    await act(async () => root.render(card(MEMORY_MESSAGES[1])));
    expect(hrefs()).toEqual([REFUSED]);
    await act(async () => root.render(card(OTHER_MESSAGES[0])));
    expect(hrefs()).toEqual([]);
  });

  it("links the Settings memory target to its section", async () => {
    await act(async () => root.render(
      <DeviceTab
        GPU_LIMIT_MIN_PERCENT={10}
        commitGpuMemoryLimit={() => {}}
        device={{ engine: "MLX", gpu: NO_WORKER_CONNECTED }}
        gpu={{ platform: "macos" }}
        gpuLimitPercent={100}
        gpuTargetLabel="Use all available"
        macGpuMemory
        setGpuLimitPercent={() => {}}
        visibleWorkers={[]}
      />,
    ));
    expect(container.textContent).toContain("Memory target");
    expect(hrefs()).toContain("#help/memory-admission/the-memory-target");
  });

  // The Models page warnings and the prompt-cache note render deep inside larger screens; their
  // links are literal HelpLink tags, so check the source names the right section.
  it.each([
    ["screens/ModelManagerScreen.jsx", "warnings-before-you-start"],
    ["screens/modelManager/ModelCard.jsx", "warnings-before-you-start"],
    ["components/PrefixKvCacheDetail.jsx", "how-the-check-works-today"],
    ["screens/settings/DeviceTab.jsx", "the-memory-target"],
    ["components/MemoryRefusalHelp.jsx", "if-a-job-is-refused"],
  ])("%s links memory-admission#%s", (path, anchor) => {
    const targets = findHelpTargets(readFileSync(resolve(SRC, path), "utf8"), `src/${path}`);
    expect(targets.filter((target) => target.topic === "memory-admission").map((target) => target.anchor)).toContain(anchor);
  });
});
