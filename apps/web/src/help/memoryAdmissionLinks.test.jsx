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
import { isAdmissionRefusal } from "../components/MemoryRefusalHelp.jsx";
import { WorkerProgressCard } from "../components/WorkerProgressCard.jsx";
import { DeviceTab } from "../screens/settings/DeviceTab.jsx";
import { SimpleJobCard } from "../simple/SimpleJobCard.jsx";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";
import { findHelpTargets } from "./helpSourceChecks.js";

const SRC = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const REFUSED = "#help/memory-admission/if-a-job-is-refused";

// Failed jobs as the worker writes them. A memory-admission refusal carries
// `result.admissionRefusal`; every other failure — including ones whose words mention admission
// or memory — does not, and must not link.
const failedJob = (error, result = {}) => ({ id: "job-1", type: "image_generate", status: "failed", error, payload: {}, result });
const REFUSED_JOB = failedJob(
  "z_image (q8) refused at run admission in run (resident): needs 30000000000 B (27.94 GiB) but only 20000000000 B (18.63 GiB) is available after 2147483648 B (2.00 GiB) reserve",
  {
    seed: 7,
    admissionRefusal: { reasonCode: "insufficient_memory", domain: "unified_memory", neededBytes: 30000000000, availableBytes: 20000000000 },
  },
);
const LLM_REFUSED_JOB = failedJob(
  "prompt-refine generation failed: request requires an estimated 9000000000 bytes of native workspace but only 4000000000 bytes are available; reduce prompt/media length or max_new_tokens",
  { admissionRefusal: { reasonCode: "insufficient_memory", domain: "unified_memory", neededBytes: 9000000000, availableBytes: 4000000000 } },
);
const OTHER_JOBS = [
  failedJob("SenseNova-U1 MLX admission was not prepared"),
  failedJob("CUDA VRAM snapshot around generator load failed: nvidia-smi exited 9"),
  failedJob("candle flux load failed: backend op failed: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")"),
  failedJob("download ended early", { seed: 7 }),
];

describe("memory admission links (SW-7505)", () => {
  let root, container;
  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    ({ root, container } = mountRoot());
  });
  afterEach(() => unmountRoot(root, container));
  const hrefs = () => [...container.querySelectorAll("a.help-link")].map((link) => link.getAttribute("href"));

  it("treats only a job carrying result.admissionRefusal as refused for memory", () => {
    expect(isAdmissionRefusal(REFUSED_JOB)).toBe(true);
    expect(isAdmissionRefusal(LLM_REFUSED_JOB)).toBe(true);
    for (const job of OTHER_JOBS) expect(isAdmissionRefusal(job), job.error).toBe(false);
    expect(isAdmissionRefusal({ id: "job-1", status: "failed", error: "x" })).toBe(false);
    expect(isAdmissionRefusal(null)).toBe(false);
  });

  it("links a failed Advanced job card refused for memory, and no other failure", async () => {
    const context = { visibleWorkers: [], workersById: new Map() };
    const card = (job) => (
      <AppContext.Provider value={context}>
        <WorkerProgressCard job={job} />
      </AppContext.Provider>
    );
    for (const job of [REFUSED_JOB, LLM_REFUSED_JOB]) {
      await act(async () => root.render(card(job)));
      await act(async () => waitForLazyScreenImports());
      expect(hrefs(), job.error).toContain(REFUSED);
    }
    for (const job of OTHER_JOBS) {
      await act(async () => root.render(card(job)));
      await act(async () => waitForLazyScreenImports());
      expect(hrefs(), job.error).not.toContain(REFUSED);
    }
  });

  it("links a failed Simple job card refused for memory, and no other failure", async () => {
    await act(async () => root.render(<SimpleJobCard job={REFUSED_JOB} />));
    expect(hrefs()).toEqual([REFUSED]);
    for (const job of OTHER_JOBS) {
      await act(async () => root.render(<SimpleJobCard job={job} />));
      expect(hrefs(), job.error).toEqual([]);
    }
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
