import React, { useState } from "react";
import { isDesktop } from "../../runtime.js";
import { Dlss5Setup } from "./Dlss5Setup.jsx";
import { NO_WORKER_CONNECTED } from "../../deviceSummary.js";
import { HelpLink } from "../../help/HelpLink.jsx";

export function DeviceTab({
  GPU_LIMIT_MIN_PERCENT,
  commitGpuMemoryLimit,
  cudaGpuMemory,
  device,
  gpu,
  gpuLimitPercent,
  gpuTargetLabel,
  gpuTelemetry,
  macGpuMemory,
  rerunSetupWizard,
  restartWorker: requestRestart,
  setGpuLimitPercent,
  telemetryGibLabel,
  unifiedGb,
  visibleWorkers,
}) {
  const [restarts, setRestarts] = useState(0);
  async function restartWorker() {
    await requestRestart();
    setRestarts((count) => count + 1);
  }
  return (
<div className="settings-tab-body">
            <div className="settings-group-title">This machine</div>
            <div className="settings-kv-list">
              <div className="settings-kv">
                <span>Engine</span>
                <span>{device.engine}</span>
              </div>
              <div className="settings-kv">
                <span>GPU</span>
                <span>
                  {device.gpu}
                  {device.gpu === NO_WORKER_CONNECTED ? (
                    <>
                      {" "}
                      <HelpLink anchor="this-machine" topic="settings">What to do</HelpLink>
                    </>
                  ) : null}
                </span>
              </div>
              {macGpuMemory ? (
                <div className="settings-kv">
                  <span>Unified memory</span>
                  <span>
                    {unifiedGb} GiB
                    {typeof gpu.wiredLimitMb === "number"
                      ? ` · system cap ${Math.round(gpu.wiredLimitMb / 1024)} GiB`
                      : ""}
                  </span>
                </div>
              ) : null}
            </div>

            {macGpuMemory || cudaGpuMemory ? (
              <>
                <div className="work-panel-divider" />
                <div className="settings-group-title">GPU memory</div>
                <div>
                  <div className="settings-row settings-row--baseline">
                    <div className="settings-row-title">Memory target</div>
                    <div className="settings-readout">{gpuTargetLabel}</div>
                  </div>
                  <input
                    className="settings-range"
                    type="range"
                    min={GPU_LIMIT_MIN_PERCENT}
                    max={100}
                    step={5}
                    value={gpuLimitPercent ?? ""}
                    disabled={gpuLimitPercent === null}
                    aria-label={macGpuMemory ? "GPU memory target for SceneWorks (percent of unified memory)" : "MOSS training GPU memory target (percent of selected GPU VRAM)"}
                    onChange={(event) => setGpuLimitPercent(Number(event.target.value))}
                    onMouseUp={(event) => commitGpuMemoryLimit(Number(event.target.value))}
                    onKeyUp={(event) => commitGpuMemoryLimit(Number(event.target.value))}
                    onTouchEnd={(event) => commitGpuMemoryLimit(Number(event.target.value))}
                  />
                  <div className="settings-scale">
                    <span>{GPU_LIMIT_MIN_PERCENT}%</span>
                    <span>Use all available</span>
                  </div>
                  <p className="settings-note settings-note--spaced">
                    {macGpuMemory ? (
                      <>An MLX soft target, not an OS memory quota. Native MOSS training also uses
                        it for memory admission and refuses jobs that cannot fit. Changes apply
                        to new jobs without a restart; active jobs keep their admitted cap.{" "}
                        <code>sudo sysctl iogpu.wired_limit_mb=&lt;MB&gt;</code> raises the system cap
                        on 96/128 GB Macs.</>
                    ) : (
                      <>For native MOSS training only: limits its admission budget using the actual
                        selected GPU&apos;s total VRAM, not host RAM or another GPU. Other CUDA jobs
                        retain their existing memory policy. Changes apply to new jobs without a restart.</>
                    )}{" "}
                    <HelpLink anchor="the-memory-target" topic="memory-admission">How the memory target and memory checks work</HelpLink>
                  </p>
                  {macGpuMemory && gpuTelemetry ? (
                    <div className="settings-inset settings-inset--spaced">
                      <div className="settings-inset-title">Live MLX memory</div>
                      <div className="settings-kv">
                        <span>Active</span>
                        <span className="settings-mono">
                          {telemetryGibLabel(gpuTelemetry.activeBytes)}
                        </span>
                      </div>
                      <div className="settings-kv">
                        <span>Peak</span>
                        <span className="settings-mono">
                          {telemetryGibLabel(gpuTelemetry.peakBytes)}
                        </span>
                      </div>
                      {gpuTelemetry.limitBytes !== null && gpuTelemetry.limitBytes !== undefined ? (
                        <div className="settings-kv">
                          <span>Limit</span>
                          <span className="settings-mono">
                            {telemetryGibLabel(gpuTelemetry.limitBytes, 0)}
                          </span>
                        </div>
                      ) : null}
                    </div>
                  ) : null}
                </div>
              </>
            ) : null}

            {gpu?.platform === "windows" || gpu?.platform === "linux" ? (
              <p className="settings-note">
                Requires current NVIDIA drivers with CUDA support.{" "}
                {!cudaGpuMemory ? (
                  <>
                    GPU memory target unavailable: NVIDIA VRAM metadata could not be read. Check the driver and retry.{" "}
                    <HelpLink anchor="memory-target" topic="settings">About the memory target</HelpLink>
                  </>
                ) : "The MOSS training target is not a per-process quota for other CUDA jobs."}
              </p>
            ) : null}

            {isDesktop && gpu?.platform === "windows" ? (
              <Dlss5Setup restarts={restarts} restartWorker={restartWorker} visibleWorkers={visibleWorkers} />
            ) : null}

            <div className="work-panel-divider" />
            <div className="settings-group-title">Maintenance</div>
            {/* Available in both modes: desktop restarts via Tauri, a remote admin via REST
                (epic 4484 story 12). */}
            <div className="settings-row">
              <div>
                <div className="settings-row-title">Inference worker</div>
                <div className="settings-row-sub">
                  Restart to pick up credential changes or clear a stuck job.
                </div>
              </div>
              <button className="settings-btn" type="button" onClick={restartWorker}>
                Restart
              </button>
            </div>
            {isDesktop ? (
              <div className="settings-row">
                <div>
                  <div className="settings-row-title">Setup wizard</div>
                  <div className="settings-row-sub">
                    Re-open the guided setup to download more models or create a project.
                  </div>
                </div>
                <button className="settings-btn" type="button" onClick={rerunSetupWizard}>
                  Re-run
                </button>
              </div>
            ) : null}
          </div>
  );
}
