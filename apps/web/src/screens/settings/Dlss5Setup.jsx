import React, { useEffect, useState } from "react";
import { canWorkerTakeWork, hasCapability, hasReadyWorker } from "../../appHelpers.js";
import { tauriInvoke as invoke } from "../../runtime.js";

// Settings → Device → DLSS 5 (SW-F396), in the desktop app on Windows only. The user points
// SceneWorks at their own copy of video2dlssnr. The shell shows the folder picker and its
// confirmation, and no path is ever sent from here.
export function Dlss5Setup({ restarts, restartWorker, visibleWorkers }) {
  const [status, setStatus] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  async function run(command, label) {
    setBusy(label);
    setError("");
    try {
      setStatus(await invoke(command));
    } catch (failure) {
      setError(failure?.message || String(failure));
    } finally {
      setBusy("");
    }
  }

  const offered = hasReadyWorker(visibleWorkers, "image_dlss5");
  // Read again after a restart, and when a worker starts or stops offering DLSS 5.
  useEffect(() => {
    let current = true;
    invoke("get_dlss5_status").then(
      (loaded) => current && setStatus(loaded),
      (failure) => current && setError(failure?.message || String(failure)),
    );
    return () => {
      current = false;
    };
  }, [offered, restarts]);

  if (!status?.supported && !error) return null;

  // A worker reads the folder when it starts, so a new, changed or cleared folder needs a restart. While the
  // worker is already starting there is nothing to restart.
  const running = visibleWorkers.some(
    (worker) => canWorkerTakeWork(worker) && hasCapability(worker, "gpu"),
  );
  const needsRestart = running && (offered ? status?.workerOutdated : status?.ready);
  return (
    <>
      <div className="work-panel-divider" />
      <div className="settings-group-title">DLSS 5 (Experimental)</div>
      <div className="settings-row">
        <div>
          <div className="settings-row-title">video2dlssnr folder</div>
          <div className="settings-row-sub">
            {status?.folder ? <span className="settings-mono">{status.folder}</span> : "Not set"}
          </div>
          <div className="settings-row-sub">
            Adds a DLSS 5 tool to the Image Editor. SceneWorks does not include the tool: the folder
            needs your own video2dlssnr.exe, nvngx.dll_dlssnr.dll and nvngx_dlssnr.dll.
          </div>
        </div>
        <button
          className="settings-btn"
          type="button"
          disabled={Boolean(busy)}
          onClick={() => run("choose_dlss5_folder", "choose")}
        >
          Choose…
        </button>
        {status?.folder ? (
          <>
            <button
              className="settings-btn"
              type="button"
              disabled={Boolean(busy)}
              onClick={() => run("check_dlss5", "check")}
            >
              {busy === "check" ? "Checking…" : "Check"}
            </button>
            <button
              className="settings-btn"
              type="button"
              disabled={Boolean(busy)}
              onClick={() => run("clear_dlss5_folder", "clear")}
            >
              Clear
            </button>
          </>
        ) : null}
      </div>
      {error || status?.folder ? (
        <p className="settings-note" role={error || !status.ready ? "alert" : "status"}>
          {error || status.message}
        </p>
      ) : null}
      {needsRestart && !error ? (
        <div className="settings-row">
          <div className="settings-row-sub">Restart the inference worker to apply this.</div>
          <button className="settings-btn" type="button" onClick={restartWorker}>
            Restart worker
          </button>
        </div>
      ) : null}
    </>
  );
}
