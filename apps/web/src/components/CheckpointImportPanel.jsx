import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { WorkerProgressCard } from "./WorkerProgressCard.jsx";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView } from "../help/useHelpSubView.js";
import { modelsHelp } from "../screens/modelManager/models.help.js";
import { simpleModelsHelp } from "../simple/simpleModels.help.js";
import { appConfirm } from "../appConfirm.jsx";
import { formatBytes } from "../formatting.js";
import { hasPresentCredential } from "../credentials.js";
import { isDesktop, tauriInvoke } from "../runtime.js";
import { modelBlock } from "../modelEligibility.js";
import { modelCapabilityChips } from "../modelCapabilities.js";
import { normalizeLoraFamily } from "../presetUtils.js";
import {
  MANAGED_SOURCES,
  MANAGED_SOURCE_CREDENTIAL_HOST,
  OWNERSHIP_CHOICES,
  OWNERSHIP_LINKED,
  OWNERSHIP_MANAGED,
  approveLibraryRoot,
  describeRefusal,
  duplicateWarningText,
  fetchLibraryRoots,
  isLocalOnlyRefusal,
  isMossFamily,
  linkedCorrection,
  linkedImportBody,
  managedImportBody,
  managedSourceProblem,
  modelCheckpointId,
  modelCompatibilityProblem,
  MOSS_IMPORT_BASES,
  removeLibraryRoot,
  rescanLibraryCheckpoint,
  rootRemovalCopy,
  scanLibraryRoot,
  updateLibraryRoot,
} from "../checkpointLibrary.js";

// The one "add a model" experience, for both ownerships and both shells (epic 20398, sc-20650).
//
// It is ONE component on purpose. The two ownerships share the validation surface, the queued-job
// progress cards, cancel, retry and the refusal rendering; the only thing that differs is what the
// user names — a checkpoint inside a library they already keep, or a transfer SceneWorks performs.
// Two panels would have meant two places for a refusal to be swallowed, and the epic's whole point
// is that a checkpoint's ownership is a choice rather than a fork in the product.
//
// Everything the panel needs from the outside is injected, which is what lets the tests drive the
// full flow — including the desktop bridge — without a transport:
//   `library`     — the six library-root routes.
//   `pickFolder`  — the native folder chooser. Defaults to the desktop bridge's `choose_folder` and
//                   is absent in a remote browser, where the path is typed instead.
//   `onImportModel` — the app's existing `createModelImportJob`. BOTH ownerships end here.
//
// The panel opens COLLAPSED. The Model Manager is a busy page and this is a disclosure on it; it is
// a button + labelled region rather than a `<details>` element so the open state is assertable by
// role and so the screen's "no collapsible cards" invariant is untouched.

const DEFAULT_LIBRARY = {
  fetchRoots: fetchLibraryRoots,
  approve: approveLibraryRoot,
  update: updateLibraryRoot,
  remove: removeLibraryRoot,
  scan: scanLibraryRoot,
  rescan: rescanLibraryCheckpoint,
};

const NEUTRAL = Object.freeze({ tone: "neutral", text: "", detail: "", reason: null });

function toneClass(tone) {
  if (tone === "success") return "inline-success";
  if (tone === "error") return "inline-warning";
  return "inline-note";
}

// Every failure that reaches the user goes through here, so no call site can quietly turn a typed
// refusal into a default. `detail` carries the store's `[checkpoint-plan:<code>] …` sentence, which
// is where the actionable evidence lives (the inspector's diagnostics, the two drift digests).
function failureMessage(error) {
  const described = describeRefusal(error);
  return {
    tone: "error",
    text: isLocalOnlyRefusal(error)
      ? "A model library can only be added or relinked from SceneWorks running on this machine."
      : described.message,
    detail: isLocalOnlyRefusal(error) ? described.message : "",
    reason: described.reason,
  };
}

export function CheckpointImportPanel({
  token,
  families = [],
  models = [],
  // `null` means "not looked up", which is NOT the same as "looked up and none stored". The
  // credential notice only speaks when the caller actually read the keychain, so a screen that
  // never loads credentials cannot make the panel claim a credential is missing.
  credentials = null,
  macCapabilities,
  pendingJobs = [],
  completedJobs = [],
  onImportModel,
  onCancelJob,
  onRetryJob,
  onOpenQueue,
  onRefreshCatalog,
  onOpenSettings,
  compact = false,
  defaultOpen = false,
  repairRequest = null,
  library = DEFAULT_LIBRARY,
  pickFolder = isDesktop ? () => tauriInvoke("choose_folder") : null,
  headingId = "checkpoint-import-heading",
}) {
  const [open, setOpen] = useState(defaultOpen);
  const [ownership, setOwnership] = useState(OWNERSHIP_LINKED);
  // The open panel's ownership choice, for the help icon (SW-7503). The panel serves both UIs;
  // each shell ignores the report addressed to the other mode.
  const helpFacets = { import: open ? ownership : null };
  useHelpSubView(modelsHelp, helpFacets);
  useHelpSubView(simpleModelsHelp, helpFacets);
  // TWO independent operation tracks, because they run concurrently and neither may speak for the
  // other. A library scan resolving mid-import used to clear `busy` (re-enabling the submit button
  // under a running import) and overwrite the import's error with its own success — which took the
  // "Try again" button away while `lastAttempt` was still the thing that failed.
  const [message, setMessage] = useState(NEUTRAL); // library-lifecycle track
  const [busy, setBusy] = useState(""); // library-lifecycle track
  const [importMessage, setImportMessage] = useState(NEUTRAL); // import track
  const [importBusy, setImportBusy] = useState(false); // import track

  // Linked state.
  const [roots, setRoots] = useState([]);
  const [rootsLoaded, setRootsLoaded] = useState(false);
  const [activeRootId, setActiveRootId] = useState("");
  const [scan, setScan] = useState(null);
  const [pathDraft, setPathDraft] = useState("");
  // Adding a library and renaming an existing one can be visible at the same
  // time. Keep their drafts separate so opening/cancelling a rename never
  // overwrites the name prepared for the next library.
  const [addLabelDraft, setAddLabelDraft] = useState("");
  const [renameLabelDraft, setRenameLabelDraft] = useState("");
  const [renaming, setRenaming] = useState("");
  const [linkedDeclarations, setLinkedDeclarations] = useState({});

  // H3 is the supported video import. Architecture detection cannot establish its trained
  // conditioning partition, so both compatibility fields start unselected.
  const [managed, setManaged] = useState({
    kind: "upload",
    file: null,
    path: "",
    url: "",
    repo: "",
    revision: "",
    expectedSha256: "",
    modelVersionId: "",
    fileId: "",
    name: "",
    family: "",
    type: "image",
    baseModel: "",
    minimaxH3Partition: "",
  });
  const [repairModelId, setRepairModelId] = useState(null);
  const consumedRepairRequest = useRef(null);
  useEffect(() => {
    const model = repairRequest?.model;
    if (!model || model.importedSource?.ownershipMode !== "managed" || consumedRepairRequest.current === repairRequest) return;
    consumedRepairRequest.current = repairRequest;
    setRepairModelId(model.id);
    setOpen(true);
    setOwnership(OWNERSHIP_MANAGED);
    // Only seed an untouched declaration. The source chooser and any existing draft stay the
    // user's; a repair never guesses a source path/partition or submits anything automatically.
    setManaged((current) => current.family ? current : ({
      ...current,
      name: current.name || model.name || "",
      family: model.family || "",
      type: model.type || "image",
      baseModel: current.baseModel || model.importedSource.baseModel || "",
      minimaxH3Partition: current.minimaxH3Partition || model.importedSource.declaredPartition || "",
    }));
  }, [repairRequest]);
  const [fileInputKey, setFileInputKey] = useState(0);
  // The last submission, kept so "Try again" re-sends exactly what failed rather than whatever the
  // form happens to hold by then.
  const [lastAttempt, setLastAttempt] = useState(null);
  const importFamilies = useMemo(
    () => Array.from(new Set([...families, ...models.filter((model) => model.family === "minimax-h3").map((model) => model.family)])).sort(),
    [families, models],
  );
  const isH3Import = managed.family === "minimax-h3";
  const isMossImport = isMossFamily(managed.family);
  const compatibleMossBases = models.filter((model) => MOSS_IMPORT_BASES.includes(model.id));
  const compatibleH3Bases = models.filter((model) => ["minimax_h3", "minimax_h3_ref"].includes(model.id));

  const modelsByCheckpoint = useMemo(() => {
    const index = new Map();
    for (const model of models) {
      const id = modelCheckpointId(model);
      if (id) index.set(id, model);
    }
    return index;
  }, [models]);

  const loadRoots = useCallback(async () => {
    setBusy("roots");
    try {
      const response = await library.fetchRoots(token);
      const next = Array.isArray(response?.roots) ? response.roots : [];
      setRoots(next);
      setRootsLoaded(true);
      setMessage((current) => (current.tone === "error" ? NEUTRAL : current));
      return next;
    } catch (error) {
      setMessage(failureMessage(error));
      setRootsLoaded(true);
      return null;
    } finally {
      setBusy("");
    }
  }, [library, token]);

  useEffect(() => {
    if (!open || ownership !== OWNERSHIP_LINKED || rootsLoaded) return;
    loadRoots();
  }, [open, ownership, rootsLoaded, loadRoots]);

  const runScan = useCallback(
    async (rootId) => {
      // Drop the previous root's result BEFORE the await: `activeRootId` moves synchronously, so
      // leaving the old `scan` on screen would render one root's candidates under another root's
      // id. Nothing rendered from `scan` reads `activeRootId` any more, and nothing is rendered at
      // all until the new root's answer arrives.
      setScan(null);
      setActiveRootId(rootId);
      setBusy(`scan:${rootId}`);
      try {
        const result = await library.scan(token, rootId);
        setScan(result);
        setMessage(NEUTRAL);
        return result;
      } catch (error) {
        setScan(null);
        setMessage(failureMessage(error));
        return null;
      } finally {
        setBusy("");
      }
    },
    [library, token],
  );

  // A library the user has to press a button to look inside is a library whose Needs Relink /
  // Needs Rescan state they never see. The first root scans as soon as the roots load, so the
  // states that require an action are on screen at the moment the panel opens.
  useEffect(() => {
    if (!open || ownership !== OWNERSHIP_LINKED || !rootsLoaded) return;
    if (activeRootId || roots.length === 0) return;
    runScan(roots[0].rootId);
  }, [open, ownership, rootsLoaded, activeRootId, roots, runScan]);

  async function choosePath(setter) {
    if (!pickFolder) return;
    const picked = await pickFolder().catch(() => null);
    if (picked) setter(String(picked));
  }

  async function addLibrary() {
    const path = pathDraft.trim();
    if (!path) {
      setMessage({ ...NEUTRAL, tone: "error", text: "Choose the folder your checkpoints live in." });
      return;
    }
    setBusy("approve");
    try {
      const root = await library.approve(token, { path, label: addLabelDraft.trim() || undefined });
      setPathDraft("");
      setAddLabelDraft("");
      const next = await loadRoots();
      setMessage({ ...NEUTRAL, tone: "success", text: `Added ${root?.displayLabel ?? path}.` });
      if (root?.rootId) await runScan(root.rootId);
      return next;
    } catch (error) {
      setMessage(failureMessage(error));
      return null;
    } finally {
      setBusy("");
    }
  }

  async function relinkRoot(rootId) {
    let path = pathDraft.trim();
    if (pickFolder) {
      const picked = await pickFolder().catch(() => null);
      if (picked) path = String(picked);
    }
    if (!path) {
      setMessage({ ...NEUTRAL, tone: "error", text: "Choose where this library lives now." });
      return;
    }
    setBusy(`relink:${rootId}`);
    try {
      await library.update(token, rootId, { path });
      setPathDraft("");
      await loadRoots();
      await runScan(rootId);
      setMessage({ ...NEUTRAL, tone: "success", text: "Library relinked. Its checkpoints are selectable again." });
      onRefreshCatalog?.();
    } catch (error) {
      setMessage(failureMessage(error));
    } finally {
      setBusy("");
    }
  }

  async function renameRoot(rootId) {
    const label = renameLabelDraft.trim();
    if (!label) {
      setMessage({ ...NEUTRAL, tone: "error", text: "Enter a name for this library." });
      return;
    }
    setBusy(`rename:${rootId}`);
    try {
      await library.update(token, rootId, { label });
      setRenaming("");
      setRenameLabelDraft("");
      await loadRoots();
      setMessage({ ...NEUTRAL, tone: "success", text: "Library renamed." });
    } catch (error) {
      setMessage(failureMessage(error));
    } finally {
      setBusy("");
    }
  }

  async function forgetRoot(root) {
    const copy = rootRemovalCopy(root, activeRootId === root.rootId ? scan : null);
    if (!(await appConfirm({ ...copy, cancelLabel: "Cancel", tone: "danger" }))) return;
    setBusy(`forget:${root.rootId}`);
    try {
      const result = await library.remove(token, root.rootId);
      if (activeRootId === root.rootId) {
        setActiveRootId("");
        setScan(null);
      }
      await loadRoots();
      const dropped = result?.removedCheckpoints?.length ?? 0;
      setMessage({
        ...NEUTRAL,
        tone: "success",
        text: `SceneWorks forgot this library${dropped ? ` and ${dropped} checkpoint record${dropped === 1 ? "" : "s"}` : ""}. Your files were not touched.`,
      });
      onRefreshCatalog?.();
    } catch (error) {
      setMessage(failureMessage(error));
    } finally {
      setBusy("");
    }
  }

  async function rescanCheckpoint(rootId, relativePath) {
    setBusy(`rescan:${relativePath}`);
    try {
      const status = await library.rescan(token, rootId, relativePath);
      await runScan(rootId);
      setMessage(
        status?.state === "ready"
          ? { ...NEUTRAL, tone: "success", text: `${relativePath} is selectable again.` }
          : { ...NEUTRAL, tone: "error", text: status?.detail || `${relativePath} still cannot be used.`, reason: status?.state ?? null },
      );
      onRefreshCatalog?.();
    } catch (error) {
      setMessage(failureMessage(error));
    } finally {
      setBusy("");
    }
  }

  // BOTH ownerships submit here. One queue, one progress surface, one retry.
  async function submit(attempt) {
    if (!onImportModel) return;
    setLastAttempt(attempt);
    setImportBusy(true);
    setImportMessage({ ...NEUTRAL, tone: "neutral", text: attempt.file ? "Uploading the checkpoint before queueing." : "Validating and queueing." });
    try {
      const job = await onImportModel(attempt.file ? { ...attempt.body, file: attempt.file } : attempt.body);
      const modelId = job?.payload?.modelId;
      // The detector's verdict, when the user left family on Auto-detect (sc-14020). Reported
      // because "which family did this turn out to be" is the one thing an auto-detected import
      // leaves the user unable to predict.
      const resolvedFamily = job?.payload?.manifestEntry?.family;
      const detected = !attempt.body.family && resolvedFamily ? ` Detected family: ${normalizeLoraFamily(resolvedFamily)}.` : "";
      setImportMessage({
        ...NEUTRAL,
        tone: "success",
        text: `${modelId ? `Import queued for ${modelId}.` : "Import queued."}${detected}`,
      });
      if (attempt.file) setFileInputKey((current) => current + 1);
      setManaged((current) => ({ ...current, file: null, path: "", url: "", repo: "", name: "" }));
    } catch (error) {
      setImportMessage(failureMessage(error));
    } finally {
      setImportBusy(false);
    }
  }

  // Linked compatibility belongs to the rendered candidate, never to hidden managed form state.
  // The scan establishes architecture only; its H3 partition remains an explicit user declaration.
  //
  // The root id comes from the RENDERED scan, never from `activeRootId`: starting a second root's
  // scan moves `activeRootId` immediately, and a click landing in that window would otherwise post
  // the candidate the user is looking at under the other root's id.
  function submitLinked(candidate) {
    const rootId = scan?.root?.rootId ?? "";
    const relativePath = candidate.candidate.relativePath;
    const headerFamily = candidate.candidate.headerFamily;
    const declared = linkedDeclarations[JSON.stringify([rootId, relativePath])];
    const declaration = headerFamily === "minimax-h3"
      ? { family: "minimax-h3", type: "video", ...declared }
      : isMossFamily(headerFamily) ? { family: headerFamily, ...declared } : {};
    const problem = modelCompatibilityProblem(declaration);
    if (problem) {
      setImportMessage({ ...NEUTRAL, tone: "error", text: problem });
      return;
    }
    return submit({
      body: linkedImportBody({
        rootId: scan?.root?.rootId ?? "",
        relativePath: candidate.candidate.relativePath,
        name: candidate.candidate.relativePath.split("/").pop(),
        ...declaration,
      }),
    });
  }

  function submitManaged(event) {
    event?.preventDefault?.();
    const problem = managedSourceProblem(managed);
    if (problem) {
      setImportMessage({ ...NEUTRAL, tone: "error", text: problem });
      return;
    }
    return submit({
      body: { ...managedImportBody(managed), ...(repairModelId ? { repairModelId, modelId: repairModelId } : {}) },
      file: managed.kind === "upload" ? managed.file : null,
    });
  }

  const managedSource = MANAGED_SOURCES.find((source) => source.kind === managed.kind) ?? MANAGED_SOURCES[0];
  const credentialHost = MANAGED_SOURCE_CREDENTIAL_HOST[managed.kind] ?? null;
  const credentialsKnown = Array.isArray(credentials);
  const credentialMissing = credentialHost && credentialsKnown ? !hasPresentCredential(credentials, credentialHost) : false;

  return (
    <section aria-labelledby={headingId} className={compact ? "checkpoint-import compact" : "checkpoint-import"}>
      <h3 className="checkpoint-import-heading" id={headingId}>
        Add a model
      </h3>
      <button
        aria-controls="checkpoint-import-body"
        aria-expanded={open}
        className="checkpoint-import-toggle"
        onClick={() => setOpen((current) => !current)}
        type="button"
      >
        {open ? "Hide options" : "Add a model"}
      </button>

      {open ? (
        <div className="checkpoint-import-body" id="checkpoint-import-body">
          <div aria-label="Model ownership" className="checkpoint-ownership" role="radiogroup">
            {OWNERSHIP_CHOICES.map((choice) => (
              <button
                aria-checked={ownership === choice.id}
                className={ownership === choice.id ? "checkpoint-ownership-choice active" : "checkpoint-ownership-choice"}
                key={choice.id}
                onClick={() => { setOwnership(choice.id); if (choice.id === OWNERSHIP_LINKED) setRepairModelId(null); }}
                role="radio"
                type="button"
              >
                <span className="checkpoint-ownership-label">{choice.label}</span>
                <span className="checkpoint-ownership-summary">{choice.summary}</span>
              </button>
            ))}
          </div>

          {ownership === OWNERSHIP_LINKED
            ? renderLinked()
            : renderManaged()}

          <p aria-live="polite" className={`${toneClass(message.tone)} checkpoint-library-status`} role="status">
            {message.text}
          </p>
          {message.detail ? <p className="checkpoint-import-detail">{message.detail}</p> : null}
          <p aria-live="polite" className={`${toneClass(importMessage.tone)} checkpoint-import-status`} role="status">
            {importMessage.text}
          </p>
          {importMessage.detail ? <p className="checkpoint-import-detail">{importMessage.detail}</p> : null}
          {/* Gated on the IMPORT track's tone: "Try again" re-POSTs `lastAttempt`, so offering it
              beside a library failure (a relink that was refused, say) would re-send an unrelated
              import the user has moved on from. */}
          {importMessage.tone === "error" && lastAttempt ? (
            <button disabled={importBusy} onClick={() => submit(lastAttempt)} type="button">
              Try again
            </button>
          ) : null}
        </div>
      ) : null}

      {/* Progress and duplicate warnings sit OUTSIDE the disclosure. An import already running is
          not an option the user is choosing between — collapsing it away would hide a job that is
          consuming the machine, and hide the cancel button that stops it. */}
      {pendingJobs.length ? (
        <div className="checkpoint-import-progress">
          <strong>Imports in progress</strong>
          <div className="local-job-stack">
            {pendingJobs.map((job) => (
              <WorkerProgressCard
                job={job}
                key={job.id}
                onCancel={onCancelJob}
                onOpenQueue={onOpenQueue}
                onRetry={onRetryJob}
              />
            ))}
          </div>
        </div>
      ) : null}

      {completedJobs
        .map((job) => ({ job, warning: duplicateWarningText(job) }))
        .filter((entry) => entry.warning)
        .map((entry) => (
          <p className="inline-note checkpoint-duplicate-warning" key={entry.job.id} role="note">
            {entry.warning}
          </p>
        ))}
    </section>
  );

  function renderLinked() {
    return (
      <div className="checkpoint-linked">
        <div className="checkpoint-linked-add">
          <label>
            Library folder
            <input
              disabled={busy === "approve"}
              onChange={(event) => setPathDraft(event.target.value)}
              placeholder={pickFolder ? "Choose a folder" : "/Volumes/Models/checkpoints"}
              value={pathDraft}
            />
          </label>
          {pickFolder ? (
            <button onClick={() => choosePath(setPathDraft)} type="button">
              Choose folder
            </button>
          ) : null}
          <label>
            Name
            <input
              disabled={busy === "approve"}
              onChange={(event) => setAddLabelDraft(event.target.value)}
              placeholder="Optional"
              value={addLabelDraft}
            />
          </label>
          <button disabled={busy === "approve"} onClick={addLibrary} type="button">
            Add library
          </button>
        </div>

        {roots.length === 0 && rootsLoaded ? (
          <p className="checkpoint-empty">
            No linked libraries yet. Point SceneWorks at a folder of checkpoints — the files stay where they are.{" "}
            <HelpLink anchor="use-existing-model-library" topic="models">How linked libraries work</HelpLink>
          </p>
        ) : null}

        <ul aria-label="Linked libraries" className="checkpoint-root-list">
          {roots.map((root) => (
            <li className="checkpoint-root" key={root.rootId}>
              <div className="checkpoint-root-head">
                <span className="checkpoint-root-label">{root.displayLabel ?? root.label ?? root.path}</span>
                <span className="checkpoint-root-path">{root.path}</span>
              </div>
              <div className="checkpoint-root-actions">
                <button disabled={busy === `scan:${root.rootId}`} onClick={() => runScan(root.rootId)} type="button">
                  {busy === `scan:${root.rootId}` ? "Scanning…" : "Rescan library"}
                </button>
                <button disabled={busy === `relink:${root.rootId}`} onClick={() => relinkRoot(root.rootId)} type="button">
                  Relink library
                </button>
                <button onClick={() => { setRenaming(root.rootId); setRenameLabelDraft(root.label ?? ""); }} type="button">
                  Rename
                </button>
                <button disabled={busy === `forget:${root.rootId}`} onClick={() => forgetRoot(root)} type="button">
                  Remove library
                </button>
              </div>
              {renaming === root.rootId ? (
                <div className="checkpoint-root-rename">
                  <label>
                    New name
                    <input onChange={(event) => setRenameLabelDraft(event.target.value)} value={renameLabelDraft} />
                  </label>
                  <button disabled={busy === `rename:${root.rootId}`} onClick={() => renameRoot(root.rootId)} type="button">
                    Save name
                  </button>
                  <button onClick={() => { setRenaming(""); setRenameLabelDraft(""); }} type="button">
                    Cancel rename
                  </button>
                </div>
              ) : null}
            </li>
          ))}
        </ul>

        {scan ? renderScan() : null}
      </div>
    );
  }

  function renderScan() {
    // The root directory is not there. Every checkpoint under it is Needs Relink — a lifecycle
    // state with a button, NOT a missing model. Saying "not installed" here would invite the user
    // to re-download bytes that are sitting on a drive they only have to plug back in.
    if (scan.available === false) {
      return (
        <div className="checkpoint-scan checkpoint-scan-unavailable" role="group" aria-label="Library needs relink">
          <p className="checkpoint-state-headline">Needs relink</p>
          <p>
            This library’s folder is not available right now — it was moved, renamed, or its drive is not attached.
            Nothing was lost, and its models are all still installed.
          </p>
          <button disabled={busy === `relink:${scan.root.rootId}`} onClick={() => relinkRoot(scan.root.rootId)} type="button">
            Relink library
          </button>
        </div>
      );
    }
    const candidates = scan.candidates ?? [];
    return (
      <div className="checkpoint-scan">
        <ul aria-label="Checkpoints in this library" className="checkpoint-candidate-list">
          {candidates.map((entry) => renderCandidate(entry))}
        </ul>
        {candidates.length === 0 ? <p className="checkpoint-empty">No checkpoints found in this library.</p> : null}
        {(scan.unmatched ?? []).length ? (
          <div className="checkpoint-unmatched" role="group" aria-label="Checkpoints no longer found">
            <p className="checkpoint-state-headline">Needs rescan</p>
            <p>
              SceneWorks has records for these checkpoints but did not find them in the library this time. They were
              renamed, moved, or replaced, and their SceneWorks records are intact.
            </p>
            <ul>
              {scan.unmatched.map((status) => (
                <li key={status.checkpointId}>
                  <span>{status.relativePath}</span>
                  <button
                    disabled={busy === `rescan:${status.relativePath}`}
                    onClick={() => rescanCheckpoint(status.rootId, status.relativePath)}
                    type="button"
                  >
                    Rescan checkpoint
                  </button>
                  {status.detail ? <span className="checkpoint-import-detail">{status.detail}</span> : null}
                </li>
              ))}
            </ul>
          </div>
        ) : null}
        {(scan.diagnostics ?? []).length ? (
          <ul aria-label="Library scan notes" className="checkpoint-diagnostics">
            {scan.diagnostics.map((diagnostic, index) => (
              <li key={`${diagnostic.code ?? "note"}-${index}`}>{diagnostic.message ?? diagnostic.code}</li>
            ))}
          </ul>
        ) : null}
      </div>
    );
  }

  function renderCandidate(entry) {
    // Same rule as `submitLinked`: the correction acts on the root whose scan is ON SCREEN.
    const renderedRootId = scan?.root?.rootId ?? "";
    const candidate = entry.candidate ?? {};
    const correction = linkedCorrection(entry.status);
    const model = entry.status ? modelsByCheckpoint.get(entry.status.checkpointId) : null;
    const chips = model ? modelCapabilityChips(model) : [];
    const block = model ? modelBlock(model, macCapabilities) : null;
    const declarationKey = JSON.stringify([renderedRootId, candidate.relativePath]);
    return (
      <li className="checkpoint-candidate" key={entry.checkpointId ?? candidate.relativePath}>
        <div className="checkpoint-candidate-head">
          <span className="checkpoint-candidate-path">{candidate.relativePath}</span>
          <span className="checkpoint-candidate-meta">
            {[
              candidate.container,
              candidate.sizeBytes ? formatBytes(candidate.sizeBytes) : null,
              candidate.headerFamily,
              candidate.headerRole,
              candidate.quantization,
            ]
              .filter(Boolean)
              .join(" · ")}
          </span>
        </div>
        {chips.length ? (
          <ul aria-label={`${candidate.relativePath} capabilities`} className="model-capabilities">
            {chips.map((chip) => (
              <li className="chip" key={chip}>
                {chip}
              </li>
            ))}
          </ul>
        ) : null}
        {block?.blocked ? <p className="inline-warning checkpoint-eligibility">{block.text}</p> : null}
        {correction ? (
          <div className="checkpoint-candidate-correction" role="group" aria-label={`${candidate.relativePath} ${correction.headline}`}>
            <p className="checkpoint-state-headline">{correction.headline}</p>
            <p>{correction.summary}</p>
            {correction.detail ? <p className="checkpoint-import-detail">{correction.detail}</p> : null}
            <button
              disabled={busy === `rescan:${candidate.relativePath}` || busy === `relink:${renderedRootId}`}
              onClick={() =>
                correction.action === "relink"
                  ? relinkRoot(renderedRootId)
                  : rescanCheckpoint(renderedRootId, candidate.relativePath)
              }
              type="button"
            >
              {correction.label}
            </button>
          </div>
        ) : null}
        {candidate.headerFamily === "minimax-h3" ? renderH3Declaration(
          linkedDeclarations[declarationKey] ?? {},
          (field, value) => setLinkedDeclarations((current) => ({
            ...current,
            [declarationKey]: { ...current[declarationKey], [field]: value },
          })),
          `${candidate.relativePath} compatibility`,
        ) : null}
        {isMossFamily(candidate.headerFamily) ? renderMossDeclaration(
          linkedDeclarations[declarationKey]?.baseModel,
          (baseModel) => setLinkedDeclarations((current) => ({ ...current, [declarationKey]: { baseModel } })),
          `${candidate.relativePath} compatibility`,
        ) : null}
        {entry.selectable ? (
          <button disabled={importBusy} onClick={() => submitLinked(entry)} type="button">
            Use this checkpoint
          </button>
        ) : correction ? null : (
          <p className="checkpoint-candidate-unselectable">
            SceneWorks has only read this file’s header. Selecting it reads the whole file first, which is what makes it
            safe to run.
            <button disabled={importBusy} onClick={() => submitLinked(entry)} type="button">
              Validate and use
            </button>
          </p>
        )}
      </li>
    );
  }

  function renderH3Declaration(declaration, onChange, label = "MiniMax-H3 compatibility") {
    return (
      <div aria-label={label} className="models-import-grid checkpoint-h3-declaration" role="group">
        <label>
          Compatible base model
          <select onChange={(event) => onChange("baseModel", event.target.value)} value={declaration.baseModel ?? ""}>
            <option value="">Select baseModel</option>
            {compatibleH3Bases.map((model) => (
              <option key={model.id} value={model.id}>{model.name ?? model.id}</option>
            ))}
          </select>
        </label>
        <label>
          MiniMax-H3 partition
          <select onChange={(event) => onChange("minimaxH3Partition", event.target.value)} value={declaration.minimaxH3Partition ?? ""}>
            <option value="">Select minimaxH3Partition</option>
            <option value="fl2va">fl2va — first/last frame</option>
            <option value="ref2va">ref2va — reference images</option>
            <option value="hybrid">hybrid — base or references</option>
          </select>
        </label>
        <p className="inline-note checkpoint-h3-compatibility-note">
          Declare the fine-tune’s trained compatibility; tensor shapes identify architecture only.
          fl2va and hybrid require baseModel minimax_h3; ref2va requires minimax_h3_ref.
          Hybrid supports either operation, not simultaneous keyframes and references.
        </p>
      </div>
    );
  }

  // Base and SFT checkpoints have identical tensors, so only the user can say which one a file is.
  function renderMossDeclaration(baseModel, onChange, label = "MOSS-Image compatibility") {
    return (
      <div aria-label={label} className="models-import-grid" role="group">
        <label>
          MOSS-Image version
          <select onChange={(event) => onChange(event.target.value)} value={baseModel ?? ""}>
            <option value="">Select Base or SFT</option>
            {compatibleMossBases.map((model) => (
              <option key={model.id} value={model.id}>{model.name ?? model.id}</option>
            ))}
          </select>
        </label>
        <p className="inline-note">
          Pick the version this file was made from. SFT adds the sampler, scheduler and fast-step choices;
          Base does not have them.
        </p>
      </div>
    );
  }

  function renderManaged() {
    return (
      <form aria-label="Add to SceneWorks" className="checkpoint-managed" onSubmit={submitManaged}>
        {repairModelId ? <div role="status">
          Repairing {repairModelId}. This keeps the selected model ID. The original installation stays protected until the replacement is validated and published.
          <button type="button" disabled={importBusy} onClick={() => setRepairModelId(null)}>Cancel repair</button>
        </div> : null}
        <div aria-label="Where the checkpoint comes from" className="segmented-control compact-segment" role="radiogroup">
          {MANAGED_SOURCES.map((source) => (
            <button
              aria-checked={managed.kind === source.kind}
              className={managed.kind === source.kind ? "active" : ""}
              key={source.kind}
              onClick={() => setManaged((current) => ({ ...current, kind: source.kind }))}
              role="radio"
              type="button"
            >
              {source.label}
            </button>
          ))}
        </div>
        <p className="checkpoint-source-hint">{managedSource.hint}</p>

        <div className="models-import-grid">
          {managed.kind === "upload" ? (
            <label>
              Model File
              <span className="file-picker-row">
                <span className="file-upload-button">
                  Choose
                  <input
                    accept=".safetensors,.ckpt,.pt,.bin"
                    key={fileInputKey}
                    onChange={(event) => setManaged((current) => ({ ...current, file: event.target.files?.[0] ?? null }))}
                    type="file"
                  />
                </span>
                <span className="selected-file-name">{managed.file?.name ?? "No file selected"}</span>
              </span>
            </label>
          ) : null}
          {managed.kind === "localPath" ? (
            <label>
              Source path
              <input
                onChange={(event) => setManaged((current) => ({ ...current, path: event.target.value }))}
                placeholder="/Users/you/Downloads/model.safetensors"
                value={managed.path}
              />
            </label>
          ) : null}
          {managed.kind === "localPath" && pickFolder ? (
            <button
              onClick={() => choosePath((value) => setManaged((current) => ({ ...current, path: value })))}
              type="button"
            >
              Choose source folder
            </button>
          ) : null}
          {managed.kind === "url" || managed.kind === "civitai" ? (
            <label>
              {managed.kind === "civitai" ? "Civitai URL" : "Source URL"}
              <input
                onChange={(event) => setManaged((current) => ({ ...current, url: event.target.value }))}
                placeholder="https://..."
                value={managed.url}
              />
            </label>
          ) : null}
          {managed.kind === "civitai" ? (
            <>
              <label>
                Model version id
                <input
                  onChange={(event) => setManaged((current) => ({ ...current, modelVersionId: event.target.value }))}
                  placeholder="Optional"
                  value={managed.modelVersionId}
                />
              </label>
              <label>
                File id
                <input
                  onChange={(event) => setManaged((current) => ({ ...current, fileId: event.target.value }))}
                  placeholder="Optional"
                  value={managed.fileId}
                />
              </label>
            </>
          ) : null}
          {managed.kind === "huggingFace" ? (
            <>
              <label>
                Hugging Face repo
                <input
                  onChange={(event) => setManaged((current) => ({ ...current, repo: event.target.value }))}
                  placeholder="owner/name"
                  value={managed.repo}
                />
              </label>
              <label>
                Revision
                <input
                  onChange={(event) => setManaged((current) => ({ ...current, revision: event.target.value }))}
                  placeholder="Optional"
                  value={managed.revision}
                />
              </label>
            </>
          ) : null}
          {managed.kind === "url" || managed.kind === "civitai" ? (
            <label>
              Expected SHA-256
              <input
                onChange={(event) => setManaged((current) => ({ ...current, expectedSha256: event.target.value }))}
                placeholder="Optional"
                value={managed.expectedSha256}
              />
            </label>
          ) : null}
          <label>
            Type
            <select
              onChange={(event) => setManaged((current) => ({
                ...current,
                type: event.target.value,
                family: "",
                baseModel: "",
                minimaxH3Partition: "",
              }))}
              value={managed.type}
            >
              <option value="image">Image</option>
              <option value="video">Video</option>
            </select>
          </label>
          <label>
            Family
            <select
              disabled={!importFamilies.length}
              onChange={(event) => {
                const family = event.target.value;
                const familyType = family === "minimax-h3" ? "video"
                  : models.find((model) => model.family === family && ["image", "video"].includes(model.type))?.type ?? "image";
                setManaged((current) => ({
                  ...current,
                  family,
                  type: family ? familyType : current.type,
                  baseModel: "",
                  minimaxH3Partition: "",
                }));
              }}
              value={managed.family}
            >
              {importFamilies.length ? (
                <>
                  <option value="">Auto-detect</option>
                  {importFamilies.map((family) => (
                    <option key={family} value={family}>
                      {family}
                    </option>
                  ))}
                </>
              ) : (
                <option value="">No known families</option>
              )}
            </select>
          </label>
          {managed.type === "video" && !managed.family ? (
            <p className="inline-note">
              For MiniMax-H3, choose family minimax-h3 to declare its compatible base model and partition.
            </p>
          ) : null}
          {isH3Import ? renderH3Declaration(managed, (field, value) =>
            setManaged((current) => ({ ...current, [field]: value })),
          ) : null}
          {managed.type === "image" && !managed.family ? (
            <p className="inline-note">
              Auto-detect adds a MOSS-Image file as Base. For an SFT file, choose the MOSS-Image family first.
            </p>
          ) : null}
          {isMossImport ? renderMossDeclaration(managed.baseModel, (baseModel) =>
            setManaged((current) => ({ ...current, baseModel })),
          ) : null}
          <label>
            Name
            <input
              onChange={(event) => setManaged((current) => ({ ...current, name: event.target.value }))}
              placeholder="Optional"
              value={managed.name}
            />
          </label>
          <button disabled={importBusy} type="submit">
            {importBusy ? "Queueing…" : repairModelId ? "Repair selected model" : "Queue Import"}
          </button>
        </div>
        {/* Only speaks when the caller actually read the keychain (`credentials` is an array).
            With `null` — a screen that never looked — the panel says nothing rather than telling
            the user a credential is missing it never went looking for. */}
        {credentialHost && credentialsKnown ? (
          credentialMissing ? (
            <p className="inline-note checkpoint-credential-notice">
              No {credentialHost} credential is stored. A gated or paid download will be refused until you add one in
              Settings.
              {onOpenSettings ? (
                <button onClick={onOpenSettings} type="button">
                  Add token in Settings
                </button>
              ) : null}
            </p>
          ) : (
            <p className="inline-note checkpoint-credential-notice">
              A {credentialHost} credential is stored. Gated and paid downloads will use it.
            </p>
          )
        ) : null}
      </form>
    );
  }
}
