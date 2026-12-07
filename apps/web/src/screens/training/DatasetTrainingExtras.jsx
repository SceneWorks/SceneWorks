import React, { useLayoutEffect, useRef, useState } from "react";

import { AssetThumbnail } from "../../components/assetMedia.jsx";
import { Icon } from "../../components/Icons.jsx";
import { Modal } from "../../components/Modal.jsx";
import { errorMessage } from "../../errorMessage.js";
import { itemSplit } from "../../training/irisCurricula.js";
import { imageAssetName } from "../../training/datasetHelpers.js";
import { itemSidecarState, matchSidecarFiles } from "../../training/irisTaskOptions.js";
import { SUBJECT_MASK_ACCEPT } from "../../training/subjectMasks.js";

// Training extras (SW-7468): the files and flags some trainers read besides an item's image and
// caption, one row per item and one column per extra. It replaces the per-card Holdout, subject-mask
// and LTX controls and the old "Iris sidecars" disclosure (sc-25687 / sc-25688), and keeps each one's
// handler, saved field and enable rule:
//   Holdout        → onToggleHoldout(selectionId, on)  → the item's `split` on save (Iris only)
//   Subject mask   → onUploadMask(asset, file) / onRemoveMask(asset) → POST / DELETE …/items/:id/subject-mask (image sets)
//   Depth map      → onIrisSidecar(item, "depth", file, { scale, minDepth, maxDepth }) → irisDepth.path
//   Valid mask     → onIrisSidecar(item, "mask", file)     → irisDepth.maskPath
//   Degraded input → onIrisSidecar(item, "degraded", file) → irisDegradedImage
//   LTX bundle     → onUploadPreparedBundle(asset, file) / onRemovePreparedBundle(asset) → ltxPreparedBundlePath
// Every file cell attaches, replaces and removes; like an Iris file, a removal applies at once. A
// column shows when any item has that extra or the user turns it on; LTX starts on for clip sets.

const SIDECAR = {
  depth: {
    label: "Depth map", plural: "depth maps", accept: ".npy,.png",
    format: "An aligned .npy or grayscale PNG depth map.",
    match: "photo.npy, photo_depth.png and photo.depth.png attach to photo.png.",
  },
  mask: {
    label: "Valid mask", plural: "valid masks", accept: ".npy,.png",
    format: "The depth map's valid-pixel mask: an aligned .npy or grayscale PNG.",
    match: "photo.npy, photo_mask.png and photo.mask.png attach to photo.png.",
  },
  degraded: {
    label: "Degraded input", plural: "degraded inputs", accept: ".png,.jpg,.jpeg,.webp",
    format: "The restoration input: the image at 1× or an integer downscale.",
    match: "photo.jpg attaches to photo.png.",
  },
};
const DEPTH_FIELDS = [
  ["scale", "Depth scale (e.g. 0.001 for mm PNG)"],
  ["minDepth", "Min valid depth"],
  ["maxDepth", "Max valid depth"],
];
const LTX_ACCEPT = ".safetensors,application/octet-stream";
const HOLDOUT_TITLE = "Iris training: a holdout item is never trained on; it is the holdout set the run validates against.";
const SAVE_FIRST = "Save the dataset first";
const COLUMNS = [
  { id: "holdout", label: "Holdout", toggle: "Holdout · Iris" },
  { id: "subjectMask", label: "Subject mask", toggle: "Subject mask" },
  { id: "depth", label: "Depth map", toggle: "Depth map · Iris depth", kind: "depth" },
  { id: "mask", label: "Valid mask", toggle: "Valid mask · Iris depth", kind: "mask" },
  { id: "degraded", label: "Degraded input", toggle: "Degraded input · Iris restoration", kind: "degraded" },
  { id: "ltx", label: "LTX prepared bundle", toggle: "LTX prepared bundle" },
];

function fileExtension(path) {
  return /\.[a-z0-9]+$/i.exec(String(path ?? ""))?.[0].toLowerCase() ?? "Attached";
}

function sidecarPath(item, kind) {
  if (kind === "depth") return item?.irisDepth?.path;
  if (kind === "mask") return item?.irisDepth?.maskPath;
  return item?.irisDegradedImage;
}

// A file picker behind a real button, so the keyboard reaches it; the hidden input does the choosing.
function FilePick({ children, accept, ariaLabel, disabled, title, className, multiple = false, onFiles }) {
  const input = useRef(null);
  return (
    <>
      <button aria-label={ariaLabel} className={className} disabled={disabled} onClick={() => input.current?.click()} title={title} type="button">
        {children}
      </button>
      <input
        accept={accept}
        aria-label={ariaLabel}
        disabled={disabled}
        hidden
        multiple={multiple}
        onChange={(event) => {
          const files = [...(event.target.files ?? [])];
          event.target.value = "";
          if (files.length) onFiles(files);
        }}
        ref={input}
        type="file"
      />
    </>
  );
}

// A file extra's cell: the attached state with Replace and Remove, or a dashed Attach…. `pick`
// renders the attach/replace control, so a depth cell can open its dialog.
function FileCell({ has, label, attention, stateTitle, busy, error, pick, onRemove, removeLabel, removeDisabled }) {
  return (
    <td>
      {has ? (
        <span className="dataset-extras-cell">
          <span className={["dataset-extras-state", attention ? "attention" : ""].filter(Boolean).join(" ")} title={stateTitle}>
            <span aria-hidden="true" className="dataset-extras-dot" />
            {label}
          </span>
          {pick({ className: "dataset-extras-replace", text: busy ? "Uploading…" : "Replace" })}
          <button aria-label={removeLabel} className="dataset-extras-remove" disabled={removeDisabled} onClick={onRemove} title="Remove" type="button">
            <Icon.Close size={12} />
          </button>
        </span>
      ) : pick({ className: "dataset-extras-attach", text: busy ? "Uploading…" : "Attach…" })}
      {error ? <p className="inline-warning" role="alert">{error}</p> : null}
    </td>
  );
}

// Attach depth maps / valid masks / degraded inputs: by filename for the whole set, or one file for
// one item. Depth scale, min and max live here, where they take effect.
function SidecarAttachDialog({ kind, row, depthFields, onDepthFieldsChange, busy, disabled, status, onFiles, onClose }) {
  const spec = SIDECAR[kind];
  const title = row ? `${spec.label} for ${row.name}` : `Attach ${spec.plural} by filename`;
  return (
    <Modal className="dataset-caption-modal dataset-small-modal" labelledBy="dataset-extras-attach-title" onClose={onClose}>
      <header className="dataset-caption-head">
        <div>
          <p className="eyebrow">Training extras</p>
          <h2 id="dataset-extras-attach-title">{title}</h2>
        </div>
        <button className="modal-close" onClick={onClose} type="button">
          Close
        </button>
      </header>
      <div className="dataset-caption-body">
        <p className="dataset-parquet-copy">{spec.format}{row ? "" : ` Files match items by name: ${spec.match}`}</p>
        {kind === "depth" ? (
          <div className="training-advanced-grid">
            {DEPTH_FIELDS.map(([key, label]) => (
              <label key={key}>
                {label}
                <input
                  onChange={(event) => onDepthFieldsChange({ ...depthFields, [key]: event.target.value })}
                  step="any"
                  type="number"
                  value={depthFields[key] ?? ""}
                />
              </label>
            ))}
          </div>
        ) : null}
        <div>
          <FilePick
            accept={spec.accept}
            ariaLabel={title}
            className="secondary-action strong"
            disabled={busy || disabled}
            multiple={!row}
            onFiles={onFiles}
          >
            {busy ? "Attaching…" : row ? "Choose file…" : "Choose files…"}
          </FilePick>
        </div>
        {status.message ? <p className="inline-success">{status.message}</p> : null}
        {status.error ? <p className="inline-warning">{status.error}</p> : null}
      </div>
      <footer className="dataset-caption-footer">
        <button className="secondary-action" onClick={onClose} type="button">
          Done
        </button>
      </footer>
    </Modal>
  );
}

// Memoized: the panel keeps this table mounted (hidden) beside the caption grid once visited, and
// every prop is stable across caption edits, so typing a caption never re-renders every row.
export const DatasetTrainingExtras = React.memo(function DatasetTrainingExtras({
  rows = [],
  video = false,
  savedItemBySelection,
  holdoutById,
  onToggleHoldout,
  canToggleHoldout = false,
  maskStatusByItemId,
  onUploadMask,
  onRemoveMask,
  onMaskUploaded,
  onUploadPreparedBundle,
  onRemovePreparedBundle,
  onIrisSidecar,
}) {
  const [toggled, setToggled] = useState({});
  const [cellBusy, setCellBusy] = useState({});
  const [cellErrors, setCellErrors] = useState({});
  const [dialog, setDialog] = useState(null);
  const [depthFields, setDepthFields] = useState({});
  const [sidecarBusy, setSidecarBusy] = useState(false);
  const [status, setStatus] = useState({ message: "", error: "" });
  // A sidecar batch belongs to the handler it started with: a new dataset/project/token (a new
  // handler) or an unmount stops it before the next file.
  const batchOwner = useRef(null);
  useLayoutEffect(() => {
    batchOwner.current = {};
    setSidecarBusy(false);
    setStatus({ message: "", error: "" });
    return () => { batchOwner.current = null; };
  }, [onIrisSidecar]);

  const entries = rows.map((asset) => ({
    asset,
    id: asset.id,
    name: asset.displayName ?? imageAssetName(asset),
    item: savedItemBySelection?.get(asset.id),
  }));
  // The same enable rules the card controls had: Holdout while the trainer takes it, subject masks and
  // Iris files on image sets, an LTX bundle on any item.
  const available = {
    holdout: canToggleHoldout && !video && typeof onToggleHoldout === "function",
    subjectMask: !video && typeof onUploadMask === "function",
    depth: !video,
    mask: !video,
    degraded: !video,
    ltx: true,
  };
  const has = {
    holdout: ({ id, item }) => itemSplit(holdoutById, id, item) === "holdout",
    subjectMask: ({ item }) => Boolean(item && maskStatusByItemId?.get(item.id)?.hasMask),
    depth: ({ item }) => itemSidecarState(item).depth,
    mask: ({ item }) => itemSidecarState(item).mask,
    degraded: ({ item }) => itemSidecarState(item).degraded,
    ltx: ({ item }) => Boolean(String(item?.ltxPreparedBundlePath ?? "").trim()),
  };
  const columns = COLUMNS.filter((column) => available[column.id]).map((column) => {
    const count = entries.filter(has[column.id]).length;
    const shown = count > 0 || (toggled[column.id] ?? (column.id === "ltx" && video));
    return { ...column, count, shown, locked: count > 0 };
  });
  const shownColumns = columns.filter((column) => column.shown);
  const savedItems = entries.map((entry) => entry.item).filter((item) => item?.id);

  async function runCell(key, task, fallback) {
    setCellBusy((busy) => ({ ...busy, [key]: true }));
    setCellErrors((errors) => ({ ...errors, [key]: "" }));
    try {
      await task();
    } catch (error) {
      setCellErrors((errors) => ({ ...errors, [key]: errorMessage(error, fallback) }));
    } finally {
      setCellBusy((busy) => ({ ...busy, [key]: false }));
    }
  }

  async function applySidecars(jobs, unmatched = []) {
    const owner = batchOwner.current;
    setSidecarBusy(true);
    setStatus({ message: "", error: "" });
    const errors = [];
    let done = 0;
    for (const { item, kind, file } of jobs) {
      try {
        await onIrisSidecar(item, kind, file, file && kind === "depth" ? depthFields : undefined);
        done += 1;
      } catch (error) {
        errors.push(`${item.displayName ?? item.id}: ${errorMessage(error, "failed")}`);
      }
      if (batchOwner.current !== owner) return;
    }
    setSidecarBusy(false);
    setStatus({
      message: `${done} sidecar change${done === 1 ? "" : "s"} applied.${unmatched.length ? ` No item matched: ${unmatched.join(", ")}.` : ""}`,
      error: errors.join(" · "),
    });
  }

  // A dialog shows the status of the attach it runs, never an earlier one's.
  function openDialog(next) {
    setStatus({ message: "", error: "" });
    setDialog(next);
  }

  function renderCell(column, entry) {
    const { asset, id, name, item } = entry;
    const key = `${id}:${column.id}`;
    const busy = Boolean(cellBusy[key]);
    const unsaved = !item?.id;
    if (column.id === "holdout") {
      return (
        <td key={column.id}>
          <input
            aria-label={`Holdout for ${name}`}
            checked={has.holdout(entry)}
            onChange={(event) => onToggleHoldout(id, event.target.checked)}
            title={HOLDOUT_TITLE}
            type="checkbox"
          />
        </td>
      );
    }
    if (column.id === "subjectMask") {
      const maskStatus = item ? maskStatusByItemId?.get(item.id) : undefined;
      return (
        <FileCell
          attention={maskStatus?.empty}
          busy={busy}
          error={cellErrors[key]}
          has={Boolean(maskStatus?.hasMask)}
          key={column.id}
          label={maskStatus?.empty ? "No subject in mask" : maskStatus?.source === "upload" ? "Uploaded" : "Generated"}
          onRemove={() => runCell(key, () => onRemoveMask(asset), "Could not remove the subject mask.")}
          removeDisabled={unsaved || busy || typeof onRemoveMask !== "function"}
          removeLabel={`Remove subject mask of ${name}`}
          stateTitle={maskStatus?.empty ? "No person was detected — the mask is empty. Upload a replacement mask." : undefined}
          pick={({ className, text }) => (
            <FilePick
              accept={SUBJECT_MASK_ACCEPT}
              ariaLabel={`Upload subject mask for ${name}`}
              className={className}
              disabled={unsaved || busy}
              onFiles={([file]) => runCell(key, async () => {
                await onUploadMask(asset, file);
                onMaskUploaded?.();
              }, "Could not upload the subject mask.")}
              title={unsaved ? SAVE_FIRST : undefined}
            >
              {text}
            </FilePick>
          )}
        />
      );
    }
    if (column.id === "ltx") {
      return (
        <FileCell
          busy={busy}
          error={cellErrors[key]}
          has={has.ltx(entry)}
          key={column.id}
          label="Prepared"
          onRemove={() => runCell(key, () => onRemovePreparedBundle(asset), "Could not remove the LTX prepared bundle.")}
          removeDisabled={unsaved || busy || typeof onRemovePreparedBundle !== "function"}
          removeLabel={`Remove LTX prepared bundle of ${name}`}
          pick={({ className, text }) => (
            <FilePick
              accept={LTX_ACCEPT}
              ariaLabel={`Upload LTX prepared bundle for ${name}`}
              className={className}
              disabled={unsaved || busy || typeof onUploadPreparedBundle !== "function"}
              onFiles={([file]) => runCell(key, () => onUploadPreparedBundle(asset, file), "Could not upload the LTX prepared bundle.")}
              title={unsaved ? SAVE_FIRST : undefined}
            >
              {text}
            </FilePick>
          )}
        />
      );
    }
    const { kind } = column;
    const spec = SIDECAR[kind];
    const blocked = !onIrisSidecar || unsaved || sidecarBusy;
    const blockedTitle = !onIrisSidecar || unsaved ? SAVE_FIRST : undefined;
    return (
      <FileCell
        has={has[kind](entry)}
        key={column.id}
        label={fileExtension(sidecarPath(item, kind))}
        onRemove={() => applySidecars([{ item, kind, file: null }])}
        removeDisabled={blocked}
        removeLabel={`Remove ${spec.label.toLowerCase()} of ${name}`}
        pick={({ className, text }) => kind === "depth" ? (
          // A depth map takes its scale and valid range, so one item's attach opens the depth dialog.
          <button className={className} disabled={blocked} onClick={() => openDialog({ kind, row: entry })} title={blockedTitle} type="button">
            {text}
          </button>
        ) : (
          <FilePick
            accept={spec.accept}
            ariaLabel={`${spec.label} for ${name}`}
            className={className}
            disabled={blocked}
            onFiles={([file]) => applySidecars([{ item, kind, file }])}
            title={blockedTitle}
          >
            {text}
          </FilePick>
        )}
      />
    );
  }

  const unit = video ? "clip" : "image";
  return (
    <div className="dataset-extras">
      <p className="dataset-extras-copy">
        Files and flags some trainers read besides the {unit} and its caption. A column shows when any {unit} has
        that extra or you turn it on.
      </p>
      <div aria-label="Show extras" className="dataset-extras-toggles" role="group">
        <span className="dataset-extras-label">Show</span>
        {columns.map((column) => (
          <button
            aria-pressed={column.shown}
            className={["dataset-extras-toggle", column.shown ? "on" : ""].filter(Boolean).join(" ")}
            disabled={column.locked}
            key={column.id}
            onClick={() => setToggled((current) => ({ ...current, [column.id]: !column.shown }))}
            title={column.locked ? `Shown while any ${unit} has one` : undefined}
            type="button"
          >
            {column.toggle}
          </button>
        ))}
      </div>
      {!video ? (
        <div aria-label="Attach by filename" className="dataset-extras-bulk" role="group">
          <strong>Attach by filename</strong>
          <span className="dataset-extras-hint">photo.npy, photo_depth.png and photo_mask.png match photo.png</span>
          {Object.entries(SIDECAR).map(([kind, spec]) => (
            <button
              className="secondary-action"
              disabled={!onIrisSidecar || sidecarBusy || !savedItems.length}
              key={kind}
              onClick={() => openDialog({ kind })}
              title={onIrisSidecar ? undefined : SAVE_FIRST}
              type="button"
            >
              {spec.plural.charAt(0).toUpperCase() + spec.plural.slice(1)}…
            </button>
          ))}
        </div>
      ) : null}
      {!dialog && status.message ? <p className="inline-success">{status.message}</p> : null}
      {!dialog && status.error ? <p className="inline-warning">{status.error}</p> : null}
      <div className="dataset-extras-scroll">
        <table aria-label="Training extras" className="dataset-extras-table">
          <thead>
            <tr>
              <th scope="col">{video ? "Clip" : "Image"}</th>
              {shownColumns.map((column) => <th key={column.id} scope="col">{column.label}</th>)}
            </tr>
          </thead>
          <tbody>
            {shownColumns.length ? (
              <tr className="dataset-extras-coverage">
                <th scope="row">Coverage</th>
                {shownColumns.map((column) => (
                  <td aria-label={`${column.label} coverage`} key={column.id}>{column.count} / {entries.length}</td>
                ))}
              </tr>
            ) : null}
            {entries.map((entry) => (
              <tr key={entry.id}>
                <th className="dataset-extras-item" scope="row">
                  <span aria-hidden="true" className="dataset-extras-thumb">
                    {entry.asset.type === "video" ? <Icon.Video size={16} /> : <AssetThumbnail asset={entry.asset} />}
                  </span>
                  <span className="dataset-extras-name" title={entry.name}>{entry.name}</span>
                </th>
                {shownColumns.map((column) => renderCell(column, entry))}
              </tr>
            ))}
          </tbody>
        </table>
        {!entries.length ? (
          <div className="empty-panel compact-panel">No {unit}s yet.</div>
        ) : !shownColumns.length ? (
          <div className="empty-panel compact-panel">Turn on an extra above to attach it.</div>
        ) : null}
      </div>
      {dialog ? (
        <SidecarAttachDialog
          busy={sidecarBusy}
          depthFields={depthFields}
          disabled={!onIrisSidecar}
          kind={dialog.kind}
          onClose={() => setDialog(null)}
          onDepthFieldsChange={setDepthFields}
          onFiles={(files) => {
            if (dialog.row) {
              applySidecars([{ item: dialog.row.item, kind: dialog.kind, file: files[0] }]);
              return;
            }
            const { matches, unmatched } = matchSidecarFiles(savedItems, files, dialog.kind);
            applySidecars(matches.map(({ item, file }) => ({ item, kind: dialog.kind, file })), unmatched);
          }}
          row={dialog.row}
          status={status}
        />
      ) : null}
    </div>
  );
});
