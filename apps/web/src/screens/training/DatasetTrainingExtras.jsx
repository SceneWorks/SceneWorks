import React, { useCallback, useLayoutEffect, useMemo, useRef, useState } from "react";

import { AssetThumbnail } from "../../components/assetMedia.jsx";
import { Icon } from "../../components/Icons.jsx";
import { Modal } from "../../components/Modal.jsx";
import { HelpLink } from "../../help/HelpLink.jsx";
import { errorMessage } from "../../errorMessage.js";
import { itemSplit } from "../../training/irisCurricula.js";
import { assetDisplayName } from "../../training/datasetHelpers.js";
import { itemSidecarState, matchSidecarFiles } from "../../training/irisTaskOptions.js";
import { SUBJECT_MASK_ACCEPT } from "../../training/subjectMasks.js";
import { useLatestHandlers } from "../../training/useLatestHandlers.js";
import { FOCUSABLE_CONTROLS, rowAtOffset, useMeasuredElement, useMeasuredHeights } from "./datasetWindowing.js";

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
// Once shown, a column stays shown for this mount when its last extra is removed, and focus moves
// to that cell's Attach button.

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
const COLUMN_BY_ID = Object.fromEntries(COLUMNS.map((column) => [column.id, column]));
// Large sets mount only the rows in view plus an overscan on either side and the focused row, the
// way the caption grid does (DatasetCaptionWindow); spacer rows stand in for the rest.
const WINDOW_THRESHOLD = 50;
const ROW_ESTIMATE = 49;
const OVERSCAN_ROWS = 6;

function fileExtension(path) {
  return /\.[a-z0-9]+$/i.exec(String(path ?? ""))?.[0].toLowerCase() ?? "Attached";
}

function sidecarPath(item, kind) {
  if (kind === "depth") return item?.irisDepth?.path;
  if (kind === "mask") return item?.irisDepth?.maskPath;
  return item?.irisDegradedImage;
}

function hasLtxBundle(item) {
  return Boolean(String(item?.ltxPreparedBundlePath ?? "").trim());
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
// renders the attach/replace control, so a depth cell can open its dialog. `busy` names the running
// operation ("upload" or "remove").
function FileCell({ cellKey, has, label, attention, stateTitle, busy, error, pick, onRemove, removeLabel, removeDisabled }) {
  const busyText = busy === "remove" ? "Removing…" : "Uploading…";
  return (
    <td data-extras-cell={cellKey}>
      {has ? (
        <span className="dataset-extras-cell">
          <span className={["dataset-extras-state", attention ? "attention" : ""].filter(Boolean).join(" ")} title={stateTitle}>
            <span aria-hidden="true" className="dataset-extras-dot" />
            {label}
          </span>
          {pick({ className: "dataset-extras-replace", text: busy ? busyText : "Replace" })}
          <button aria-label={removeLabel} className="dataset-extras-remove" disabled={removeDisabled} onClick={onRemove} title="Remove" type="button">
            <Icon.Close size={12} />
          </button>
        </span>
      ) : pick({ className: "dataset-extras-attach", text: busy ? busyText : "Attach…" })}
      {error ? <p className="inline-warning" role="alert">{error}</p> : null}
    </td>
  );
}

// One item's row. Every prop is item-scoped or stable (`columns`, `caps` and `actions` keep their
// identity), so a change to one item's cell re-renders that row alone.
const ExtrasRow = React.memo(function ExtrasRow({
  asset, item, columns, holdout, maskStatus, busy, errors, caps, sidecarBusy, actions, rowIndex, onMeasure,
}) {
  const ref = useRef(null);
  useMeasuredElement(ref, asset.id, onMeasure);
  const { id } = asset;
  const name = assetDisplayName(asset);
  const unsaved = !item?.id;

  function renderCell(columnId) {
    const key = `${id}:${columnId}`;
    const cellBusy = busy?.[columnId];
    const error = errors?.[columnId];
    if (columnId === "holdout") {
      return (
        <td data-extras-cell={key} key={columnId}>
          <input
            aria-label={`Holdout for ${name}`}
            checked={holdout}
            onChange={(event) => actions.toggleHoldout(id, event.target.checked)}
            title={HOLDOUT_TITLE}
            type="checkbox"
          />
        </td>
      );
    }
    if (columnId === "subjectMask") {
      return (
        <FileCell
          attention={maskStatus?.empty}
          busy={cellBusy}
          cellKey={key}
          error={error}
          has={Boolean(maskStatus?.hasMask)}
          key={columnId}
          label={maskStatus?.empty ? "No subject in mask" : maskStatus?.source === "upload" ? "Uploaded" : "Generated"}
          onRemove={() => actions.removeMask(asset)}
          removeDisabled={unsaved || Boolean(cellBusy) || !caps.removeMask}
          removeLabel={`Remove subject mask of ${name}`}
          stateTitle={maskStatus?.empty ? "No person was detected — the mask is empty. Upload a replacement mask." : undefined}
          pick={({ className, text }) => (
            <FilePick
              accept={SUBJECT_MASK_ACCEPT}
              ariaLabel={`Upload subject mask for ${name}`}
              className={className}
              disabled={unsaved || Boolean(cellBusy)}
              onFiles={([file]) => actions.uploadMask(asset, file)}
              title={unsaved ? SAVE_FIRST : undefined}
            >
              {text}
            </FilePick>
          )}
        />
      );
    }
    if (columnId === "ltx") {
      return (
        <FileCell
          busy={cellBusy}
          cellKey={key}
          error={error}
          has={hasLtxBundle(item)}
          key={columnId}
          label="Prepared"
          onRemove={() => actions.removeLtx(asset)}
          removeDisabled={unsaved || Boolean(cellBusy) || !caps.removeLtx}
          removeLabel={`Remove LTX prepared bundle of ${name}`}
          pick={({ className, text }) => (
            <FilePick
              accept={LTX_ACCEPT}
              ariaLabel={`Upload LTX prepared bundle for ${name}`}
              className={className}
              disabled={unsaved || Boolean(cellBusy) || !caps.uploadLtx}
              onFiles={([file]) => actions.uploadLtx(asset, file)}
              title={unsaved ? SAVE_FIRST : undefined}
            >
              {text}
            </FilePick>
          )}
        />
      );
    }
    const kind = columnId;
    const spec = SIDECAR[kind];
    const blocked = !caps.iris || unsaved || sidecarBusy;
    const blockedTitle = !caps.iris || unsaved ? SAVE_FIRST : undefined;
    return (
      <FileCell
        cellKey={key}
        has={itemSidecarState(item)[kind]}
        key={columnId}
        label={fileExtension(sidecarPath(item, kind))}
        onRemove={() => actions.removeSidecar(id, item, kind)}
        removeDisabled={blocked}
        removeLabel={`Remove ${spec.label.toLowerCase()} of ${name}`}
        pick={({ className, text }) => kind === "depth" ? (
          // A depth map takes its scale and valid range, so one item's attach opens the depth dialog.
          <button className={className} disabled={blocked} onClick={() => actions.openSidecar(kind, { name, item })} title={blockedTitle} type="button">
            {text}
          </button>
        ) : (
          <FilePick
            accept={spec.accept}
            ariaLabel={`${spec.label} for ${name}`}
            className={className}
            disabled={blocked}
            onFiles={([file]) => actions.attachSidecar(item, kind, file)}
            title={blockedTitle}
          >
            {text}
          </FilePick>
        )}
      />
    );
  }

  return (
    <tr aria-rowindex={rowIndex} data-extras-row={id} ref={ref}>
      <th className="dataset-extras-item" scope="row">
        <span aria-hidden="true" className="dataset-extras-thumb">
          {asset.type === "video" ? <Icon.Video size={16} /> : <AssetThumbnail asset={asset} />}
        </span>
        <span className="dataset-extras-name" title={name}>{name}</span>
      </th>
      {columns.map(renderCell)}
    </tr>
  );
});

function SpacerRow({ height, colSpan }) {
  return (
    <tr aria-hidden="true" className="dataset-extras-spacer">
      <td colSpan={colSpan} style={{ height, padding: 0, border: 0 }} />
    </tr>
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
// every prop is stable across caption edits, so typing a caption never re-renders the table.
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
  // Per row, then per column: the running operation ("upload" / "remove") and the last error. Nested
  // so one cell's change leaves every other row's object (and so that row's render) alone.
  const [cellBusy, setCellBusy] = useState({});
  const [cellErrors, setCellErrors] = useState({});
  // The cell (`row:column`) whose Attach button takes focus once its removal shows.
  const [pendingFocus, setPendingFocus] = useState(null);
  const [dialog, setDialog] = useState(null);
  const [depthFields, setDepthFields] = useState({});
  const [sidecarBusy, setSidecarBusy] = useState(false);
  const [status, setStatus] = useState({ message: "", error: "" });
  const rootRef = useRef(null);
  // A sidecar batch belongs to the handler it started with: a new dataset/project/token (a new
  // handler) or an unmount stops it before the next file.
  const batchOwner = useRef(null);
  useLayoutEffect(() => {
    batchOwner.current = {};
    setSidecarBusy(false);
    setStatus({ message: "", error: "" });
    return () => { batchOwner.current = null; };
  }, [onIrisSidecar]);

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
  const counts = { holdout: 0, subjectMask: 0, depth: 0, mask: 0, degraded: 0, ltx: 0 };
  const rowState = rows.map((asset) => {
    const item = savedItemBySelection?.get(asset.id);
    const maskStatus = item ? maskStatusByItemId?.get(item.id) : undefined;
    const holdout = itemSplit(holdoutById, asset.id, item) === "holdout";
    const sidecars = itemSidecarState(item);
    if (holdout) counts.holdout += 1;
    if (item && maskStatus?.hasMask) counts.subjectMask += 1;
    if (sidecars.depth) counts.depth += 1;
    if (sidecars.mask) counts.mask += 1;
    if (sidecars.degraded) counts.degraded += 1;
    if (hasLtxBundle(item)) counts.ltx += 1;
    return { asset, item, maskStatus, holdout };
  });
  const columns = COLUMNS.filter((column) => available[column.id]).map((column) => {
    const count = counts[column.id];
    const shown = count > 0 || (toggled[column.id] ?? (column.id === "ltx" && video));
    return { ...column, count, shown, locked: count > 0 };
  });
  // A column some item has is turned on, so it stays shown once the last one is removed: the cell
  // under the cursor keeps its place. Set while rendering (React's adjust-state-on-render pattern),
  // so the column never drops out for a frame.
  const pin = columns.filter((column) => column.count > 0 && toggled[column.id] !== true);
  if (pin.length) {
    setToggled((current) => ({ ...current, ...Object.fromEntries(pin.map((column) => [column.id, true])) }));
  }
  const shownColumns = columns.filter((column) => column.shown);
  const shownKey = shownColumns.map((column) => column.id).join(" ");
  const shownIds = useMemo(() => (shownKey ? shownKey.split(" ") : []), [shownKey]);
  const savedItems = rowState.map((row) => row.item).filter((item) => item?.id);
  const caps = useMemo(() => ({
    removeMask: typeof onRemoveMask === "function",
    uploadLtx: typeof onUploadPreparedBundle === "function",
    removeLtx: typeof onRemovePreparedBundle === "function",
    iris: Boolean(onIrisSidecar),
  }), [onRemoveMask, onUploadPreparedBundle, onRemovePreparedBundle, onIrisSidecar]);

  function patchCell(setter, rowId, columnId, value) {
    setter((current) => ({ ...current, [rowId]: { ...current[rowId], [columnId]: value } }));
  }

  async function runCell(rowId, columnId, kind, task, fallback) {
    patchCell(setCellBusy, rowId, columnId, kind);
    patchCell(setCellErrors, rowId, columnId, "");
    try {
      await task();
      return true;
    } catch (error) {
      patchCell(setCellErrors, rowId, columnId, errorMessage(error, fallback));
      return false;
    } finally {
      patchCell(setCellBusy, rowId, columnId, undefined);
    }
  }

  // Resolves true when every change applied and the batch still belongs to this handler.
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
      if (batchOwner.current !== owner) return false;
    }
    setSidecarBusy(false);
    setStatus({
      message: `${done} sidecar change${done === 1 ? "" : "s"} applied.${unmatched.length ? ` No item matched: ${unmatched.join(", ")}.` : ""}`,
      error: errors.join(" · "),
    });
    return errors.length === 0;
  }

  // A dialog shows the status of the attach it runs, never an earlier one's.
  function openDialog(next) {
    setStatus({ message: "", error: "" });
    setDialog(next);
  }

  // Stable for the rows: each call reaches this render's handlers.
  const actions = useLatestHandlers({
    toggleHoldout: (id, on) => onToggleHoldout(id, on),
    uploadMask: (asset, file) => runCell(asset.id, "subjectMask", "upload", async () => {
      await onUploadMask(asset, file);
      onMaskUploaded?.();
    }, "Could not upload the subject mask."),
    removeMask: async (asset) => {
      if (await runCell(asset.id, "subjectMask", "remove", () => onRemoveMask(asset), "Could not remove the subject mask.")) {
        setPendingFocus(`${asset.id}:subjectMask`);
      }
    },
    uploadLtx: (asset, file) => runCell(asset.id, "ltx", "upload", () => onUploadPreparedBundle(asset, file), "Could not upload the LTX prepared bundle."),
    removeLtx: async (asset) => {
      if (await runCell(asset.id, "ltx", "remove", () => onRemovePreparedBundle(asset), "Could not remove the LTX prepared bundle.")) {
        setPendingFocus(`${asset.id}:ltx`);
      }
    },
    attachSidecar: (item, kind, file) => applySidecars([{ item, kind, file }]),
    removeSidecar: async (rowId, item, kind) => {
      if (await applySidecars([{ item, kind, file: null }])) setPendingFocus(`${rowId}:${kind}`);
    },
    openSidecar: (kind, row) => openDialog({ kind, row }),
  });

  // After a removal, focus the cell's Attach button once the answered state (a new saved item or
  // mask report) reaches it, unless the user has already moved focus somewhere outside the table.
  useLayoutEffect(() => {
    if (!pendingFocus) return;
    const cell = [...(rootRef.current?.querySelectorAll("[data-extras-cell]") ?? [])]
      .find((node) => node.dataset.extrasCell === pendingFocus);
    const attach = cell?.querySelector(".dataset-extras-attach");
    if (cell && !attach) return;
    setPendingFocus(null);
    const active = document.activeElement;
    if (attach && (!active || active === document.body || rootRef.current.contains(active))) attach.focus();
  }, [pendingFocus, savedItemBySelection, maskStatusByItemId]);

  // Windowing (large sets): the rows in view, an overscan either side and the focused row are
  // mounted; the header and the coverage row always are.
  const scrollRef = useRef(null);
  const headRef = useRef(null);
  const coverageRef = useRef(null);
  const windowed = rows.length > WINDOW_THRESHOLD;
  const [viewport, setViewport] = useState({ top: 0, height: 720 });
  const [heights, measure] = useMeasuredHeights();
  const [focusedId, setFocusedId] = useState(null);
  const [pendingRowFocus, setPendingRowFocus] = useState(null);
  const offsets = useMemo(() => {
    if (!windowed) return null;
    const list = [0];
    for (const asset of rows) list.push(list.at(-1) + (heights.get(asset.id) ?? ROW_ESTIMATE));
    return list;
  }, [windowed, rows, heights]);
  // The viewport in item-row coordinates: the sticky header and coverage row sit above row 0.
  const syncViewport = useCallback(() => {
    const element = scrollRef.current;
    if (!element) return;
    const head = headRef.current?.offsetHeight ?? 0;
    element.style.setProperty("--dataset-extras-head", `${head}px`);
    const top = Math.max(0, element.scrollTop - head - (coverageRef.current?.offsetHeight ?? 0));
    const height = element.clientHeight || 720;
    setViewport((current) => (current.top === top && current.height === height ? current : { top, height }));
  }, []);
  useLayoutEffect(() => {
    if (!windowed) return;
    syncViewport();
    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", syncViewport);
      return () => window.removeEventListener("resize", syncViewport);
    }
    const observer = new ResizeObserver(syncViewport);
    observer.observe(scrollRef.current);
    return () => observer.disconnect();
  }, [windowed, syncViewport]);
  useLayoutEffect(() => {
    if (!pendingRowFocus) return;
    const row = [...(scrollRef.current?.querySelectorAll("[data-extras-row]") ?? [])]
      .find((node) => node.dataset.extrasRow === pendingRowFocus.id);
    const controls = row?.querySelectorAll(FOCUSABLE_CONTROLS);
    const target = pendingRowFocus.backward ? controls?.[controls.length - 1] : controls?.[0];
    target?.focus({ preventScroll: true });
    setPendingRowFocus(null);
  }, [pendingRowFocus]);

  let indexes = rowState.map((_, index) => index);
  if (windowed) {
    const first = Math.max(0, rowAtOffset(offsets, viewport.top) - OVERSCAN_ROWS);
    const last = Math.min(rows.length, rowAtOffset(offsets, viewport.top + viewport.height) + OVERSCAN_ROWS + 1);
    const mounted = new Set(Array.from({ length: last - first }, (_, index) => first + index));
    const focusedIndex = focusedId === null ? -1 : rows.findIndex((asset) => String(asset.id) === focusedId);
    if (focusedIndex >= 0) mounted.add(focusedIndex);
    indexes = [...mounted].sort((a, b) => a - b);
  }
  const headerRows = shownIds.length ? 2 : 1;
  const colSpan = shownIds.length + 1;
  const bodyRows = [];
  let cursor = 0;
  for (const index of indexes) {
    if (windowed && index > cursor) {
      bodyRows.push(<SpacerRow colSpan={colSpan} height={offsets[index] - offsets[cursor]} key={`gap-${cursor}`} />);
    }
    const { asset, item, maskStatus, holdout } = rowState[index];
    bodyRows.push(
      <ExtrasRow
        actions={actions}
        asset={asset}
        busy={cellBusy[asset.id]}
        caps={caps}
        columns={shownIds}
        errors={cellErrors[asset.id]}
        holdout={holdout}
        item={item}
        key={asset.id}
        maskStatus={maskStatus}
        onMeasure={windowed ? measure : undefined}
        rowIndex={windowed ? headerRows + index + 1 : undefined}
        sidecarBusy={sidecarBusy}
      />,
    );
    cursor = index + 1;
  }
  if (windowed && cursor < rows.length) {
    bodyRows.push(<SpacerRow colSpan={colSpan} height={offsets[rows.length] - offsets[cursor]} key={`gap-${cursor}`} />);
  }

  // Tab off the last control of the last mounted row (or Shift+Tab off the first of the first)
  // mounts the neighboring row and focuses it, as the caption grid does.
  function onTableKeyDown(event) {
    if (!windowed || event.key !== "Tab") return;
    const row = event.target.closest?.("[data-extras-row]");
    if (!row) return;
    const controls = [...row.querySelectorAll(FOCUSABLE_CONTROLS)];
    const edge = event.shiftKey ? controls[0] : controls.at(-1);
    if (event.target !== edge) return;
    const index = rows.findIndex((asset) => String(asset.id) === row.dataset.extrasRow);
    const next = index + (event.shiftKey ? -1 : 1);
    if (next < 0 || next >= rows.length || indexes.includes(next)) return;
    event.preventDefault();
    const nextId = String(rows[next].id);
    scrollRef.current.scrollTop = offsets[next];
    syncViewport();
    setFocusedId(nextId);
    setPendingRowFocus({ id: nextId, backward: event.shiftKey });
  }

  const unit = video ? "clip" : "image";
  return (
    <div className="dataset-extras" ref={rootRef}>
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
      <div
        className={["dataset-extras-scroll", windowed ? "windowed" : ""].filter(Boolean).join(" ")}
        onBlurCapture={windowed ? (event) => {
          if (!event.currentTarget.contains(event.relatedTarget)) setFocusedId(null);
        } : undefined}
        onFocusCapture={windowed ? (event) => {
          const id = event.target.closest?.("[data-extras-row]")?.dataset.extrasRow;
          if (id) setFocusedId(id);
        } : undefined}
        onKeyDown={onTableKeyDown}
        onScroll={windowed ? syncViewport : undefined}
        ref={scrollRef}
      >
        <table aria-label="Training extras" aria-rowcount={windowed ? headerRows + rows.length : undefined} className="dataset-extras-table">
          <thead ref={headRef}>
            <tr aria-rowindex={windowed ? 1 : undefined}>
              <th scope="col">{video ? "Clip" : "Image"}</th>
              {shownIds.map((id) => <th key={id} scope="col">{COLUMN_BY_ID[id].label}</th>)}
            </tr>
          </thead>
          <tbody>
            {shownColumns.length ? (
              <tr aria-rowindex={windowed ? 2 : undefined} className="dataset-extras-coverage" ref={coverageRef}>
                <th scope="row">Coverage</th>
                {shownColumns.map((column) => (
                  <td key={column.id}>{column.count} / {rows.length}</td>
                ))}
              </tr>
            ) : null}
            {bodyRows}
          </tbody>
        </table>
        {!rows.length ? (
          <div className="empty-panel compact-panel">No {unit}s yet. <HelpLink topic="data-sets" anchor="add-images" /></div>
        ) : !shownColumns.length ? (
          <div className="empty-panel compact-panel">Turn on an extra above to attach it. <HelpLink topic="data-sets" anchor="training-extras" /></div>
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
