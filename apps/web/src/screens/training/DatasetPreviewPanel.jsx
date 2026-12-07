import React from "react";
import { itemSplit } from "../../training/irisCurricula.js";
import { imageAssetName } from "../../training/datasetHelpers.js";
import { AssetThumbnail } from "../../components/assetMedia.jsx";
import { Icon } from "../../components/Icons.jsx";
import { ReadinessFlagDetails } from "./DatasetDoctor.jsx";

const EMPTY_OBJECT = Object.freeze({});
// Same provenance vocabulary as the caption card's pill (sc-2025, sc-24829).
const captionModeLabels = { subjectOnly: "subject only", triggerOnly: "trigger words" };

export function captionSourceLabel(source, mode) {
  if (source === "imported") return "Imported";
  if (source === "auto") return captionModeLabels[mode] ? `Auto · ${captionModeLabels[mode]}` : "Auto";
  return "Manual";
}

// Thumbnails rendered on each side of the current item in the dataset strip. Datasets can hold
// thousands of items, so the strip is a window around the current one, never the whole scope.
export const DATASET_STRIP_RADIUS = 12;

// SW-7466: the large viewer's thumbnail strip in dataset mode; a click jumps to that item.
export function DatasetStrip({ scope, currentIndex, onSelect }) {
  const start = Math.max(0, currentIndex - DATASET_STRIP_RADIUS);
  const end = Math.min(scope.length, currentIndex + DATASET_STRIP_RADIUS + 1);
  return (
    <nav aria-label="Dataset items" className="preview-dataset-strip">
      {scope.slice(start, end).map((item, offset) => {
        const index = start + offset;
        const current = index === currentIndex;
        return (
          <button
            aria-current={current ? "true" : undefined}
            aria-label={`Show ${item.displayName ?? imageAssetName(item)}`}
            className={current ? "current" : ""}
            key={item.id}
            onClick={() => (current ? null : onSelect(item, index < currentIndex ? "previous" : "next"))}
            type="button"
          >
            <AssetThumbnail asset={item} />
          </button>
        );
      })}
    </nav>
  );
}

// SW-7466: the large viewer's right-hand panel in dataset mode. Every value comes from the dataset
// editor's live snapshot (see training/datasetPreviewController.js), and every action calls the
// same handler the item's card calls, so the viewer and the card never disagree.
export function DatasetPreviewPanel({ asset, state, onRemove }) {
  const {
    captionDraftById = EMPTY_OBJECT, readinessByKey, holdoutById, savedItemBySelection,
    canToggleHoldout, canToggleItemAck, captioning, video, handlers,
  } = state;
  const name = asset.displayName ?? imageAssetName(asset);
  const draft = captionDraftById[asset.id] ?? EMPTY_OBJECT;
  const source = draft.source ?? "manual";
  const readinessEntry = readinessByKey?.get(asset.id);
  const savedItem = savedItemBySelection?.get(asset.id);
  const isVideo = video || asset.type === "video";
  const holdout = itemSplit(holdoutById, asset.id, savedItem) === "holdout";

  return (
    <aside aria-label="Dataset item" className="preview-dataset-panel">
      <div className="preview-dataset-caption-head">
        <p className="eyebrow">Caption</p>
        <span className={`training-caption-source source-${source}`}>{captionSourceLabel(source, draft.mode)}</span>
      </div>
      <textarea
        aria-label={`Viewer caption for ${name}`}
        className={["preview-dataset-caption", !String(draft.text ?? "").trim() ? "is-empty" : ""].filter(Boolean).join(" ")}
        onChange={(event) => handlers.updateCaption(asset.id, event.target.value)}
        placeholder={isVideo ? "Describe this clip…" : "Describe this image…"}
        rows={6}
        value={draft.text ?? ""}
      />
      <ReadinessFlagDetails
        dismissLabel="Dismiss finding"
        entry={readinessEntry}
        onToggle={
          readinessEntry && canToggleItemAck
            ? (check, dismissed) => handlers.toggleItemAck(readinessEntry, check, dismissed)
            : undefined
        }
      />
      {canToggleHoldout && !isVideo ? (
        <label className="training-checkbox-field" title="Iris training: a holdout item is never trained on; it is the holdout set the run validates against.">
          <input
            checked={holdout}
            onChange={(event) => handlers.toggleHoldout(asset.id, event.target.checked)}
            type="checkbox"
          />
          Holdout (validation only)
        </label>
      ) : null}
      <div className="preview-dataset-actions">
        {!isVideo ? (
          <button
            className="preview-dataset-recaption"
            disabled={captioning}
            onClick={() => handlers.recaption(asset)}
            type="button"
          >
            <Icon.Sparkle size={15} />
            Re-caption
          </button>
        ) : null}
        <button className="secondary-action" onClick={() => onRemove(asset)} type="button">
          <Icon.Trash size={15} />
          Remove from dataset
        </button>
      </div>
      <p className="preview-dataset-footnote">Edits join the dataset&apos;s unsaved changes.</p>
    </aside>
  );
}
