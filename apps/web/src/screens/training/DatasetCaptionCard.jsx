import React from "react";
import { AssetThumbnail } from "../../components/assetMedia.jsx";
import { Icon } from "../../components/Icons.jsx";
import { projectFileUrl } from "../../api/media.js";
import { captionSourceLabel, imageAssetName } from "../../training/datasetHelpers.js";
import { EditReferenceRail } from "./EditReferenceRail.jsx";
import { ReadinessBadge } from "./DatasetDoctor.jsx";

const EMPTY_OBJECT = Object.freeze({});
const EMPTY_ARRAY = Object.freeze([]);

// SW-7468: the card is the thumbnail (opens the large viewer in dataset mode), the name, the caption
// source and the editable caption. Re-caption and Remove are icon buttons that show on hover and on
// keyboard focus. Holdout, subject masks, LTX bundles and the Iris files live in the Training extras
// tab; the item's quality findings live in the viewer and the Doctor readout.
//
// Every changing value is item-scoped. Shared handlers retain identity and read
// the current screen/panel closures; React's default shallow comparison includes them.
export const DatasetCaptionCard = React.memo(function DatasetCaptionCard({
  asset, captionDraft, namedCaptionDraft, savedItem, readinessEntry, readinessPending,
  maskSrc, showEditPairs, assetsById, referenceCap, referenceIds, captioning, handlers,
}) {
  const disabled = asset.status?.rejected || asset.status?.trashed;
  const draft = captionDraft ?? EMPTY_OBJECT;
  const source = draft.source ?? "manual";
  const name = asset.displayName ?? imageAssetName(asset);
  const video = asset.type === "video";

  // Named caption fields (sc-25685): a fresh `.json` import's, else the saved item's.
  const namedCaptions = namedCaptionDraft ?? savedItem?.captions;
  const namedCaptionFields =
    namedCaptions && typeof namedCaptions === "object" && !Array.isArray(namedCaptions)
      ? Object.keys(namedCaptions)
      : [];

  return (
    <article
      className={["training-caption-card", disabled ? "disabled" : ""].filter(Boolean).join(" ")}
      data-caption-id={asset.id}
    >
      <button
        aria-label={`Open ${name} in the viewer`}
        className="training-caption-card-thumb"
        onClick={() => handlers.preview(asset)}
        type="button"
      >
        {/* A clip shows its own first frame: dataset clips carry no generated poster image. */}
        {video ? (
          <video aria-hidden="true" muted playsInline preload="metadata" src={projectFileUrl(asset.projectId, asset.file?.path)} />
        ) : <AssetThumbnail asset={asset} />}
        {maskSrc ? (
          <img
            alt={`Subject mask for ${name}`}
            className="training-subject-mask-overlay"
            decoding="async"
            src={maskSrc}
          />
        ) : null}
        {/* Only flash pending on the first load — during an ack-triggered refetch the
            prior report's badges hold steady rather than blinking to "·". */}
        {video ? null : <ReadinessBadge entry={readinessEntry} loading={readinessPending} />}
      </button>
      <div className="training-caption-card-body">
        <div className="training-caption-card-meta">
          <strong title={name}>{name}</strong>
          <span className={`training-caption-source source-${source}`}>{captionSourceLabel(source, draft.mode)}</span>
          {disabled ? (
            <span className="training-asset-badge">{asset.status?.trashed ? "Trashed" : "Rejected"}</span>
          ) : null}
        </div>
        {showEditPairs ? (
          <EditReferenceRail
            assetsById={assetsById}
            cap={referenceCap}
            itemName={name}
            onAdd={() => handlers.pickReferences({ selectionId: asset.id, name })}
            onChange={(ids) => handlers.setItemReferences(asset.id, ids)}
            referenceIds={referenceIds ?? EMPTY_ARRAY}
          />
        ) : null}
        <textarea
          aria-label={`Caption for ${name}`}
          className={[
            "training-caption-card-text",
            !String(draft.text ?? "").trim() ? "is-empty" : "",
          ]
            .filter(Boolean)
            .join(" ")}
          onChange={(event) => handlers.updateCaption(asset.id, event.target.value)}
          placeholder={
            showEditPairs
              ? "Edit instruction"
              : video ? "Describe this clip…" : "Describe this image…"
          }
          rows={3}
          value={draft.text ?? ""}
        />
        {namedCaptionFields.length ? (
          <span
            className="training-field-hint training-caption-named-fields"
            title={namedCaptionFields.map((field) => `${field}: ${namedCaptions[field]}`).join("\n")}
          >
            +{namedCaptionFields.length} caption field{namedCaptionFields.length === 1 ? "" : "s"}:{" "}
            {namedCaptionFields.join(", ")}
          </span>
        ) : null}
      </div>
      {/* Last in DOM order so Tab from the caption reaches them before the next card; CSS lays them
          over the thumbnail's top-left corner. */}
      <div className="training-caption-card-actions">
        {video ? null : (
          <button
            aria-label={`Re-caption ${name}`}
            className="training-caption-card-icon ai-action"
            disabled={captioning}
            onClick={() => handlers.recaption(asset)}
            title="Re-caption"
            type="button"
          >
            <Icon.Sparkle size={14} />
          </button>
        )}
        <button
          aria-label={`Remove ${name}`}
          className="training-caption-card-icon"
          onClick={() => handlers.removeAsset(asset.id)}
          title="Remove from dataset"
          type="button"
        >
          <Icon.Trash size={14} />
        </button>
      </div>
    </article>
  );
});
