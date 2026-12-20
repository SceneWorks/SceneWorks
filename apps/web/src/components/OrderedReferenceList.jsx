import React from "react";
import { moveReference, referenceOrdinalLabel } from "../imageReferenceLimits.js";
import { AssetPreviewCopy } from "./AssetPicker.jsx";
import { AssetThumbnail } from "./assetMedia.jsx";
import { Icon } from "./Icons.jsx";

// The ordered-reference rail, shared by Image Studio and the Simple shell (sc-24113).
//
// # Why its own component rather than a change to the picker
//
// The asset pickers are used by many screens for sets whose ORDER means nothing, and they render a
// selection, not a sequence. Teaching them about order would push an ordering concept onto every
// caller that has none. This renders the order the picker's array already has, and is mounted only
// where order is semantic.
//
// # Two presentations
//
// With `assetFor`, each reference is one card holding its thumbnail, name and controls; Image Studio
// draws it through the picker's `renderSelection`, so an image and the controls that act on it are
// never in two places. Without it, the rows are text only, for surfaces that show the images
// themselves.
//
// # Why order is semantic here
//
// Qwen-Image 2.1's template NUMBERS the references (`<image1>` …) and its block-causal attention
// makes each one visible only to what follows, so swapping two is a DIFFERENT request. Two things
// follow, and this component exists for both:
//
//  * the ordinal is VISIBLE, because the prompt conventions for this family name images directly
//    ("use the second image as a mask") and a user who cannot see which one is second cannot write
//    that prompt;
//  * the order is EDITABLE in place, because the only alternative was to remove every reference and
//    re-add them in the right sequence.
//
// Ordering-only callers hide empty/single lists. An instance-removal owner keeps its rail mounted
// through 2 -> 1 -> 0 so the last attachment remains removable without changing selection modes.
export function OrderedReferenceList({
  assetIds = [],
  onChange,
  // (id) => label, so each caller can name an asset the way its own screen does.
  labelFor,
  className = "",
  // Layout controls bind attachment instances, including repeated assets, not asset ids.
  itemKeys,
  onMove,
  onRemove,
  firstOrdinal = 1,
  // SW-7101: (index) => the token the model's prompt names this reference by (`<Picture N>`), or
  // null. With `onInsertToken`, each row offers to insert it — so a single reference is listed too.
  tokenFor,
  onInsertToken,
  // (id) => asset | undefined. Switches the rows to thumbnail cards; an id that does not resolve
  // keeps its card (labelled by `labelFor`) so it can still be moved or removed.
  assetFor,
  // Shown inside the list when it is mounted with no references.
  emptyLabel,
}) {
  const inserts = typeof tokenFor === "function" && typeof onInsertToken === "function";
  // Only a model whose prompt actually names its references lists a lone reference; for any other
  // model `tokenFor` yields null and the list keeps its two-reference threshold.
  const namesReferences = inserts && Array.isArray(assetIds)
    && assetIds.some((_, index) => tokenFor(index + firstOrdinal - 1));
  if (!Array.isArray(assetIds) || (assetIds.length < 2 && !onRemove && !namesReferences)) {
    return null;
  }
  const move = (from, to) => onMove ? onMove(from, to) : onChange(moveReference(assetIds, from, to));
  const cards = typeof assetFor === "function";
  const label = (id) => (typeof labelFor === "function" ? labelFor(id) : id);
  return (
    <ol className={["ordered-references", cards && "ordered-reference-cards", className].filter(Boolean).join(" ")}>
      {!assetIds.length && emptyLabel ? <li className="asset-picker-empty">{emptyLabel}</li> : assetIds.map((id, index) => (
        <li className="ordered-reference" key={itemKeys?.[index] ?? `${id}:${index}`}>
          <span className="ordered-reference-ordinal">{referenceOrdinalLabel(index + firstOrdinal - 1)}</span>
          {cards ? (
            <ReferenceCardBody asset={assetFor(id)} fallbackLabel={label(id)} />
          ) : (
            <span className="ordered-reference-label">{label(id)}</span>
          )}
          <span className="ordered-reference-actions">
            <button
              aria-label={`Move ${referenceOrdinalLabel(index + firstOrdinal - 1)} earlier`}
              className="secondary-action"
              disabled={index === 0}
              onClick={() => move(index, index - 1)}
              type="button"
            >
              {cards ? <Icon.ArrowLeft size={14} /> : "↑"}
            </button>
            <button
              aria-label={`Move ${referenceOrdinalLabel(index + firstOrdinal - 1)} later`}
              className="secondary-action"
              disabled={index === assetIds.length - 1}
              onClick={() => move(index, index + 1)}
              type="button"
            >
              {cards ? <Icon.ArrowRight size={14} /> : "↓"}
            </button>
            {onRemove ? <button aria-label={`Remove ${referenceOrdinalLabel(index + firstOrdinal - 1)}`}
              className="secondary-action ordered-reference-remove" type="button" onClick={() => onRemove(index)}>
              {cards ? <Icon.Close size={14} /> : "Remove"}
            </button> : null}
            {inserts && tokenFor(index + firstOrdinal - 1) ? (
              <button
                aria-label={`Insert ${tokenFor(index + firstOrdinal - 1)} into the prompt`}
                className="secondary-action"
                onClick={() => onInsertToken(tokenFor(index + firstOrdinal - 1))}
                type="button"
              >
                Insert {tokenFor(index + firstOrdinal - 1)}
              </button>
            ) : null}
          </span>
        </li>
      ))}
    </ol>
  );
}

function ReferenceCardBody({ asset, fallbackLabel }) {
  return (
    <>
      <span className="ordered-reference-thumb">
        {asset ? <AssetThumbnail asset={asset} /> : <span aria-hidden="true">?</span>}
      </span>
      <span className="ordered-reference-label">
        {asset ? <AssetPreviewCopy asset={asset} /> : <strong title={fallbackLabel}>{fallbackLabel}</strong>}
      </span>
    </>
  );
}
