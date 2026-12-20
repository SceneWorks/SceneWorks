import { titleForAsset } from "../assetTitle.js";
import React, { useEffect, useMemo, useRef, useState } from "react";
import { fileMatchesMediaKind, uploadFiles } from "../uploadFiles.js";
import {
  AssetThumbnail,
  assetCanRenderAsAudio,
  assetCanRenderAsImage,
  assetCanRenderAsVideo,
} from "./assetMedia.jsx";
import { assetMatchesCharacter, characterAssetIdIndex } from "../characterMembership.js";
import { FileDropzone } from "./FileDropzone.jsx";
import { Modal } from "./Modal.jsx";
import { useDatasetPicker } from "../hooks/useDatasetPicker.js";
import { DatasetPickerControls } from "./DatasetPickerControls.jsx";
import { useAppStaticOptional } from "../context/AppContext.js";
import { useDatasetSourceAssets } from "../hooks/useDatasetSourceAssets.js";

function indexAssets(assets) {
  const index = new Map();
  for (const asset of assets) if (!index.has(asset.id)) index.set(asset.id, asset);
  return index;
}

const categoryOptions = [
  ["all", "All"],
  ["image", "Images"],
  ["video", "Video"],
  ["upload", "Uploads"],
  ["render", "Renders"],
];

const sourceMediaTabs = [
  ["assets", "Assets"],
  ["upload", "File Upload"],
  ["character", "Character"],
  ["dataset", "Dataset"],
];

// sc-6042: Character Assets "Import" dialog tabs. Images/Videos pick from the
// Project library; Upload brings files in from the local computer. All three add
// the chosen media to the character's asset library.
const characterImportTabs = [
  ["images", "Images"],
  ["videos", "Videos"],
  ["upload", "Upload"],
];

function compactDate(value) {
  if (!value) {
    return "No date";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "No date";
  }
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  }).format(date);
}


function typeLabel(asset) {
  if (assetCanRenderAsImage(asset)) {
    return asset.type === "frame" ? "Frame" : "Image";
  }
  if (assetCanRenderAsVideo(asset)) {
    return "Video";
  }
  return asset?.type ? asset.type[0].toUpperCase() + asset.type.slice(1) : "Asset";
}

function sourceLabel(asset) {
  if (asset?.type === "upload") {
    return "Upload";
  }
  if (asset?.recipe?.mode) {
    return asset.recipe.mode.replaceAll("_", " ");
  }
  if (asset?.generationSetId) {
    return "Render";
  }
  return asset?.recipe?.model ?? asset?.file?.mimeType ?? "Library";
}

function statusLabel(asset) {
  if (asset?.status?.trashed) {
    return "Trashed";
  }
  if (asset?.status?.rejected) {
    return "Rejected";
  }
  if (asset?.status?.favorite) {
    return "Favorite";
  }
  return asset?.status?.state ?? asset?.status?.label ?? "";
}

function assetIdentity(asset) {
  const id = String(asset?.id ?? "");
  return id.length <= 8 ? id : `...${id.slice(-6)}`;
}

function categoryMatches(asset, category) {
  if (category === "all") {
    return true;
  }
  if (category === "image") {
    return assetCanRenderAsImage(asset);
  }
  if (category === "video") {
    return assetCanRenderAsVideo(asset);
  }
  if (category === "upload") {
    return asset?.type === "upload" || asset?.source === "upload" || asset?.file?.source === "upload";
  }
  if (category === "render") {
    return Boolean(asset?.generationSetId || asset?.recipe || asset?.type === "render");
  }
  return true;
}

function searchableText(asset) {
  return [
    titleForAsset(asset),
    asset?.id,
    asset?.type,
    asset?.file?.mimeType,
    asset?.recipe?.mode,
    asset?.recipe?.model,
    asset?.recipe?.prompt,
    statusLabel(asset),
  ]
    .filter(Boolean)
    .join(" ")
    .toLowerCase();
}

function assetSearchIndex(assets) {
  return new Map(assets.map((asset) => [asset.id, searchableText(asset)]));
}

function normalizeSelection(ids, assets, multiple, preserveDatasetSources = false) {
  const available = new Set(assets.map((asset) => asset.id));
  // Read-only dataset sources arrive through a separate lookup. Preserve the
  // user's IDs while that lookup is pending, including when the modal opens first.
  const kept = ids.filter((id) => available.has(id) || (preserveDatasetSources && typeof id === "string" && id.startsWith("dataset-item:")));
  return multiple ? kept : kept.slice(0, 1);
}

function projectMatches(asset, projectId) {
  return Boolean(projectId) && asset?.projectId === projectId;
}

export function activeProjectMediaAsset(asset, projectId, mediaKind) {
  return (
    projectMatches(asset, projectId) &&
    assetMatchesMediaKind(asset, mediaKind) &&
    !asset?.status?.trashed &&
    !asset?.status?.rejected
  );
}

function filterPickerAssets(assets, query, searchIndex) {
  const needle = query.trim().toLowerCase();
  return assets.filter((asset) => !needle || searchIndex.get(asset.id)?.includes(needle));
}

// The `role="listbox"` asset-card grid shared by all three pickers (sc-8937): the
// thumbnail + title/type/source/date/id/status card, its selected styling, and the
// empty-state row. The pickers differ only in selection model and activation, passed
// as callbacks so markup/classes/aria/keyboard behavior stay identical:
//   - `isSelected(asset)` — single-select (id equality) vs multi-select (membership),
//   - `onSelect(asset)` — click handler (set the id, or toggle by asset/id),
//   - `onActivate(asset)` — optional double-click confirm; omit for grids without one,
//   - `ariaMultiselectable` — `undefined` (single), `true`, or `multiple || undefined`,
//   - `emptyLabel` — the empty-state message.
function PickerCardGrid({ assets, isSelected, onSelect, onActivate, ariaMultiselectable, emptyLabel, disabled = false }) {
  return (
    <div aria-multiselectable={ariaMultiselectable} className="asset-picker-grid" role="listbox">
      {assets.map((asset) => {
        const selected = isSelected(asset);
        const status = statusLabel(asset);
        return (
          <button
            aria-selected={selected}
            className={selected ? "asset-picker-card asset-tile-windowed selected" : "asset-picker-card asset-tile-windowed"}
            disabled={disabled}
            key={asset.id}
            onClick={() => onSelect(asset)}
            onDoubleClick={onActivate ? () => onActivate(asset) : undefined}
            role="option"
            type="button"
          >
            <AssetThumbnail asset={asset} />
            <span className="asset-picker-card-copy">
              <strong>{titleForAsset(asset)}</strong>
              <small>
                {typeLabel(asset)} | {sourceLabel(asset)}
              </small>
              <small title={asset.id}>
                {compactDate(asset.createdAt ?? asset.updatedAt)} | ID {assetIdentity(asset)}
                {status ? ` | ${status}` : ""}
              </small>
            </span>
          </button>
        );
      })}
      {assets.length ? null : <div className="empty-panel compact-panel">{emptyLabel}</div>}
    </div>
  );
}

// The name + type/date/id lines naming one selected asset, shared by every selection preview.
export function AssetPreviewCopy({ asset }) {
  return (
    <>
      <strong title={titleForAsset(asset)}>{titleForAsset(asset)}</strong>
      <small title={asset.id}>
        {typeLabel(asset)} | {compactDate(asset.createdAt ?? asset.updatedAt)} | ID {assetIdentity(asset)}
      </small>
    </>
  );
}

export function AssetPreviewChips({ assets, emptyLabel = "No asset selected" }) {
  if (!assets.length) {
    return <div className="asset-picker-empty">{emptyLabel}</div>;
  }

  return (
    <div className="asset-preview-chips">
      {assets.map((asset) => (
        <div className="asset-preview-chip" key={asset.id}>
          <AssetThumbnail asset={asset} />
          <span>
            <AssetPreviewCopy asset={asset} />
          </span>
        </div>
      ))}
    </div>
  );
}

export function ImageEditSourcePickerField({
  assets,
  buttonLabel = "Select image",
  characters = [],
  changeLabel = "Change",
  // clearable=true renders a "Remove" control next to "Change" that resets the
  // selection to "" (onChange("")). Opt-in because some callers (e.g. the edit
  // Source image) require a picked asset; enable it where the source is optional
  // — img2img reference, the optional second edit image, control images — so a
  // once-picked image can actually be un-picked rather than sticking until reload.
  clearable = false,
  emptyLabel = "No source image selected",
  eyebrow = "Image Edit",
  importAsset,
  label = "Source image",
  multiple = false,
  onChange,
  projectId,
  renderSelection,
  // Callers must resolve dataset IDs outside the catalog before opting in.
  reuseDatasetSources = false,
  value = "",
  values = [],
}) {
  return (
    <MediaSourcePickerField
      assets={assets}
      buttonLabel={buttonLabel}
      characters={characters}
      changeLabel={changeLabel}
      clearable={clearable}
      emptyLabel={emptyLabel}
      eyebrow={eyebrow}
      importAsset={importAsset}
      label={label}
      mediaKind="image"
      renderSelection={renderSelection}
      reuseDatasetSources={reuseDatasetSources}
      multiple={multiple}
      onChange={onChange}
      projectId={projectId}
      value={value}
      values={values}
    />
  );
}

export function VideoSourcePickerField({
  assets,
  buttonLabel = "Select clip",
  characters = [],
  changeLabel = "Change",
  clearable = false,
  emptyLabel = "No source clip selected",
  importAsset,
  label = "Source clip",
  multiple = false,
  onChange,
  projectId,
  value = "",
  values = [],
}) {
  return (
    <MediaSourcePickerField
      assets={assets}
      buttonLabel={buttonLabel}
      characters={characters}
      changeLabel={changeLabel}
      clearable={clearable}
      emptyLabel={emptyLabel}
      eyebrow="Video Studio"
      importAsset={importAsset}
      label={label}
      mediaKind="video"
      multiple={multiple}
      onChange={onChange}
      projectId={projectId}
      value={value}
      values={values}
    />
  );
}

export function MediaSourcePickerField({
  assets,
  buttonLabel = "Select",
  characters = [],
  changeLabel = "Change",
  clearable = false,
  emptyLabel = "No asset selected",
  mediaKind = "image",
  eyebrow = mediaKind === "audio" ? "Audio" : "Image Edit",
  importAsset,
  label = "Source",
  multiple = false,
  onChange,
  projectId,
  // (assetFor) => node, drawn in place of the default preview chips. For callers whose selection is
  // a sequence with per-item controls; `assetFor(id)` also resolves read-only dataset sources, and
  // is undefined for an id that no longer resolves.
  renderSelection,
  reuseDatasetSources = false,
  showCharacters = true,
  value = "",
  values = [],
}) {
  const [open, setOpen] = useState(false);
  const app = useAppStaticOptional();
  const sourceProjectId = projectId ?? app?.activeProject?.id;
  const selectedIds = multiple ? values : value ? [value] : [];
  const sourceAssets = useDatasetSourceAssets({ assets, assetIds: selectedIds, projectId: sourceProjectId, token: app?.token });
  const selectableAssets = useMemo(
    () =>
      sourceAssets.filter((asset) =>
        activeProjectMediaAsset(asset, sourceProjectId, mediaKind),
      ),
    [sourceAssets, mediaKind, sourceProjectId],
  );
  const selectableById = useMemo(() => indexAssets(selectableAssets), [selectableAssets]);
  const assetsById = useMemo(() => indexAssets(assets), [assets]);
  const assetFor = (id) => selectableById.get(id) ?? assetsById.get(id);
  const selectedAssets = selectedIds.map(assetFor).filter(Boolean);

  function confirm(ids) {
    onChange(multiple ? ids : ids[0] ?? "");
    setOpen(false);
  }

  return (
    <div className="asset-picker-field">
      <div className="asset-picker-head">
        <span className="asset-picker-label">{label}</span>
        <div className="asset-picker-actions">
          {/* Gate on the value, not the resolved asset: a still-sent id that no longer
              resolves (asset trashed/filtered out) must still be clearable. */}
          {clearable && selectedIds.length ? (
            <button className="asset-picker-clear" onClick={() => onChange(multiple ? [] : "")} type="button">
              Remove
            </button>
          ) : null}
          <button aria-haspopup="dialog" onClick={() => setOpen(true)} type="button">
            {selectedAssets.length ? changeLabel : buttonLabel}
          </button>
        </div>
      </div>
      {renderSelection
        ? renderSelection(assetFor)
        : <AssetPreviewChips assets={selectedAssets} emptyLabel={emptyLabel} />}
      {open ? (
        <MediaSourcePickerModal
          assets={selectableAssets}
          characters={characters}
          eyebrow={eyebrow}
          importAsset={importAsset}
          initialSelectedIds={selectedIds}
          mediaKind={mediaKind}
          multiple={multiple}
          onCancel={() => setOpen(false)}
          onConfirm={confirm}
          projectId={sourceProjectId}
          reuseDatasetSources={reuseDatasetSources}
          showCharacters={showCharacters}
          title={label}
        />
      ) : null}
    </div>
  );
}

function assetMatchesMediaKind(asset, mediaKind) {
  if (mediaKind === "video") {
    return assetCanRenderAsVideo(asset);
  }
  if (mediaKind === "audio") {
    return assetCanRenderAsAudio(asset);
  }
  return assetCanRenderAsImage(asset) || asset?.type === "frame";
}

// Callers that open this modal directly supply active project assets of the requested kind.
export function MediaSourcePickerModal({
  assets,
  characters = [],
  eyebrow = "Library",
  importAsset,
  initialSelectedIds,
  mediaKind = "image",
  multiple = false,
  onCancel,
  onConfirm,
  projectId,
  reuseDatasetSources = false,
  showCharacters = true,
  title,
}) {
  const [tab, setTab] = useState("assets");
  const [query, setQuery] = useState("");
  const [preparing, setPreparing] = useState(false);
  const datasetPicker = useDatasetPicker({ enabled: tab === "dataset", assets, projectId, importAsset });
  const selectableAssets = useMemo(
    () => datasetPicker.allAssets.filter((asset) => assetMatchesMediaKind(asset, mediaKind) && !asset.status?.trashed && !asset.status?.rejected),
    [datasetPicker.allAssets, mediaKind],
  );
  const [selectedIds, setSelectedIds] = useState(() => normalizeSelection(initialSelectedIds, assets, multiple, reuseDatasetSources));
  const selectedSet = new Set(selectedIds);
  const selectedIdsRef = useRef(normalizeSelection(initialSelectedIds, assets, multiple, reuseDatasetSources));
  const selectionVersionRef = useRef(0);
  const [characterId, setCharacterId] = useState(characters[0]?.id ?? "");
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const mediaLabel = mediaKind;

  useEffect(() => {
    setSelectedIds((ids) => {
      const nextIds = normalizeSelection(ids, selectableAssets, multiple, reuseDatasetSources);
      selectedIdsRef.current = nextIds;
      return nextIds;
    });
  }, [selectableAssets, multiple, reuseDatasetSources]);

  function updateSelectedIds(updater) {
    const nextIds = updater(selectedIdsRef.current);
    selectedIdsRef.current = nextIds;
    setSelectedIds(nextIds);
    return nextIds;
  }

  useEffect(() => {
    if (characterId && characters.some((character) => character.id === characterId)) {
      return;
    }
    setCharacterId(characters[0]?.id ?? "");
  }, [characters, characterId]);

  const selectedCharacter = characters.find((character) => character.id === characterId) ?? null;
  const characterReferenceIds = useMemo(() => characterAssetIdIndex(characters), [characters]);
  const characterAssets = useMemo(
    () =>
      assets.filter((asset) =>
        assetMatchesCharacter(asset, characterId, selectedCharacter, characterReferenceIds.get(characterId)),
      ),
    [assets, characterId, selectedCharacter, characterReferenceIds],
  );
  // The Assets tab shows the project library minus media that already belongs
  // to a character when the Character tab is enabled. Without that tab, all
  // supplied project media stays available under Assets.
  const nonCharacterAssets = useMemo(
    () =>
      assets.filter(
        (asset) =>
          !asset.datasetOwned && (!showCharacters || !characters.some((character) =>
            assetMatchesCharacter(asset, character.id, character, characterReferenceIds.get(character.id)),
          )),
      ),
    [assets, characters, characterReferenceIds, showCharacters],
  );
  const allCharacterAssetCount = assets.filter((asset) => !asset.datasetOwned).length - nonCharacterAssets.length;
  const datasetAssets = useMemo(
    () => datasetPicker.datasetAssets.filter((asset) => assetMatchesMediaKind(asset, mediaKind) && !asset.status?.trashed && !asset.status?.rejected),
    [datasetPicker.datasetAssets, mediaKind],
  );
  const tabAssets = tab === "dataset" ? datasetAssets : tab === "character" ? characterAssets : nonCharacterAssets;
  const searchIndex = useMemo(() => assetSearchIndex(tabAssets), [tabAssets]);
  const visibleAssets = useMemo(() => filterPickerAssets(tabAssets, query, searchIndex), [tabAssets, query, searchIndex]);

  async function handleUpload(files) {
    const selectedFiles = Array.from(files ?? []);
    if (!selectedFiles.length || uploading) {
      return;
    }
    if (!importAsset) {
      setUploadError("File upload is unavailable in this context.");
      return;
    }
    if (selectedFiles.some((file) => !fileMatchesMediaKind(file, mediaKind))) {
      setUploadError(`Choose ${mediaLabel} files only.`);
      return;
    }
    setUploading(true);
    setUploadError("");
    const selectionVersion = selectionVersionRef.current;
    try {
      const outcomes = await Promise.allSettled(
        (multiple ? selectedFiles : selectedFiles.slice(0, 1)).map((file) =>
          importAsset(file, { select: false, throwOnError: true }),
        ),
      );
      const importedIds = outcomes
        .filter((outcome) => outcome.status === "fulfilled" && outcome.value?.id && assetMatchesMediaKind(outcome.value, mediaKind))
        .map((outcome) => outcome.value.id);
      const failureCount = outcomes.length - importedIds.length;
      // Uploads settle later than card clicks. Merge into the latest selection rather than
      // the render-time `selectedIds` captured when the upload began. A manual single-select
      // made while the import was pending wins over the import's automatic selection.
      const nextIds = updateSelectedIds((currentIds) =>
        multiple
          ? [...new Set([...currentIds, ...importedIds])]
          : selectionVersion === selectionVersionRef.current
            ? importedIds.slice(0, 1)
            : currentIds,
      );
      if (failureCount) {
        setUploadError(
          importedIds.length
            ? `Imported ${importedIds.length} ${mediaLabel}${importedIds.length === 1 ? "" : "s"}; ${failureCount} failed.`
            : `Could not import the selected ${mediaLabel}${outcomes.length === 1 ? "" : "s"}.`,
        );
        return;
      }
      if (importedIds.length) {
        await confirmSelection(nextIds);
      }
    } catch (err) {
      setUploadError(err?.message ?? `Could not import the ${mediaLabel}.`);
    } finally {
      setUploading(false);
    }
  }

  async function confirmSelection(ids) {
    if (preparing) return;
    if (reuseDatasetSources || !ids.some((id) => selectableAssets.find((asset) => asset.id === id)?.datasetOwned)) {
      onConfirm(ids);
      return;
    }
    setPreparing(true);
    setUploadError("");
    try {
      onConfirm(await datasetPicker.resolveSelection(ids));
    } catch (error) {
      if (error.name !== "AbortError") setUploadError(error.message ?? "Could not use the dataset selection.");
    } finally {
      setPreparing(false);
    }
  }

  function switchTab(nextTab) {
    setTab(nextTab);
    setQuery("");
    setUploadError("");
  }

  function renderAssetGrid(emptyLabel) {
    function toggleAsset(asset) {
      selectionVersionRef.current += 1;
      updateSelectedIds((ids) => {
        if (multiple) {
          return ids.includes(asset.id) ? ids.filter((id) => id !== asset.id) : [...ids, asset.id];
        }
        return [asset.id];
      });
    }

    return (
      <PickerCardGrid
        ariaMultiselectable={multiple || undefined}
        assets={visibleAssets}
        disabled={preparing}
        emptyLabel={emptyLabel}
        isSelected={(asset) => selectedSet.has(asset.id)}
        onActivate={multiple ? undefined : (asset) => confirmSelection([asset.id])}
        onSelect={toggleAsset}
      />
    );
  }

  return (
    <Modal className="asset-picker-modal image-edit-source-modal media-source-modal" labelledBy="asset-picker-title" onClose={onCancel}>
      <header className="asset-picker-modal-head">
        <div>
          <p className="eyebrow">{eyebrow}</p>
          <h2 id="asset-picker-title">Choose {title.toLowerCase()}</h2>
        </div>
        <button className="modal-close" onClick={onCancel} type="button">
          Close
        </button>
      </header>

      <div className="asset-picker-toolbar">
        <div className="segmented-control compact-segment" role="tablist" aria-label={`Source ${mediaLabel} source`}>
          {sourceMediaTabs.filter(([key]) => showCharacters || key !== "character").map(([key, label]) => (
            <button
              aria-selected={tab === key}
              className={tab === key ? "active" : ""}
              disabled={preparing}
              key={key}
              onClick={() => switchTab(key)}
              role="tab"
              type="button"
            >
              {label}
              {key === "assets" ? <span>{nonCharacterAssets.length}</span> : null}
              {key === "character" ? <span>{allCharacterAssetCount}</span> : null}
            </button>
          ))}
        </div>
        {tab === "upload" ? null : (
          <input
            aria-label={`Search source ${mediaLabel}s`}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={tab === "dataset" ? "Search dataset assets" : tab === "character" ? "Search character assets" : "Search project assets"}
            value={query}
          />
        )}
      </div>

      {tab === "assets" ? renderAssetGrid(`No active project ${mediaLabel}s match this view`) : null}

      {tab === "upload" ? (
        <FileDropzone
          accept={`${mediaKind}/*`}
          active={dragActive}
          busy={uploading}
          hint={uploading ? `Importing ${mediaLabel}${multiple ? "s" : ""}...` : `Drop ${multiple ? `${mediaLabel}s` : `a ${mediaLabel}`} here, or`}
          multiple={multiple}
          onActiveChange={setDragActive}
          onFiles={handleUpload}
        />
      ) : null}
      {uploadError ? <p className="inline-warning">{uploadError}</p> : null}

      {tab === "character" ? (
        <div className="dataset-add-character">
          <label>
            Character
            <select aria-label="Character" onChange={(event) => setCharacterId(event.target.value)} value={characterId}>
              {characters.length ? null : <option value="">No characters yet</option>}
              {characters.map((character) => (
                <option key={character.id} value={character.id}>
                  {character.name ?? character.id}
                </option>
              ))}
            </select>
          </label>
          {renderAssetGrid(characterId ? `No active ${mediaLabel}s for this character` : "Select a character")}
        </div>
      ) : null}

      <DatasetPickerControls disabled={preparing} picker={datasetPicker}>
        {renderAssetGrid(datasetPicker.emptyLabel)}
      </DatasetPickerControls>

      <footer className="asset-picker-footer">
        <span>
          {selectedIds.length
            ? `${selectedIds.length} selected`
            : tab === "upload"
              ? `Upload ${multiple ? `${mediaLabel}s` : `a ${mediaLabel}`} to use ${multiple ? "them" : "it"}`
              : "No selection"}
        </span>
        <div className="detail-actions">
          <button onClick={onCancel} type="button">
            Cancel
          </button>
          <button disabled={preparing || uploading || (!multiple && !selectedIds.length)} onClick={() => confirmSelection(selectedIds)} type="button">
            {preparing ? "Preparing selection…" : "Use Selection"}
          </button>
        </div>
      </footer>
    </Modal>
  );
}

export function AssetPickerField({
  assets,
  buttonLabel = "Select",
  emptyLabel,
  label,
  changeLabel = "Change",
  // Optional local-file import (sc-17137 review, B3): when the caller passes the app importer
  // and a mediaKind, the modal grows the same dropzone the image/clip source pickers carry, so
  // a picker scoped to a kind the project has none of (e.g. reference audio in a project with
  // no audio assets) is not a dead end. Absent, the picker is byte-identical to before.
  importAsset = null,
  mediaKind = null,
  multiple = false,
  onChange,
  // showCategories=false drops the All/Images/Video/Uploads/Renders segmented
  // control and renders just a scoped multi-select grid (sc-6042). Used by the
  // character reference picker, which is already scoped to one character's
  // assets, so the category tabs were redundant/empty noise there.
  showCategories = true,
  value = "",
  values = [],
}) {
  const [open, setOpen] = useState(false);
  const selectedIds = multiple ? values : value ? [value] : [];
  const assetsById = useMemo(() => indexAssets(assets), [assets]);
  const selectedAssets = selectedIds.map((id) => assetsById.get(id)).filter(Boolean);

  function confirm(ids) {
    onChange(multiple ? ids : ids[0] ?? "");
    setOpen(false);
  }

  return (
    <div className="asset-picker-field">
      <div className="asset-picker-head">
        <span className="asset-picker-label">{label}</span>
        <button aria-haspopup="dialog" onClick={() => setOpen(true)} type="button">
          {selectedAssets.length ? changeLabel : buttonLabel}
        </button>
      </div>
      <AssetPreviewChips assets={selectedAssets} emptyLabel={emptyLabel ?? (multiple ? "No assets selected" : "No asset selected")} />
      {open ? (
        <AssetPickerModal
          assets={assets}
          importAsset={importAsset}
          initialSelectedIds={selectedIds}
          mediaKind={mediaKind}
          multiple={multiple}
          onCancel={() => setOpen(false)}
          onConfirm={confirm}
          showCategories={showCategories}
          title={label}
        />
      ) : null}
    </div>
  );
}

export function AssetPickerModal({
  assets,
  importAsset = null,
  initialSelectedIds,
  mediaKind = null,
  multiple = false,
  onCancel,
  onConfirm,
  showCategories = true,
  title = "Select assets",
}) {
  const [category, setCategory] = useState("all");
  const [query, setQuery] = useState("");
  const [selectedIds, setSelectedIds] = useState(() => normalizeSelection(initialSelectedIds, assets, multiple));
  const selectedSet = new Set(selectedIds);
  const selectedIdsRef = useRef(normalizeSelection(initialSelectedIds, assets, multiple));
  const selectionVersionRef = useRef(0);
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const canImport = typeof importAsset === "function" && Boolean(mediaKind);
  const mediaLabel = mediaKind ?? "file";

  useEffect(() => {
    setSelectedIds((ids) => {
      const nextIds = normalizeSelection(ids, assets, multiple);
      selectedIdsRef.current = nextIds;
      return nextIds;
    });
  }, [assets, multiple]);

  function updateSelectedIds(updater) {
    const nextIds = updater(selectedIdsRef.current);
    selectedIdsRef.current = nextIds;
    setSelectedIds(nextIds);
    return nextIds;
  }

  // Mirrors MediaSourcePickerModal's upload path: import each file with `select: false` (a
  // field-scoped picker must not hijack the app-wide Library selection), keep only imports of
  // the picker's media kind, then confirm the enlarged selection when every import landed.
  async function handleUpload(files) {
    const selectedFiles = Array.from(files ?? []);
    if (!selectedFiles.length || uploading || !canImport) {
      return;
    }
    if (selectedFiles.some((file) => !fileMatchesMediaKind(file, mediaKind))) {
      setUploadError(`Choose ${mediaLabel} files only.`);
      return;
    }
    setUploading(true);
    setUploadError("");
    const selectionVersion = selectionVersionRef.current;
    try {
      const outcomes = await Promise.allSettled(
        (multiple ? selectedFiles : selectedFiles.slice(0, 1)).map((file) =>
          importAsset(file, { select: false, throwOnError: true }),
        ),
      );
      const importedIds = outcomes
        .filter(
          (outcome) =>
            outcome.status === "fulfilled" &&
            outcome.value?.id &&
            assetMatchesMediaKind(outcome.value, mediaKind),
        )
        .map((outcome) => outcome.value.id);
      const failureCount = outcomes.length - importedIds.length;
      const nextIds = updateSelectedIds((currentIds) =>
        multiple
          ? [...new Set([...currentIds, ...importedIds])]
          : selectionVersion === selectionVersionRef.current
            ? importedIds.slice(0, 1)
            : currentIds,
      );
      if (failureCount) {
        setUploadError(
          importedIds.length
            ? `Imported ${importedIds.length} ${mediaLabel} file${importedIds.length === 1 ? "" : "s"}; ${failureCount} failed.`
            : `Could not import the selected ${mediaLabel} file${outcomes.length === 1 ? "" : "s"}.`,
        );
        return;
      }
      if (importedIds.length) {
        onConfirm(nextIds);
      }
    } catch (err) {
      setUploadError(err?.message ?? `Could not import the ${mediaLabel} file.`);
    } finally {
      setUploading(false);
    }
  }

  const categoryCounts = useMemo(() => {
    return Object.fromEntries(categoryOptions.map(([key]) => [key, assets.filter((asset) => categoryMatches(asset, key)).length]));
  }, [assets]);

  const searchIndex = useMemo(() => assetSearchIndex(assets), [assets]);

  // With the category control hidden the grid is unfiltered (the caller already
  // scoped `assets`), so pin the active category to "all".
  const activeCategory = showCategories ? category : "all";
  const visibleAssets = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return assets.filter((asset) => categoryMatches(asset, activeCategory) && (!needle || searchIndex.get(asset.id)?.includes(needle)));
  }, [assets, activeCategory, query, searchIndex]);

  function toggleAsset(asset) {
    selectionVersionRef.current += 1;
    updateSelectedIds((ids) => {
      if (multiple) {
        return ids.includes(asset.id) ? ids.filter((id) => id !== asset.id) : [...ids, asset.id];
      }
      return [asset.id];
    });
  }

  return (
    <Modal className="asset-picker-modal" labelledBy="asset-picker-title" onClose={onCancel}>
        <header className="asset-picker-modal-head">
          <div>
            <p className="eyebrow">Library</p>
            <h2 id="asset-picker-title">{title}</h2>
          </div>
          <button className="modal-close" onClick={onCancel} type="button">
            Close
          </button>
        </header>

        <div className="asset-picker-toolbar">
          {showCategories ? (
            <div className="segmented-control compact-segment" role="tablist" aria-label="Asset category">
              {categoryOptions.map(([key, label]) => (
                <button className={category === key ? "active" : ""} key={key} onClick={() => setCategory(key)} type="button">
                  {label} <span>{categoryCounts[key]}</span>
                </button>
              ))}
            </div>
          ) : null}
          <input
            aria-label="Search assets"
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search title, type, prompt"
            value={query}
          />
        </div>

        <PickerCardGrid
          ariaMultiselectable={multiple || undefined}
          assets={visibleAssets}
          emptyLabel="No assets match this view"
          isSelected={(asset) => selectedSet.has(asset.id)}
          onActivate={(asset) => !multiple && onConfirm([asset.id])}
          onSelect={(asset) => toggleAsset(asset)}
        />

        {canImport ? (
          <FileDropzone
            accept={`${mediaKind}/*`}
            active={dragActive}
            busy={uploading}
            hint={
              uploading
                ? `Importing ${mediaLabel}${multiple ? " files" : ""}...`
                : `Drop ${multiple ? `${mediaLabel} files` : `a ${mediaLabel} file`} here, or`
            }
            multiple={multiple}
            onActiveChange={setDragActive}
              onFiles={handleUpload}
          />
        ) : null}
        {canImport && uploadError ? <p className="inline-warning">{uploadError}</p> : null}

        <footer className="asset-picker-footer">
          <span>{selectedIds.length ? `${selectedIds.length} selected` : "No selection"}</span>
          <div className="detail-actions">
            <button onClick={onCancel} type="button">
              Cancel
            </button>
            <button disabled={!multiple && !selectedIds.length} onClick={() => onConfirm(selectedIds)} type="button">
              Use Selection
            </button>
          </div>
        </footer>
    </Modal>
  );
}

// sc-6042: Import media into a character's asset library. Three tabs, all
// multi-select: Images and Videos pull from the Project asset library (of the
// matching type, excluding media already in this character's library); Upload
// brings file(s) in from the local computer. Project selections are attached via
// onImport(assetIds); uploads are imported into the project first (importAsset)
// then handed to the same onImport so both paths converge on one "attach" step.
export function CharacterImportDialog({
  assets = [],
  projectId,
  characterId,
  character,
  characterName,
  importAsset,
  onImport,
  onClose,
}) {
  const [tab, setTab] = useState("images");
  const [query, setQuery] = useState("");
  const [selectedIds, setSelectedIds] = useState([]);
  const selectedSet = new Set(selectedIds);
  const [dragActive, setDragActive] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const imageCandidates = useMemo(
    () =>
      assets.filter(
        (asset) => activeProjectMediaAsset(asset, projectId, "image") && !assetMatchesCharacter(asset, characterId, character),
      ),
    [assets, projectId, characterId, character],
  );
  const videoCandidates = useMemo(
    () =>
      assets.filter(
        (asset) => activeProjectMediaAsset(asset, projectId, "video") && !assetMatchesCharacter(asset, characterId, character),
      ),
    [assets, projectId, characterId, character],
  );

  const tabAssets = tab === "videos" ? videoCandidates : imageCandidates;
  const searchIndex = useMemo(() => assetSearchIndex(tabAssets), [tabAssets]);
  const visibleAssets = useMemo(() => filterPickerAssets(tabAssets, query, searchIndex), [tabAssets, query, searchIndex]);

  function toggleAsset(id) {
    setSelectedIds((ids) => (ids.includes(id) ? ids.filter((value) => value !== id) : [...ids, id]));
  }

  function switchTab(next) {
    setTab(next);
    setQuery("");
    setSelectedIds([]);
    setError("");
  }

  const [pendingAttachments, setPendingAttachments] = useState([]);
  async function attach(assetIds, { keepOpen = false } = {}) {
    const result = await onImport(assetIds);
    if (result?.failedIds?.length) {
      setPendingAttachments(result.failedIds);
      setSelectedIds(result.failedIds);
      setTab("images");
      setError(`Attached ${result.attached} of ${assetIds.length}. Retry the remaining assets.`);
      setBusy(false);
      return result;
    }
    setPendingAttachments([]);
    if (!keepOpen) onClose();
    return result ?? { attached: assetIds.length, failedIds: [] };
  }

  async function commitSelection() {
    if (!selectedIds.length || busy) {
      return;
    }
    setBusy(true);
    setError("");
    try {
      await attach(selectedIds);
    } catch (err) {
      setError(err?.message ?? "Could not import the selection.");
      setBusy(false);
    }
  }

  async function handleUploadFiles(fileList) {
    const files = Array.from(fileList ?? []);
    if (!files.length || busy) {
      return;
    }
    if (!importAsset) {
      setError("File upload is unavailable in this context.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const outcomes = await uploadFiles(files, (file) => importAsset(file, { throwOnError: true }));
      const importedIds = outcomes.filter((item) => item.value).map((item) => item.value.id);
      const failures = outcomes.filter((item) => item.error);
      const attachment = importedIds.length ? await attach(importedIds, { keepOpen: failures.length > 0 }) : null;
      if (failures.length) {
        const pending = attachment?.failedIds?.length ?? 0;
        setError(`Attached ${attachment?.attached ?? 0} of ${files.length}. Failed uploads: ${failures.map(({ file }) => file.name).join(", ")}. Retry those files.${pending ? ` ${pending} attachments can also be retried.` : ""}`);
        setBusy(false);
      } else if (!importedIds.length) {
        setError("Upload failed — try another file.");
        setBusy(false);
      }
    } catch (err) {
      setError(err?.message ?? "Upload failed — try another file.");
      setBusy(false);
    }
  }

  function renderGrid(emptyLabel) {
    return (
      <PickerCardGrid
        ariaMultiselectable
        assets={visibleAssets}
        emptyLabel={emptyLabel}
        isSelected={(asset) => selectedSet.has(asset.id)}
        onSelect={(asset) => toggleAsset(asset.id)}
      />
    );
  }

  return (
    <Modal className="asset-picker-modal character-import-modal" labelledBy="character-import-title" onClose={onClose}>
      <header className="asset-picker-modal-head">
        <div>
          <p className="eyebrow">Character assets</p>
          <h2 id="character-import-title">Import to {characterName || "character"}</h2>
        </div>
        <button className="modal-close" onClick={onClose} type="button">
          Close
        </button>
      </header>

      <div className="asset-picker-toolbar">
        <div className="segmented-control compact-segment" role="tablist" aria-label="Import source">
          {characterImportTabs.map(([key, label]) => (
            <button
              aria-selected={tab === key}
              className={tab === key ? "active" : ""}
              key={key}
              onClick={() => switchTab(key)}
              role="tab"
              type="button"
            >
              {label}
              {key === "images" ? <span>{imageCandidates.length}</span> : null}
              {key === "videos" ? <span>{videoCandidates.length}</span> : null}
            </button>
          ))}
        </div>
        {tab === "upload" ? null : (
          <input
            aria-label="Search project assets"
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search project assets"
            value={query}
          />
        )}
      </div>

      {tab === "images" ? renderGrid("No project images to import") : null}
      {tab === "videos" ? renderGrid("No project videos to import") : null}

      {tab === "upload" ? (
        <FileDropzone
          accept="image/*,video/*"
          active={dragActive}
          busy={busy}
          hint={busy ? "Importing…" : "Drop images or videos here, or"}
          multiple
          onActiveChange={setDragActive}
          onFiles={handleUploadFiles}
        />
      ) : null}

      {error ? <p className="inline-warning">{error}</p> : null}
      {pendingAttachments.length ? <button type="button" disabled={busy} onClick={async () => {
        setBusy(true);
        setError("");
        try { await attach(pendingAttachments); } catch (err) { setError(err?.message ?? "Could not attach assets."); setBusy(false); }
      }}>Retry {pendingAttachments.length} attachments</button> : null}

      {tab === "upload" ? null : (
        <footer className="asset-picker-footer">
          <span>{selectedIds.length ? `${selectedIds.length} selected` : "No selection"}</span>
          <div className="detail-actions">
            <button onClick={onClose} type="button">
              Cancel
            </button>
            <button className="primary-action" disabled={!selectedIds.length || busy} onClick={commitSelection} type="button">
              {busy ? "Importing…" : `Import ${selectedIds.length || ""}`.trim()}
            </button>
          </div>
        </footer>
      )}
    </Modal>
  );
}
