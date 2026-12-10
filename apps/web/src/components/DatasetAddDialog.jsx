import { titleForAsset } from "../assetTitle.js";
import React, { useEffect, useMemo, useState } from "react";
import { isLibraryAsset } from "../constants.js";
import { assetMatchesCharacter } from "../characterMembership.js";
import { AssetThumbnail, assetCanRenderAsImage } from "./assetMedia.jsx";
import { FileDropzone } from "./FileDropzone.jsx";
import { Modal } from "./Modal.jsx";
import { useDatasetPicker } from "../hooks/useDatasetPicker.js";
import { DatasetPickerControls } from "./DatasetPickerControls.jsx";


const TABS = [
  ["file", "File"],
  ["library", "Asset Library"],
  ["character", "Character"],
  ["dataset", "Dataset"],
];

// Multi-select grid shared by the Library and Character tabs. Selection is
// local to the dialog; nothing is added to the dataset until "Add" is pressed.
function CandidateGrid({ assets, selectedIds, onToggle, emptyLabel, multiple = true, disabled = false }) {
  if (!assets.length) {
    return <div className="empty-panel compact-panel">{emptyLabel}</div>;
  }
  const selectedSet = new Set(selectedIds);
  return (
    <div aria-multiselectable={multiple || undefined} className="dataset-add-grid" role="listbox">
      {assets.map((asset) => {
        const selected = selectedSet.has(asset.id);
        return (
          <button
            aria-selected={selected}
            className={selected ? "dataset-add-card asset-tile-windowed selected" : "dataset-add-card asset-tile-windowed"}
            disabled={disabled}
            key={asset.id}
            onClick={() => onToggle(asset.id)}
            role="option"
            type="button"
          >
            <AssetThumbnail asset={asset} />
            <span>{titleForAsset(asset)}</span>
          </button>
        );
      })}
    </div>
  );
}

// Add-to-dataset modal: drag/upload files, pick from the scoped Asset Library,
// or pull images from a character or workspace dataset. The dataset
// editor owns membership + import; this dialog only collects a selection or
// hands files back via onImport.
export function DatasetAddDialog({
  assets = [],
  memberIds = [],
  characters = [],
  importing = false,
  importProgress = "",
  importError = "",
  onCancelImport,
  onImport,
  onAdd,
  onClose,
  title = "Add images to dataset",
  eyebrow = "Add images",
  confirmLabel = "Add",
  fileAccept = "image/*,.txt,text/plain",
  fileHint = "Drag images and caption .txt files here, or",
  multiple = true,
  // The tab it opens on: the Data Sets "Add images" menu opens the library or the file drop directly.
  initialTab = "file",
  // Told the open tab, on open and on every switch (the Data Sets page reports it to the help icon).
  onTabChange,
}) {
  const [preparing, setPreparing] = useState(false);
  const [datasetError, setDatasetError] = useState("");
  const [tab, setTab] = useState(initialTab);
  useEffect(() => { onTabChange?.(tab); }, [tab, onTabChange]);
  const [selectedIds, setSelectedIds] = useState([]);
  const [characterId, setCharacterId] = useState(characters[0]?.id ?? "");
  const [dragActive, setDragActive] = useState(false);

  const datasetPicker = useDatasetPicker({ enabled: tab === "dataset", assets });

  const memberSet = useMemo(() => new Set(memberIds), [memberIds]);

  // Library tab: studio + uploaded media only via the shared library allow-list
  // (sc-2024 / sc-8339) — never Character Studio test outputs, Pose/Key Point library
  // assets, or unknown origins — and nothing already in the dataset.
  const libraryCandidates = useMemo(
    () =>
      assets.filter(
        (asset) =>
          assetCanRenderAsImage(asset) &&
          isLibraryAsset(asset) &&
          !memberSet.has(asset.id) &&
          !asset.status?.trashed,
      ),
    [assets, memberSet],
  );

  // Character tab: this character's images (including its Character Studio
  // outputs, which the Library tab hides), minus current members.
  const characterCandidates = useMemo(
    () => {
      const selectedCharacter = characters.find((character) => character.id === characterId) ?? null;
      return assets.filter((asset) => assetMatchesCharacter(asset, characterId, selectedCharacter) && !memberSet.has(asset.id));
    },
    [assets, characterId, characters, memberSet],
  );

  const datasetCandidates = useMemo(
    () => datasetPicker.datasetAssets.filter((asset) => assetCanRenderAsImage(asset) && !memberSet.has(asset.id) && !asset.status?.trashed && !asset.status?.rejected),
    [datasetPicker.datasetAssets, memberSet],
  );

  function toggle(id) {
    setSelectedIds((ids) => {
      if (ids.includes(id)) {
        return ids.filter((value) => value !== id);
      }
      return multiple ? [...ids, id] : [id];
    });
  }

  async function commit() {
    if (preparing) return;
    if (tab === "dataset" && selectedIds.length) {
      setPreparing(true);
      setDatasetError("");
      try {
        // Use each caller's existing file handler: the editor opens the image,
        // while dataset/pose/keypoint flows apply their own import semantics.
        const { files, assetIds } = await datasetPicker.readSelection(selectedIds);
        if (assetIds.length) await onAdd(assetIds, null);
        if (files.length) await importFiles(files);
        else setSelectedIds([]);
      } catch (error) {
        if (error.name !== "AbortError") setDatasetError(error.message ?? "Could not use the dataset selection.");
      } finally {
        setPreparing(false);
      }
      return;
    }
    if (selectedIds.length) {
      // sc-2022: adding from the Character tab associates the dataset with that
      // character on the next save; other sources pass no character.
      const result = onAdd(selectedIds, tab === "character" ? characterId : null);
      setSelectedIds(result?.rejectedIds ?? []);
    }
  }

  async function importFiles(files) {
    const result = await onImport(files);
    setSelectedIds(result?.rejectedIds ?? []);
    if (result?.rejectedIds?.length) {
      setTab("library");
    }
  }

  function switchTab(next) {
    setTab(next);
    setSelectedIds([]);
    setDatasetError("");
  }

  return (
    <Modal className="dataset-add-modal" labelledBy="dataset-add-title" onClose={onClose}>
      <header className="dataset-add-head">
        <div>
          <p className="eyebrow">{eyebrow}</p>
          <h2 id="dataset-add-title">{title}</h2>
        </div>
        <button className="modal-close" onClick={onClose} type="button">
          Close
        </button>
      </header>

      <div className="segmented-control compact-segment" role="tablist" aria-label="Add source">
        {TABS.map(([key, label]) => (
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
          </button>
        ))}
      </div>

      {tab === "file" ? (
        <FileDropzone
          accept={fileAccept}
          active={dragActive}
          busy={importing}
          busyLabel={importProgress || "Importing"}
          hint={fileHint}
          multiple={multiple}
          onActiveChange={setDragActive}
          onFiles={importFiles}
        />
      ) : null}

      {tab === "file" && importing ? <button type="button" onClick={onCancelImport}>Cancel import</button> : null}
      {tab === "file" && importProgress && importing ? <p role="status">{importProgress}</p> : null}
      {importError ? <p className="inline-warning" role="alert">{importError}</p> : null}

      {tab === "library" ? (
        <CandidateGrid
          assets={libraryCandidates}
          emptyLabel="No library images to add"
          multiple={multiple}
          onToggle={toggle}
          selectedIds={selectedIds}
        />
      ) : null}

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
          <CandidateGrid
            assets={characterCandidates}
            emptyLabel={characterId ? "No images for this character yet" : "Select a character"}
            multiple={multiple}
            onToggle={toggle}
            selectedIds={selectedIds}
          />
        </div>
      ) : null}

      <DatasetPickerControls disabled={preparing} picker={datasetPicker}>
        <CandidateGrid
          assets={datasetCandidates}
          disabled={preparing}
          emptyLabel={datasetPicker.emptyLabel}
          multiple={multiple}
          onToggle={toggle}
          selectedIds={selectedIds}
        />
      </DatasetPickerControls>
      {datasetError ? <p className="inline-warning" role="alert">{datasetError}</p> : null}

      {tab === "file" ? null : (
        <footer className="dataset-add-footer">
          <span>{selectedIds.length ? `${selectedIds.length} selected` : "No selection"}</span>
          <div className="detail-actions">
            <button onClick={onClose} type="button">
              Done
            </button>
            <button className="primary-action" disabled={preparing || importing || !selectedIds.length} onClick={commit} type="button">
              {preparing ? "Preparing selection…" : confirmLabel}
              {multiple ? ` ${selectedIds.length || ""}` : ""}
            </button>
          </div>
        </footer>
      )}
    </Modal>
  );
}
