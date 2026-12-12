import React, { useEffect, useId, useMemo, useState } from "react";
import { useAppContext } from "../../context/AppContext.js";
import { errorMessage } from "../../errorMessage.js";
import { datasetItemProjectPath } from "../../training/datasetHelpers.js";
import { AssetThumbnail } from "../../components/assetMedia.jsx";
import { Icon } from "../../components/Icons.jsx";
import { Modal } from "../../components/Modal.jsx";
import { HelpLink } from "../../help/HelpLink.jsx";

const VIDEO_FILE = /\.(mp4|webm|mov|mkv|avi|m4v)$/i;

// A dataset item's stored file, as the thumbnail component takes one.
function itemAsset(dataset, item, projectId) {
  const type = VIDEO_FILE.test(item.path) ? "video" : "image";
  return {
    id: item.id,
    projectId,
    type,
    displayName: item.displayName || item.id,
    file: { path: datasetItemProjectPath(dataset, item), mimeType: `${type}/${item.path.split(".").pop()}` },
  };
}

// Which of a training dataset's images a RefMod uses. `itemIds` starts the choice (`null` is every
// image); `onConfirm` gets the chosen ids in dataset order, or `undefined` for every image, which is
// how the API takes the whole dataset.
export function RefModDatasetItems({ dataset, itemIds, max, onCancel, onConfirm }) {
  const { activeProject, loadTrainingDataset } = useAppContext();
  const projectId = activeProject?.id;
  const titleId = useId();
  const [loaded, setLoaded] = useState(null);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [chosen, setChosen] = useState(() => new Set(itemIds ?? []));
  useEffect(() => {
    let live = true;
    loadTrainingDataset(dataset.id, projectId)
      .then((detail) => {
        if (!live) return;
        const ids = (detail?.items ?? []).map((item) => item.id);
        setLoaded(detail);
        setChosen((current) => new Set(itemIds ? ids.filter((id) => current.has(id)) : ids));
      })
      .catch((err) => live && setError(errorMessage(err, "Couldn't load the dataset's images.")));
    return () => {
      live = false;
    };
    // The dialog is opened for one dataset and one starting choice.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataset.id, projectId]);

  const items = useMemo(
    () => (loaded?.items ?? []).map((item) => itemAsset(loaded, item, projectId)),
    [loaded, projectId],
  );
  const term = query.trim().toLowerCase();
  const shown = items.filter((item) => item.displayName.toLowerCase().includes(term));
  function toggle(id) {
    setChosen((current) => {
      const next = new Set(current);
      if (!next.delete(id)) next.add(id);
      return next;
    });
  }
  function confirm() {
    const ids = items.map((item) => item.id).filter((id) => chosen.has(id));
    onConfirm(ids.length === items.length ? undefined : ids);
  }
  const overMax = chosen.size > max;
  return (
    <Modal className="asset-picker-modal refmod-items-modal" labelledBy={titleId} onClose={onCancel}>
      <header className="asset-picker-modal-head">
        <div>
          <p className="eyebrow">Training dataset</p>
          <h2 id={titleId}>Choose images from {dataset.name || dataset.id}</h2>
        </div>
        <button className="modal-close" onClick={onCancel} type="button">
          Close
        </button>
      </header>
      <div className="asset-picker-toolbar">
        <div className="refmod-actions">
          <button
            className="secondary-action"
            disabled={!shown.length}
            onClick={() => setChosen((current) => new Set([...current, ...shown.map((item) => item.id)]))}
            type="button"
          >
            Select all
          </button>
          <button className="secondary-action" disabled={!chosen.size} onClick={() => setChosen(new Set())} type="button">
            Clear
          </button>
        </div>
        <input
          aria-label="Search dataset images"
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search by name"
          type="search"
          value={query}
        />
      </div>
      <div aria-label="Dataset images" aria-multiselectable className="refmod-items-grid" role="listbox">
        {shown.map((item) => (
          <button
            aria-selected={chosen.has(item.id)}
            className="refmod-item"
            key={item.id}
            onClick={() => toggle(item.id)}
            role="option"
            title={item.displayName}
            type="button"
          >
            <AssetThumbnail asset={item} />
            <span aria-hidden="true" className="refmod-item-check">
              <Icon.Check size={13} />
            </span>
            <span className="refmod-item-name">{item.displayName}</span>
          </button>
        ))}
        {shown.length ? null : (
          <p className="refmod-empty" role="status">
            {error || (loaded ? (items.length ? "No images match your search." : "This dataset has no images.") : "Loading images…")}
            {loaded && !error ? <> <HelpLink topic="training-studio" anchor="one-refmod" /></> : null}
          </p>
        )}
      </div>
      <footer className="asset-picker-footer">
        <span>
          {overMax ? `A RefMod takes at most ${max} sources. ` : ""}
          {chosen.size} of {items.length} selected
        </span>
        <div className="detail-actions">
          <button onClick={onCancel} type="button">
            Cancel
          </button>
          <button disabled={!chosen.size || overMax || !loaded} onClick={confirm} type="button">
            Use {chosen.size} image{chosen.size === 1 ? "" : "s"}
          </button>
        </div>
      </footer>
    </Modal>
  );
}
