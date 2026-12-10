import React, { useMemo, useState } from "react";
import { MediaSourcePickerModal, activeProjectMediaAsset } from "../../components/AssetPicker.jsx";
import { AssetThumbnail } from "../../components/assetMedia.jsx";
import { Icon } from "../../components/Icons.jsx";
import { OverflowMenu } from "../../components/OverflowMenu.jsx";
import { RefModGuideLink } from "../../components/RefModGuide.jsx";
import { HelpLink } from "../../help/HelpLink.jsx";
import { REFMOD_BATCH_MAX_ITEMS, describePlan, describePlannedSource } from "../../refMods.js";
import { datasetItemCount } from "../../training/datasetHelpers.js";
import { RefModDatasetItems } from "./RefModDatasetItems.jsx";

const PICKERS = { image: "Images / GIFs", video: "Videos" };

// "24 images", or "6 of 24 images" once some are chosen.
function describeDatasetChoice(dataset, itemIds) {
  const total = datasetItemCount(dataset ?? {});
  const images = `${total} image${total === 1 ? "" : "s"}`;
  return itemIds ? `${itemIds.length} of ${images}` : images;
}

function sourceName(input, asset, datasetsById) {
  if (input.kind === "dataset") return datasetsById.get(input.datasetId)?.name || input.datasetId;
  if (input.kind === "folder") return input.path;
  return asset?.displayName ?? input.assetId;
}

// The plan's answer for each input: an asset has one source, a dataset or folder many.
function plansByInput(preview) {
  const groups = new Map();
  const group = (index) => {
    if (!groups.has(index)) groups.set(index, { sources: [], skipped: [] });
    return groups.get(index);
  };
  (preview?.sources ?? []).forEach((source, at) => {
    const planned = preview.plan.sources?.find((item) => item.inputIndex === at);
    const excluded = preview.plan.excluded?.find((item) => item.inputIndex === at);
    const reason = excluded?.reason ?? (source.status === "excluded" ? source.reason : "");
    group(source.inputIndex).sources.push({ ...source, planned, refused: Boolean(excluded) || source.status === "excluded", reason });
  });
  for (const skip of preview?.skipped ?? []) group(skip.inputIndex).skipped.push(skip);
  return groups;
}

function SourcePlan({ source }) {
  if (source.refused) return <span className="refmod-problem">Excluded: {source.reason}</span>;
  return (
    <span className="refmod-meta">
      {source.original ? `${source.original.width}×${source.original.height}` : ""}
      {source.original?.frames > 1 ? `, ${source.original.frames} frames` : ""}
      {source.planned ? ` — ${describePlannedSource(source.planned)}` : ""}
    </span>
  );
}

// What a dataset or folder became: how many of its files are used, and each one's line on request.
function CollectionPlan({ plan }) {
  const refused = plan.sources.filter((source) => source.refused).length;
  const used = plan.sources.length - refused;
  return (
    <details className="refmod-source-details">
      <summary>
        {used} of {plan.sources.length + plan.skipped.length} files used
        {refused ? ` · ${refused} excluded` : ""}
        {plan.skipped.length ? ` · ${plan.skipped.length} skipped` : ""}
      </summary>
      <ul>
        {plan.sources.map((source, at) => (
          <li key={`${source.label}-${at}`}>
            <span>{source.label}</span> <SourcePlan source={source} />
          </li>
        ))}
        {plan.skipped.map((skip) => (
          <li key={`${skip.folder}/${skip.name}`}>
            <span>{skip.name}</span> <span className="refmod-problem">Skipped: {skip.reason}</span>
          </li>
        ))}
      </ul>
    </details>
  );
}

// One RefMod's sources in order: add them, reorder them, and read what the engine plans for each on
// its own row. A dataset is added through its image chooser, which its row opens again. `preview` is the
// plan of exactly these sources, or null while there is none.
export function RefModSources({
  assets, characters, datasets, importAsset, inputs, maxInputs, onAdd, onChooseItems, onMove, onRemove, preview, projectId,
}) {
  const [picking, setPicking] = useState(null);
  const [choosing, setChoosing] = useState(null); // { dataset, index?, itemIds }: no index while adding
  const [folderOpen, setFolderOpen] = useState(false);
  const [folderPath, setFolderPath] = useState("");
  const assetsById = useMemo(() => new Map(assets.map((asset) => [asset.id, asset])), [assets]);
  const datasetsById = useMemo(() => new Map(datasets.map((dataset) => [dataset.id, dataset])), [datasets]);
  const pickable = useMemo(
    () => (picking ? assets.filter((asset) => activeProjectMediaAsset(asset, projectId, picking)) : []),
    [assets, picking, projectId],
  );
  const plans = useMemo(() => plansByInput(preview), [preview]);
  function addAssets(ids) {
    const present = new Set(inputs.filter((input) => input.kind === "asset").map((input) => input.assetId));
    onAdd(ids.filter((id) => !present.has(id)).map((assetId) => ({ kind: "asset", assetId })));
    setPicking(null);
  }
  function addFolder() {
    const path = folderPath.trim().replace(/\/+$/, "");
    if (!path) return;
    onAdd([{ kind: "folder", path }]);
    setFolderPath("");
    setFolderOpen(false);
  }
  return (
    <section aria-label="RefMod sources" className="refmod-section">
      <div className="refmod-section-head">
        <h3>Sources</h3>
        <RefModGuideLink section="sources-and-their-order" />
      </div>
      <div className="refmod-add-bar">
        <button aria-haspopup="dialog" className="secondary-action" onClick={() => setPicking("image")} type="button">
          <Icon.Image size={15} />
          Add images or GIFs
        </button>
        <button aria-haspopup="dialog" className="secondary-action" onClick={() => setPicking("video")} type="button">
          <Icon.Video size={15} />
          Add videos
        </button>
        <OverflowMenu
          align="start"
          disabled={!datasets.length}
          items={datasets.map((dataset) => ({
            id: dataset.id,
            label: dataset.name || dataset.id,
            onSelect: () => setChoosing({ dataset, itemIds: [] }),
          }))}
          label="Add dataset"
        />
        <button aria-expanded={folderOpen} className="secondary-action" onClick={() => setFolderOpen((open) => !open)} type="button">
          <Icon.Folder size={15} />
          Add folder
        </button>
      </div>
      {folderOpen ? (
        <div className="refmod-folder">
          <input
            aria-label="Project folder"
            autoFocus
            onChange={(event) => setFolderPath(event.target.value)}
            onKeyDown={(event) => (event.key === "Enter" ? addFolder() : undefined)}
            placeholder="assets/uploads/my-refs"
            type="text"
            value={folderPath}
          />
          <button className="secondary-action" disabled={!folderPath.trim()} onClick={addFolder} type="button">
            Add this folder
          </button>
          <p className="refmod-note">A folder of this project, under assets/ or training/datasets/.</p>
        </div>
      ) : null}
      {inputs.length ? (
        <ol aria-label="Source order" className="refmod-sources">
          {inputs.map((input, index) => {
            const asset = input.kind === "asset" ? assetsById.get(input.assetId) : null;
            const name = sourceName(input, asset, datasetsById);
            const plan = plans.get(index);
            return (
              <li className="refmod-source" key={input.key}>
                <span aria-hidden="true" className="refmod-source-number">{index + 1}</span>
                <span aria-hidden="true" className="refmod-source-thumb">
                  {asset ? <AssetThumbnail asset={asset} /> : input.kind === "dataset" ? <Icon.Library size={18} /> : <Icon.Folder size={18} />}
                </span>
                <div className="refmod-source-text">
                  <strong>{name}</strong>
                  {input.kind === "folder" ? <span className="refmod-meta">Folder</span> : null}
                  {input.kind === "dataset" ? (
                    <span className="refmod-meta">
                      Dataset · {describeDatasetChoice(datasetsById.get(input.datasetId), input.itemIds)}
                    </span>
                  ) : null}
                  {!plan ? null : input.kind === "asset" ? (
                    plan.sources.map((source) => <SourcePlan key={source.label} source={source} />)
                  ) : (
                    <CollectionPlan plan={plan} />
                  )}
                </div>
                <div className="refmod-source-actions">
                  {datasetsById.has(input.datasetId) ? (
                    <button
                      aria-haspopup="dialog"
                      aria-label={`Choose images from ${name}`}
                      className="refmod-text-button"
                      onClick={() =>
                        setChoosing({ dataset: datasetsById.get(input.datasetId), index, itemIds: input.itemIds ?? null })
                      }
                      type="button"
                    >
                      Choose images
                    </button>
                  ) : null}
                  <button aria-label={`Move ${name} earlier`} className="icon-btn" disabled={index === 0} onClick={() => onMove(index, -1)} title="Move earlier" type="button">
                    <Icon.ChevDown className="refmod-icon-up" size={16} />
                  </button>
                  <button aria-label={`Move ${name} later`} className="icon-btn" disabled={index === inputs.length - 1} onClick={() => onMove(index, 1)} title="Move later" type="button">
                    <Icon.ChevDown size={16} />
                  </button>
                  <button aria-label={`Remove ${name}`} className="icon-btn" onClick={() => onRemove(index)} title="Remove" type="button">
                    <Icon.Close size={16} />
                  </button>
                </div>
              </li>
            );
          })}
        </ol>
      ) : (
        <p className="refmod-empty">No sources yet. Add them in the order the RefMod should hold them. <HelpLink topic="training-studio" anchor="one-refmod" /></p>
      )}
      {picking ? (
        <MediaSourcePickerModal
          assets={pickable}
          characters={characters}
          eyebrow="Training Studio"
          importAsset={importAsset}
          initialSelectedIds={[]}
          mediaKind={picking}
          multiple
          onCancel={() => setPicking(null)}
          onConfirm={addAssets}
          showCharacters={picking === "image"}
          title={PICKERS[picking]}
        />
      ) : null}
      {choosing ? (
        <RefModDatasetItems
          dataset={choosing.dataset}
          itemIds={choosing.itemIds}
          max={maxInputs}
          onCancel={() => setChoosing(null)}
          onConfirm={(itemIds) => {
            if (choosing.index === undefined) onAdd([{ kind: "dataset", datasetId: choosing.dataset.id, itemIds }]);
            else onChooseItems(choosing.index, itemIds);
            setChoosing(null);
          }}
        />
      ) : null}
    </section>
  );
}

// Batch mode: every training dataset of the project, with the RefMod each selected one becomes — its
// name, the images it uses, and what the engine plans for it or why it is refused.
export function RefModBatchDatasets({ datasets, items, maxInputs, onChooseItems, onRename, onToggle, preview }) {
  const [choosing, setChoosing] = useState(null);
  const itemsById = new Map(items.map((item) => [item.datasetId, item]));
  const plans = new Map((preview?.items ?? []).map((item) => [item.datasetId, item]));
  return (
    <section aria-label="RefMod batch datasets" className="refmod-section">
      <div className="refmod-section-head">
        <h3>Training datasets</h3>
        <RefModGuideLink section="batch-creation-and-recovery" />
        <span className="refmod-section-count">
          {items.length} of at most {REFMOD_BATCH_MAX_ITEMS} selected
        </span>
      </div>
      {datasets.length ? (
        <ul className="refmod-sources">
          {datasets.map((dataset) => {
            const item = itemsById.get(dataset.id);
            const label = dataset.name || dataset.id;
            const plan = item ? plans.get(dataset.id) : null;
            const unmasked = plan?.preview?.maskWarnings?.length ?? 0;
            return (
              <li className="refmod-source refmod-batch-row" data-selected={Boolean(item)} key={dataset.id}>
                <label className="refmod-check">
                  <input checked={Boolean(item)} onChange={(event) => onToggle(dataset, event.target.checked)} type="checkbox" />
                  {label}
                </label>
                {item ? (
                  <label className="refmod-inline-field">
                    Name
                    <input
                      aria-label={`RefMod name for ${label}`}
                      onChange={(event) => onRename(dataset.id, event.target.value)}
                      placeholder={label}
                      type="text"
                      value={item.name}
                    />
                  </label>
                ) : null}
                {item ? (
                  <span className="refmod-meta">
                    {describeDatasetChoice(dataset, item.itemIds)}{" "}
                    <button
                      aria-haspopup="dialog"
                      aria-label={`Choose images from ${label}`}
                      className="refmod-text-button"
                      onClick={() => setChoosing({ dataset, itemIds: item.itemIds ?? null })}
                      type="button"
                    >
                      Choose images
                    </button>
                  </span>
                ) : null}
                {!plan ? null : plan.status === "refused" ? (
                  <span className="refmod-problem">Can&rsquo;t be created: {plan.error}</span>
                ) : (
                  <span className="refmod-meta">
                    {describePlan(plan.preview.plan, { exact: plan.preview.exact })}
                    {unmasked ? ` · ${unmasked} source(s) unmasked` : ""}
                  </span>
                )}
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="refmod-empty">This project has no training datasets yet. <HelpLink topic="data-sets" /></p>
      )}
      {choosing ? (
        <RefModDatasetItems
          dataset={choosing.dataset}
          itemIds={choosing.itemIds}
          max={maxInputs}
          onCancel={() => setChoosing(null)}
          onConfirm={(itemIds) => {
            onChooseItems(choosing.dataset.id, itemIds);
            setChoosing(null);
          }}
        />
      ) : null}
    </section>
  );
}
