import React, { useEffect, useImperativeHandle } from "react";
import { useDatasetPickerData } from "../hooks/useDatasetPickerData.js";

// Shared dropdown and load/retry presentation for every dataset-capable picker.
export default function DatasetPickerSource({ options, pickerRef, onState, disabled = false, children }) {
  const picker = useDatasetPickerData(options);
  const { allAssets, datasetAssets, emptyLabel } = picker;
  useEffect(() => { onState({ allAssets, datasetAssets, emptyLabel }); }, [onState, allAssets, datasetAssets, emptyLabel]);
  useImperativeHandle(pickerRef, () => ({ readSelection: picker.readSelection, resolveSelection: picker.resolveSelection }));
  return (
    <div className={picker.error ? "dataset-add-character dataset-picker-error" : "dataset-add-character"}>
      <label>
        Dataset
        <select aria-label="Dataset" disabled={disabled || !picker.datasets.length} onChange={(event) => picker.setDatasetId(event.target.value)} value={picker.datasetId}>
          {picker.datasets.length ? null : <option value="">{picker.loading ? "Loading datasets…" : "No datasets yet"}</option>}
          {picker.datasets.map((dataset) => (
            <option key={dataset.id} value={dataset.id}>{dataset.name ?? dataset.id}</option>
          ))}
        </select>
      </label>
      {picker.error ? <p className="inline-warning" role="alert">{picker.error} <button disabled={disabled} onClick={picker.retry} type="button">Retry</button></p> : null}
      {children}
    </div>
  );
}
