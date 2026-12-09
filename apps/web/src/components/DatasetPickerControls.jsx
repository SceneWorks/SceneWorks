import React, { lazy, Suspense } from "react";
import { trackedLazyImport } from "./LazyScreen.jsx";

const DatasetPickerSource = lazy(() => trackedLazyImport(() => import("./DatasetPickerSource.jsx")));

export function DatasetPickerControls({ picker, disabled = false, children }) {
  const { options, requested, sourceRef, onState } = picker.source;
  if (!requested && !options.enabled) return null;
  return (
    <div className="dataset-picker-source" hidden={!options.enabled}>
      <Suspense fallback={<p role="status">Loading datasets…</p>}>
        <DatasetPickerSource disabled={disabled} onState={onState} options={options} pickerRef={sourceRef}>
          {children}
        </DatasetPickerSource>
      </Suspense>
    </div>
  );
}
