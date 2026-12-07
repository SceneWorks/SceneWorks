import { useEffect, useRef, useState } from "react";

const EMPTY = [];

// Keep the training/dataset runtime out of studio route loads. Once requested, the
// source stays mounted until the modal closes so selections survive tab switches.
export function useDatasetPicker(options) {
  const [requested, setRequested] = useState(options.enabled);
  const [state, setState] = useState(null);
  const sourceRef = useRef(null);
  useEffect(() => { if (options.enabled) setRequested(true); }, [options.enabled]);
  return {
    allAssets: state?.allAssets ?? options.assets,
    datasetAssets: state?.datasetAssets ?? EMPTY,
    emptyLabel: state?.emptyLabel ?? "Loading dataset assets…",
    readSelection: (ids) => sourceRef.current.readSelection(ids),
    resolveSelection: (ids, options) => sourceRef.current.resolveSelection(ids, options),
    source: { options, requested, sourceRef, onState: setState },
  };
}
