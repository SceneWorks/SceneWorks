import { useEffect, useLayoutEffect, useState } from "react";

// SW-7466: the bridge between the dataset editor and the App-level large viewer.
//
// The viewer mounts in App, outside the dataset editor's React subtree, while the caption drafts,
// holdout split, readiness findings and item actions all live in TrainingStudio / the editor
// panel. Passing those values as an argument of `openPreview` would freeze them at open time: an
// edit typed in the viewer would never come back, and a card edit would never reach the viewer.
// So the editor owns this small external store instead. It republishes the live values after
// every commit that changes them, and the viewer reads them with `useSyncExternalStore` — one
// source of truth, so the card and the viewer show the same draft both ways. The handlers ride
// in the same snapshot as fixed-identity wrappers over the editor's latest closures
// (`useLatestHandlers`), so no stale closure survives a re-render.
//
// The snapshot is `null` while the editor that owns the controller is not mounted, or once its
// dataset changed (a new controller replaces it). The viewer closes on `null` rather than linger
// in dataset mode with handlers that act on a dataset that is no longer on screen.
export function createDatasetPreviewController(datasetKey) {
  let values = null;
  let attached = false;
  let snapshot = null;
  const listeners = new Set();
  const emit = () => {
    snapshot = attached ? values : null;
    for (const listener of listeners) listener();
  };
  return {
    datasetKey,
    // The grid's item ids, in grid order, when the viewer last opened: the viewer's scope.
    scopeIds: [],
    open(scopeAssets) {
      this.scopeIds = scopeAssets.map((asset) => asset.id);
      return this;
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    getSnapshot() {
      return snapshot;
    },
    publish(next) {
      values = next;
      emit();
    },
    // Reversible so StrictMode's mount → cleanup → mount leaves the controller attached.
    attach() {
      attached = true;
      emit();
    },
    detach() {
      attached = false;
      emit();
    },
  };
}

// One controller per dataset the user opens: opening another dataset (or starting a new draft)
// hands out a new controller and detaches the old one, which closes a viewer still bound to it.
// A draft's first save is not opening another dataset — the same draft just gains an id — so the
// controller, and a viewer open on it, carry over. `savedDraft` is the dataset object that first
// save returned; a dataset loaded from the selector is a different object even when the ids match.
export function useDatasetPreviewController(activeDataset, savedDraft) {
  const datasetId = activeDataset?.id ?? null;
  const [bound, setBound] = useState(() => ({ datasetId, controller: createDatasetPreviewController(datasetId ?? "draft") }));
  let current = bound;
  if (bound.datasetId !== datasetId) {
    const firstSave = bound.datasetId === null && activeDataset === savedDraft;
    current = { datasetId, controller: firstSave ? bound.controller : createDatasetPreviewController(datasetId ?? "draft") };
    setBound(current);
  }
  const { controller } = current;
  useEffect(() => {
    controller.attach();
    return () => controller.detach();
  }, [controller]);
  return controller;
}

// Publish the editor's live values. A layout effect, so a viewer edit and the re-render it causes
// land in the same commit flush and the viewer's controlled textarea never sees a stale value.
export function usePublishDatasetPreview(controller, values) {
  useLayoutEffect(() => {
    controller.publish(values);
  }, [controller, values]);
}
