import { assetsApi } from "../api/assetsResources.js";
import { appConfirm } from "../appConfirm.jsx";

// Asset purges (useAssetActions). A purge always follows a user action (Delete permanently, Empty
// Trash, or the cleanup after an Image Editor AI operation, editorScratch.js), so this module loads
// on the first purge instead of with the app shell.

// Assets per batch purge request. The API makes one OS-trash call per request, so a
// chunk costs about as much as a single item did; chunking keeps each request bounded
// (the API accepts up to 500) and lets Empty Trash report progress.
export const PURGE_BATCH_SIZE = 100;

// Resolves true when the asset is gone, false when it is kept (refused or failed).
export async function purgeAsset({ token, setAssets, setError, setSelectedAssetId }, asset) {
  try {
    let result = await assetsApi.purge(asset.projectId, asset.id, token, { method: "DELETE" });
    // The purge first tries the OS trash (recoverable). If that fails nothing was
    // removed; confirm before falling back to a permanent delete. Routed through the
    // desktop-safe appConfirm (sc-12068) — window.confirm no-ops in the Tauri WebView.
    if (result?.status === "trash_unavailable") {
      const proceed = await appConfirm({
        title: "Move to trash failed",
        message: "Cannot move to trash. Continue to permanently delete.",
        confirmLabel: "Delete permanently",
        cancelLabel: "Cancel",
        tone: "danger",
      });
      if (!proceed) {
        setError("");
        return false;
      }
      result = await assetsApi.purgePermanently(asset.projectId, asset.id, token, { method: "DELETE" });
    }
  } catch (err) {
    // A previous purge (or another client) may have already removed this asset.
    // Drop the stale catalog entry, but keep project/route 404s as failures.
    if (err.status !== 404 || err.detail !== "Asset not found") {
      setError(err.message);
      return false;
    }
  }
  setAssets((items) => items.filter((item) => item.id !== asset.id));
  setSelectedAssetId((current) => (current === asset.id ? null : current));
  setError("");
  return true;
}

// Purge many assets (Empty Trash) in chunked batch requests. Same outcome per asset as
// purgeAsset: whatever the OS trash refused is offered for permanent deletion, here in
// ONE confirmation for the whole refused subset. Assets that are already gone count as
// purged. A request failure stops the run; a per-asset failure is reported at the end.
// Resolves true when every asset was purged, false otherwise.
export async function purgeAssets({ token, setAssets, setError, setSelectedAssetId }, assets, { onProgress = () => {} } = {}) {
  const targets = (assets ?? []).filter((asset) => asset?.id);
  const total = targets.length;
  let completed = 0;
  const failures = [];
  const dropFromCatalog = (ids) => {
    if (!ids.size) return;
    setAssets((items) => items.filter((item) => !ids.has(item.id)));
    setSelectedAssetId((current) => (ids.has(current) ? null : current));
  };
  const runBatches = async (batchAssets, permanent) => {
    const unavailable = [];
    const byProject = new Map();
    for (const asset of batchAssets) {
      byProject.set(asset.projectId, [...(byProject.get(asset.projectId) ?? []), asset]);
    }
    for (const [projectId, projectAssets] of byProject) {
      for (let start = 0; start < projectAssets.length; start += PURGE_BATCH_SIZE) {
        const chunk = projectAssets.slice(start, start + PURGE_BATCH_SIZE);
        const byId = new Map(chunk.map((asset) => [asset.id, asset]));
        const response = await assetsApi.purgeBatch(projectId, token, {
          method: "POST",
          body: JSON.stringify({ assetIds: [...byId.keys()], permanent }),
        });
        const removed = new Set();
        for (const result of response?.results ?? []) {
          const asset = byId.get(result.id);
          if (!asset) continue;
          if (result.status === "purged" || result.status === "not_found") {
            removed.add(asset.id);
          } else if (result.status === "trash_unavailable" && !permanent) {
            unavailable.push(asset);
          } else {
            failures.push(result.detail || `Could not purge ${asset.displayName || asset.id}.`);
          }
        }
        dropFromCatalog(removed);
        completed += removed.size;
        onProgress(completed, total);
      }
    }
    return unavailable;
  };
  try {
    const unavailable = await runBatches(targets, false);
    if (unavailable.length) {
      // Nothing of these was removed; confirm before deleting them for good. Routed
      // through the desktop-safe appConfirm (sc-12068).
      const proceed = await appConfirm({
        title: "Move to trash failed",
        message: unavailable.length === 1
          ? "Cannot move to trash. Continue to permanently delete."
          : `Cannot move ${unavailable.length} items to trash. Continue to permanently delete them.`,
        confirmLabel: "Delete permanently",
        cancelLabel: "Cancel",
        tone: "danger",
      });
      if (!proceed) {
        setError(failures[0] ?? "");
        return false;
      }
      await runBatches(unavailable, true);
    }
  } catch (err) {
    setError(err.message);
    return false;
  }
  if (failures.length) {
    setError(failures.length === 1 ? failures[0] : `Could not purge ${failures.length} items: ${failures[0]}`);
    return false;
  }
  setError("");
  return true;
}
