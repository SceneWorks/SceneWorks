import { useAppDomainValue } from "../context/useAppDomainValue.js";
import { assetsApi } from "../api/assetsResources.js";
import { useCallback, useLayoutEffect } from "react";
import { appConfirm } from "../appConfirm.jsx";

// Assets per batch purge request. The API makes one OS-trash call per request, so a
// chunk costs about as much as a single item did; chunking keeps each request bounded
// (the API accepts up to 500) and lets Empty Trash report progress.
export const PURGE_BATCH_SIZE = 100;

// F-189: extracted from App along its existing concern boundary.
export function useAssetActions({
  token, setAssets, setError, refreshCharacters, setSelectedAssetId, previewNavigation, previewDirectionRef, setPreviewAsset, closePreview, purgeAssetRef, activeProject, activeProjectRef
}) {
  const updateAssetStatus = useCallback(
    async (asset, changes) => {
      try {
        const updated = await assetsApi.status(asset.projectId, asset.id, token, {
          method: "PATCH",
          body: JSON.stringify(changes),
        });
        setAssets((items) => items.map((item) => (item.id === updated.id ? updated : item)));
        setError("");
      } catch (err) {
        setError(err.message);
      }
    },
    [setAssets, setError, token],
  );

  const updateAssetTags = useCallback(
    async (asset, tags, { throwOnError = false } = {}) => {
      try {
        const updated = await assetsApi.tags(asset.projectId, asset.id, token, {
          method: "PATCH",
          body: JSON.stringify({ tags }),
        });
        setAssets((items) => items.map((item) => (item.id === updated.id ? updated : item)));
        setError("");
        return updated;
      } catch (err) {
        setError(err.message);
        if (throwOnError) throw err;
        return null;
      }
    },
    [setAssets, setError, token],
  );

  // A move endpoint returns the whole moved upscale-fold group (sc-10205) as an
  // array, requested asset first — merge every member into state or the hidden
  // fold-mate lingers with a stale origin until the next full refresh.
  const mergeMovedAssets = useCallback((moved) => {
    const list = Array.isArray(moved) ? moved : [moved];
    const byId = new Map(list.map((item) => [item.id, item]));
    setAssets((items) => items.map((item) => byId.get(item.id) ?? item));
    return list[0];
  }, [setAssets]);

  // Promote a character asset into the Main Asset Library (sc-8341): a true move —
  // the backend flips origin + detaches the character, so refresh characters too.
  const moveAssetToLibrary = useCallback(
    async (asset) => {
      try {
        const moved = await assetsApi.moveToLibrary(asset.projectId, asset.id, token, {
          method: "POST",
        });
        const updated = mergeMovedAssets(moved);
        refreshCharacters(asset.projectId);
        setError("");
        return updated;
      } catch (err) {
        setError(err.message);
        throw err;
      }
    },
    [token, mergeMovedAssets, refreshCharacters, setError],
  );

  // Move an asset into a character's assets (sc-10200): the true-move twin of
  // moveAssetToLibrary, NOT a link — the backend flips origin to character_studio
  // (so the asset leaves the Library) and re-anchors the character association
  // without touching the curated references[] ("Approved set"). Refresh characters
  // so any curated reference the move detached drops out of their panels too.
  const moveAssetToCharacter = useCallback(
    async (asset, characterId) => {
      try {
        const moved = await assetsApi.moveToCharacter(asset.projectId, asset.id, token, {
          method: "POST",
          body: JSON.stringify({ characterId }),
        });
        const updated = mergeMovedAssets(moved);
        refreshCharacters(asset.projectId);
        setError("");
        return updated;
      } catch (err) {
        setError(err.message);
        throw err;
      }
    },
    [token, mergeMovedAssets, refreshCharacters, setError],
  );

  const deleteAsset = useCallback(
    async (asset) => {
      try {
        await assetsApi.item(asset.projectId, asset.id, token, { method: "DELETE" });
        setAssets((items) =>
          items.map((item) =>
            item.id === asset.id ? { ...item, status: { ...item.status, trashed: true } } : item,
          ),
        );
        // Discard moves the media into trash/<id> on disk. Read the normalized
        // record so Trashcan thumbnails and previews use its new file URL.
        const updated = await assetsApi.item(asset.projectId, asset.id, token);
        setAssets((items) => items.map((item) => (item.id === updated.id ? updated : item)));
        setError("");
      } catch (err) {
        setError(err.message);
      }
    },
    [setAssets, setError, token],
  );

  const purgeAsset = useCallback(
    async (asset) => {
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
    },
    [setAssets, setError, setSelectedAssetId, token],
  );

  // Purge many assets (Empty Trash) in chunked batch requests. Same outcome per asset as
  // purgeAsset: whatever the OS trash refused is offered for permanent deletion, here in
  // ONE confirmation for the whole refused subset. Assets that are already gone count as
  // purged. A request failure stops the run; a per-asset failure is reported at the end.
  // Resolves true when every asset was purged, false otherwise.
  const purgeAssets = useCallback(
    async (assets, { onProgress = () => {} } = {}) => {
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
    },
    [setAssets, setError, setSelectedAssetId, token],
  );

  const deletePreviewAsset = useCallback(
    async (asset) => {
      const { previous, next } = previewNavigation;
      const target =
        previewDirectionRef.current === "previous" ? previous ?? next : next ?? previous;
      await deleteAsset(asset);
      if (target) {
        setPreviewAsset(target);
      } else {
        closePreview();
      }
    },
    [closePreview, deleteAsset, previewDirectionRef, previewNavigation, setPreviewAsset],
  );

  const previewAssetInDirection = useCallback((asset, direction) => {
    if (direction) {
      previewDirectionRef.current = direction;
    }
    setPreviewAsset(asset);
  }, [previewDirectionRef, setPreviewAsset]);

  const purgePreviewAsset = useCallback(
    async (asset) => {
      await purgeAsset(asset);
      closePreview();
    },
    [closePreview, purgeAsset],
  );

  // Keep the ref current for the App-level scratch-op survivor (sc-8850), which purges
  // from the SSE/sweep path without re-subscribing. Published from a post-commit effect
  // rather than the render body (sc-9641, following sc-8940): render-body ref mutation is
  // unsafe because a discarded concurrent/StrictMode render could leave the ref pointing
  // at an uncommitted closure. useLayoutEffect (no dep array) mirrors the sc-8940 refresh
  // block above so the ref always holds the newest *committed* purgeAsset, and flushes
  // before any passive effect on the same commit. `purgeAsset` is a useCallback([token]),
  // so this only rewrites when the token changes. It lives here (not in the sc-8940 block)
  // because purgeAsset is defined after it; the sole read site (the scratch registry's
  // purge callback) fires from the SSE/sweep path — post-commit — never during render.
  useLayoutEffect(() => {
    purgeAssetRef.current = purgeAsset;
  });

  const importAsset = useCallback(
    async (file, options = {}) => {
      if (!activeProject || !file) {
        const error = new Error("Create or open a project first.");
        if (options.throwOnError) {
          throw error;
        }
        setError(error.message);
        return;
      }
      const projectId = activeProject.id;
      const isCurrent = () => !options.signal?.aborted && activeProjectRef.current?.id === projectId;
      const body = new FormData();
      body.append("file", file);
      // Optional lineage for derived imports (Image Editor Save, sc-2434): link the
      // new asset to the source it was opened from + record the edit-chain provenance.
      if (options.sourceAssetId) body.append("sourceAssetId", options.sourceAssetId);
      if (options.provenance) body.append("provenance", JSON.stringify(options.provenance));
      try {
        const imported = await assetsApi.list(projectId, token, {
          method: "POST",
          body,
          signal: options.signal,
        });
        if (!isCurrent()) return null;
        setAssets((items) => [imported, ...items.filter((item) => item.id !== imported.id)]);
        // Field-scoped pickers select the imported asset in their own local value. Let them opt
        // out of changing the app-wide Library selection, which studios also observe as a request
        // to replace their PRIMARY source (for example First frame / Left clip).
        if (options.select !== false) {
          setSelectedAssetId(imported.id);
        }
        setError("");
        return imported;
      } catch (err) {
        if (!isCurrent()) return null;
        if (options.throwOnError) {
          throw err;
        }
        setError(err.message);
        return null;
      }
    },
    [activeProject, activeProjectRef, setAssets, setError, setSelectedAssetId, token],
  );
  const context = useAppDomainValue({
    updateAssetStatus,
    updateAssetTags,
    moveAssetToLibrary,
    moveAssetToCharacter,
    deleteAsset,
    purgeAsset,
    purgeAssets,
    importAsset
  });
  return { ...context, deletePreviewAsset, previewAssetInDirection, purgePreviewAsset, context };
}
