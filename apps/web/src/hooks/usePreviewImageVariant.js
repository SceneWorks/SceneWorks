import { useEffect, useState } from "react";

export function usePreviewImageVariant(asset, initialAssetId) {
  const upscaledId = asset.variants?.upscaled?.id;
  const originalId = asset.variants?.original?.id;
  const { id, projectId } = asset;
  const hasUpscaleVariants = Boolean(asset.variants?.original && asset.variants?.upscaled);
  const [selection, setSelection] = useState(null);
  useEffect(() => {
    setSelection(null);
  }, [id, projectId, originalId, upscaledId, initialAssetId]);

  const samePair = selection && selection.id === id && selection.projectId === projectId &&
    selection.originalId === originalId && selection.upscaledId === upscaledId && selection.initialAssetId === initialAssetId;
  const originalByDefault = !upscaledId || (initialAssetId && initialAssetId === originalId);
  const variantMode = samePair ? selection.mode : originalByDefault ? "original" : "upscaled";
  return {
    displayedAsset: hasUpscaleVariants ? asset.variants[variantMode] : asset,
    hasUpscaleVariants,
    variantMode,
    setVariantMode: (mode) => setSelection({ id, projectId, originalId, upscaledId, initialAssetId, mode }),
  };
}
