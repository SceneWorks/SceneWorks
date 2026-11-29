import { useEffect, useState } from "react";

export function usePreviewImageVariant(asset) {
  const upscaledId = asset.variants?.upscaled?.id;
  const { id, projectId } = asset;
  const hasUpscaleVariants = Boolean(asset.variants?.original && asset.variants?.upscaled);
  const [selection, setSelection] = useState(null);
  useEffect(() => {
    setSelection(null);
  }, [id, projectId, upscaledId]);

  const variantMode = selection && selection.id === id && selection.projectId === projectId && selection.upscaledId === upscaledId
    ? selection.mode
    : upscaledId ? "upscaled" : "original";
  return {
    displayedAsset: hasUpscaleVariants ? asset.variants[variantMode] : asset,
    hasUpscaleVariants,
    variantMode,
    setVariantMode: (mode) => setSelection({ id, projectId, upscaledId, mode }),
  };
}
