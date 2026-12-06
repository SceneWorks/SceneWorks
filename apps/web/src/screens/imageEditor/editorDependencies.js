// Image Editor-only utility dependency helpers (Tile ControlNet + SAM3 segmentation).
// Kept out of imageJobs.js, which vite.config.js forces into the eager app-shared chunk,
// so these editor-only helpers load with the lazy Image Editor route.

// The SDXL tile ControlNet the Detail enhancer requires — every `image_detail` run feeds the working
// image through it (worker `detail.rs`). It ships as a standalone `type:"utility"` catalog entry, so it
// is ABSENT from the image-only picker list (`imageModels`): a detail-capable backbone can be installed
// while this dependency is not, and the job would fail at run time with "tile ControlNet weights not
// found". Look it up in the FULL catalog so the Detail panel can gate the run + offer a one-click install.
export const TILE_CONTROLNET_MODEL_ID = "controlnet_tile_sdxl";
export const SAM3_SEGMENT_MODEL_ID = "sam3_person_segment";

export function tileControlNetModel(models) {
  return (models ?? []).find((model) => model.id === TILE_CONTROLNET_MODEL_ID) ?? null;
}

// A torn/incomplete dependency cannot run a job even though repair is available.
export function tileControlNetInstalled(models) {
  const model = tileControlNetModel(models);
  return Boolean(model) && model.installState !== "missing" && model.installState !== "incomplete";
}

// SAM3 segmentation is cache-only at job time. Platform capability alone is not
// readiness: the utility checkpoint must already be complete in Model Manager.
export function sam3SegmentModel(models) {
  return (models ?? []).find((model) => model.id === SAM3_SEGMENT_MODEL_ID) ?? null;
}

export function sam3SegmentInstalled(models) {
  const model = sam3SegmentModel(models);
  return Boolean(model) && model.installState === "installed";
}
