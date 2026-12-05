// DLSS 5 (SW-F396) for the Image Editor. Kept out of imageJobs.js, which is in the eager
// app-shared chunk, so this editor-only code loads with the lazy Image Editor route.
// The choices and defaults of `sceneworks_core::dlss5::Dlss5Settings`, which
// validates them. `skin: null` leaves skin to the model.
export const DLSS5_STYLES = [
  { key: "default", label: "Default" },
  { key: "natural", label: "Natural" },
  { key: "cinematic", label: "Cinematic" },
];
export const DLSS5_DEFAULTS = { style: "default", strength: 1, structure: 1, tone: 1, skin: null };
// The smallest side the tool can run on (`dlss5::MIN_SIDE`).
export const DLSS5_MIN_SIDE = 256;

// The `POST /api/v1/jobs` body for an image_dlss5 job. Which program runs is the host's setting and
// never part of a request.
export function buildDlss5JobBody({ project, requestedGpu, sourceAssetId, settings, displayName }) {
  const { skin, ...rest } = settings;
  return {
    type: "image_dlss5",
    projectId: project.id,
    projectName: project.name ?? null,
    requestedGpu,
    payload: {
      projectId: project.id,
      sourceAssetId,
      displayName,
      settings: skin === null ? rest : { ...rest, skin },
    },
  };
}
