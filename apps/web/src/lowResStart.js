// Kept apart from `imageStudio/samplingControls.js` because `workflowShare.js` needs it too, without
// the studio's controls.

// Krea 2 starts low-res from noise only: its reference latent is encoded at the output size.
export const isKrea2 = (model) => model?.family === "krea_2";

// At least one step runs small and one at full size; any switch step between is the user's to try.
export function lowResStartMaxK(executedSteps) {
  const m = Number.isFinite(Number(executedSteps)) ? Math.trunc(Number(executedSteps)) : 0;
  return Math.max(0, m - 1);
}
