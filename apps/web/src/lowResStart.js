// Kept apart from `imageStudio/samplingControls.js` because `workflowShare.js`, which loads at
// startup, needs it too.

// Krea 2 starts low-res from noise only and must reach full size by the middle of its schedule.
export const isKrea2 = (model) => model?.family === "krea_2";

export function lowResStartMaxK(model, executedSteps) {
  const m = Number.isFinite(Number(executedSteps)) ? Math.trunc(Number(executedSteps)) : 0;
  return Math.max(0, isKrea2(model) ? Math.floor(m / 2) : m - 1);
}
