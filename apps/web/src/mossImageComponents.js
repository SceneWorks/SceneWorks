// Which optional MOSS packages a request needs and whether they are installed. Kept out of
// mossImage.js, which loads with the app shell, because only lazily loaded screens use it.
import { mossAccelerated, mossAccelerationMode, mossFlowSampling } from "./mossImage.js";
// Every optional package a request runs on, acceleration first. An edit loads the edit adapter beside
// the 4-step, 8-step or DMD2 LoRA it selects.
export function mossComponentPurposes(options, mode) {
  const edit = mode === "edit_image";
  // An edit never runs DMD's fixed step codes (it has no edit sampler), so it needs none of their files.
  const acceleration = mossFlowSampling(options) ? `moss_${options.acceleration}`
    : mossAccelerated(options) && !edit ? `moss_dmd_${options.acceleration}` : null;
  return [acceleration, edit ? "moss_image_edit" : null].filter(Boolean);
}
export function mossComponentPurpose(options, mode) {
  if (mode === "edit_image") return "moss_image_edit";
  return mossComponentPurposes(options)[0] ?? null;
}
// Whether the checkpoint declares the optional 8-step package the acceleration control selects: the
// catalog's `conditionalPurposes` (projected from the manifest's `conditionalComponents[].requiredFor`)
// carries that purpose. Base, SFT and their imported fine-tunes declare it.
export function mossAccelerationAvailable(model, mode) {
  const purpose = mossComponentPurpose({ acceleration: mossAccelerationMode }, mode);
  return Boolean(purpose && model?.conditionalPurposes?.[purpose]);
}
// The first package that is not installed, or ready when every one the request needs is.
export function mossComponentState(model, options, mode) {
  const purposes = mossComponentPurposes(options, mode);
  for (const purpose of purposes) {
    const component = model?.conditionalPurposes?.[purpose];
    const state = component?.blocked ? "blocked" : component?.installState ?? "missing";
    if (state !== "installed") return { ready: false, purpose, state };
  }
  return { ready: true, purpose: purposes[0] ?? null, state: "installed" };
}
