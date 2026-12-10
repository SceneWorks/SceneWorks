import { loadStudioSettings } from "../../hooks/useStudioSettings.js";
import {
  availableModels,
  IMAGE_MODES,
  imageModelServesMode,
  VIDEO_MODES,
  videoModelServesMode,
} from "../../modelEligibility.js";
import { promptBuilderSupportsModel } from "./usePromptBuilderLaunch.js";

// SW-7473 (E5): the studios the main-navigation entry can send a built prompt to, per shell.
// `view` is the id that shell navigates by — an Advanced `activeView` or a Simple screen id — and
// is also the `view` of the studio launch that carries the prompt there. The Simple UI has no
// Character Studio. `studio` is the shell-independent studio id the builder launch carries (the same
// one each studio's own button sets); SW-7477 keys the builder session by it.
// Two constants rather than a map keyed by shell name: workflow_share.rs reads any `advanced` key
// as a job's advanced-settings map, and this is not one.
const ADVANCED_SHELL_TARGETS = Object.freeze([
  { view: "Image", studio: "image", label: "Image Studio" },
  { view: "Video", studio: "video", label: "Video Studio" },
  { view: "Characters", studio: "character", label: "Character Studio" },
]);
const SIMPLE_SHELL_TARGETS = Object.freeze([
  { view: "image", studio: "image", label: "Image Studio" },
  { view: "video", studio: "video", label: "Video Studio" },
]);
export const PROMPT_BUILDER_SHELLS = Object.freeze(["advanced", "simple"]);
export function promptBuilderTargetStudios(shell) {
  if (shell === "advanced") return ADVANCED_SHELL_TARGETS;
  if (shell === "simple") return SIMPLE_SHELL_TARGETS;
  return [];
}

const imageMode = (mode) => (IMAGE_MODES.includes(mode) ? mode : "text_to_image");
const videoMode = (mode) => (VIDEO_MODES.includes(mode) ? mode : "text_to_video");

// The models a target studio's own picker would show for the mode it was last left in, under the
// same eligibility predicates the studio uses, minus models the builder cannot write for.
function offeredModels(shell, view, mode, { imageModels = [], videoModels = [], caps }) {
  let models;
  if (shell === "simple") {
    // Simple filters the catalog by mode only (SimpleImageStudio / SimpleVideoStudio).
    models = view === "video"
      ? videoModels.filter((entry) => videoModelServesMode(entry, videoMode(mode), caps))
      : imageModels.filter((entry) => imageModelServesMode(entry, imageMode(mode), caps));
  } else if (view === "Video") {
    models = availableModels(videoModels, caps).filter((entry) => videoModelServesMode(entry, videoMode(mode), caps));
  } else if (view === "Characters") {
    // Character Studio's Test tab offers every served image model.
    models = availableModels(imageModels, caps);
  } else {
    models = availableModels(imageModels, caps).filter((entry) => imageModelServesMode(entry, imageMode(mode), caps));
  }
  return models.filter(promptBuilderSupportsModel);
}

/**
 * The target studios for `shell`, each with the models it offers and the model to preselect.
 *
 * @param {"advanced"|"simple"} shell
 * @param {{ imageModels, videoModels, caps, lastSelection: (view) => ({ mode, model }) }} sources
 *   `lastSelection` reads what the studio itself last had selected; the preselected model is that
 *   one when the studio still offers it, otherwise the first offered model.
 */
export function promptBuilderTargets(shell, { lastSelection = () => ({}), ...catalogs }) {
  return promptBuilderTargetStudios(shell).map((target) => {
    const last = lastSelection(target.view) ?? {};
    const models = offeredModels(shell, target.view, last.mode, catalogs);
    const defaultModelId = models.some((entry) => entry.id === last.model) ? last.model : models[0]?.id ?? "";
    // SW-7478: whether the studio runs a Batch Roulette (the launch's `batch`, see batchRoulette.js).
    // Advanced Image Studio has a prompt batch, but not in Edit mode, whose batch is a dataset.
    // `batchText` is that studio's batch list. SW-7479: Video Studio (both shells), Character Studio
    // and Simple Image Studio run one too, with no prompt-batch list; the models offered here all
    // take a prompt.
    if (shell !== "advanced" || target.view !== "Image") {
      return { ...target, models, defaultModelId, batch: true, batchList: false };
    }
    return { ...target, models, defaultModelId, batch: imageMode(last.mode) !== "edit_image", batchText: last.batchText };
  });
}

const ADVANCED_SETTINGS_STUDIO = { Image: "image", Video: "video" };

// The Advanced studios' last selection, from their per-workspace settings snapshot. Character
// Studio keeps no model preference, so it starts on its first offered model like the studio does.
export function advancedLastSelection(workspaceId) {
  return (view) => {
    const studio = ADVANCED_SETTINGS_STUDIO[view];
    if (!studio) return {};
    try {
      const saved = loadStudioSettings(studio, workspaceId);
      // SW-7478: Image Studio's batch list, so Batch Roulette can tell whether it has unsaved changes.
      return { mode: saved.mode, model: saved.model, batchText: saved.batchPromptsText };
    } catch {
      // A snapshot the studio itself refuses to read: fall back to the studio's defaults.
      return {};
    }
  };
}

// The Simple studios' last selection, from the shell's live studio-state store (useStudioState).
export function simpleLastSelection(studioState) {
  return (view) => ({
    mode: studioState?.values?.get(`${view}:mode`),
    model: studioState?.values?.get(`${view}:model`),
  });
}
