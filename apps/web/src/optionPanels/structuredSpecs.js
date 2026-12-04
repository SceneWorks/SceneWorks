// Lightweight tree-shakeable OptionSpec definitions for secondary structured surfaces
// (`WorkflowDropPanel`, `FilmRenderOptions`). Kept free of `optionPanelSchema.json` and
// character/preset schemas so lazy route chunks stay well inside Vite bundle budgets.
import { createOptionRegistry } from "./registry.js";

export const SAMPLE_INDEX_SPEC = /*#__PURE__*/ Object.freeze({
  id: "advanced.mossImageSampleIndex",
  location: "advanced",
  key: "mossImageSampleIndex",
  intent: "whatToMake",
  appliesWhen: "always",
  ui: { label: "Sample index", renderer: "sampleIndex" },
});

export const FILM_RENDER_OPTION_REGISTRY = /*#__PURE__*/ createOptionRegistry([
  [
    {
      id: "film.renderRegime",
      appliesWhen: "always",
      ui: { label: "Render regime", renderer: "radioGroup" },
    },
  ],
]);
