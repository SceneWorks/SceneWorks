// Help sub-views of the Advanced Image Studio (SW-7499): the open Prompt guide dialog (SW-7505),
// the open prompt tool, Batch, the open settings tab and the mode, most specific first. docs/help/pages/image-studio.md maps each value
// to a section (`appliesTo` `advanced:Image/<facet>=<value>#<anchor>`). The settings tab is open
// by default, so it comes before the mode: close the tab to reach the mode's section. See
// docs/help/README.md "Sub-views".
export const imageStudioHelp = {
  mode: "advanced",
  page: "Image",
  facets: {
    dialog: ["guide"],
    tool: ["imageReference", "structure", "describe", "refine", "qwenRewrite", "h3Expand"],
    batch: ["prompts", "dataset"],
    tab: ["model", "loras", "refmods", "style", "sampling", "finish"],
    mode: ["text_to_image", "edit_image", "character_image"],
  },
};
