// Help sub-views of the Simple Image screen (SW-7499): the open sheet (model picker, Size & aspect,
// Add LoRA or Prompt guide; SW-7505, so the sheet's own "?" opens its section), then the open prompt
// helper, then the Text or Edit tab. docs/help/pages/image-studio.md maps each value to a
// "Simple UI" subsection (`appliesTo` `simple:image/<facet>=<value>#<anchor>`). See
// docs/help/README.md "Sub-views".
export const simpleImageHelp = {
  mode: "simple",
  page: "image",
  facets: {
    sheet: ["model", "size", "lora", "guide"],
    tool: ["refine", "qwenRewrite", "h3Expand"],
    mode: ["text_to_image", "edit_image"],
  },
};
