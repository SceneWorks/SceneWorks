// Help sub-views of the Simple Image screen (SW-7499): the open prompt helper, then the Text or
// Edit tab. docs/help/pages/image-studio.md maps each value to a "Simple UI" subsection
// (`appliesTo` `simple:image/<facet>=<value>#<anchor>`). See docs/help/README.md "Sub-views".
export const simpleImageHelp = {
  mode: "simple",
  page: "image",
  facets: {
    tool: ["refine", "qwenRewrite", "h3Expand"],
    mode: ["text_to_image", "edit_image"],
  },
};
