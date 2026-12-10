// Help sub-views of the Image Editor (SW-7499): the Keyboard shortcuts list while it is open,
// then the selected tool. docs/help/pages/image-editor.md maps each value to a section
// (`appliesTo` `advanced:ImageEditor/<facet>=<value>#<anchor>`). See docs/help/README.md
// "Sub-views".
export const imageEditorHelp = {
  mode: "advanced",
  page: "ImageEditor",
  facets: {
    dialog: ["shortcuts"],
    tool: ["move", "transform", "crop", "upscale", "detail", "color", "dlss5", "deai", "cutout", "edit", "boxes", "depth"],
  },
};
