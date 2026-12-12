// Sub-views the Models page reports to the help icon (SW-7503). See docs/help/README.md "Sub-views".
// `tab` is owned by ModelManagerScreen; `import` (the open Add a model panel's ownership choice)
// by CheckpointImportPanel, which reports it to this declaration and to the Simple one alike:
// each shell ignores the report for the other UI mode.
export const modelsHelp = {
  mode: "advanced",
  page: "Models",
  facets: {
    import: ["linked", "managed"],
    tab: ["image", "video", "audio", "vector", "utility", "lora", "refmod", "search"],
  },
};
