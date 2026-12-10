// Sub-views the Simple Model Manager reports to the help icon (SW-7503). See docs/help/README.md
// "Sub-views". `tab` is owned by SimpleModelManager; `import` by CheckpointImportPanel.
export const simpleModelsHelp = {
  mode: "simple",
  page: "models",
  facets: {
    import: ["linked", "managed"],
    tab: ["image", "video", "utility", "loras"],
  },
};
