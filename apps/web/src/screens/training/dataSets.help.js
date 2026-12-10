// Help sub-views of the Data Sets page (SW-7502), most specific first: a message covering the
// page (locked, no workspace, no trainable base model; TrainingStudio reports it), the tab of the
// Add images dialog, the open dialog, the expanded Dataset Doctor readout, the health-tile filter
// and the results tab (DatasetEditorPanel reports these). The help icon opens the section
// that docs/help/pages/data-sets.md maps to them (`appliesTo`
// `advanced:LibraryDataSets/<facet>=<value>#<anchor>`). See docs/help/README.md "Sub-views".
export const dataSetsHelp = {
  mode: "advanced",
  page: "LibraryDataSets",
  facets: {
    gate: ["setup"],
    add: ["file", "library", "character", "dataset"],
    dialog: ["add", "parquet", "caption", "prompt-batch", "rename-files", "move", "references"],
    doctor: ["findings"],
    filter: ["missing", "flagged", "duplicates"],
    tab: ["grid", "extras"],
  },
};
