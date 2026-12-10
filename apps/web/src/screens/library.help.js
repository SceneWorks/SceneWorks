// Sub-views the Assets page reports to the help icon (SW-7503). See docs/help/README.md "Sub-views".
// `selection=batch` while tiles are ticked (the batch bar is showing); `collection` is the
// Assets / Trashcan switch. `dialog=batch` while the Batch operations dialog is open (SW-7505).
export const libraryHelp = {
  mode: "advanced",
  page: "Library",
  facets: { dialog: ["batch"], selection: ["batch"], collection: ["assets", "trashcan"] },
};
