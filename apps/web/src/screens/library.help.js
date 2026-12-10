// Sub-views the Assets page reports to the help icon (SW-7503). See docs/help/README.md "Sub-views".
// `selection=batch` while tiles are ticked (the batch bar is showing); `collection` is the
// Assets / Trashcan switch.
export const libraryHelp = {
  mode: "advanced",
  page: "Library",
  facets: { selection: ["batch"], collection: ["assets", "trashcan"] },
};
