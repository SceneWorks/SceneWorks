// Help sub-views of the Dataset Catalogs page (SW-7502): the record inspector (a video shot or
// any other record) and the open curation panel. CatalogCuration reports both. The help icon
// opens the section that docs/help/pages/dataset-catalogs.md maps to them (`appliesTo`
// `advanced:DatasetCatalogs/<facet>=<value>#<anchor>`). See docs/help/README.md "Sub-views".
export const datasetCatalogsHelp = {
  mode: "advanced",
  page: "DatasetCatalogs",
  facets: {
    inspector: ["shot", "record"],
    panel: ["curation"],
  },
};
