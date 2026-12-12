// Help sub-views of the Advanced Characters page (SW-7501). Facets run most specific first: an open
// likeness comparison on the visible Assets tab (reported by LikenessCompare), the open archived
// list, then the active tab (both reported by CharacterStudio). The help icon opens the section of
// docs/help/pages/characters.md that its `appliesTo` maps to the reported value. See
// docs/help/README.md "Sub-views".
export const characterStudioHelp = {
  mode: "advanced",
  page: "Characters",
  facets: {
    likeness: ["open"],
    archived: ["open"],
    tab: ["character", "assets", "angles", "poses", "test"],
  },
};
