// Help sub-views of the Advanced Audio Studio page (SW-7501). The help icon opens the section of
// docs/help/pages/audio-studio.md that its `appliesTo` maps to the reported values. Facets run most
// specific first: the Song Lab's tab and licence screen (reported by Yue2SongLab), then the Song Lab
// surface and the standard mode tab (reported by AudioStudio). AudioStudio also reports its open
// Prompt guide dialog first (SW-7505). See docs/help/README.md "Sub-views".
export const audioStudioHelp = {
  mode: "advanced",
  page: "Audio",
  facets: {
    dialog: ["guide"],
    labTab: ["compose", "cover", "scores", "compare"],
    labGate: ["license"],
    surface: ["yue2"],
    mode: ["speech", "music", "sfx", "voiceclone"],
  },
};
