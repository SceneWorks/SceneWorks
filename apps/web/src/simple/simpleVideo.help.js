// Help sub-views of the Simple Video screen (SW-7500). The help icon opens the section of the
// "Simple UI" part of docs/help/pages/video-studio.md that the topic's `appliesTo` maps to the
// reported value: the open Refine panel first, then the mode tab. The integrity test reads this
// file; see docs/help/README.md "Sub-views".
export const simpleVideoHelp = {
  mode: "simple",
  page: "video",
  facets: {
    panel: ["refine"],
    mode: ["text_to_video", "image_to_video"],
  },
};
