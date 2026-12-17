// Help sub-views of the Advanced Video Studio (SW-7500). The help icon opens the section of
// docs/help/pages/video-studio.md that the topic's `appliesTo` maps to the reported value, trying
// the facets in this order: the open Prompt guide dialog (SW-7505), the open Refine card, the
// Linked takes or Upscale video results view, the open settings tab, the Replace person comparison, then the
// mode. The integrity test reads this file; see docs/help/README.md "Sub-views".
export const videoStudioHelp = {
  mode: "advanced",
  page: "Video",
  facets: {
    dialog: ["guide"],
    panel: ["refine"],
    results: ["linked", "continuous", "upscale"],
    tab: ["model", "loras", "refmods", "style", "sampling"],
    comparison: ["side_by_side", "ab"],
    mode: [
      "text_to_video",
      "image_to_video",
      "first_last_frame",
      "reference_to_video",
      "extend_clip",
      "video_bridge",
      "video_to_video",
      "reference_video_to_video",
      "multi_video_to_video",
      "ads2v",
      "replace_person",
      "animate_character",
    ],
  },
};
