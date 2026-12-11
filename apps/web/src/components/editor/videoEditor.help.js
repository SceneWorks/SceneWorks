// Help sub-views of the Video Editor (SW-7500). The help icon opens the section of
// docs/help/pages/video-editor.md that the topic's `appliesTo` maps to the reported value: the
// open Guides dialog (reported by EditorGuides, SW-7505), then the Film workflow step when Film shows its steps (or "start" on its start screen), else the editor
// mode. The integrity test reads
// this file; see docs/help/README.md "Sub-views".
export const videoEditorHelp = {
  mode: "advanced",
  page: "Editor",
  facets: {
    dialog: ["guides"],
    step: ["start", "script", "references", "plan", "shots", "review", "sound"],
    mode: ["film", "timeline"],
  },
};
