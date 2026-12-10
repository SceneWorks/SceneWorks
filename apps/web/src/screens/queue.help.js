// Help sub-views of the Advanced Queue page (SW-7504). The help icon opens the section of
// docs/help/pages/queue.md that `appliesTo` maps to the reported value: `prioritize=selected`
// while waiting jobs are ticked for Move to top, `project=filtered` while the Project filter
// shows one workspace. The help integrity test reads this file; see docs/help/README.md
// "Sub-views".
export const queueHelp = {
  mode: "advanced",
  page: "Queue",
  facets: { prioritize: ["selected"], project: ["filtered"] },
};
