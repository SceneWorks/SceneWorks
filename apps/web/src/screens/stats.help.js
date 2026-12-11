// Help sub-views of the Advanced Generation Stats page (SW-7504). While a run's detail panel is
// open, the help icon opens the "Run detail" section of docs/help/pages/generation-stats.md
// (`appliesTo` `advanced:Stats/detail=run#run-detail`). The help integrity test reads this
// file; see docs/help/README.md "Sub-views".
export const statsHelp = {
  mode: "advanced",
  page: "Stats",
  facets: { detail: ["run"] },
};
