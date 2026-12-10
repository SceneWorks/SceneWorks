// Help sub-views of the Advanced Settings page (SW-7493): its tabs. The help icon opens the
// section that docs/help/pages/settings.md maps to the active tab (`appliesTo`
// `advanced:Settings/tab=<value>#<anchor>`). The help integrity test reads this file; see
// docs/help/README.md "Sub-views".
export const settingsHelp = {
  mode: "advanced",
  page: "Settings",
  facets: { tab: ["appearance", "settings", "device", "server"] },
};
