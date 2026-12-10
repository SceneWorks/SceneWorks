// Help sub-views of the desktop setup wizard (SW-7498): its two steps. The help icon opens the
// section of docs/help/getting-started/setup-wizard.md that `appliesTo` maps to the active step
// (`advanced:SetupWizard/step=<value>#<anchor>`). The help integrity test reads this file; see
// docs/help/README.md "Sub-views".
export const setupWizardHelp = {
  mode: "advanced",
  page: "SetupWizard",
  facets: { step: ["models", "project"] },
};
