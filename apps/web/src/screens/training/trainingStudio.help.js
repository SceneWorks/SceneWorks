// Help sub-views of the Training Studio page (SW-7502): the RefMod creation mode, a message
// covering the page (locked, no workspace, no trainable base model), and the action row (New
// training, Continue training, RefMod). The help icon opens the section that
// docs/help/pages/training-studio.md maps to them (`appliesTo`
// `advanced:Train/<facet>=<value>#<anchor>`). TrainingStudio reports `gate` and `action`;
// RefModPanel reports `refmod`. See docs/help/README.md "Sub-views".
export const trainingStudioHelp = {
  mode: "advanced",
  page: "Train",
  facets: {
    refmod: ["single", "batch"],
    gate: ["setup"],
    action: ["new", "continue", "refmod"],
  },
};
