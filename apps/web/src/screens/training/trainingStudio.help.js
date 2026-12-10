// Help sub-views of the Training Studio page (SW-7502): the action row (New training,
// Continue training, RefMod) and, inside RefMod, its creation mode. The help icon opens the
// section that docs/help/pages/training-studio.md maps to them (`appliesTo`
// `advanced:Train/<facet>=<value>#<anchor>`). TrainingStudio reports `action`; RefModPanel
// reports `refmod`. See docs/help/README.md "Sub-views".
export const trainingStudioHelp = {
  mode: "advanced",
  page: "Train",
  facets: {
    refmod: ["single", "batch"],
    action: ["new", "continue", "refmod"],
  },
};
