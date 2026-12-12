// The help sections the App-level model library dialogs open from their "Help for this dialog"
// button (SW-7505). These dialogs can sit over any page, so no page reports them as a sub-view;
// they pass the target to Modal's `help` prop instead. helpIntegrity.test.js checks each target.
export const MODEL_LIBRARY_HELP_TARGETS = Object.freeze({
  missing: "models#when-a-models-library-is-missing",
  restart: "models#model-library-location",
});
