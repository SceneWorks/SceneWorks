// Screens that replace the Advanced page area before the app is usable (SW-7491). They are
// not sidebar pages, but the help icon still opens a topic for them: a topic claims
// `advanced:SetupWizard` or `advanced:FirstWorkspace` in its `appliesTo`. Kept apart from
// helpContext.js so the shell can import it without the resolver.
export const HELP_GATE_PAGES = Object.freeze({ setup: "SetupWizard", firstWorkspace: "FirstWorkspace" });
