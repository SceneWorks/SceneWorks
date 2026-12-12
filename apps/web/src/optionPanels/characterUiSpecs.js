// UI-only controls that have no wire carrier in `crates/sceneworks-options`:
// character CRUD metadata (`character.*`) and the Character Test resolution preset
// picker (`characterTest.resolution`, which splits into native `characterTest.width`
// and `characterTest.height`). Plain data (no JSON import) so the help reference generator
// can read the same specs the Character Studio registry serves.
export const CHARACTER_UI_ONLY_SPECS = [
  { id: "character.builder", shape: "object", appliesWhen: "always", ui: { label: "Character identity", renderer: "characterBuilder" } },
  { id: "character.name", shape: "text", appliesWhen: "always", ui: { label: "Name", renderer: "text" } },
  { id: "character.type", shape: "oneOf", appliesWhen: "always", ui: { label: "Type", renderer: "select" } },
  { id: "character.description", shape: "text", appliesWhen: "always", ui: { label: "Notes", renderer: "textarea" } },
  { id: "characterTest.resolution", shape: "oneOf", default: { literal: '"1024x1024"' }, appliesWhen: { modality: "image" }, ui: { label: "Resolution", renderer: "select" } },
];
