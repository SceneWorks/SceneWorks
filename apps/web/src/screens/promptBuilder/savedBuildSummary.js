// SW-7477: a one-line description of a saved build's contents, for the builder's Load list and the
// Preset Manager. Reads the stored build without the catalog (the Preset Manager route must not
// load the catalog chunk), so it counts rather than names: "Woman · 6 picks · 2 pinned · 1 edited step".

const count = (value, one, many) => `${value} ${value === 1 ? one : many}`;
const plainObject = (value) => (value && typeof value === "object" && !Array.isArray(value) ? value : {});
const listTotal = (map) => Object.values(plainObject(map)).reduce((total, ids) => total + (Array.isArray(ids) ? ids.length : 0), 0);

export function savedBuildSummary(build) {
  const stored = plainObject(build);
  const roulette = plainObject(stored.roulette);
  const variant = typeof stored.variant === "string" && stored.variant
    ? stored.variant[0].toUpperCase() + stored.variant.slice(1)
    : "Person";
  const picks = listTotal(stored.selections);
  const pinned = listTotal(roulette.pinnedOptions)
    + Object.values(plainObject(roulette.categoryStates)).filter((state) => state === "pinned").length
    + (roulette.variantPinned === true ? 1 : 0);
  const edited = Object.keys(plainObject(stored.edits)).length;
  return [
    variant,
    count(picks, "pick", "picks"),
    pinned ? `${pinned} pinned` : "",
    edited ? count(edited, "edited step", "edited steps") : "",
  ].filter(Boolean).join(" · ");
}

// The longest saved-build name the API accepts (`MAX_PROMPT_BUILD_NAME_CHARS` in prompt_builds.rs).
export const MAX_SAVED_BUILD_NAME_LENGTH = 120;
