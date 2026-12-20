// The eager asset replay entry point needs only the continuous-video settings reader.
export function recipeVideoWindows(recipe) {
  const settings = recipe?.normalizedSettings?.videoWindows ?? recipe?.rawAdapterSettings?.videoWindows;
  return settings && typeof settings === "object" && !Array.isArray(settings) ? settings : null;
}
