export function isIdeogram46(model) {
  return (model?.id ?? model) === "ideogram_4_6_dev";
}

export const ideogram46Defaults = Object.freeze({
  promptMode: "magic",
  snapback: true,
  matchFirst: true,
});

const scheduleFields = ["mu", "std", "alpha"];
const enhancementFields = ["enhanceMaxTokens", "enhanceTemperature"];

function numericFields(source, names) {
  return Object.fromEntries(names.filter((name) => source?.[name] != null && source[name] !== "")
    .map((name) => [name, Number(source[name])]));
}

export function ideogram46Advanced(options = ideogram46Defaults) {
  const enhancePrompt = options.promptMode === "magic";
  return {
    enhancePrompt,
    ...(enhancePrompt ? numericFields(options, enhancementFields) : {}),
    ideogram46: { snapback: options.snapback, ...numericFields(options, scheduleFields) },
  };
}

export function ideogram46FromRecipe(recipe) {
  const raw = recipe.rawAdapterSettings ?? {};
  const prompt = recipe.prompt ?? "";
  const requestedWidth = raw.ideogram46RequestedSize?.[0] ??
    (recipe.uiDimensionIntent ? recipe.uiDimensionIntent.width : recipe.normalizedSettings?.width);
  return {
    promptMode: prompt.trimStart().startsWith("{") ? "structured" : raw.enhancePrompt === true ? "magic" : "raw",
    ...numericFields(raw.ideogram46, scheduleFields),
    ...numericFields(raw, enhancementFields),
    snapback: raw.ideogram46?.snapback ?? true,
    matchFirst: (requestedWidth ?? 0) === 0,
  };
}

export function validateIdeogram46Prompt(prompt, options) {
  if (options?.promptMode !== "structured") return;
  let caption;
  try { caption = JSON.parse(prompt); } catch { /* Report the same actionable error below. */ }
  if (!caption || typeof caption !== "object" || Array.isArray(caption)) {
    throw new Error("Enter a JSON caption object in Structured caption mode.");
  }
}
