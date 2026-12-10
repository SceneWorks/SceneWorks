// How a studio applies a prompt the Prompt Builder returns (SW-7472, E3). Kept apart from the
// builder's own modules so a studio can import it without pulling the catalog into its bundle.

export const PROMPT_BUILDER_REPLACE = "replace";
export const PROMPT_BUILDER_APPEND = "append";

// SW-7474: the format the returned prompt is written in (`result.format`; promptFormat.js picks it
// from the target model). Directive lines are for a structured-prompt model.
export const PROMPT_FORMAT_PHRASES = "phrases";
export const PROMPT_FORMAT_TAGS = "tags";
export const PROMPT_FORMAT_DIRECTIVES = "directives";

// Replace swaps the studio prompt for the built one. Append adds it after the current prompt:
// directive lines (`format`) on a new line, anything else after a comma unless the current prompt
// already ends in punctuation.
export function applyBuiltPrompt(current, built, mode, format) {
  const addition = String(built ?? "").trim();
  if (mode !== PROMPT_BUILDER_APPEND) return addition;
  const existing = String(current ?? "").replace(/\s+$/, "");
  if (!existing) return addition;
  if (!addition) return existing;
  if (format === PROMPT_FORMAT_DIRECTIVES) return `${existing}\n${addition}`;
  return /[,.;:!?]$/.test(existing) ? `${existing} ${addition}` : `${existing}, ${addition}`;
}

// SW-7474: the builder's negative phrases are added to the studio's effective negative prompt (the
// user's text, or the model's default while untouched) in both Replace and Append, so a model's
// curated default is never dropped. A phrase already there as a comma part, in any case, is skipped.
export function mergeNegativePhrases(current, addition) {
  const seen = new Set(String(current ?? "").split(",").map((part) => part.trim().toLowerCase()));
  const added = String(addition ?? "").split(",").map((part) => part.trim())
    .filter((part) => part && !seen.has(part.toLowerCase()) && seen.add(part.toLowerCase()));
  return applyBuiltPrompt(current, added.join(", "), PROMPT_BUILDER_APPEND);
}
