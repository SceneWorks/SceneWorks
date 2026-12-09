// How a studio applies a prompt the Prompt Builder returns (SW-7472, E3). Kept apart from the
// builder's own modules so a studio can import it without pulling the catalog into its bundle.

export const PROMPT_BUILDER_REPLACE = "replace";
export const PROMPT_BUILDER_APPEND = "append";

// SW-7474: the format the returned prompt is written in (`result.format`; promptFormat.js picks it
// from the target model). Directive lines are for a structured-prompt model.
export const PROMPT_FORMAT_PHRASES = "phrases";
export const PROMPT_FORMAT_TAGS = "tags";
export const PROMPT_FORMAT_DIRECTIVES = "directives";

// Replace swaps the studio prompt for the built one. Append adds it after the current prompt,
// separated by a comma unless the current prompt already ends in punctuation.
export function applyBuiltPrompt(current, built, mode) {
  const addition = String(built ?? "").trim();
  if (mode !== PROMPT_BUILDER_APPEND) return addition;
  const existing = String(current ?? "").replace(/\s+$/, "");
  if (!existing) return addition;
  if (!addition) return existing;
  return /[,.;:!?]$/.test(existing) ? `${existing} ${addition}` : `${existing}, ${addition}`;
}
