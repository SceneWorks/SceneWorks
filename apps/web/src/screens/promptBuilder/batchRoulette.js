// Batch Roulette (SW-7478, feature SW-F401 E17): N independent Roulette rolls of one build, listed
// for review before anything runs.
//
// Every roll starts from the same build, so pins, Roll / Pinned / Off states and hand-edited steps
// hold in every entry exactly as they do for a single Roulette roll (roulette.js `rollBuild`). An
// entry keeps its rolled build and what `formatOf(build)` made of it; `formatOf` is the builder's
// one build-to-prompt function (promptFormat.js `formatPrompt` for the target model), the same one
// Replace and Append return. An entry is `{ id, build, prompt, negativePrompt, length, limit }`:
//
// - `prompt`: the formatted prompt made safe for a prompt batch (`batchPromptText`);
// - `negativePrompt`: the roll's negative phrases;
// - `length` and `limit`: the prompt's length and the model's limit in characters (limit null when
//   no model is known). The studio cuts a longer prompt to the limit (imagePromptLimit.js).
//
// Entries avoid repeating each other's prompt as the studio will send it: a roll whose prompt, cut
// to the limit and compared without case or spacing differences, is already in the list is rolled
// again, up to DISTINCT_ATTEMPTS times. When the pinned and Off choices leave too few combinations,
// the last roll is kept even though it repeats, and `duplicateCount` says how many entries repeat
// an earlier one.
import { clipPromptChars, promptCharCount } from "../../imagePromptLimit.js";
import { mergeNegativePhrases, PROMPT_FORMAT_DIRECTIVES } from "./returnPrompt.js";
import { rollBuild } from "./roulette.js";

// The batch result contract (E18). Generate returns `{ mode: PROMPT_BUILDER_BATCH, prompts, batch }`
// through the launch's `onReturn` (or, for the main-navigation entry, a studio launch's
// `promptBuilder.result`), the same path a single prompt takes:
//
// - `prompts`: `{ prompt, negativePrompt }` entries in list order, one generation each;
// - `negative`: the entries' negative phrases, de-duplicated (one set when every entry has the
//   same). A studio with one negative prompt for the whole batch adds these to it, as it does for a
//   single prompt's `negative`;
// - `batch`: the prompt batch the builder saved from the prompts (the server's record: id, name,
//   scope, prompts, tags, variables), which a studio with saved prompt batches loads as is.
//
// A studio tells a batch result from a single prompt by `batch` (or `mode`). The launch's `batch`
// says whether Generate is on:
//
// - `true`: the studio runs this payload. The builder reads whether it can start one now (the app's
//   background batch for the launch's `studio`, the open project) from the app context. Image,
//   Video and Character Studio set it, in both shells where they exist (SW-7479 added all but
//   Advanced Image Studio);
// - `false`: the studio has a batch mode, but cannot run one now. `batchReason` says why (SW-7479:
//   the studio's option check refuses its settings, or Simple Image Studio is in MOSS edit); with no
//   reason the builder describes Advanced Image Studio's Edit mode;
// - absent: the studio has no batch mode.
//
// A launch that runs batches also carries `batchText`, the studio's current batch list, so the
// builder can tell whether Generate would replace unsaved changes (`hasUnsavedBatchList`).
//
// SW-7479: a launch with `batchList: false` is a studio with no prompt-batch list (Video and
// Character Studio). Generate neither saves a prompt batch nor mentions a list it replaces, so the
// result has no `batch`; such a studio tells a batch result by `mode`.
export const PROMPT_BUILDER_BATCH = "batch";

// The most prompts one batch rolls. Matches Image Studio's BATCH_RENDER_CAP (100): a batch at the
// limit with one image per prompt queues without the large-run confirmation, and more images per
// prompt still meet that confirmation in the studio.
export const BATCH_ROULETTE_MAX = 100;
export const BATCH_ROULETTE_DEFAULT = 4;

// How many rolls one entry tries before it keeps a prompt the list already has. Measured
// 2026-12-09 in Vitest/jsdom on the shipped catalog: 100 entries from an empty build took about
// 32 ms, and 100 entries with every step pinned (every entry retried to this bound) about 85 ms.
export const DISTINCT_ATTEMPTS = 12;

let nextEntryId = 0;

/** The form two prompts are compared in: lower case, runs of whitespace as one space, trimmed. */
export function promptKey(prompt) {
  return String(prompt ?? "").replace(/\s+/g, " ").trim().toLowerCase();
}

/** Why a typed count is not a batch size, or null when it is one. */
export function batchCountProblem(value) {
  const text = String(value ?? "").trim();
  if (!text) return "Enter how many prompts to roll.";
  const count = Number(text);
  if (!Number.isInteger(count) || count < 1) return `Enter a whole number from 1 to ${BATCH_ROULETTE_MAX}.`;
  if (count > BATCH_ROULETTE_MAX) return `Batch Roulette rolls at most ${BATCH_ROULETTE_MAX} prompts at a time.`;
  return null;
}

/** A typed count as a batch size: a whole number from 1 to BATCH_ROULETTE_MAX, or null. */
export function batchCount(value) {
  return batchCountProblem(value) ? null : Number(String(value).trim());
}

/**
 * A prompt in `format` as a prompt-batch entry. A batch reads `{{…}}` as a variable or alternation
 * (promptBatch.js) and has no escape, so each `{{` / `}}` gets a space inside it, which the batch
 * keeps as literal text. It reads each line as one prompt, so line breaks become spaces, except in
 * directive lines (`Key: text` per line), which stay one multi-line prompt: the batch keeps that as
 * a `---` block.
 */
export function batchPromptText(prompt, format) {
  const text = String(prompt ?? "")
    .replace(/\{(?=\{)/g, "{ ")
    .replace(/\}(?=\})/g, "} ");
  if (format !== PROMPT_FORMAT_DIRECTIVES) return text.replace(/\s*\n\s*/g, " ").trim();
  return text.split("\n").map((line) => line.trim()).filter(Boolean).join("\n");
}

/** Whether an entry is longer than its model's limit, so the studio cuts it. */
export function overLimit(entry) {
  return entry.limit !== null && entry.length > entry.limit;
}

// The form an entry is compared in: its prompt as the studio will send it (cut to the limit).
function sentKey(entry) {
  return promptKey(overLimit(entry) ? clipPromptChars(entry.prompt, entry.limit) : entry.prompt);
}

// An entry's text from `formatOf(build)` (`{ prompt, negative, format, limit }`).
function entryText(output) {
  const prompt = batchPromptText(output.prompt, output.format);
  return { prompt, negativePrompt: output.negative ?? "", length: promptCharCount(prompt), limit: output.limit ?? null };
}

/**
 * Whether the studio's current batch list (`batchText`) holds text that no saved prompt batch holds.
 * `savedBatches` is the app's prompt-batch list; `joinLines` is promptBatch.js `joinPromptLines`.
 */
export function hasUnsavedBatchList(batchText, savedBatches, joinLines) {
  if (!String(batchText ?? "").trim()) return false;
  return !(savedBatches ?? []).some((entry) => joinLines(entry.prompts ?? []) === batchText);
}

// One roll whose prompt is not in `taken`, or the last of DISTINCT_ATTEMPTS rolls when every one was.
function rollDistinct(build, catalog, rng, formatOf, taken) {
  let entry;
  for (let attempt = 0; attempt < DISTINCT_ATTEMPTS; attempt += 1) {
    const rolled = rollBuild(build, catalog, rng);
    entry = { build: rolled, ...entryText(formatOf(rolled)) };
    if (!taken.has(sentKey(entry))) break;
  }
  return entry;
}

/**
 * Roll `count` entries from `build` with one random source. Returns entries in roll order; `id` is
 * unique for the page's life and stays with an entry through rerolls.
 */
export function rollBatch(build, catalog, count, rng, formatOf) {
  const taken = new Set();
  const entries = [];
  for (let index = 0; index < count; index += 1) {
    const entry = rollDistinct(build, catalog, rng, formatOf, taken);
    taken.add(sentKey(entry));
    nextEntryId += 1;
    entries.push({ id: nextEntryId, ...entry });
  }
  return entries;
}

/**
 * Roll entry `id` again from `build`, leaving every other entry as it is. The new prompt avoids the
 * other entries' prompts and the entry's own previous prompt while the build allows it.
 */
export function rerollBatchEntry(entries, id, build, catalog, rng, formatOf) {
  const taken = new Set(entries.map(sentKey));
  return entries.map((entry) => (entry.id === id ? { id, ...rollDistinct(build, catalog, rng, formatOf, taken) } : entry));
}

export function removeBatchEntry(entries, id) {
  return entries.filter((entry) => entry.id !== id);
}

/** How many entries repeat the prompt (as the studio will send it) of an earlier entry. */
export function duplicateCount(entries) {
  return entries.length - new Set(entries.map(sentKey)).size;
}

/** How many entries assembled no prompt text at all (every category Off or empty). */
export function emptyCount(entries) {
  return entries.filter((entry) => !promptKey(entry.prompt)).length;
}

/**
 * A saved prompt batch's `negativePrompts`: each prompt's own negative phrases, keyed by the prompt
 * line, for prompts that have any. Image Studio's batch runner sends each job its prompt's entry
 * added to the studio's negative prompt, so one roll's negatives never reach another roll's job.
 */
export function negativePromptsByPrompt(prompts) {
  return Object.fromEntries(prompts.filter((item) => item.negativePrompt).map((item) => [item.prompt, item.negativePrompt]));
}

/** The payload Generate returns to the studio, before the saved `batch` is added. */
export function batchResult(entries) {
  return {
    mode: PROMPT_BUILDER_BATCH,
    prompts: entries.map(({ prompt, negativePrompt }) => ({ prompt, negativePrompt })),
    negative: entries.reduce((union, entry) => mergeNegativePhrases(union, entry.negativePrompt), ""),
  };
}
