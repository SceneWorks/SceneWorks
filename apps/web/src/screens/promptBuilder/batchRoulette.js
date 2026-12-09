// Batch Roulette (SW-7478, feature SW-F401 E17): N independent Roulette rolls of one build, listed
// for review before anything runs.
//
// Every roll starts from the same build, so pins, Roll / Pinned / Off states and hand-edited steps
// hold in every entry exactly as they do for a single Roulette roll (roulette.js `rollBuild`). An
// entry keeps its rolled build and the prompt `promptOf(build)` assembled from it; `promptOf` is the
// builder's one build-to-prompt function, the same one Replace and Append return. A batch prompt is
// that text made safe for a prompt batch (`batchPromptText`): one line, with no `{{…}}` that the
// batch would read as a variable.
//
// Entries avoid repeating each other's prompt: a roll whose prompt (compared without case or
// spacing differences) is already in the list is rolled again, up to DISTINCT_ATTEMPTS times. When
// the pinned and Off choices leave too few combinations, the last roll is kept even though it
// repeats, and `duplicateCount` says how many entries repeat an earlier one.
import { rollBuild } from "./roulette.js";

// The batch result contract (E18). Generate returns `{ mode: PROMPT_BUILDER_BATCH, prompts, batch }`
// through the launch's `onReturn` (or, for the main-navigation entry, a studio launch's
// `promptBuilder.result`), the same path a single prompt takes:
//
// - `prompts`: `{ prompt }` entries in list order, one generation each;
// - `batch`: the prompt batch the builder saved from them (the server's record: id, name, scope,
//   prompts, tags, variables), which a studio with saved prompt batches loads as is.
//
// A studio tells a batch result from a single prompt by `batch` (or `mode`). The launch's `batch`
// says whether Generate is on:
//
// - `true`: the studio runs this payload. Only Image Studio sets it, so the builder reads whether
//   it can start one now (the app's background image batch, the open project) from the app context;
// - `false`: the studio has a batch mode, but not in its current mode;
// - absent: the studio has no batch mode.
//
// A launch that runs batches also carries `batchText`, the studio's current batch list, so the
// builder can tell whether Generate would replace unsaved changes (`hasUnsavedBatchList`).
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
 * A prompt as a prompt-batch entry. A batch reads each line as one prompt (a multi-line prompt
 * would become a `---` block) and `{{…}}` as a variable or alternation (promptBatch.js), and it has
 * no escape. So line breaks become spaces, and each `{{` / `}}` gets a space inside it, which the
 * batch keeps as literal text.
 */
export function batchPromptText(prompt) {
  return String(prompt ?? "")
    .replace(/\s*\n\s*/g, " ")
    .replace(/\{(?=\{)/g, "{ ")
    .replace(/\}(?=\})/g, "} ")
    .trim();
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
function rollDistinct(build, catalog, rng, promptOf, taken) {
  let rolled;
  let prompt;
  for (let attempt = 0; attempt < DISTINCT_ATTEMPTS; attempt += 1) {
    rolled = rollBuild(build, catalog, rng);
    prompt = batchPromptText(promptOf(rolled));
    if (!taken.has(promptKey(prompt))) break;
  }
  return { build: rolled, prompt };
}

/**
 * Roll `count` entries from `build` with one random source. Returns `[{ id, build, prompt }]` in
 * roll order; `id` is unique for the page's life and stays with an entry through rerolls.
 */
export function rollBatch(build, catalog, count, rng, promptOf) {
  const taken = new Set();
  const entries = [];
  for (let index = 0; index < count; index += 1) {
    const entry = rollDistinct(build, catalog, rng, promptOf, taken);
    taken.add(promptKey(entry.prompt));
    nextEntryId += 1;
    entries.push({ id: nextEntryId, ...entry });
  }
  return entries;
}

/**
 * Roll entry `id` again from `build`, leaving every other entry as it is. The new prompt avoids the
 * other entries' prompts and the entry's own previous prompt while the build allows it.
 */
export function rerollBatchEntry(entries, id, build, catalog, rng, promptOf) {
  const taken = new Set(entries.map((entry) => promptKey(entry.prompt)));
  return entries.map((entry) => (entry.id === id ? { id, ...rollDistinct(build, catalog, rng, promptOf, taken) } : entry));
}

export function removeBatchEntry(entries, id) {
  return entries.filter((entry) => entry.id !== id);
}

/** How many entries repeat the prompt of an earlier entry. */
export function duplicateCount(entries) {
  return entries.length - new Set(entries.map((entry) => promptKey(entry.prompt))).size;
}

/** How many entries assembled no prompt text at all (every category Off or empty). */
export function emptyCount(entries) {
  return entries.filter((entry) => !promptKey(entry.prompt)).length;
}

/** The payload Generate returns to the studio, before the saved `batch` is added. */
export function batchResult(entries) {
  return { mode: PROMPT_BUILDER_BATCH, prompts: entries.map((entry) => ({ prompt: entry.prompt })) };
}
