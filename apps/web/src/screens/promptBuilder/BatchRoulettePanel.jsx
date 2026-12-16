import React, { useCallback, useEffect, useRef, useState } from "react";
import { appConfirm } from "../../appConfirm.jsx";
import { Icon } from "../../components/Icons.jsx";
import { useAppContextOptional, useAppStaticOptional } from "../../context/AppContext.js";
import { joinPromptLines } from "../../promptBatch.js";
import {
  BATCH_ROULETTE_DEFAULT,
  BATCH_ROULETTE_MAX,
  DISTINCT_ATTEMPTS,
  batchCount,
  batchCountProblem,
  batchResult,
  duplicateCount,
  emptyCount,
  hasUnsavedBatchList,
  negativePromptsByPrompt,
  overLimit,
  removeBatchEntry,
  rerollBatchEntry,
  rollBatch,
} from "./batchRoulette.js";

// Batch Roulette (SW-7478, feature SW-F401 E17/E18/E25): a count, Roll batch, the review list with
// Reroll and Remove on each entry, and Generate, which saves the list as a prompt batch and hands it
// to the studio. The rolls themselves are batchRoulette.js; this file holds the list state and its
// controls. SW-7479: a studio with no prompt-batch list (Video and Character Studio, launch
// `batchList: false`) gets the list without a saved prompt batch.

const COUNT_ID = "prompt-builder-batch-count";
const COUNT_ERROR_ID = "prompt-builder-batch-count-error";
const GENERATE_NOTE_ID = "prompt-builder-batch-generate-note";
const REPLACES_NOTE_ID = "prompt-builder-batch-replaces-note";

/**
 * The list state. `randomSource()` returns the builder's random source (the one Roulette uses), and
 * `formatOf(build)` is the builder's build-to-prompt function (`formatPrompt` for the target model).
 */
export function useBatchRoulette({ build, catalog, randomSource, formatOf }) {
  const [entries, setEntries] = useState([]);
  const [status, setStatus] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  // The app's prompt-batch catalog (usePromptBatches), the same store Image Studio's Save uses.
  const { createPromptBatch, deletePromptBatch } = useAppStaticOptional() ?? {};
  // The last saved batch and the result it was saved for. When a delivery is refused (the page
  // being left said no) and Generate runs again on the same list, the saved batch is reused
  // rather than saved a second time.
  const savedRef = useRef(null);
  // Which Generate is still wanted. `cancel()` (a confirmed discard) and the builder closing move it
  // on, so a Generate still waiting on its unsaved-list question or its save delivers nothing: it
  // must not start a batch or open a studio for work the user threw away.
  const attemptRef = useRef(0);
  // Why the last pending Generate was dropped: "discard" (a confirmed discard or the builder
  // closing, which says nothing) or "list" (the list changed under it, which says so).
  const droppedRef = useRef(null);
  const cancel = useCallback(() => {
    attemptRef.current += 1;
    droppedRef.current = "discard";
  }, []);
  useEffect(() => cancel, [cancel]);
  // SW-7509: every change to the list drops a Generate still saving it. The save holds the list as
  // it was when Generate was pressed, so delivering it would run a prompt since removed or replaced.
  const setList = (next) => {
    attemptRef.current += 1;
    droppedRef.current = "list";
    setEntries(next);
  };
  return {
    entries,
    status,
    saving,
    error,
    /**
     * Save the list as a global prompt batch named for when it was generated, then `deliver` the
     * batch result with the saved batch as `batch` (see PROMPT_BUILDER_BATCH in batchRoulette.js).
     * A list already saved unchanged is not saved again. A failed save keeps the builder open with
     * the list and says why. With `save: false` (a studio with no prompt-batch list, SW-7479) the
     * result is delivered without a saved batch.
     */
    async generate(deliver, { save = true } = {}) {
      if (saving) return;
      const attempt = attemptRef.current;
      const result = batchResult(entries);
      if (!save) return deliver(result);
      const key = JSON.stringify(result.prompts);
      let saved = savedRef.current?.key === key ? savedRef.current.batch : null;
      if (!saved) {
        setSaving(true);
        setError("");
        try {
          if (typeof createPromptBatch !== "function") throw new Error("Prompt batches cannot be saved here.");
          saved = await createPromptBatch({
            name: `Batch Roulette ${new Date().toLocaleString()}`,
            scope: "global",
            prompts: result.prompts.map((item) => item.prompt),
            negativePrompts: negativePromptsByPrompt(result.prompts),
            tags: [],
            variables: [],
            lastValues: {},
          });
          // Discarded, or the list changed, while saving: the batch never runs, so it is deleted
          // again rather than left in the prompt-batch list as one the user never generated (best
          // effort).
          if (attempt !== attemptRef.current) {
            if (saved?.id && typeof deletePromptBatch === "function") {
              deletePromptBatch(saved.id, saved.scope ?? "global").catch(() => {});
            }
            if (droppedRef.current === "list") {
              setStatus("The list changed while Generate was saving it, so nothing ran. Generate again to run this list.");
            }
            return;
          }
          savedRef.current = { key, batch: saved };
        } catch (cause) {
          if (attempt === attemptRef.current) setError(`Could not save the prompt batch: ${cause?.message || "unknown error"}`);
          return;
        } finally {
          setSaving(false);
        }
      }
      await deliver({ ...result, batch: saved });
    },
    /** The current Generate attempt, for a caller that awaits before calling `generate`. */
    attempt: () => attemptRef.current,
    /** Drop any Generate still pending (a confirmed discard). Stable across renders. */
    cancel,
    roll(count) {
      const rolled = rollBatch(build, catalog, count, randomSource(), formatOf);
      setList(rolled);
      setStatus(`Rolled ${rolled.length} ${rolled.length === 1 ? "prompt" : "prompts"}.`);
    },
    reroll(id, number) {
      setList(rerollBatchEntry(entries, id, build, catalog, randomSource(), formatOf));
      setStatus(`Rerolled prompt ${number}.`);
    },
    remove(id, number) {
      const left = removeBatchEntry(entries, id);
      setList(left);
      setStatus(`Removed prompt ${number}. ${left.length} ${left.length === 1 ? "prompt" : "prompts"} left.`);
    },
    clear() {
      setList([]);
      setStatus("Cleared the batch list.");
    },
  };
}

export const REPLACE_UNSAVED_BATCH_CONFIRM = Object.freeze({
  title: "Replace the unsaved batch list?",
  message: "Generate replaces the studio's batch list, which has changes that are not saved in a prompt batch. Those changes are lost.",
  confirmLabel: "Replace and generate",
  cancelLabel: "Keep reviewing",
  tone: "danger",
});

// Why Generate is off, or null when it is on. `batch` is the launch's batch support (see
// PROMPT_BUILDER_BATCH in batchRoulette.js); `running` and `noProject` say the studio cannot start
// a batch now.
//
// SW-7479: each studio that runs Batch Roulette has its own background batch in the app, found by
// the launch's `studio` (an Image Studio launch may leave it out) and, for Image Studio, its `shell`.
const BACKGROUND_BATCH = { video: "backgroundVideoBatch", character: "backgroundCharacterBatch" };
const backgroundBatch = (app, { studio, shell } = {}) => app?.[BACKGROUND_BATCH[studio]
  ?? (shell === "simple" ? "backgroundSimpleImageBatch" : "backgroundImageBatch")];
function generateBlocker({ entries, batch, batchReason, studio, running, noProject }) {
  // SW-7479: a studio that says why it cannot run a batch now (`batchReason`) is quoted; the
  // default describes Advanced Image Studio's Edit mode.
  if (batch === false && batchReason) return `${studio} cannot run a prompt batch now: ${batchReason}`;
  if (batch === false) {
    return `${studio} cannot run a prompt batch in its current mode. Image Studio runs them in Text to image and Character mode; its Edit batch runs one prompt over a dataset.`;
  }
  if (batch !== true) return `${studio} has no batch mode. Return one prompt at a time with Replace or Append.`;
  if (running) return `${studio} is still running a batch. Generate turns on when it has finished queueing.`;
  if (noProject) return `${studio} has no project open. Open a project to generate.`;
  if (!entries.length) return "Roll a batch to review its prompts first.";
  if (emptyCount(entries)) return "Some prompts are empty. Reroll or remove them, or pick something in a step and roll again.";
  return null;
}

/**
 * `launch` is the builder's launch (`studioLabel`, `batch`, `batchText`); `onGenerate` returns the
 * list to the studio.
 */
export function BatchRoulettePanel({ id, state, launch, onGenerate }) {
  const [countText, setCountText] = useState(String(BATCH_ROULETTE_DEFAULT));
  const listRef = useRef(null);
  const rollButtonRef = useRef(null);
  const focusAfterRemove = useRef(null);
  const savedBatches = useAppStaticOptional()?.promptBatches;
  // A studio's batch runs on in the app with the studio closed (useBatchController), so its state
  // and the open project come from the app, live: Generate turns on when a batch finishes.
  const app = useAppContextOptional();
  const running = Boolean(backgroundBatch(app, launch ?? undefined)?.batchRun?.submitting);
  const noProject = Boolean(app) && !app.activeProject;
  const countProblem = batchCountProblem(countText);
  const count = batchCount(countText);
  const { entries } = state;
  const duplicates = duplicateCount(entries);
  const studio = launch?.studioLabel || "This studio";
  const blocker = generateBlocker({ entries, batch: launch?.batch, batchReason: launch?.batchReason, studio, running, noProject });
  // Only a studio with a prompt-batch list (Image Studio) has one for Generate to replace.
  const hasList = launch?.batch === true && launch.batchList !== false;
  const replaces = hasList
    ? `Generate replaces ${studio}'s current batch list with these prompts and runs them.`
    : null;
  const noteIds = [blocker ? GENERATE_NOTE_ID : null, replaces ? REPLACES_NOTE_ID : null].filter(Boolean).join(" ");

  // Generate replaces the studio's batch list; when that list has unsaved changes, ask first.
  // A discard or a close while the question is open drops this Generate (`state.cancel`).
  const generate = async () => {
    const attempt = state.attempt();
    if (hasList && hasUnsavedBatchList(launch.batchText, savedBatches, joinPromptLines)
      && !(await appConfirm(REPLACE_UNSAVED_BATCH_CONFIRM))) return;
    if (attempt === state.attempt()) onGenerate();
  };

  // Removing an entry moves focus to the entry that takes its place (or the one before it), and to
  // Roll batch when the list empties, so keyboard focus never falls out of the builder.
  const remove = (entry, index) => {
    focusAfterRemove.current = index;
    state.remove(entry.id, index + 1);
  };
  useEffect(() => {
    const index = focusAfterRemove.current;
    if (index === null) return;
    focusAfterRemove.current = null;
    const buttons = listRef.current?.querySelectorAll(".prompt-builder-batch-remove") ?? [];
    (buttons[Math.min(index, buttons.length - 1)] ?? rollButtonRef.current)?.focus();
  }, [entries]);

  return (
    <section aria-label="Batch Roulette" className="prompt-builder-batch" id={id}>
      <div className="prompt-builder-batch-controls">
        <label htmlFor={COUNT_ID}>Prompts</label>
        <input
          aria-describedby={countProblem ? `${COUNT_ID}-hint ${COUNT_ERROR_ID}` : `${COUNT_ID}-hint`}
          aria-invalid={Boolean(countProblem)}
          id={COUNT_ID}
          inputMode="numeric"
          max={BATCH_ROULETTE_MAX}
          min={1}
          onChange={(event) => setCountText(event.target.value)}
          step={1}
          type="number"
          value={countText}
        />
        <span className="prompt-builder-batch-hint" id={`${COUNT_ID}-hint`}>1 to {BATCH_ROULETTE_MAX}</span>
        <button
          aria-describedby={countProblem ? COUNT_ERROR_ID : undefined}
          className="secondary-action"
          disabled={!count}
          onClick={() => state.roll(count)}
          ref={rollButtonRef}
          type="button"
        >
          Roll batch
        </button>
        <button
          className="secondary-action"
          disabled={!entries.length}
          onClick={() => {
            state.clear();
            rollButtonRef.current?.focus();
          }}
          type="button"
        >
          Clear list
        </button>
        <span aria-hidden="true" className="prompt-builder-spacer" />
        <button
          aria-describedby={noteIds || undefined}
          className="primary-action"
          disabled={Boolean(blocker) || state.saving}
          onClick={generate}
          type="button"
        >
          {entries.length ? `Generate ${entries.length}` : "Generate"}
        </button>
      </div>
      {countProblem ? <p className="prompt-builder-batch-error" id={COUNT_ERROR_ID}>{countProblem}</p> : null}
      {replaces ? <p className="prompt-builder-batch-note" id={REPLACES_NOTE_ID}>{replaces}</p> : null}
      {blocker ? <p className="prompt-builder-batch-note" id={GENERATE_NOTE_ID}>{blocker}</p> : null}
      {state.error ? <p className="prompt-builder-batch-error" role="alert">{state.error}</p> : null}
      <div className="prompt-builder-live" role="status">
        <p className="prompt-builder-batch-status">{state.status}</p>
        {duplicates ? (
          <p className="prompt-builder-batch-duplicates">
            {/* The roll stops trying after DISTINCT_ATTEMPTS, so this states what happened, not why:
                the pins may leave too few combinations, or the tries were unlucky (SW-7483). */}
            <Icon.Warning size={14} /> {duplicates} of {entries.length} prompts repeat an earlier one:{" "}
            {DISTINCT_ATTEMPTS} rolls each found no different prompt. Reroll them, or unpin something or set
            more categories to Roll for more combinations.
          </p>
        ) : null}
      </div>
      {entries.length ? (
        <ol aria-label="Batch prompts" className="prompt-builder-batch-list" ref={listRef}>
          {entries.map((entry, index) => (
            <li key={entry.id}>
              <span aria-hidden="true" className="prompt-builder-batch-number">{index + 1}</span>
              <div className="prompt-builder-batch-text">
                <p className="prompt-builder-batch-prompt">{entry.prompt || <em>Empty prompt</em>}</p>
                {overLimit(entry) ? (
                  <p className="prompt-builder-batch-over">
                    <Icon.Warning size={14} /> {entry.length.toLocaleString("en-US")} characters, over the model&apos;s
                    limit of {entry.limit.toLocaleString("en-US")}: {studio} cuts the end off. Unpin or turn off something
                    and reroll.
                  </p>
                ) : null}
              </div>
              <button
                aria-label={`Reroll prompt ${index + 1}`}
                className="secondary-action"
                onClick={() => state.reroll(entry.id, index + 1)}
                type="button"
              >
                Reroll
              </button>
              <button
                aria-label={`Remove prompt ${index + 1}`}
                className="secondary-action prompt-builder-batch-remove"
                onClick={() => remove(entry, index)}
                type="button"
              >
                Remove
              </button>
            </li>
          ))}
        </ol>
      ) : null}
    </section>
  );
}
