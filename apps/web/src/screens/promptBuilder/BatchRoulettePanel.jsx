import React, { useEffect, useRef, useState } from "react";
import { Icon } from "../../components/Icons.jsx";
import { useAppStaticOptional } from "../../context/AppContext.js";
import {
  BATCH_ROULETTE_DEFAULT,
  BATCH_ROULETTE_MAX,
  batchCount,
  batchResult,
  duplicateCount,
  emptyCount,
  removeBatchEntry,
  rerollBatchEntry,
  rollBatch,
} from "./batchRoulette.js";

// Batch Roulette (SW-7478, feature SW-F401 E17/E18/E25): a count, Roll batch, the review list with
// Reroll and Remove on each entry, and Generate, which saves the list as a prompt batch and hands it
// to the studio. The rolls themselves are batchRoulette.js; this file holds the list state and its
// controls.

const COUNT_ID = "prompt-builder-batch-count";
const GENERATE_NOTE_ID = "prompt-builder-batch-generate-note";

/**
 * The list state. `randomSource()` returns the builder's random source (the one Roulette uses), and
 * `promptOf(build)` is the builder's build-to-prompt function.
 */
export function useBatchRoulette({ build, catalog, randomSource, promptOf }) {
  const [entries, setEntries] = useState([]);
  const [status, setStatus] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  // The app's prompt-batch catalog (usePromptBatches), the same store Image Studio's Save uses.
  const createPromptBatch = useAppStaticOptional()?.createPromptBatch;
  // The last saved batch and the result it was saved for. When a delivery is refused (the page
  // being left said no) and Generate runs again on the same list, the saved batch is reused
  // rather than saved a second time.
  const savedRef = useRef(null);
  return {
    entries,
    status,
    saving,
    error,
    /**
     * Save the list as a global prompt batch named for when it was generated, then `deliver` the
     * batch result with the saved batch as `batch` (see PROMPT_BUILDER_BATCH in batchRoulette.js).
     * A list already saved unchanged is not saved again. A failed save keeps the builder open with
     * the list and says why.
     */
    async generate(deliver) {
      if (saving) return;
      const result = batchResult(entries);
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
            tags: [],
            variables: [],
            lastValues: {},
          });
          savedRef.current = { key, batch: saved };
        } catch (cause) {
          setError(`Could not save the prompt batch: ${cause?.message || "unknown error"}`);
          return;
        } finally {
          setSaving(false);
        }
      }
      await deliver({ ...result, batch: saved });
    },
    roll(count) {
      const rolled = rollBatch(build, catalog, count, randomSource(), promptOf);
      setEntries(rolled);
      setStatus(`Rolled ${rolled.length} ${rolled.length === 1 ? "prompt" : "prompts"}.`);
    },
    reroll(id, number) {
      setEntries(rerollBatchEntry(entries, id, build, catalog, randomSource(), promptOf));
      setStatus(`Rerolled prompt ${number}.`);
    },
    remove(id, number) {
      const left = removeBatchEntry(entries, id);
      setEntries(left);
      setStatus(`Removed prompt ${number}. ${left.length} ${left.length === 1 ? "prompt" : "prompts"} left.`);
    },
    clear() {
      setEntries([]);
      setStatus("Cleared the batch list.");
    },
  };
}

// Why Generate is off, or null when it is on.
function generateBlocker({ entries, batch, studioLabel }) {
  const studio = studioLabel || "This studio";
  if (batch === false) {
    return `${studio} cannot run a prompt batch in its current mode. Image Studio runs them in Text to image and Character mode; its Edit batch runs one prompt over a dataset.`;
  }
  if (batch !== true) return `${studio} has no batch mode yet. Return one prompt at a time with Replace or Append.`;
  if (!entries.length) return "Roll a batch to review its prompts first.";
  if (emptyCount(entries)) return "Some prompts are empty. Reroll or remove them, or pick something in a step and roll again.";
  return null;
}

/**
 * `batch` is the launch's batch support (see PROMPT_BUILDER_BATCH in batchRoulette.js); `onGenerate`
 * returns the list to the studio.
 */
export function BatchRoulettePanel({ id, state, batch, studioLabel, onGenerate }) {
  const [countText, setCountText] = useState(String(BATCH_ROULETTE_DEFAULT));
  const listRef = useRef(null);
  const rollButtonRef = useRef(null);
  const focusAfterRemove = useRef(null);
  const count = batchCount(countText);
  const { entries } = state;
  const duplicates = duplicateCount(entries);
  const blocker = generateBlocker({ entries, batch, studioLabel });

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
          aria-describedby={`${COUNT_ID}-hint`}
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
          aria-describedby={blocker ? GENERATE_NOTE_ID : undefined}
          className="primary-action"
          disabled={Boolean(blocker) || state.saving}
          onClick={onGenerate}
          type="button"
        >
          {entries.length ? `Generate ${entries.length}` : "Generate"}
        </button>
      </div>
      {blocker ? <p className="prompt-builder-batch-note" id={GENERATE_NOTE_ID}>{blocker}</p> : null}
      {state.error ? <p className="prompt-builder-batch-error" role="alert">{state.error}</p> : null}
      <div className="prompt-builder-live" role="status">
        <p className="prompt-builder-batch-status">{state.status}</p>
        {duplicates ? (
          <p className="prompt-builder-batch-duplicates">
            <Icon.Warning size={14} /> {duplicates} of {entries.length} prompts repeat an earlier one: the pinned,
            edited and Off choices leave too few combinations for that many different prompts. Unpin something
            or set more categories to Roll, then reroll.
          </p>
        ) : null}
      </div>
      {entries.length ? (
        <ol aria-label="Batch prompts" className="prompt-builder-batch-list" ref={listRef}>
          {entries.map((entry, index) => (
            <li key={entry.id}>
              <span aria-hidden="true" className="prompt-builder-batch-number">{index + 1}</span>
              <p className="prompt-builder-batch-prompt">{entry.prompt || <em>Empty prompt</em>}</p>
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
