import React, { useCallback, useDeferredValue, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { appConfirm } from "../../appConfirm.jsx";
import { writeClipboardText } from "../../clipboard.js";
import { Icon } from "../../components/Icons.jsx";
import { Modal } from "../../components/Modal.jsx";
import { usePageLeaveGuard } from "../../hooks/usePageLeaveGuard.js";
import {
  categoryState,
  filledStepCount,
  hasUnreturnedWork,
  isOptionPinned,
  isOptionSelected,
  isStepEdited,
  isStepPinned,
  isVariantPinned,
  reducePromptBuild,
  stepText,
  switchVariant,
} from "./buildState.js";
import { catalogView, PROMPT_BUILDER_CATALOG, SUBJECT_VARIANT_TITLES, SUBJECT_VARIANTS } from "./catalog.js";
import { BatchRoulettePanel, useBatchRoulette } from "./BatchRoulettePanel.jsx";
import { activeConflicts, describeConflict } from "./exclusions.js";
import { formatPrompt, PROMPT_FORMAT_DIRECTIVES, PROMPT_FORMAT_TAGS } from "./promptFormat.js";
import { PROMPT_BUILDER_APPEND, PROMPT_BUILDER_REPLACE } from "./returnPrompt.js";
import {
  canGoBack,
  canGoForward,
  createRng,
  emptyRollHistory,
  historyPosition,
  navigateHistory,
  randomSeed,
  recordRoll,
  rollBuildDetailed,
} from "./roulette.js";
import { CategoryStateControl, describeRoll, describeShownRoll, PinToggle, RouletteBar } from "./RouletteControls.jsx";
import { BuildNotice, loadedBuildNotice, SavedBuildsControls } from "./SavedBuildsDialog.jsx";
import { SEARCH_RESULT_LIMIT, searchCatalog, searchTerms } from "./search.js";
import { usePromptBuilderSession, useStorePromptBuilderSession } from "./usePromptBuilderSession.js";
import "./PromptBuilder.css";

// Prompt Builder (SW-7472, feature SW-F401). A full-window view over the whole app — sidebar and
// header included — opened from a studio's prompt box. The user picks picture tiles step by step,
// can edit each step's text by hand, and sends the assembled prompt back with Replace prompt or
// Append to prompt. Exit (or Esc) with unreturned picks asks before discarding them.
//
// SW-7475 adds the Man / Woman / Person subject variant switcher (E7), warnings for picked
// combinations the catalog excludes (E13), and a search across every step (E12).
//
// SW-7476 adds Roulette (E14-E16): a Roulette button with Back and Forward through the rolls, a
// Roll / Pinned / Off control per category, and pins on picked tiles, on each step (side panel) and
// on the subject variant. The roll itself is roulette.js `rollBuildDetailed`; roll history lives in
// this component, not in the build, because only rolled selections are history.
//
// SW-7474 writes the returned prompt in the target model's format (promptFormat.js `formatPrompt`,
// the one assembly path for the preview, Copy, Replace/Append and Batch Roulette), returns the
// picked options' negative phrases with it, and meters the prompt against the model's limit.
//
// SW-7478 adds Batch Roulette (E17/E18): a panel, opened from the toolbar, that rolls N prompts from
// the current build for review; Generate saves them as a prompt batch and returns them all to the
// studio through the same `onReturn`.
//
// SW-7477 adds the session (E19: reopening for the same target studio restores the last build;
// usePromptBuilderSession.js, keyed by `launch.shell` and the launch's `studio` id: "image",
// "video" or "character") and saved builds (E20: Save build / Load build; SavedBuildsDialog.jsx).
// Unsaved work, for the Exit guard, is work changed since the builder opened or since the last
// load or save; a restored session alone is not.
//
// `launch` is the App-level launch object: `{ studio, studioLabel, shell, model, onReturn({ prompt,
// negative, format, mode }) }`, where `studio` is the target studio's id, `shell` is "advanced" or
// "simple" (App stamps it) and `model` is the target studio's selected model entry (null when
// unknown), plus `batch` and `batchText` (the studio's batch support and list, see batchRoulette.js).
// The studio that opened the builder stays mounted underneath, so `onReturn` writes straight into
// its prompt state and leaves every other setting untouched.

export const DISCARD_PROMPT_BUILD_CONFIRM = Object.freeze({
  title: "Discard this prompt build?",
  message: "Your picks and edits have not been sent to the studio. Leaving now discards them.",
  confirmLabel: "Discard",
  cancelLabel: "Keep building",
  tone: "danger",
});

const CONFLICTS_ID = "prompt-builder-conflicts";

export const UNPIN_EDITED_STEP_CONFIRM = Object.freeze({
  title: "Unpin this edited step?",
  message: "You typed this step's text by hand, which keeps it pinned. Unpinning it replaces your text with the text of its picks, and Roulette can then change it.",
  confirmLabel: "Unpin and discard text",
  cancelLabel: "Keep my text",
  tone: "danger",
});

const FORMAT_NOTES = Object.freeze({
  [PROMPT_FORMAT_TAGS]: "Tags for a tag-trained model",
  [PROMPT_FORMAT_DIRECTIVES]: "Directive lines for a structured-prompt model",
});

// What Replace or Append will send (E9), in the target model's format, with its negative phrases
// and its length against the model's prompt limit (E11). Past the limit the meter warns through a
// polite live region; it never blocks the return.
function PromptOutput({ output, modelName }) {
  const over = output.limit !== null && output.length > output.limit;
  const count = (value) => value.toLocaleString("en-US");
  return (
    <section aria-labelledby="prompt-builder-output-title" className="prompt-builder-output">
      <div className="prompt-builder-output-head">
        <h3 id="prompt-builder-output-title">Returned prompt</h3>
        {FORMAT_NOTES[output.format] ? <span className="prompt-builder-format">{FORMAT_NOTES[output.format]}</span> : null}
      </div>
      <p className="prompt-builder-output-text">{output.prompt || "Pick tiles or type in a step to build a prompt."}</p>
      {output.negative ? (
        <p className="prompt-builder-output-negative">
          <strong>Negative prompt:</strong> {output.negative}
        </p>
      ) : null}
      <p className={over ? "prompt-builder-meter over" : "prompt-builder-meter"}>
        {output.limit === null
          ? `${count(output.length)} characters`
          : `${count(output.length)} / ${count(output.limit)} characters`}
      </p>
      <p className="prompt-builder-meter-warning" role="status">
        {over ? (
          <>
            <Icon.Warning size={14} /> This prompt is longer than {modelName || "the model"} accepts
            ({count(output.limit)} characters). Shorten it before generating.
          </>
        ) : null}
      </p>
    </section>
  );
}

// A picked tile carries its own pin (E14); the pin is a sibling button, never nested in the tile.
function OptionTile({ option, categoryTitle, selected, pinned, conflicted, onToggle, onTogglePin }) {
  const pinLabel = `Pin ${option.title} in ${categoryTitle}`;
  const [imageFailed, setImageFailed] = useState(false);
  const showImage = Boolean(option.image) && !imageFailed;
  return (
    <div className="prompt-builder-tile-wrap">
      <button
        aria-describedby={conflicted ? CONFLICTS_ID : undefined}
        aria-pressed={selected}
        className={`prompt-builder-tile${showImage ? "" : " text-only"}${selected ? " selected" : ""}${conflicted ? " conflicted" : ""}`}
        onClick={onToggle}
        title={option.phrase}
        type="button"
      >
        {showImage ? (
          <span aria-hidden="true" className="prompt-builder-tile-image">
            <img alt="" loading="lazy" onError={() => setImageFailed(true)} src={option.image} />
          </span>
        ) : null}
        <span className="prompt-builder-tile-title">{option.title}</span>
        {selected ? (
          <span aria-hidden="true" className="prompt-builder-tile-check">
            <Icon.Check size={13} />
          </span>
        ) : null}
      </button>
      {selected ? (
        <PinToggle
          className="prompt-builder-tile-pin"
          label={pinLabel}
          onToggle={onTogglePin}
          pinned={pinned}
          title={pinned ? `${option.title} in ${categoryTitle} is pinned: Roulette keeps it` : `${pinLabel} so Roulette keeps it`}
        />
      ) : null}
    </div>
  );
}

// A subheading inside a category's tile grid wherever the options' display group changes (SW-7480:
// outfit types, Indoor and Outdoor settings). It spans the whole grid row; categories without
// groups render none.
function OptionGroupHeading({ group, previous }) {
  if (!group || group === previous) return null;
  return <h4 className="prompt-builder-option-group">{group}</h4>;
}

// One category's heading and tiles, in the build's variant. A variant category the variant does not
// offer at all (facial hair for Woman) says so instead of showing an empty group.
function CategorySection({ category, idPrefix, build, conflictedIds, variantTitle, onToggle, onTogglePin, onSetState }) {
  const headingId = `${idPrefix}-${category.id}`;
  const modeId = `${idPrefix}-mode-${category.id}`;
  return (
    <section className="prompt-builder-category">
      <div className="prompt-builder-category-head">
        <h3 id={headingId}>{category.title}</h3>
        <span className="prompt-builder-category-mode" id={modeId}>
          {category.selection === "multiple" ? "Pick any" : "Pick one"}
        </span>
        <CategoryStateControl
          categoryTitle={category.title}
          edited={isStepEdited(build, category.stepId)}
          onChange={(state) => onSetState(category.id, state)}
          state={categoryState(build, category.id)}
        />
      </div>
      {category.options.length ? (
        <div aria-describedby={modeId} aria-labelledby={headingId} className="prompt-builder-tiles" role="group">
          {category.options.map((option, index) => (
            <React.Fragment key={option.id}>
              <OptionGroupHeading group={option.group} previous={category.options[index - 1]?.group} />
              <OptionTile
                categoryTitle={category.title}
                conflicted={conflictedIds.has(option.id)}
                onToggle={() => onToggle(category.id, option.id)}
                onTogglePin={() => onTogglePin(category.id, option.id)}
                option={option}
                pinned={isOptionPinned(build, category.id, option.id)}
                selected={isOptionSelected(build, category.id, option.id)}
              />
            </React.Fragment>
          ))}
        </div>
      ) : (
        <p className="prompt-builder-category-empty">Not offered for {variantTitle}.</p>
      )}
    </section>
  );
}

// Man / Woman / Person (E7). A group of toggle buttons rather than radios: a switch can drop picks,
// so it happens only on a deliberate click, Enter or Space, never as a side effect of arrow keys
// moving focus. `aria-pressed` exposes which variant is on; the visible label names the group.
function VariantSwitcher({ variant, onChange }) {
  return (
    <div aria-labelledby="prompt-builder-variant-label" className="prompt-builder-variants" role="group">
      <span className="prompt-builder-variants-label" id="prompt-builder-variant-label">Subject variant</span>
      {SUBJECT_VARIANTS.map((item) => (
        <button
          aria-pressed={item === variant}
          className={item === variant ? "prompt-builder-variant active" : "prompt-builder-variant"}
          key={item}
          onClick={() => onChange(item)}
          type="button"
        >
          {SUBJECT_VARIANT_TITLES[item]}
        </button>
      ))}
    </div>
  );
}

function SearchBox({ query, onChange }) {
  const inputRef = useRef(null);
  const clear = () => {
    onChange("");
    inputRef.current?.focus();
  };
  return (
    <div className="prompt-builder-search" role="search">
      <Icon.Search size={14} />
      <input
        aria-label="Search options in every step"
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          // Esc clears a search first; with nothing typed it reaches the builder and exits.
          if (event.key === "Escape" && query) {
            event.preventDefault();
            event.stopPropagation();
            clear();
          }
        }}
        placeholder="Search all steps"
        ref={inputRef}
        type="search"
        value={query}
      />
      {query ? (
        <button aria-label="Clear search" className="prompt-builder-search-clear" onClick={clear} type="button">
          <Icon.Close size={13} />
        </button>
      ) : null}
    </div>
  );
}

function StepTabs({ steps, activeStepId, filledStepIds, panelShown, onSelect }) {
  const tabRefs = useRef(new Map());
  const onKeyDown = (event) => {
    const index = steps.findIndex((step) => step.id === activeStepId);
    let next = -1;
    if (event.key === "ArrowRight") next = (index + 1) % steps.length;
    else if (event.key === "ArrowLeft") next = (index - 1 + steps.length) % steps.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = steps.length - 1;
    if (next < 0) return;
    event.preventDefault();
    onSelect(steps[next].id);
    tabRefs.current.get(steps[next].id)?.focus();
  };
  return (
    <div aria-label="Prompt Builder steps" className="prompt-builder-steps" onKeyDown={onKeyDown} role="tablist">
      {steps.map((step, index) => {
        const active = step.id === activeStepId;
        return (
          <button
            aria-controls={panelShown ? "prompt-builder-step-panel" : undefined}
            aria-selected={active}
            className={active ? "prompt-builder-step active" : "prompt-builder-step"}
            id={`prompt-builder-tab-${step.id}`}
            key={step.id}
            onClick={() => onSelect(step.id)}
            ref={(node) => {
              if (node) tabRefs.current.set(step.id, node);
              else tabRefs.current.delete(step.id);
            }}
            role="tab"
            tabIndex={active ? 0 : -1}
            type="button"
          >
            <span aria-hidden="true" className="prompt-builder-step-index">{index + 1}</span>
            {step.title}
            {filledStepIds.has(step.id) ? <span aria-hidden="true" className="prompt-builder-step-dot" /> : null}
          </button>
        );
      })}
    </div>
  );
}

// `rng` (optional) is the random source Roulette rolls with; tests pass a seeded one. Without it the
// builder seeds its own once.
export function PromptBuilderScreen({ launch, onClose, catalog = PROMPT_BUILDER_CATALOG, rng }) {
  const session = usePromptBuilderSession(launch, catalog);
  const [build, dispatch] = useReducer(
    (state, action) => reducePromptBuild(state, action, catalog),
    session.initialBuild,
  );
  useStorePromptBuilderSession(session, build);
  const [buildNotice, setBuildNotice] = useState(session.notice);
  const [activeStepId, setActiveStepId] = useState(catalog.steps[0]?.id ?? null);
  const [copyStatus, setCopyStatus] = useState("");
  const [query, setQuery] = useState("");
  const [variantNotice, setVariantNotice] = useState(null);
  const [rollHistory, setRollHistory] = useState(emptyRollHistory);
  const [rollStatus, setRollStatus] = useState("");
  const rngRef = useRef(null);
  const randomSource = () => (rngRef.current ??= rng ?? createRng(randomSeed()));
  // The one build-to-prompt function: Replace, Append, Copy and every Batch Roulette entry use it.
  const formatOf = (target) => formatPrompt(target, catalog, launch?.model ?? null);
  const output = formatOf(build);
  const assembled = output.prompt;
  const [batchShown, setBatchShown] = useState(false);
  const batch = useBatchRoulette({ build, catalog, randomSource, formatOf });
  const cancelBatch = batch.cancel;
  const hasWork = hasUnreturnedWork(build);
  // An unreturned Batch Roulette list is unsaved work too (E4), alongside the session's changes.
  const dirty = (hasWork && session.isModified(build)) || batch.entries.length > 0;
  const dirtyRef = useRef(dirty);
  dirtyRef.current = dirty;
  const confirmingRef = useRef(false);
  const copyButtonRef = useRef(null);
  // True while Replace/Append hands the prompt over: a return may itself navigate (the
  // main-navigation entry opens its target studio), and that move must not ask about the very
  // build being returned.
  const returningRef = useRef(false);
  const toolbarRef = useRef(null);
  const mountedRef = useRef(false);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Search (E12) runs on a deferred copy of the query, memoized per catalog, variant and query, so
  // typing in a step's text box never re-runs it and a fast typist is not blocked by large result
  // renders. At most SEARCH_RESULT_LIMIT tiles render; the status line says how many matched.
  const deferredQuery = useDeferredValue(query);
  const searching = searchTerms(deferredQuery).length > 0;
  const search = useMemo(
    () => searchCatalog(catalog, build.variant, deferredQuery, SEARCH_RESULT_LIMIT),
    [catalog, build.variant, deferredQuery],
  );
  const shownCount = Math.min(search.total, SEARCH_RESULT_LIMIT);
  let searchStatus = "";
  if (searching && !search.total) searchStatus = `No options match "${deferredQuery.trim()}".`;
  else if (searching && search.total > shownCount) {
    searchStatus = `Showing ${shownCount} of ${search.total} matching options. Refine your search to see the rest.`;
  } else if (searching) searchStatus = `${search.total} ${search.total === 1 ? "option matches" : "options match"}`;

  // App navigation while the builder is open (it closes the builder) goes through the same
  // page-exit guard every other page uses.
  // A confirmed discard also puts the stored session back (SW-7477) once the builder closes, so the
  // picks really are gone; a later guard that refuses the navigation leaves the builder and its
  // session as they were.
  usePageLeaveGuard(() => returningRef.current || !dirtyRef.current || appConfirm(DISCARD_PROMPT_BUILD_CONFIRM).then((discard) => {
    session.confirmDiscard(discard);
    // A discarded Batch Roulette list must not still be generated by a Generate waiting on its save.
    if (discard) batch.cancel();
    return discard;
  }));

  // Exit and Esc ask only about the builder's own work. They do not run the page-exit guards:
  // leaving the builder keeps the user in the studio that opened it.
  const requestExit = useCallback(async () => {
    if (confirmingRef.current) return;
    if (!dirtyRef.current) {
      onClose();
      return;
    }
    confirmingRef.current = true;
    const discard = await appConfirm(DISCARD_PROMPT_BUILD_CONFIRM);
    confirmingRef.current = false;
    if (!discard) return;
    session.confirmDiscard(true);
    cancelBatch();
    onClose();
  }, [cancelBatch, onClose, session]);

  // `onReturn` may answer false (or a promise of false) when the prompt could not be delivered —
  // the main-navigation entry's move to its studio was refused by the page being left — and the
  // builder then stays open with the build intact.
  const deliver = async (result) => {
    if (returningRef.current) return;
    returningRef.current = true;
    // A returned build is kept as the session, even after an earlier discard whose navigation
    // another page refused.
    session.confirmDiscard(false);
    try {
      const delivered = await launch?.onReturn?.(result);
      // A return that waited (the main-navigation entry's page-exit question) closes only this
      // builder: once it has closed, `onClose` would close whatever the app opened next.
      if (delivered !== false && mountedRef.current) onClose();
    } finally {
      returningRef.current = false;
    }
  };
  const finish = (mode) => (assembled
    ? deliver({ prompt: assembled, negative: output.negative, format: output.format, mode })
    : undefined);

  const copy = async () => {
    const ok = await writeClipboardText(assembled);
    // The clipboard fallback (WebKitGTK) focuses a temporary textarea outside this dialog and then
    // removes it, which would strand focus on <body> where Esc no longer reaches the builder.
    copyButtonRef.current?.focus();
    setCopyStatus(ok ? "Copied" : "Copy failed");
  };

  // Subject variant (E7): switching keeps the picks the new variant offers and lists the dropped
  // ones in a dismissible notice. The list accumulates across consecutive switches until the user
  // dismisses it, so a later switch that drops nothing never hides an earlier loss.
  const changeVariant = (variant) => {
    if (variant === build.variant) return;
    const { dropped } = switchVariant(build, catalog, variant);
    dispatch({ type: "setVariant", variant });
    setVariantNotice((current) => {
      if (!current && !dropped.length) return null;
      const items = [...(current?.dropped ?? [])];
      for (const item of dropped) {
        if (!items.some((kept) => kept.categoryId === item.categoryId && kept.optionId === item.optionId)) {
          items.push({ ...item, missingIn: variant });
        }
      }
      return { variant, dropped: items };
    });
  };
  // The dismiss button goes away with the notice; keep focus inside the builder so Esc still works.
  const dismissVariantNotice = () => {
    setVariantNotice(null);
    toolbarRef.current?.querySelector('button[aria-pressed="true"]')?.focus();
  };
  const toggle = (categoryId, optionId) => dispatch({ type: "toggle", categoryId, optionId });
  const togglePin = (categoryId, optionId) => dispatch({ type: "toggleOptionPin", categoryId, optionId });
  const setState = (categoryId, state) => dispatch({ type: "setCategoryState", categoryId, state });

  // Roulette (E14/E15): roll outside the reducer (the random source is stateful) and record it.
  const roll = () => {
    const result = rollBuildDetailed(build, catalog, randomSource());
    const history = recordRoll(rollHistory, build, result.build);
    dispatch({ type: "replace", build: result.build });
    setRollHistory(history);
    const variantChanged = result.build.variant !== build.variant;
    setRollStatus(describeRoll({
      roll: historyPosition(history).roll,
      rolledPicks: result.rolledPicks,
      unfilled: result.unfilled,
      variantTitle: variantChanged ? SUBJECT_VARIANT_TITLES[result.build.variant] : null,
    }));
  };
  // Back and Forward (E16) restore a recorded roll's picks; pins, states and edits stay as they are.
  // Hand picks made since the last roll or restore are recorded first, so moving never loses them.
  const moveRoll = (step) => {
    const moved = navigateHistory(rollHistory, build, catalog, step);
    if (!moved) return;
    dispatch({ type: "replace", build: moved.build });
    setRollHistory(moved.history);
    setRollStatus(describeShownRoll(historyPosition(moved.history), moved.dropped));
  };
  // An edited step counts as pinned (E15); unpinning it discards the typed text, so ask first.
  const toggleStepPin = async (step) => {
    const pinned = isStepPinned(build, catalog, step.id);
    if (pinned && isStepEdited(build, step.id) && !(await appConfirm(UNPIN_EDITED_STEP_CONFIRM))) return;
    dispatch({ type: "setStepPinned", stepId: step.id, pinned: !pinned });
  };
  const showStep = (stepId) => {
    setQuery("");
    setActiveStepId(stepId);
  };
  // Saved builds (E20). A saved build is safe, so it is the new reference for unsaved work; a loaded
  // build starts a fresh roll history, because history restores picks onto the current pins.
  const buildSaved = (entry, saved) => {
    session.markBaseline(saved);
    setBuildNotice({ message: `Saved "${entry.name}".`, dropped: [] });
  };
  const loadBuild = ({ entry, restored }) => {
    session.markBaseline(restored.build);
    dispatch({ type: "replace", build: restored.build });
    setRollHistory(emptyRollHistory());
    setRollStatus("");
    setVariantNotice(null);
    setBuildNotice(loadedBuildNotice(entry, restored, catalog));
  };

  const view = catalogView(catalog, build.variant);
  const variantTitle = SUBJECT_VARIANT_TITLES[build.variant];
  const activeStep = view.stepById.get(activeStepId) ?? view.steps[0];
  const filledStepIds = new Set(catalog.steps.filter((step) => stepText(build, catalog, step.id).trim()).map((step) => step.id));
  const conflicts = activeConflicts(build, catalog);
  const conflictedIds = new Set(conflicts.flatMap((conflict) => [conflict.option, ...conflict.others].map((pick) => pick.optionId)));
  const categoryProps = { build, conflictedIds, variantTitle, onToggle: toggle, onTogglePin: togglePin, onSetState: setState };
  const variantPinned = isVariantPinned(build);
  const target = [launch?.studioLabel, launch?.model?.name].filter(Boolean).join(" · ");

  return (
    <Modal className="prompt-builder" help="prompt-builder" labelledBy="prompt-builder-title" onClose={requestExit}>
      <header className="prompt-builder-header">
        <div className="prompt-builder-heading">
          <h2 id="prompt-builder-title">Prompt Builder</h2>
          {target ? <p>For {target}</p> : null}
        </div>
        <span aria-hidden="true" className="prompt-builder-spacer" />
        <SavedBuildsControls build={build} catalog={catalog} onLoad={loadBuild} onSaved={buildSaved} />
        <button
          className="secondary-action"
          disabled={!assembled}
          onClick={() => finish(PROMPT_BUILDER_APPEND)}
          type="button"
        >
          Append to prompt
        </button>
        <button
          className="primary-action"
          disabled={!assembled}
          onClick={() => finish(PROMPT_BUILDER_REPLACE)}
          type="button"
        >
          Replace prompt
        </button>
        <button className="secondary-action prompt-builder-exit" onClick={requestExit} type="button">
          <Icon.Close size={15} /> Exit
        </button>
      </header>

      <div className="prompt-builder-body">
        <div className="prompt-builder-main">
          <div className="prompt-builder-toolbar" ref={toolbarRef}>
            <VariantSwitcher onChange={changeVariant} variant={build.variant} />
            <PinToggle
              className="prompt-builder-variant-pin"
              label="Pin subject variant"
              onToggle={() => dispatch({ type: "setVariantPinned", pinned: !variantPinned })}
              pinned={variantPinned}
              title={variantPinned ? `Subject variant pinned: Roulette keeps ${variantTitle}` : "Pin subject variant so Roulette keeps it"}
            />
            <SearchBox onChange={setQuery} query={query} />
            <RouletteBar
              canBack={canGoBack(rollHistory, build)}
              canForward={canGoForward(rollHistory)}
              onBack={() => moveRoll(-1)}
              onForward={() => moveRoll(1)}
              onRoll={roll}
              position={historyPosition(rollHistory)}
              status={rollStatus}
            />
            <button
              aria-controls={batchShown ? "prompt-builder-batch" : undefined}
              aria-expanded={batchShown}
              className="secondary-action"
              onClick={() => setBatchShown((shown) => !shown)}
              type="button"
            >
              Batch Roulette
            </button>
          </div>
          {batchShown ? (
            <BatchRoulettePanel
              id="prompt-builder-batch"
              launch={launch}
              onGenerate={() => batch.generate(deliver, { save: launch?.batchList !== false })}
              state={batch}
            />
          ) : null}
          <StepTabs
            activeStepId={activeStep?.id}
            filledStepIds={filledStepIds}
            onSelect={showStep}
            panelShown={!searching}
            steps={view.steps}
          />
          {catalog.problems.length ? (
            <p className="prompt-builder-problems" role="alert">
              Some catalog entries could not be loaded: {catalog.problems.join(" ")}
            </p>
          ) : null}
          <div className="prompt-builder-live" role="status">
            {variantNotice ? (
              <div className="prompt-builder-notice">
                <div>
                  <p>
                    Switched to {SUBJECT_VARIANT_TITLES[variantNotice.variant]}. Variant switches removed{" "}
                    {variantNotice.dropped.length === 1 ? "this pick" : `these ${variantNotice.dropped.length} picks`}:
                  </p>
                  <ul>
                    {variantNotice.dropped.map((item) => (
                      <li key={`${item.categoryId}:${item.optionId}`}>
                        {item.categoryTitle}: {item.title} (not offered for {SUBJECT_VARIANT_TITLES[item.missingIn]})
                      </li>
                    ))}
                  </ul>
                </div>
                <button
                  aria-label="Dismiss notice"
                  className="prompt-builder-notice-dismiss"
                  onClick={dismissVariantNotice}
                  type="button"
                >
                  <Icon.Close size={13} />
                </button>
              </div>
            ) : null}
          </div>
          <div className="prompt-builder-live" role="status">
            <BuildNotice
              notice={buildNotice}
              onDismiss={() => {
                setBuildNotice(null);
                toolbarRef.current?.querySelector('button[aria-pressed="true"]')?.focus();
              }}
            />
          </div>
          <div className="prompt-builder-live prompt-builder-conflicts" id={CONFLICTS_ID} role="status">
            {conflicts.map((conflict) => (
              <p className="prompt-builder-conflict" key={JSON.stringify(conflict.exclusion)}>
                <Icon.Warning size={14} /> {describeConflict(conflict, catalog, build.variant)}
              </p>
            ))}
          </div>
          <p className="prompt-builder-live prompt-builder-result-count" role="status">
            {searchStatus}
          </p>
          {searching ? (
            <div aria-label="Search results" className="prompt-builder-step-panel prompt-builder-results" role="region">
              {search.groups.map(({ step, categories }) => (
                <section aria-labelledby={`prompt-builder-result-step-${step.id}`} className="prompt-builder-result-step" key={step.id}>
                  <h3 className="prompt-builder-result-step-title" id={`prompt-builder-result-step-${step.id}`}>{step.title}</h3>
                  {categories.map(({ category, options }) => (
                    <CategorySection
                      {...categoryProps}
                      category={{ ...category, options }}
                      idPrefix="prompt-builder-result-category"
                      key={category.id}
                    />
                  ))}
                </section>
              ))}
            </div>
          ) : activeStep ? (
            <div
              aria-labelledby={`prompt-builder-tab-${activeStep.id}`}
              className="prompt-builder-step-panel"
              id="prompt-builder-step-panel"
              role="tabpanel"
            >
              {activeStep.categories.map((category) => (
                <CategorySection {...categoryProps} category={category} idPrefix="prompt-builder-category" key={category.id} />
              ))}
            </div>
          ) : null}
        </div>

        <aside aria-label="Prompt text" className="prompt-builder-side">
          <div className="prompt-builder-side-head">
            <h3>Prompt</h3>
            <span aria-live="polite" className="prompt-builder-filled">
              {filledStepCount(build, catalog)} of {catalog.steps.length} steps filled
            </span>
          </div>
          <div className="prompt-builder-step-texts">
            {catalog.steps.map((step) => {
              const text = stepText(build, catalog, step.id);
              const edited = isStepEdited(build, step.id);
              const hasPicks = step.categories.some((category) => build.selections[category.id]);
              return (
                <div className="prompt-builder-step-text" key={step.id}>
                  <div className="prompt-builder-step-text-head">
                    <label htmlFor={`prompt-builder-text-${step.id}`}>{step.title}</label>
                    {edited ? <span className="prompt-builder-edited">Edited</span> : null}
                    <PinToggle
                      label={`Pin ${step.title} step`}
                      onToggle={() => toggleStepPin(step)}
                      pinned={isStepPinned(build, catalog, step.id)}
                      title={edited ? `${step.title} is edited, so Roulette keeps it as typed` : `Pin every category in ${step.title}`}
                    />
                    <button
                      aria-label={`Clear ${step.title}`}
                      className="prompt-builder-clear"
                      disabled={!hasPicks && !edited}
                      onClick={() => dispatch({ type: "clearStep", stepId: step.id })}
                      type="button"
                    >
                      Clear
                    </button>
                  </div>
                  <textarea
                    id={`prompt-builder-text-${step.id}`}
                    onChange={(event) => dispatch({ type: "edit", stepId: step.id, text: event.target.value })}
                    placeholder="Pick tiles or type here"
                    rows={2}
                    value={text}
                  />
                </div>
              );
            })}
            <PromptOutput modelName={launch?.model?.name} output={output} />
          </div>
          <div className="prompt-builder-side-actions">
            <button className="secondary-action" disabled={!hasWork} onClick={() => dispatch({ type: "clearAll" })} type="button">
              Clear all
            </button>
            <button className="secondary-action" disabled={!assembled} onClick={copy} ref={copyButtonRef} type="button">
              <Icon.Duplicate size={14} /> Copy
            </button>
            <span className="prompt-builder-copy-status" role="status">{copyStatus}</span>
          </div>
        </aside>
      </div>
    </Modal>
  );
}
