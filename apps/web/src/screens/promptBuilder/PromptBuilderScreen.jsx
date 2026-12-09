import React, { useCallback, useReducer, useRef, useState } from "react";
import { appConfirm } from "../../appConfirm.jsx";
import { writeClipboardText } from "../../clipboard.js";
import { Icon } from "../../components/Icons.jsx";
import { Modal } from "../../components/Modal.jsx";
import { usePageLeaveGuard } from "../../hooks/usePageLeaveGuard.js";
import {
  assemblePrompt,
  emptyBuild,
  filledStepCount,
  hasUnreturnedWork,
  isOptionSelected,
  isStepEdited,
  reducePromptBuild,
  stepText,
} from "./buildState.js";
import { PROMPT_BUILDER_CATALOG } from "./catalog.js";
import { PROMPT_BUILDER_APPEND, PROMPT_BUILDER_REPLACE } from "./returnPrompt.js";
import "./PromptBuilder.css";

// Prompt Builder (SW-7472, feature SW-F401). A full-window view over the whole app — sidebar and
// header included — opened from a studio's prompt box. The user picks picture tiles step by step,
// can edit each step's text by hand, and sends the assembled prompt back with Replace prompt or
// Append to prompt. Exit (or Esc) with unreturned picks asks before discarding them.
//
// `launch` is the App-level launch object: `{ studioLabel, modelLabel, onReturn({ prompt, mode }) }`.
// The studio that opened the builder stays mounted underneath, so `onReturn` writes straight into
// its prompt state and leaves every other setting untouched.

export const DISCARD_PROMPT_BUILD_CONFIRM = Object.freeze({
  title: "Discard this prompt build?",
  message: "Your picks and edits have not been sent to the studio. Leaving now discards them.",
  confirmLabel: "Discard",
  cancelLabel: "Keep building",
  tone: "danger",
});

function OptionTile({ option, selected, onToggle }) {
  const [imageFailed, setImageFailed] = useState(false);
  const showImage = Boolean(option.image) && !imageFailed;
  return (
    <button
      aria-pressed={selected}
      className={`prompt-builder-tile${showImage ? "" : " text-only"}${selected ? " selected" : ""}`}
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
  );
}

function StepTabs({ steps, activeStepId, filledStepIds, onSelect }) {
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
            aria-controls="prompt-builder-step-panel"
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

export function PromptBuilderScreen({ launch, onClose, catalog = PROMPT_BUILDER_CATALOG }) {
  const [build, dispatch] = useReducer(
    (state, action) => reducePromptBuild(state, action, catalog),
    undefined,
    emptyBuild,
  );
  const [activeStepId, setActiveStepId] = useState(catalog.steps[0]?.id ?? null);
  const [copyStatus, setCopyStatus] = useState("");
  const assembled = assemblePrompt(build, catalog);
  const dirty = hasUnreturnedWork(build);
  const dirtyRef = useRef(dirty);
  dirtyRef.current = dirty;
  const confirmingRef = useRef(false);
  const copyButtonRef = useRef(null);
  // True while Replace/Append hands the prompt over: a return may itself navigate (the
  // main-navigation entry opens its target studio), and that move must not ask about the very
  // build being returned.
  const returningRef = useRef(false);

  // App navigation while the builder is open (it closes the builder) goes through the same
  // page-exit guard every other page uses.
  usePageLeaveGuard(() => returningRef.current || !dirtyRef.current || appConfirm(DISCARD_PROMPT_BUILD_CONFIRM));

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
    if (discard) onClose();
  }, [onClose]);

  // `onReturn` may answer false (or a promise of false) when the prompt could not be delivered —
  // the main-navigation entry's move to its studio was refused by the page being left — and the
  // builder then stays open with the build intact.
  const finish = async (mode) => {
    if (!assembled || returningRef.current) return;
    returningRef.current = true;
    try {
      const delivered = await launch?.onReturn?.({ prompt: assembled, mode });
      if (delivered !== false) onClose();
    } finally {
      returningRef.current = false;
    }
  };

  const copy = async () => {
    const ok = await writeClipboardText(assembled);
    // The clipboard fallback (WebKitGTK) focuses a temporary textarea outside this dialog and then
    // removes it, which would strand focus on <body> where Esc no longer reaches the builder.
    copyButtonRef.current?.focus();
    setCopyStatus(ok ? "Copied" : "Copy failed");
  };

  const activeStep = catalog.stepById.get(activeStepId) ?? catalog.steps[0];
  const filledStepIds = new Set(catalog.steps.filter((step) => stepText(build, catalog, step.id).trim()).map((step) => step.id));
  const target = [launch?.studioLabel, launch?.modelLabel].filter(Boolean).join(" · ");

  return (
    <Modal className="prompt-builder" labelledBy="prompt-builder-title" onClose={requestExit}>
      <header className="prompt-builder-header">
        <div className="prompt-builder-heading">
          <h2 id="prompt-builder-title">Prompt Builder</h2>
          {target ? <p>For {target}</p> : null}
        </div>
        <span aria-hidden="true" className="prompt-builder-spacer" />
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
          <StepTabs
            activeStepId={activeStep?.id}
            filledStepIds={filledStepIds}
            onSelect={setActiveStepId}
            steps={catalog.steps}
          />
          {catalog.problems.length ? (
            <p className="prompt-builder-problems" role="alert">
              Some catalog entries could not be loaded: {catalog.problems.join(" ")}
            </p>
          ) : null}
          {activeStep ? (
            <div
              aria-labelledby={`prompt-builder-tab-${activeStep.id}`}
              className="prompt-builder-step-panel"
              id="prompt-builder-step-panel"
              role="tabpanel"
            >
              {activeStep.categories.map((category) => (
                <section className="prompt-builder-category" key={category.id}>
                  <div className="prompt-builder-category-head">
                    <h3 id={`prompt-builder-category-${category.id}`}>{category.title}</h3>
                    <span className="prompt-builder-category-mode" id={`prompt-builder-category-mode-${category.id}`}>
                      {category.selection === "multiple" ? "Pick any" : "Pick one"}
                    </span>
                  </div>
                  <div
                    aria-describedby={`prompt-builder-category-mode-${category.id}`}
                    aria-labelledby={`prompt-builder-category-${category.id}`}
                    className="prompt-builder-tiles"
                    role="group"
                  >
                    {category.options.map((option) => (
                      <OptionTile
                        key={option.id}
                        onToggle={() => dispatch({ type: "toggle", categoryId: category.id, optionId: option.id })}
                        option={option}
                        selected={isOptionSelected(build, category.id, option.id)}
                      />
                    ))}
                  </div>
                </section>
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
          </div>
          <div className="prompt-builder-side-actions">
            <button className="secondary-action" disabled={!dirty} onClick={() => dispatch({ type: "clearAll" })} type="button">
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
