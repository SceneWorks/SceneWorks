import React, { useId } from "react";
import { Icon } from "../../components/Icons.jsx";
import { CATEGORY_OFF, CATEGORY_PINNED, CATEGORY_ROLL, CATEGORY_STATES } from "./buildState.js";

// Prompt Builder Roulette controls (SW-7476, feature SW-F401 E14/E16/E25): the Roulette bar with
// roll history, the pin toggle used for options, steps and the subject variant, and the per-category
// Roll / Pinned / Off control. Every control is a native button: keyboard-reachable, with an
// accessible name that names what it acts on and its state in `aria-pressed`.

export const CATEGORY_STATE_LABELS = Object.freeze({
  [CATEGORY_ROLL]: "Roll",
  [CATEGORY_PINNED]: "Pinned",
  [CATEGORY_OFF]: "Off",
});

function PinIcon({ size = 13 }) {
  return (
    <svg aria-hidden="true" fill="none" height={size} stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" viewBox="0 0 24 24" width={size}>
      <path d="M9 3h6l-1 6 4 4H6l4-4zM12 13v8" />
    </svg>
  );
}

function DiceIcon({ size = 15 }) {
  return (
    <svg aria-hidden="true" fill="none" height={size} stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.7" viewBox="0 0 24 24" width={size}>
      <rect height="16" rx="3" width="16" x="4" y="4" />
      <path d="M9 9h.01M15 9h.01M12 12h.01M9 15h.01M15 15h.01" strokeWidth="2.6" />
    </svg>
  );
}

/**
 * A pin toggle. `label` names what it pins ("Pin Subject step") and stays the same in both states;
 * `aria-pressed` says whether it is pinned.
 */
export function PinToggle({ pinned, label, onToggle, title, className = "" }) {
  return (
    <button
      aria-label={label}
      aria-pressed={pinned}
      className={`prompt-builder-pin${pinned ? " pinned" : ""}${className ? ` ${className}` : ""}`}
      onClick={onToggle}
      title={title ?? label}
      type="button"
    >
      <PinIcon />
    </button>
  );
}

/**
 * Roll / Pinned / Off for one category (E14): three toggle buttons in a group named for the category,
 * exactly one pressed. Each button's name includes the category title, so it reads on its own too.
 */
export function CategoryStateControl({ categoryTitle, state, edited, onChange }) {
  // On an edited step the buttons keep their stored state, but rolls keep the typed text; each
  // button is described by the note so a screen reader hears that too (E25).
  const noteId = useId();
  return (
    <div aria-label={`Roulette for ${categoryTitle}`} className="prompt-builder-category-state" role="group">
      {CATEGORY_STATES.map((item) => (
        <button
          aria-describedby={edited ? noteId : undefined}
          aria-label={`${categoryTitle}: ${CATEGORY_STATE_LABELS[item]}`}
          aria-pressed={item === state}
          className={item === state ? "active" : undefined}
          key={item}
          onClick={() => onChange(item)}
          type="button"
        >
          {CATEGORY_STATE_LABELS[item]}
        </button>
      ))}
      {edited ? <span className="prompt-builder-category-state-note" id={noteId}>Edited step: kept as typed</span> : null}
    </div>
  );
}

function pluralize(count, one, many) {
  return `${count} ${count === 1 ? one : many}`;
}

/** The sentence the Roulette bar announces after a roll. */
export function describeRoll({ roll, rolledPicks, unfilled, variantTitle }) {
  let text = `Roll ${roll}: rolled ${pluralize(rolledPicks, "pick", "picks")}`;
  if (variantTitle) text += `, subject variant ${variantTitle}`;
  if (unfilled.length) {
    text += `; ${pluralize(unfilled.length, "category", "categories")} had no valid option (${unfilled.map((item) => item.categoryTitle).join(", ")})`;
  }
  return `${text}.`;
}

export function describePosition({ roll, rolls }) {
  if (!rolls) return "No rolls yet";
  return roll === null ? "Your picks" : `Roll ${roll} of ${rolls}`;
}

/**
 * The sentence the Roulette bar announces after Back or Forward. `dropped` lists the restored picks
 * left out because the current pinned or edited picks exclude them.
 */
export function describeShownRoll({ roll, rolls }, dropped = []) {
  const shown = roll === null ? "Showing your own picks" : `Showing roll ${roll} of ${rolls}`;
  if (!dropped.length) return `${shown}.`;
  const names = dropped.map((item) => `${item.categoryTitle}: ${item.title}`).join(", ");
  return `${shown}; left out ${pluralize(dropped.length, "pick", "picks")} that your pinned picks exclude (${names}).`;
}

/**
 * The Roulette button with Back and Forward through roll history (E16). Back and Forward use
 * `aria-disabled` rather than `disabled`, so focus stays on them at either end of the history.
 * The status line is always mounted so screen readers announce each roll politely.
 */
export function RouletteBar({ position, canBack, canForward, status, onRoll, onBack, onForward }) {
  return (
    <div aria-label="Roulette" className="prompt-builder-roulette" role="group">
      <button className="secondary-action prompt-builder-roll" onClick={onRoll} type="button">
        <DiceIcon /> Roulette
      </button>
      <button
        aria-disabled={!canBack}
        aria-label="Previous roll"
        className="prompt-builder-roll-nav"
        onClick={canBack ? onBack : undefined}
        title="Previous roll"
        type="button"
      >
        <Icon.ArrowLeft size={14} />
      </button>
      <span className="prompt-builder-roll-position">{describePosition(position)}</span>
      <button
        aria-disabled={!canForward}
        aria-label="Next roll"
        className="prompt-builder-roll-nav"
        onClick={canForward ? onForward : undefined}
        title="Next roll"
        type="button"
      >
        <Icon.ArrowRight size={14} />
      </button>
      <p className="prompt-builder-live prompt-builder-roll-status" role="status">{status}</p>
    </div>
  );
}
