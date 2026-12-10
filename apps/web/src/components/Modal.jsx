import React, { useContext, useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import { HelpActionsContext } from "../help/helpActions.js";
import { Icon } from "./Icons.jsx";

const FOCUSABLE_SELECTOR = [
  "a[href]",
  "button:not([disabled])",
  "input:not([disabled])",
  "select:not([disabled])",
  "textarea:not([disabled])",
  '[contenteditable="true"]',
  '[tabindex]:not([tabindex="-1"])',
].join(",");

function focusableChildren(dialog) {
  return [...dialog.querySelectorAll(FOCUSABLE_SELECTOR)].filter(
    (element) =>
      !element.hidden && element.getAttribute("aria-hidden") !== "true",
  );
}

export function useDialogFocus(dialogRef, onClose) {
  useEffect(() => {
    const previousFocus = document.activeElement;
    dialogRef.current?.focus({ preventScroll: true });
    return () => {
      if (
        previousFocus?.isConnected &&
        typeof previousFocus.focus === "function"
      ) {
        previousFocus.focus();
      }
    };
  }, [dialogRef]);

  const onKeyDown = (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      onClose();
      return;
    }
    if (event.key === "Tab") {
      const dialog = dialogRef.current;
      if (!dialog) return;
      const focusable = focusableChildren(dialog);
      if (focusable.length === 0) {
        event.preventDefault();
        dialog.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      const focusIsOnContainer = document.activeElement === dialog;
      if (
        event.shiftKey &&
        (document.activeElement === first ||
          focusIsOnContainer ||
          !dialog.contains(document.activeElement))
      ) {
        event.preventDefault();
        last.focus();
      } else if (
        !event.shiftKey &&
        (document.activeElement === last ||
          focusIsOnContainer ||
          !dialog.contains(document.activeElement))
      ) {
        event.preventDefault();
        first.focus();
      }
    }
  };

  // When the focused control inside the dialog disables or removes itself (a Clear button that
  // clears its own step, a list entry's Remove), focus falls back to <body>, outside the dialog, and
  // its onKeyDown no longer hears Escape or Tab. Escape then did nothing and Tab walked into the
  // page behind the modal (SW-7483). Only while focus is on <body>, the topmost open dialog handles
  // the key as if focus were inside it.
  const latestOnKeyDown = useRef(onKeyDown);
  latestOnKeyDown.current = onKeyDown;
  useEffect(() => {
    const onDocumentKeyDown = (event) => {
      const dialog = dialogRef.current;
      if (!dialog || event.defaultPrevented) return;
      if (document.activeElement && document.activeElement !== document.body) return;
      const open = document.querySelectorAll('[aria-modal="true"]');
      if (open[open.length - 1] !== dialog) return;
      latestOnKeyDown.current(event);
    };
    document.addEventListener("keydown", onDocumentKeyDown);
    return () => document.removeEventListener("keydown", onDocumentKeyDown);
  }, [dialogRef]);

  return onKeyDown;
}

// Shared modal primitive: a backdrop that closes on outside mousedown, a
// role="dialog" container that closes on Escape, and focus moved into the
// dialog on mount. Extracted so every overlay behaves consistently for
// keyboard and pointer users.
//
// The overlay is portaled to `document.body` rather than rendered inline at the
// call site. A `position: fixed` backdrop only anchors to the viewport when no
// ancestor establishes a containing block; any ancestor with `transform`,
// `filter`, `backdrop-filter`, `contain`, `will-change`, or `perspective` traps
// it inside that ancestor's box, so an inline modal ends up "contained in the
// parent" instead of covering the screen. Portaling to `body` makes the backdrop
// a direct child of `body`, immune to any such ancestor. React portals preserve
// synthetic event bubbling, so the Escape / backdrop-click / focus handlers
// below keep working exactly as before.
//
// The backdrop covers the top bar, so a dialog carries its own help button (SW-7502), last in the
// Tab order and fixed at the window's top right. Like the top-bar icon it opens Help with no
// target, so the sub-views the page reported, the open dialog included, pick the section. Help
// replaces the page, which unmounts it and its dialog. `help={false}` leaves it out: confirmations and required choices,
// and dialogs Help itself shows or that stay up across pages. Outside a shell there is none.
// `help="<topic>#<anchor>"` opens that section instead (SW-7505), for an App-level dialog that can
// sit over any page, so no page can report it as a sub-view (the model library prompts).
export function Modal({ children, onClose, className, describedBy, labelledBy, label, help = true }) {
  const dialogRef = useRef(null);
  const helpActions = useContext(HelpActionsContext);

  const onKeyDown = useDialogFocus(dialogRef, onClose);

  const overlay = (
    <div
      className="modal-backdrop"
      onMouseDown={(event) => event.target === event.currentTarget && onClose()}
    >
      <div
        aria-label={label}
        aria-describedby={describedBy}
        aria-labelledby={labelledBy}
        aria-modal="true"
        className={className}
        onKeyDown={onKeyDown}
        onMouseDown={(event) => event.stopPropagation()}
        ref={dialogRef}
        role="dialog"
        tabIndex={-1}
      >
        {children}
        {help && helpActions ? (
          // Outside any <form>, so no `type`; styled by `.modal-help` alone to keep the initial bundle small.
          <button aria-label="Help for this dialog" className="modal-help" onClick={() => (help.split ? helpActions.open({ topic: help.split("#")[0], anchor: help.split("#")[1] ?? null }) : helpActions.open())}>
            <Icon.Help />
          </button>
        ) : null}
      </div>
    </div>
  );

  // Guard for non-DOM environments; in the browser and jsdom `document.body`
  // always exists by render time.
  if (typeof document === "undefined") return overlay;
  return createPortal(overlay, document.body);
}
