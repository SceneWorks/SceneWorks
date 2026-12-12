import React, { useEffect, useRef, useState } from "react";
import { useDismissOnOutsideOrEscape } from "../hooks/useDismissOnOutsideOrEscape.js";
import { Icon } from "./Icons.jsx";
import "./OverflowMenu.css";

// A row's secondary actions behind one quiet button, so the row keeps only the actions people use
// most. `items`: [{ label, onSelect, id?, disabled?, danger?, title?, checked?, href?, download? }];
// falsy items are dropped. A boolean `checked` makes the item an on/off menuitemcheckbox; an `href`
// renders it as a link (a download, say). `name` says what the menu acts on ("More actions for Ada")
// and is required when `label` is not plain text. `className` adds to the trigger's classes and
// `chevron={false}` drops the ▾ for an icon-only trigger. Arrow keys move through the items and Escape
// closes the menu without closing a dialog around it.
export function OverflowMenu({
  items, label = "More", name, disabled = false, align = "end", className = "", chevron = true, title,
}) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef(null);
  const buttonRef = useRef(null);
  const menuRef = useRef(null);
  useDismissOnOutsideOrEscape(rootRef, open, setOpen);
  const menuItems = () => [...(menuRef.current?.querySelectorAll('[role^="menuitem"]:not(:disabled)') ?? [])];
  useEffect(() => {
    if (!open) return;
    menuRef.current?.scrollIntoView?.({ block: "nearest" });
    menuItems()[0]?.focus({ preventScroll: true });
  }, [open]);

  function onKeyDown(event) {
    if (!open) return;
    if (event.key === "Escape") {
      event.stopPropagation();
      setOpen(false);
      buttonRef.current?.focus();
      return;
    }
    if (event.key === "Tab") {
      setOpen(false);
      return;
    }
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const list = menuItems();
    const at = list.indexOf(document.activeElement);
    list[(at + step + list.length) % list.length]?.focus();
  }

  return (
    <span className="overflow-menu" data-align={align} onKeyDown={onKeyDown} ref={rootRef}>
      <button
        aria-expanded={open}
        aria-haspopup="menu"
        aria-label={name}
        className={["secondary-action overflow-menu-button", className].filter(Boolean).join(" ")}
        disabled={disabled}
        onClick={() => setOpen((current) => !current)}
        ref={buttonRef}
        title={title}
        type="button"
      >
        {label}
        {chevron ? <Icon.ChevDown size={14} /> : null}
      </button>
      {open ? (
        <div aria-label={name ?? label} className="overflow-menu-list" ref={menuRef} role="menu">
          {items.filter(Boolean).map((item) => {
            const checkable = typeof item.checked === "boolean";
            const props = {
              "aria-checked": checkable ? item.checked : undefined,
              className: item.danger ? "overflow-menu-item danger" : "overflow-menu-item",
              onClick: () => {
                setOpen(false);
                buttonRef.current?.focus();
                item.onSelect?.();
              },
              role: checkable ? "menuitemcheckbox" : "menuitem",
              title: item.title,
            };
            const content = (
              <>
                {item.label}
                {checkable && item.checked ? <Icon.Check className="overflow-menu-check" size={14} /> : null}
              </>
            );
            return item.href ? (
              <a {...props} download={item.download} href={item.href} key={item.id ?? item.label}>
                {content}
              </a>
            ) : (
              <button {...props} disabled={item.disabled} key={item.id ?? item.label} type="button">
                {content}
              </button>
            );
          })}
        </div>
      ) : null}
    </span>
  );
}
