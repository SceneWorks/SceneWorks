import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { Icon } from "../components/Icons.jsx";

// The Help search box (SW-7492, E8), on Help home and above every topic. An ARIA 1.2 combobox
// with a listbox popup: typing lists ranked sections, Up/Down move through them, Enter opens
// the highlighted one (the first when none is), Escape closes the list and then clears the
// box. Choosing a result calls `onChoose(topic, anchor)`; the Help screen moves focus there.
//
// `load()` resolves to the search function `(query) => results` (helpContent.js
// loadHelpSearch). It is called when the box is first focused or typed into (SW-F404); until it
// resolves a typed query shows "Loading search…", and a failed load says so with a retry.

export function HelpSearch({ load, onChoose }) {
  const id = useId();
  const listId = `${id}-results`;
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const [engine, setEngine] = useState({ search: null, error: null });
  const loading = useRef(false);
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  const start = () => {
    if (engine.search || loading.current) return;
    loading.current = true;
    setEngine({ search: null, error: null });
    load().then(
      (search) => mounted.current && setEngine({ search, error: null }),
      (error) => mounted.current && setEngine({ search: null, error }),
    ).finally(() => {
      loading.current = false;
    });
  };
  const results = useMemo(() => (engine.search ? engine.search(query) : []), [engine, query]);
  const typed = query.trim() !== "";
  const ready = engine.search !== null;
  const expanded = open && typed && results.length > 0;
  const optionId = (index) => `${id}-option-${index}`;

  const choose = (result) => {
    setQuery("");
    setOpen(false);
    setActive(-1);
    onChoose(result.topic, result.anchor);
  };

  const onKeyDown = (event) => {
    // An input method is composing (Japanese, Chinese…): its keys, Enter included, are its own.
    if (event.nativeEvent.isComposing || event.keyCode === 229) return;
    const count = results.length;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      if (!typed || !count) return;
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      setOpen(true);
      setActive((current) => (!open || current < 0 ? (step > 0 ? 0 : count - 1) : (current + step + count) % count));
    } else if (event.key === "Enter") {
      if (!expanded) return;
      event.preventDefault();
      choose(results[active >= 0 ? active : 0]);
    } else if (event.key === "Escape") {
      if (!expanded && !query) return;
      event.preventDefault();
      event.stopPropagation();
      if (expanded) {
        setOpen(false);
        setActive(-1);
      } else {
        setQuery("");
      }
    }
  };

  return (
    <div className="help-search-box">
      <Icon.Search className="help-search-icon" size={16} />
      <input
        aria-activedescendant={expanded && active >= 0 ? optionId(active) : undefined}
        aria-autocomplete="list"
        aria-controls={listId}
        aria-expanded={expanded}
        aria-label="Search help"
        autoComplete="off"
        className="help-search-input"
        onBlur={() => setOpen(false)}
        onChange={(event) => {
          start();
          setQuery(event.target.value);
          setOpen(true);
          setActive(-1);
        }}
        onFocus={() => {
          start();
          setOpen(true);
        }}
        onKeyDown={onKeyDown}
        placeholder="Search help"
        role="combobox"
        spellCheck={false}
        type="text"
        value={query}
      />
      <ul
        aria-label="Help search results"
        className="help-search-results"
        hidden={!expanded}
        id={listId}
        // Keep focus in the box for any press on the list (a result, or its scrollbar), so a
        // click lands before blur closes the list.
        onMouseDown={(event) => event.preventDefault()}
        role="listbox"
      >
        {expanded
          ? results.map((result, index) => (
            <li
              aria-selected={index === active}
              className={index === active ? "help-search-result active" : "help-search-result"}
              id={optionId(index)}
              key={result.id}
              onClick={() => choose(result)}
              onMouseMove={() => setActive(index)}
              role="option"
            >
              <span className="help-search-result-title">
                {result.title}
                {result.heading ? <span className="help-search-result-section">{result.heading}</span> : null}
              </span>
              <span className="help-search-result-snippet">
                {result.snippet.before}
                {result.snippet.match ? <mark>{result.snippet.match}</mark> : null}
                {result.snippet.after}
              </span>
            </li>
          ))
          : null}
      </ul>
      {open && typed && engine.error ? (
        <p className="help-search-empty" role="alert">
          Search could not be loaded.{" "}
          <button className="link-button" onClick={start} onMouseDown={(event) => event.preventDefault()} type="button">
            Try again
          </button>
        </p>
      ) : null}
      {open && typed && !ready && !engine.error ? <p className="help-search-empty">Loading search…</p> : null}
      {open && typed && ready && !results.length ? <p className="help-search-empty">No help topics match “{query.trim()}”.</p> : null}
      <p aria-live="polite" className="help-sr-only">
        {open && typed && ready ? `${results.length || "No"} result${results.length === 1 ? "" : "s"}` : ""}
      </p>
    </div>
  );
}

export default HelpSearch;
