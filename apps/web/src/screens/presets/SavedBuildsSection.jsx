import React, { useEffect, useMemo, useRef, useState } from "react";
import { readAccessToken } from "../../accessToken.js";
import { promptBuildsApi, subscribePromptBuildChanges } from "../../api/promptBuildsResources.js";
import { appConfirm } from "../../appConfirm.jsx";
import { Icon } from "../../components/Icons.jsx";
import { errorMessage } from "../../errorMessage.js";
import { MAX_SAVED_BUILD_NAME_LENGTH, savedBuildSummary } from "../promptBuilder/savedBuildSummary.js";
import "./SavedBuildsSection.css";

// SW-7477 (E20): the Prompt Builder's saved builds in the Preset Manager, where they are renamed and
// deleted. They are one global list (`/api/v1/prompt-builds`), saved and loaded from the builder.
// The Preset Manager's search, scope, type and sort controls apply to them as they do to presets:
// they are global, so the "This project" scope hides them, and the type menu's "Saved builds"
// shows only them.

export const SAVED_BUILDS_TYPE = "savedBuilds";

export const DELETE_SAVED_BUILD_CONFIRM = Object.freeze({
  title: "Delete this saved build?",
  confirmLabel: "Delete",
  cancelLabel: "Keep it",
  tone: "danger",
});

function sortBuilds(builds, sort) {
  const byName = (a, b) => String(a.name ?? a.id).localeCompare(String(b.name ?? b.id));
  return [...builds].sort((a, b) => {
    if (sort === "updated" || sort === "used") {
      return String(b.updatedAt ?? "").localeCompare(String(a.updatedAt ?? "")) || byName(a, b);
    }
    return byName(a, b);
  });
}

function SavedBuildCard({ entry, busy, onRename, onDelete }) {
  const [renaming, setRenaming] = useState(false);
  const [name, setName] = useState(entry.name ?? "");
  const [renameError, setRenameError] = useState("");
  const renameButtonRef = useRef(null);
  const wasRenamingRef = useRef(false);
  // Closing the rename form (saved, cancelled or Esc) puts focus back on the card's Rename button,
  // where the user opened it, instead of losing it with the removed form.
  useEffect(() => {
    if (wasRenamingRef.current && !renaming) renameButtonRef.current?.focus();
    wasRenamingRef.current = renaming;
  }, [renaming]);
  const closeRename = () => {
    setName(entry.name ?? "");
    setRenameError("");
    setRenaming(false);
  };
  const submit = async (event) => {
    event.preventDefault();
    setRenameError("");
    const result = await onRename(entry, name);
    if (result === true) {
      setRenaming(false);
    } else if (result) {
      setRenameError(result);
    }
  };
  return (
    <article className="preset-card saved-build-card">
      <div className="preset-card-head">
        {renaming ? (
          <form className="saved-build-rename" onSubmit={submit}>
            <input
              aria-describedby={renameError ? `saved-build-rename-error-${entry.id}` : undefined}
              aria-invalid={renameError ? true : undefined}
              aria-label={`New name for ${entry.name}`}
              autoFocus
              maxLength={MAX_SAVED_BUILD_NAME_LENGTH}
              onChange={(event) => setName(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Escape") {
                  event.preventDefault();
                  closeRename();
                }
              }}
              type="text"
              value={name}
            />
            <button className="primary-action" disabled={busy || !name.trim()} type="submit">Save name</button>
            <button onClick={closeRename} type="button">
              Cancel
            </button>
            {renameError ? (
              <p className="inline-warning saved-build-rename-error" id={`saved-build-rename-error-${entry.id}`} role="alert">
                {renameError}
              </p>
            ) : null}
          </form>
        ) : (
          <div className="preset-card-title">
            <strong>{entry.name ?? entry.id}</strong>
            <div>
              <span className="preset-card-model">Prompt Builder build</span>
            </div>
          </div>
        )}
        <span className="preset-kind-chip">Saved build</span>
        <span className="preset-scope-chip global">global</span>
      </div>
      <div className="preset-card-chips">
        <span className="chip">{savedBuildSummary(entry.build)}</span>
      </div>
      <div className="preset-card-actions">
        <span className="preset-card-spacer" />
        <button
          aria-label={`Rename ${entry.name}`}
          className="preset-icon-button"
          disabled={busy || renaming}
          onClick={() => setRenaming(true)}
          ref={renameButtonRef}
          title="Rename"
          type="button"
        >
          <Icon.Pencil size={14} />
        </button>
        <button
          aria-label={`Delete ${entry.name}`}
          className="preset-icon-button danger"
          disabled={busy}
          onClick={() => onDelete(entry)}
          title="Delete"
          type="button"
        >
          <Icon.Trash size={14} />
        </button>
      </div>
    </article>
  );
}

// `sortControl` is the Preset Manager's sort menu, shown here when the "Saved builds" type hides
// the presets section that normally holds it.
export function SavedBuildsSection({ search = "", scopeFilter = "all", typeFilter = "all", sort = "updated", sortControl = null }) {
  const [list, setList] = useState({ status: "loading", builds: [], error: "" });
  // Bumped to fetch the list again, for a save whose answer carried no entry to place in it.
  const [listRequest, setListRequest] = useState(0);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState({ tone: "neutral", text: "" });
  const shown = (typeFilter === "all" || typeFilter === SAVED_BUILDS_TYPE) && scopeFilter !== "project";

  useEffect(() => {
    const controller = new AbortController();
    promptBuildsApi.list(readAccessToken(), { signal: controller.signal })
      .then((builds) => setList({ status: "ready", builds: Array.isArray(builds) ? builds : [], error: "" }))
      .catch((err) => {
        if (controller.signal.aborted) return;
        setList({ status: "error", builds: [], error: errorMessage(err, "Could not load saved builds.") });
      });
    return () => controller.abort();
  }, [listRequest]);

  // Saves, renames and deletes, made here or in the Prompt Builder (which App renders over this
  // page, so this section stays mounted), reach the list as the server accepts them.
  useEffect(() => subscribePromptBuildChanges((change) => {
    if (change.type === "saved" && change.entry?.id == null) {
      setListRequest((request) => request + 1);
      return;
    }
    setList((current) => {
      if (change.type === "saved") {
        return { ...current, builds: [...current.builds.filter((entry) => entry.id !== change.entry.id), change.entry] };
      }
      if (change.type === "removed") {
        return { ...current, builds: current.builds.filter((entry) => entry.id !== change.id) };
      }
      return {
        ...current,
        builds: current.builds.map((entry) => (entry.id === change.id ? change.entry ?? { ...entry, name: change.name } : entry)),
      };
    });
  }), []);

  const visible = useMemo(() => {
    const needle = search.trim().toLowerCase();
    const matching = needle
      ? list.builds.filter((entry) => `${entry.name ?? ""} ${entry.id ?? ""}`.toLowerCase().includes(needle))
      : list.builds;
    return sortBuilds(matching, sort);
  }, [list.builds, search, sort]);

  // Resolves true when the rename stuck, so the card can leave its rename field, or the reason it
  // was refused, which the card shows in its form.
  const rename = async (entry, name) => {
    const trimmed = name.trim();
    if (!trimmed) return false;
    if (trimmed === entry.name) return true;
    setBusy(true);
    setMessage({ tone: "neutral", text: "" });
    try {
      await promptBuildsApi.rename(entry.id, trimmed, readAccessToken());
      setMessage({ tone: "success", text: `Renamed to "${trimmed}".` });
      return true;
    } catch (err) {
      return errorMessage(err, "Could not rename this saved build.");
    } finally {
      setBusy(false);
    }
  };

  const remove = async (entry) => {
    const confirmed = await appConfirm({
      ...DELETE_SAVED_BUILD_CONFIRM,
      message: `"${entry.name}" is removed from your saved builds and can no longer be loaded in the Prompt Builder.`,
    });
    if (!confirmed) return;
    setBusy(true);
    setMessage({ tone: "neutral", text: "" });
    try {
      await promptBuildsApi.remove(entry.id, readAccessToken());
      setMessage({ tone: "success", text: `Deleted "${entry.name}".` });
    } catch (err) {
      setMessage({ tone: "error", text: errorMessage(err, "Could not delete this saved build.") });
    } finally {
      setBusy(false);
    }
  };

  if (!shown) return null;
  return (
    <section aria-labelledby="saved-builds-heading" className="preset-results saved-builds">
      <div className="preset-results-head">
        <div>
          <p className="eyebrow">Prompt Builder</p>
          <h2 id="saved-builds-heading">Saved builds</h2>
        </div>
        <span className="preset-results-count">
          {visible.length} saved build{visible.length === 1 ? "" : "s"}
        </span>
        {sortControl}
      </div>
      {message.text ? (
        <p className={message.tone === "success" ? "inline-success" : "inline-warning"} role="status">{message.text}</p>
      ) : null}
      {list.status === "loading" ? <p className="saved-builds-status" role="status">Loading saved builds…</p> : null}
      {list.status === "error" ? <p className="inline-warning" role="alert">{list.error}</p> : null}
      {list.status === "ready" && !visible.length ? (
        <div className="empty-panel compact-panel">
          <span>
            {list.builds.length
              ? "No saved builds match this search."
              : "No saved builds yet. Use Save build in the Prompt Builder to keep one."}
          </span>
        </div>
      ) : null}
      {visible.length ? (
        <div className="preset-grid">
          {visible.map((entry) => (
            <SavedBuildCard busy={busy} entry={entry} key={entry.id} onDelete={remove} onRename={rename} />
          ))}
        </div>
      ) : null}
    </section>
  );
}
