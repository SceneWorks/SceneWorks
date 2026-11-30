import React, { useCallback, useEffect, useState } from "react";
import { trainingApi } from "../api/trainingResources.js";
import { isAbortError } from "../api.js";
import { errorMessage } from "../errorMessage.js";

// Named describing-prompt presets (SW-7086) for the "Create Prompt Batch from Dataset" dialog. The
// server lists the built-in default first (the selected model's default instruction, built from the
// worker's prompt asset; it cannot be changed or deleted), then the user's saved presets. Selecting
// one hands its exact text to the dialog's prompt editor (the built-in flagged, so the editor follows
// the selected model's default). Save changes updates the selected user preset; Save as new prompt
// stores the editor's current text under a new name.
export function DescribePromptPresets({ token, model = "", prompt, disabled = false, onSelect, selectedId, onSelectedIdChange }) {
  const [presets, setPresets] = useState([]);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(null);

  const load = useCallback(async (signal) => {
    const list = await trainingApi.describePromptPresets(token, { signal }, model);
    setPresets(Array.isArray(list) ? list : []);
    return list;
  }, [model, token]);

  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal).catch((loadError) => {
      if (!isAbortError(loadError)) setError(errorMessage(loadError, "Could not load the saved prompts."));
    });
    return () => controller.abort();
  }, [load]);

  useEffect(() => {
    // A preset may have been deleted since the tool last opened. Keep any draft text.
    if (presets.length && !presets.some((preset) => preset.id === selectedId)) onSelectedIdChange("default");
  }, [presets, selectedId, onSelectedIdChange]);

  const selected = presets.find((preset) => preset.id === selectedId) ?? null;

  function select(id) {
    onSelectedIdChange(id);
    setError("");
    setSaved(null);
    const preset = presets.find((entry) => entry.id === id);
    if (preset && typeof preset.prompt === "string") onSelect(preset.prompt, { builtin: Boolean(preset.builtin) });
  }

  async function saveChanges() {
    if (disabled || busy || !selected || selected.builtin || !prompt.trim() || prompt === selected.prompt) return;
    setBusy(true);
    setError("");
    setSaved(null);
    try {
      const updated = await trainingApi.describePromptPreset(selected.id, token, {
        method: "PATCH",
        body: JSON.stringify({ prompt }),
      });
      setPresets((current) => current.map((preset) => preset.id === updated.id ? updated : preset));
      setSaved(updated);
    } catch (saveError) {
      setError(errorMessage(saveError, "Could not save the prompt changes."));
    } finally {
      setBusy(false);
    }
  }

  async function saveAsNew() {
    if (disabled || busy || !name.trim() || !prompt.trim()) return;
    setBusy(true);
    setError("");
    setSaved(null);
    try {
      const created = await trainingApi.describePromptPresets(token, {
        method: "POST",
        body: JSON.stringify({ name: name.trim(), prompt }),
      });
      await load();
      if (created?.id) onSelectedIdChange(created.id);
      setSaved(created);
      setName("");
    } catch (saveError) {
      setError(errorMessage(saveError, "Could not save the prompt."));
    } finally {
      setBusy(false);
    }
  }

  async function remove() {
    if (busy || !selected || selected.builtin) return;
    setBusy(true);
    setError("");
    setSaved(null);
    try {
      await trainingApi.describePromptPreset(selected.id, token, { method: "DELETE" });
      await load();
      onSelectedIdChange("default");
    } catch (deleteError) {
      setError(errorMessage(deleteError, "Could not delete the prompt."));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="describe-prompt-presets">
      <label>
        Saved prompt
        <select disabled={disabled || busy || !presets.length} onChange={(event) => select(event.target.value)} value={selectedId}>
          {presets.map((preset) => (
            <option key={preset.id} value={preset.id}>
              {preset.builtin ? `${preset.name} (built-in)` : preset.name}
            </option>
          ))}
        </select>
      </label>
      <div className="describe-prompt-preset-actions">
        <button
          className="secondary-action"
          disabled={disabled || busy || !selected || selected.builtin || !prompt.trim() || prompt === selected.prompt}
          onClick={saveChanges}
          title={selected?.builtin ? "Save the built-in default as a new prompt to keep your edits" : "Save changes to this saved prompt"}
          type="button"
        >
          Save changes
        </button>
        <button
          className="secondary-action"
          disabled={disabled || busy || !selected || selected.builtin}
          onClick={remove}
          title={selected?.builtin ? "The built-in default cannot be deleted" : "Delete this saved prompt"}
          type="button"
        >
          Delete
        </button>
      </div>
      <label>
        Save as
        <input
          disabled={disabled || busy}
          onChange={(event) => setName(event.target.value)}
          placeholder="Preset name"
          value={name}
        />
      </label>
      <button
        className="secondary-action"
        disabled={disabled || busy || !name.trim() || !prompt.trim()}
        onClick={saveAsNew}
        type="button"
      >
        Save as new prompt
      </button>
      {saved?.id === selectedId && saved.prompt === prompt ? (
        <p className="describe-prompt-save-status" role="status">Saved changes to “{saved.name}”.</p>
      ) : null}
      {error ? <p className="inline-warning" role="alert">{error}</p> : null}
    </div>
  );
}
