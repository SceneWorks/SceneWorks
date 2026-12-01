import React, { useMemo, useRef, useState } from "react";
import { useAppContext } from "../context/AppContext.js";
import { useRefModCatalog } from "../hooks/useRefModCatalog.js";
import { refModCompositionApi } from "../api/refModCompositionResources.js";
import { completedRefModJobsKey } from "../refMods.js";
import { errorMessage } from "../errorMessage.js";
import {
  CURVE_DIRECTIONS,
  CURVE_SHAPES,
  FLAT_CURVE,
  LEGACY_CURVE_NAMES,
  MAX_REF_MOD_AXES,
  MAX_REF_MOD_COPIES,
  MAX_SCRAMBLE_SEED,
  RETENTION_PRESETS,
  UPSTREAM_NODE_DEFAULT_CURVE,
  arrayBufferBase64,
  base64Blob,
  compositionAxisIds,
  curvePolyline,
  formatControlPoints,
  normalizeRefModOptions,
  parseControlPoints,
  parsePerFrameValues,
  retentionValue,
} from "../refModComposition.js";

// MiniMax-H3 RefMod composition controls for the Video Studio (SW-6059): per-RefMod copies, signed
// A/B axis membership and reference-frame curve; request-level master retention, A/B axis values,
// deterministic scrambling and the denoising-step curve; curve previews and portable curve presets;
// the engine-resolved token total; and upstream's prompt hint, applied only when the user asks.
//
// Every number shown comes from the API's draft resolver (`preview`, which runs the engine
// resolver), never from math in the browser. Rendered beside the RefMod picker, which still owns
// adding, removing and per-RefMod strength.

const PREVIEW_W = 160;
const PREVIEW_H = 48;

function CurvePreview({ points, label }) {
  if (!points?.length) return null;
  return (
    <svg
      aria-label={label}
      className="refmod-curve-preview"
      height={PREVIEW_H}
      role="img"
      viewBox={`0 0 ${PREVIEW_W} ${PREVIEW_H}`}
      width={PREVIEW_W}
    >
      <polyline fill="none" points={curvePolyline(points, PREVIEW_W, PREVIEW_H)} stroke="currentColor" strokeWidth="2" />
    </svg>
  );
}

function downloadBlob(blob, fileName) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = fileName;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

// A `(direction, shape, value)` envelope editor with upstream preset import (PNG graph, JSON file
// or a legacy single-name curve) and export (PNG graph or JSON). An import sets exactly the curve
// the server parsed, so the preview, the editor and the request all show the effective curve.
function EnvelopeEditor({ curve, onChange, label, token, exportName }) {
  const fileRef = useRef(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  async function runImport(body) {
    setBusy(true);
    setMessage("");
    try {
      const imported = await refModCompositionApi.importCurve(token, body);
      onChange(imported.curve);
      setMessage(`Imported (${imported.source === "legacyName" ? "legacy curve" : imported.source.toUpperCase()}).`);
    } catch (err) {
      setMessage(errorMessage(err, "Couldn't import that curve preset."));
    } finally {
      setBusy(false);
    }
  }
  async function importFile(file) {
    if (!file) return;
    await runImport({ data: arrayBufferBase64(await file.arrayBuffer()) });
  }
  async function exportAs(format) {
    setBusy(true);
    setMessage("");
    try {
      const exported = await refModCompositionApi.exportCurve(token, { curve, format, name: exportName });
      downloadBlob(base64Blob(exported.data, exported.mimeType), exported.fileName);
      setMessage(`Exported ${exported.fileName}.`);
    } catch (err) {
      setMessage(errorMessage(err, "Couldn't export that curve."));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="refmod-curve-editor">
      <label>
        Direction
        <select
          aria-label={`${label} direction`}
          onChange={(event) => onChange({ ...curve, direction: event.target.value })}
          value={curve.direction}
        >
          {CURVE_DIRECTIONS.map(([value, text]) => (
            <option key={value} value={value}>
              {text}
            </option>
          ))}
        </select>
      </label>
      <label>
        Shape
        <select
          aria-label={`${label} shape`}
          onChange={(event) => onChange({ ...curve, shape: event.target.value })}
          value={curve.shape}
        >
          {CURVE_SHAPES.map((shape) => (
            <option key={shape} value={shape}>
              {shape}
            </option>
          ))}
        </select>
      </label>
      <label>
        Value
        <input
          aria-label={`${label} value`}
          max="1"
          min="0"
          onChange={(event) => onChange({ ...curve, value: Number(event.target.value) })}
          step="0.05"
          type="range"
          value={curve.value}
        />
        <output>{Number(curve.value).toFixed(2)}</output>
      </label>
      <div className="refmod-curve-presets">
        <button className="secondary-action" disabled={busy} onClick={() => fileRef.current?.click()} type="button">
          Import preset…
        </button>
        <input
          accept=".png,.json,image/png,application/json"
          aria-label={`${label} preset file`}
          hidden
          onChange={(event) => {
            importFile(event.target.files?.[0]);
            event.target.value = "";
          }}
          ref={fileRef}
          type="file"
        />
        <select
          aria-label={`${label} legacy curve`}
          disabled={busy}
          onChange={(event) => event.target.value && runImport({ legacyName: event.target.value })}
          value=""
        >
          <option value="">Legacy curve…</option>
          {LEGACY_CURVE_NAMES.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
        <button className="secondary-action" disabled={busy} onClick={() => exportAs("png")} type="button">
          Export PNG
        </button>
        <button className="secondary-action" disabled={busy} onClick={() => exportAs("json")} type="button">
          Export JSON
        </button>
      </div>
      {message ? <p className="muted refmod-curve-message">{message}</p> : null}
    </div>
  );
}

const FRAME_CURVE_TYPES = [
  ["", "Flat (no curve)"],
  ["envelope", "Envelope"],
  ["controlPoints", "Control points"],
  ["perFrame", "Per frame"],
];

function FrameCurveEditor({ curve, onChange, label, token, exportName }) {
  const [pointsText, setPointsText] = useState(() => (curve?.type === "controlPoints" ? formatControlPoints(curve.points) : "0:0, 1:1"));
  const [valuesText, setValuesText] = useState(() => (curve?.type === "perFrame" ? curve.values.join(", ") : "1, 1, 1"));
  const [textError, setTextError] = useState("");
  function setType(type) {
    setTextError("");
    if (!type) onChange(undefined);
    else if (type === "envelope") onChange({ type: "envelope", ...UPSTREAM_NODE_DEFAULT_CURVE });
    else if (type === "controlPoints") onChange({ type: "controlPoints", points: parseControlPoints(pointsText) ?? [[0, 0], [1, 1]] });
    else onChange({ type: "perFrame", values: parsePerFrameValues(valuesText) ?? [1] });
  }
  return (
    <div className="refmod-frame-curve">
      <label>
        Frame curve
        <select aria-label={`${label} frame curve`} onChange={(event) => setType(event.target.value)} value={curve?.type ?? ""}>
          {FRAME_CURVE_TYPES.map(([value, text]) => (
            <option key={value} value={value}>
              {text}
            </option>
          ))}
        </select>
      </label>
      {curve?.type === "envelope" ? (
        <EnvelopeEditor
          curve={curve}
          exportName={exportName}
          label={`${label} frame curve`}
          onChange={(next) => onChange({ type: "envelope", direction: next.direction, shape: next.shape, value: next.value })}
          token={token}
        />
      ) : null}
      {curve?.type === "controlPoints" ? (
        <label>
          Points (x:y, …)
          <input
            aria-label={`${label} control points`}
            onChange={(event) => {
              setPointsText(event.target.value);
              const points = parseControlPoints(event.target.value);
              setTextError(points ? "" : "Write points as x:y pairs separated by commas.");
              if (points) onChange({ type: "controlPoints", points });
            }}
            type="text"
            value={pointsText}
          />
        </label>
      ) : null}
      {curve?.type === "perFrame" ? (
        <label>
          One multiplier per latent frame
          <input
            aria-label={`${label} per-frame values`}
            onChange={(event) => {
              setValuesText(event.target.value);
              const values = parsePerFrameValues(event.target.value);
              setTextError(values ? "" : "Write one number per latent frame, separated by commas.");
              if (values) onChange({ type: "perFrame", values });
            }}
            type="text"
            value={valuesText}
          />
        </label>
      ) : null}
      {textError ? <p className="inline-warning">{textError}</p> : null}
    </div>
  );
}

function RefModRow({ entry, index, refMod, catalogReady, axisIds, preview, onOptions, onUnpin, token }) {
  const options = entry.options ?? {};
  const name = refMod?.name || entry.id;
  const frameCurve = preview?.frameCurves?.find((curve) => curve.entry === index);
  const blocks = preview?.blocks?.filter((block) => block.entry === index) ?? [];
  const active = preview?.activeEntries?.includes(index);
  const stale =
    catalogReady && entry.artifactSha256 && refMod?.artifactSha256 && refMod.artifactSha256 !== entry.artifactSha256;
  const update = (patch) => onOptions(normalizeRefModOptions({ ...options, ...patch }));
  return (
    <li className="refmod-composition-row" aria-label={`Composition for ${name}`}>
      <div className="refmod-composition-row-head">
        <strong>{name}</strong>
        {preview ? (
          <span className="muted">
            {active ? `${blocks.length} block${blocks.length === 1 ? "" : "s"} packed` : "not packed (zero strength, or off its axis side)"}
          </span>
        ) : null}
      </div>
      {entry.artifactSha256 ? (
        <p className={stale ? "inline-warning" : "muted"}>
          {stale
            ? "This RefMod was re-created since this request was made; the saved request names its earlier file and will be refused. "
            : `Pinned to file ${entry.artifactSha256.slice(0, 12)}… from the saved request. `}
          <button className="link-button" onClick={onUnpin} type="button">
            Use its current file
          </button>
        </p>
      ) : null}
      <label>
        Copies
        <input
          aria-label={`Copies of ${name}`}
          max={MAX_REF_MOD_COPIES}
          min="1"
          onChange={(event) => {
            const copies = Math.round(Number(event.target.value));
            if (Number.isInteger(copies) && copies >= 1 && copies <= MAX_REF_MOD_COPIES) update({ copies });
          }}
          step="1"
          type="number"
          value={options.copies ?? 1}
        />
      </label>
      <label>
        A/B axis
        <select
          aria-label={`Axis for ${name}`}
          onChange={(event) =>
            update({ axis: event.target.value ? { axis: event.target.value, side: options.axis?.side ?? "a" } : undefined })
          }
          value={options.axis?.axis ?? ""}
        >
          <option value="">No axis</option>
          {[...new Set([...axisIds, ...(options.axis ? [options.axis.axis] : [])])].map((id) => (
            <option key={id} value={id}>
              {id}
            </option>
          ))}
        </select>
      </label>
      {options.axis ? (
        <label>
          Side
          <select
            aria-label={`Axis side for ${name}`}
            onChange={(event) => update({ axis: { ...options.axis, side: event.target.value } })}
            value={options.axis.side}
          >
            <option value="a">A (negative values)</option>
            <option value="b">B (positive values)</option>
          </select>
        </label>
      ) : null}
      <FrameCurveEditor
        curve={options.frameCurve}
        exportName={`${name}-frame-curve`}
        label={name}
        onChange={(frameCurve) => update({ frameCurve })}
        token={token}
      />
      {frameCurve ? (
        frameCurve.applies ? (
          <CurvePreview label={`Frame curve preview for ${name}`} points={frameCurve.points} />
        ) : (
          <p className="muted">This RefMod has one latent frame, so its frame curve has no effect.</p>
        )
      ) : null}
    </li>
  );
}

export function RefModCompositionPanel({
  selections,
  onSelectionsChange,
  composition,
  onCompositionChange,
  preview,
  onApplyPromptHint,
}) {
  const { token, jobs = [] } = useAppContext();
  const refreshKey = completedRefModJobsKey(jobs);
  const { refMods, status } = useRefModCatalog({ token, refreshKey });
  const byId = useMemo(() => new Map(refMods.map((refMod) => [refMod.id, refMod])), [refMods]);
  const current = composition ?? {};
  const axes = current.axes ?? [];
  const axisIds = compositionAxisIds(composition).filter((id) => id.trim());
  const resolved = preview.preview;
  // The editing state stays as typed (an axis being renamed may briefly have no name); the
  // canonical wire form is `normalizeRefModComposition` of it, which the studio sends and saves.
  const setComposition = (patch) => {
    const next = { ...current, ...patch };
    for (const key of Object.keys(next)) if (next[key] === undefined) delete next[key];
    onCompositionChange(Object.keys(next).length ? next : null);
  };
  // Renaming an axis carries the RefMods on it along.
  const renameAxis = (index, id) => {
    const previous = axes[index]?.id;
    setComposition({ axes: axes.map((item, i) => (i === index ? { ...item, id } : item)) });
    if (previous && selections.some((entry) => entry.options?.axis?.axis === previous)) {
      onSelectionsChange(
        selections.map((entry) =>
          entry.options?.axis?.axis === previous
            ? { ...entry, options: { ...entry.options, axis: { ...entry.options.axis, axis: id } } }
            : entry,
        ),
      );
    }
  };
  const setEntry = (index, patch) =>
    onSelectionsChange(
      selections.map((entry, i) => {
        if (i !== index) return entry;
        const next = { ...entry, ...patch };
        for (const key of Object.keys(next)) if (next[key] === undefined) delete next[key];
        return next;
      }),
    );
  const retentionPreset = RETENTION_PRESETS.find(([name, , value]) => current.retention === name || current.retention === value);
  const stepCurve = current.stepCurve;

  if (!selections.length) return null;
  return (
    <section aria-label="RefMod composition" className="refmod-composition">
      <h4>RefMod composition</h4>
      <ul className="refmod-composition-rows">
        {selections.map((entry, index) => (
          <RefModRow
            axisIds={axisIds}
            catalogReady={status === "ready"}
            entry={entry}
            index={index}
            key={entry.id}
            onOptions={(options) => setEntry(index, { options })}
            onUnpin={() => setEntry(index, { artifactSha256: undefined })}
            preview={resolved}
            refMod={byId.get(entry.id)}
            token={token}
          />
        ))}
      </ul>
      <fieldset className="refmod-composition-request">
        <legend>Master retention</legend>
        <select
          aria-label="Retention preset"
          onChange={(event) => {
            const preset = RETENTION_PRESETS.find(([name]) => name === event.target.value);
            if (preset) setComposition({ retention: preset[2] });
          }}
          value={retentionPreset?.[0] ?? ""}
        >
          <option value="">Custom</option>
          {RETENTION_PRESETS.map(([name, text, value]) => (
            <option key={name} value={name}>
              {text} ({value})
            </option>
          ))}
        </select>
        <input
          aria-label="Master retention"
          max="1"
          min="0"
          onChange={(event) => setComposition({ retention: Number(event.target.value) })}
          step="0.05"
          type="range"
          value={retentionValue(composition)}
        />
        <output>{retentionValue(composition).toFixed(2)}</output>
        <p className="muted">Multiplies every RefMod's strength; 0 removes them all.</p>
      </fieldset>
      <fieldset className="refmod-composition-request">
        <legend>A/B axes</legend>
        {axes.map((axis, index) => (
          <div className="refmod-axis" key={index}>
            <input
              aria-label={`Axis ${index + 1} name`}
              onChange={(event) => renameAxis(index, event.target.value)}
              type="text"
              value={axis.id}
            />
            <input
              aria-label={`Axis ${axis.id || index + 1} value`}
              max="1"
              min="-1"
              onChange={(event) =>
                setComposition({ axes: axes.map((item, i) => (i === index ? { ...item, value: Number(event.target.value) } : item)) })
              }
              step="0.05"
              type="range"
              value={axis.value}
            />
            <output>{Number(axis.value).toFixed(2)}</output>
            <button
              className="secondary-action"
              onClick={() => setComposition({ axes: axes.filter((_, i) => i !== index) })}
              type="button"
            >
              Remove axis
            </button>
          </div>
        ))}
        <button
          className="secondary-action"
          disabled={axes.length >= MAX_REF_MOD_AXES}
          onClick={() => {
            let n = axes.length + 1;
            while (axisIds.includes(`axis${n}`)) n += 1;
            setComposition({ axes: [...axes, { id: `axis${n}`, value: 0 }] });
          }}
          type="button"
        >
          Add axis
        </button>
        <p className="muted">
          A RefMod on an axis is used only on the side the value points to: negative selects A, positive B; the
          magnitude scales its strength and 0 uses neither.
        </p>
      </fieldset>
      <fieldset className="refmod-composition-request">
        <legend>Scramble</legend>
        <label>
          <input
            aria-label="Scramble RefMods"
            checked={Number.isInteger(current.scrambleSeed)}
            onChange={(event) => setComposition({ scrambleSeed: event.target.checked ? 0 : undefined })}
            type="checkbox"
          />
          Shuffle the RefMods and keep a seeded subset
        </label>
        {Number.isInteger(current.scrambleSeed) ? (
          <label>
            Seed
            <input
              aria-label="Scramble seed"
              max={MAX_SCRAMBLE_SEED}
              min="0"
              onChange={(event) => {
                const seed = Math.round(Number(event.target.value));
                if (Number.isInteger(seed) && seed >= 0 && seed <= MAX_SCRAMBLE_SEED) setComposition({ scrambleSeed: seed });
              }}
              step="1"
              type="number"
              value={current.scrambleSeed}
            />
          </label>
        ) : null}
        <p className="muted">The same seed always picks and orders the same RefMods.</p>
      </fieldset>
      <fieldset className="refmod-composition-request">
        <legend>Denoising-step curve</legend>
        <label>
          <input
            aria-label="Use a step curve"
            checked={Boolean(stepCurve)}
            onChange={(event) => setComposition({ stepCurve: event.target.checked ? { ...UPSTREAM_NODE_DEFAULT_CURVE } : undefined })}
            type="checkbox"
          />
          Re-mix every reference per denoising step
        </label>
        {stepCurve ? (
          <>
            <EnvelopeEditor
              curve={stepCurve}
              exportName="step-curve"
              label="Step curve"
              onChange={(next) => setComposition({ stepCurve: next })}
              token={token}
            />
            <CurvePreview label="Step curve preview" points={resolved?.stepCurve} />
            {stepCurve.direction === FLAT_CURVE.direction && stepCurve.shape === FLAT_CURVE.shape && stepCurve.value >= 1 ? (
              <p className="muted">A flat curve at 1 leaves every step unchanged.</p>
            ) : null}
          </>
        ) : null}
      </fieldset>
      <div aria-live="polite" className="refmod-composition-totals">
        {preview.status === "error" ? <p className="inline-warning">{preview.error}</p> : null}
        {Array.isArray(resolved?.blocks) ? (
          <p>
            <strong>{Number(resolved.totalReferenceTokens).toLocaleString()} reference tokens</strong>
            {" — "}
            RefMods {Number(resolved.refModTokens).toLocaleString()} ({resolved.blocks.length} block
            {resolved.blocks.length === 1 ? "" : "s"}, copies included)
            {resolved.nativeReferenceTokens === null || resolved.nativeReferenceTokens === undefined
              ? "; reference images and clips are counted once their size is known"
              : `, reference images and clips ${Number(resolved.nativeReferenceTokens).toLocaleString()}`}
            {resolved.scrambled ? "; scrambled" : ""}
          </p>
        ) : preview.status === "loading" ? (
          <p className="muted">Resolving the composition…</p>
        ) : null}
      </div>
      {resolved?.promptHint ? (
        <div className="refmod-prompt-hint">
          <p>
            <strong>Prompt hint:</strong> <q>{resolved.promptHint}</q>
          </p>
          <p className="muted">
            Built from the active RefMods' concept types and descriptions. It is never added to your prompt
            automatically — apply it if you want the text to name what the RefMods carry.
          </p>
          <button className="secondary-action" onClick={() => onApplyPromptHint(resolved.promptHint)} type="button">
            Apply hint to prompt
          </button>
        </div>
      ) : null}
    </section>
  );
}
