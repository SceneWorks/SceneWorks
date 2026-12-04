import React, { useMemo, useRef, useState } from "react";
import { useAppContext } from "../context/AppContext.js";
import { refModCompositionApi } from "../api/refModCompositionResources.js";
import { errorMessage } from "../errorMessage.js";
import { refModDisplayName } from "../refMods.js";
import { InfoTip } from "./InfoTip.jsx";
import { RefModGuideLink } from "./RefModGuide.jsx";
import { frameCurveUnsent, refModFrameCount, slotLabel } from "../imageRefModSlots.js";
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
  editableRefModOptions,
  formatControlPoints,
  parseControlPoints,
  parsePerFrameValues,
  refModAxisIndex,
  retentionValue,
} from "../refModComposition.js";

// MiniMax-H3 RefMod composition controls for Video Studio (SW-6059) and Image Studio (SW-7368): per-RefMod copies, signed
// A/B axis membership and reference-frame curve; request-level master retention, A/B axis values,
// deterministic scrambling and the denoising-step curve; curve previews and portable curve presets;
// the engine-resolved token total; and upstream's prompt hint, applied only when the user asks.
//
// Every number shown comes from the API's draft resolver (`preview`, which runs the engine
// resolver), never from math in the browser. Rendered beside the RefMod picker, which still owns
// adding, removing and per-RefMod strength.
//
// `imageReferences` (Image Studio) is how many native reference images the request carries. An image
// counts reference slots, and shows them beside the picker, so its panel has no totals of its own.

// Control help, consistent with docs/refmods.md ("Using RefMods in Video Studio"); each group's
// Guide link opens that guide at the matching section.
const HELP = {
  copies: "Stacks this RefMod 1–10 times in a row to strengthen its pull. Each copy adds its full token count; a request’s RefMod tokens, copies included, are capped at 429,408.",
  axis: "Put this RefMod on an A/B axis: it is used only on the side the axis value points to, scaled by the value's size.",
  side: "A is used for negative axis values, B for positive ones; 0 uses neither.",
  frameCurve:
    "Weights a video RefMod's latent frames: an envelope, x:y control points, or one multiplier per frame. An image RefMod ignores it.",
  direction: "Where along the frames (or denoising steps) the reference is strongest.",
  shape: "The easing between full and released strength (upstream's curve shapes).",
  value: "Scales the whole curve, 0–1.",
  retention: "Multiplies every RefMod's strength; 0 removes them all. Presets are upstream's.",
  axes: "Blend between RefMods: negative values select side A, positive side B, and the size scales strength.",
  scramble:
    "Shuffles the contributing RefMod entries (copies included; zero-strength and off-axis rows dropped first) and keeps a seeded subset of half (rounded down, at least one) to all of them, exactly as upstream does.",
  stepCurve:
    "Re-mixes every visual condition row — native references, keyframes and RefMods — per denoising step between its pristine and blurred form. Condition audio is never re-mixed.",
  tokens:
    "RefMod tokens after axes, copies, scramble and zero strengths, plus keyframes, guide clip and native references. This is what admission charges. RefMod tokens above 429,408 (copies included) are refused.",
  promptHint: "Upstream's concept: description text for the active RefMods. Never added automatically.",
};

// What differs on a still image, where every latent frame of every copy is one reference slot.
const IMAGE_HELP = {
  ...HELP,
  copies: "Stacks this RefMod 1–10 times in a row to strengthen its pull. Each copy takes its slots and tokens again.",
  frameCurve:
    "Weights the slots of a RefMod with several latent frames, first frame to last: an envelope, x:y control points, or one multiplier per frame.",
  stepCurve:
    "At each denoising step, mixes every reference of this image between its saved form and a blurred one. That includes your reference images, not only the RefMods. Concept at end fades from full strength to none, and kept the likeness in our test renders. Concept at start does the reverse and lost most of it.",
};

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
        <InfoTip label="About Direction">{HELP.direction}</InfoTip>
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
        <InfoTip label="About Shape">{HELP.shape}</InfoTip>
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
        <InfoTip label="About Value">{HELP.value}</InfoTip>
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

const sameJson = (a, b) => JSON.stringify(a) === JSON.stringify(b);

function FrameCurveEditor({ curve, onChange, label, token, exportName, help }) {
  const [pointsText, setPointsText] = useState(() => (curve?.type === "controlPoints" ? formatControlPoints(curve.points) : "0:0, 1:1"));
  const [valuesText, setValuesText] = useState(() => (curve?.type === "perFrame" ? curve.values.join(", ") : "1, 1, 1"));
  const [textError, setTextError] = useState("");
  // The text boxes follow `curve` when it changes from outside the editor — a restored preset, a
  // replayed recipe, an imported curve. Text that already parses to the curve is kept as typed.
  const [shownCurve, setShownCurve] = useState(curve);
  // Compared by value: an unrelated edit on the row rebuilds an equal curve object, which must not
  // reset text the user is still typing.
  if (!sameJson(curve, shownCurve)) {
    setShownCurve(curve);
    if (curve?.type === "controlPoints" && !sameJson(parseControlPoints(pointsText), curve.points)) {
      setPointsText(formatControlPoints(curve.points));
      setTextError("");
    }
    if (curve?.type === "perFrame" && !sameJson(parsePerFrameValues(valuesText), curve.values)) {
      setValuesText(curve.values.join(", "));
      setTextError("");
    }
  }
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
        <InfoTip label="About Frame curve">{help}</InfoTip>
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

function RefModRow({ entry, index, refMod, axes, preview, onOptions, token, image }) {
  const help = image ? IMAGE_HELP : HELP;
  const options = entry.options ?? {};
  const name = refModDisplayName(refMod, entry);
  const frameCurve = preview?.frameCurves?.find((curve) => curve.entry === index);
  const blocks = preview?.blocks?.filter((block) => block.entry === index) ?? [];
  const active = preview?.activeEntries?.includes(index);
  // On a still, a one-frame RefMod has no frame to weight, so no curve is offered.
  const singleFrame = image && refModFrameCount(refMod) === 1;
  const packed = image ? slotLabel(preview?.imageSlots?.perRefMod?.[index] ?? 0) : `${blocks.length} block${blocks.length === 1 ? "" : "s"} packed`;
  const update = (patch) => onOptions(editableRefModOptions({ ...options, ...patch }));
  // Membership is by axis index; an axis the composition does not define stays listed by name.
  const axisIndex = refModAxisIndex(options.axis, axes);
  const undefinedAxis = options.axis && axisIndex < 0 ? options.axis.axis : "";
  const axisValue = axisIndex >= 0 ? String(axisIndex) : undefinedAxis ? "undefined" : "";
  const chooseAxis = (value) => {
    if (value === "") update({ axis: undefined });
    else if (value !== "undefined") {
      const target = Number(value);
      update({ axis: { axis: axes[target].id, side: options.axis?.side ?? "a", index: target } });
    }
  };
  return (
    <li className="refmod-composition-row" aria-label={`Composition for ${name}`}>
      <div className="refmod-composition-row-head">
        <strong>{name}</strong>
        {preview ? (
          <span className="muted">
            {active ? packed : "not packed (zero strength, or off its axis side)"}
          </span>
        ) : null}
      </div>
      <label>
        Copies
        <InfoTip label="About Copies">{help.copies}</InfoTip>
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
        <InfoTip label="About A/B axis">{HELP.axis}</InfoTip>
        <select aria-label={`Axis for ${name}`} onChange={(event) => chooseAxis(event.target.value)} value={axisValue}>
          <option value="">No axis</option>
          {axes.map((axis, position) => (
            <option key={position} value={String(position)}>
              {axis.id.trim() ? axis.id : `Axis ${position + 1} (unnamed)`}
            </option>
          ))}
          {undefinedAxis ? <option value="undefined">{undefinedAxis} (not defined)</option> : null}
        </select>
      </label>
      {options.axis ? (
        <label>
          Side
          <InfoTip label="About Side">{HELP.side}</InfoTip>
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
      {singleFrame ? (
        options.frameCurve ? (
          <p className="muted">
            {frameCurveUnsent(entry, refMod)
              ? "Its frame curve isn't sent: this RefMod has one latent frame."
              : "Its frame curve came with the saved request. This RefMod has one latent frame, so the curve only turns it off if it is zero everywhere."}{" "}
            <button className="link-button" onClick={() => update({ frameCurve: undefined })} type="button">
              Remove the curve
            </button>
          </p>
        ) : null
      ) : (
        <FrameCurveEditor
          curve={options.frameCurve}
          exportName={`${name}-frame-curve`}
          help={help.frameCurve}
          label={name}
          onChange={(frameCurve) => update({ frameCurve })}
          token={token}
        />
      )}
      {frameCurve && !singleFrame ? (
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
  catalog,
  notice = "",
  imageReferences,
}) {
  const image = imageReferences !== undefined;
  const { token } = useAppContext();
  const { refMods } = catalog;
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
  // RefMods belong to an axis by its index, so renaming carries them along — even through an empty
  // name, while which axis they are on is still known — and removing an axis takes them off it.
  const moveAxisMembers = (remap) => {
    let changed = false;
    const next = selections.map((entry) => {
      const axis = entry.options?.axis;
      const index = refModAxisIndex(axis, axes);
      if (index < 0) return entry;
      const target = remap(index);
      const nextAxis = target ? { axis: target.id, side: axis.side, index: target.index } : undefined;
      if (sameJson(nextAxis, axis)) return entry;
      changed = true;
      const options = editableRefModOptions({ ...entry.options, axis: nextAxis });
      const { options: _old, ...rest } = entry;
      return options ? { ...rest, options } : rest;
    });
    if (changed) onSelectionsChange(next);
  };
  const renameAxis = (index, id) => {
    setComposition({ axes: axes.map((item, i) => (i === index ? { ...item, id } : item)) });
    moveAxisMembers((at) => ({ id: at === index ? id : axes[at].id, index: at }));
  };
  const removeAxis = (index) => {
    setComposition({ axes: axes.filter((_, i) => i !== index) });
    moveAxisMembers((at) => (at === index ? null : { id: axes[at].id, index: at > index ? at - 1 : at }));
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

  const stepCurveFields = (
    <fieldset className="refmod-composition-request">
      <legend>
        Denoising-step curve <InfoTip label="About the step curve">{(image ? IMAGE_HELP : HELP).stepCurve}</InfoTip>{" "}
        <RefModGuideLink section="denoising-step-curve" />
      </legend>
      <label>
        <input
          aria-label="Use a step curve"
          checked={Boolean(stepCurve)}
          onChange={(event) => setComposition({ stepCurve: event.target.checked ? { ...UPSTREAM_NODE_DEFAULT_CURVE } : undefined })}
          type="checkbox"
        />
        Re-mix every reference per denoising step
      </label>
      {image ? <p className="muted">This also changes your reference images, not only the RefMods.</p> : null}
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
          {resolved?.imageSlots?.stepMixes ? (
            <p className="muted">
              Strength at each of the {resolved.imageSlots.stepMixes.length} denoising steps:{" "}
              {resolved.imageSlots.stepMixes.map((mix) => mix.toFixed(2)).join(", ")}
            </p>
          ) : null}
          {stepCurve.direction === FLAT_CURVE.direction && stepCurve.shape === FLAT_CURVE.shape && stepCurve.value >= 1 ? (
            <p className="muted">A flat curve at 1 leaves every step unchanged.</p>
          ) : null}
        </>
      ) : null}
    </fieldset>
  );

  // Without a RefMod every setting that is set stays visible and can be reset: the step curve still
  // re-mixes native references and keyframes, and the rest would act on the next RefMod added. On an
  // image the step curve is also offered whenever there is a reference image to re-mix.
  const any = selections.length > 0;
  const showStepCurve = any || Boolean(stepCurve) || imageReferences > 0;
  const scrambled = Number.isInteger(current.scrambleSeed);
  const waiting = !any && (current.retention !== undefined || axes.length > 0 || scrambled);
  if (!showStepCurve && !composition) return notice ? <p className="inline-warning refmod-preset-notice">{notice}</p> : null;
  return (
    <section aria-label="RefMod composition" className="refmod-composition">
      {notice ? <p className="inline-warning refmod-preset-notice">{notice}</p> : null}
      <h4>
        RefMod composition{" "}
        {image ? (
          <RefModGuideLink section="using-refmods-in-image-studio" />
        ) : (
          <RefModGuideLink section="using-refmods-in-video-studio" />
        )}
      </h4>
      {composition || selections.some(({ options }) => options) ? (
        <button
          className="secondary-action"
          onClick={() => {
            onCompositionChange(null);
            onSelectionsChange(selections.map(({ options: _options, ...entry }) => entry));
          }}
          type="button"
        >
          Reset composition
        </button>
      ) : null}
      {waiting ? <p className="muted">Retention, axes and scramble are not sent without a RefMod.</p> : null}
      {image && !any && !imageReferences && stepCurve ? (
        <p className="muted">The step curve is not sent without a RefMod or a reference image.</p>
      ) : null}
      <ul className="refmod-composition-rows">
        {selections.map((entry, index) => (
          <RefModRow
            axes={axes}
            entry={entry}
            image={image}
            index={index}
            key={entry.id}
            onOptions={(options) => setEntry(index, { options })}
            preview={resolved}
            refMod={byId.get(entry.id)}
            token={token}
          />
        ))}
      </ul>
      {any || current.retention !== undefined ? <fieldset className="refmod-composition-request">
        <legend>
          Master retention <InfoTip label="About Master retention">{HELP.retention}</InfoTip>{" "}
          <RefModGuideLink section="master-retention" />
        </legend>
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
      </fieldset> : null}
      {any || axes.length ? <fieldset className="refmod-composition-request">
        <legend>
          A/B axes <InfoTip label="About A/B axes">{HELP.axes}</InfoTip> <RefModGuideLink section="ab-axes" />
        </legend>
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
              onClick={() => removeAxis(index)}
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
      </fieldset> : null}
      {any || scrambled ? <fieldset className="refmod-composition-request">
        <legend>
          Scramble <InfoTip label="About Scramble">{HELP.scramble}</InfoTip> <RefModGuideLink section="scramble" />
        </legend>
        <label>
          <input
            aria-label="Scramble RefMods"
            checked={scrambled}
            onChange={(event) => setComposition({ scrambleSeed: event.target.checked ? 0 : undefined })}
            type="checkbox"
          />
          Shuffle the RefMods and keep a seeded subset
        </label>
        {scrambled ? (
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
      </fieldset> : null}
      {showStepCurve ? stepCurveFields : null}
      {image ? null : <div aria-live="polite" className="refmod-composition-totals">
        {preview.status === "error" ? <p className="inline-warning">{preview.error}</p> : null}
        {preview.status === "unavailable" ? <p className="muted">{preview.error}</p> : null}
        {Array.isArray(resolved?.blocks) ? (
          <p>
            <strong>{Number(resolved.totalTokens).toLocaleString()} reference tokens</strong>
            <InfoTip label="About reference tokens">{HELP.tokens}</InfoTip>
            {" — "}
            RefMods {Number(resolved.refModTokens).toLocaleString()} ({resolved.blocks.length} block
            {resolved.blocks.length === 1 ? "" : "s"}, copies included)
            {resolved.nativeConditionTokens === null || resolved.nativeConditionTokens === undefined
              ? "; keyframes, guide clip and reference media are counted once their size is known"
              : `, keyframes, guide clip and reference media ${Number(resolved.nativeConditionTokens).toLocaleString()}`}
            {resolved.scrambled ? "; scrambled" : ""}
          </p>
        ) : preview.status === "loading" ? (
          <p className="muted">Resolving the composition…</p>
        ) : null}
      </div>}
      {resolved?.promptHint ? (
        <div className="refmod-prompt-hint">
          <p>
            <strong>Prompt hint:</strong> <q>{resolved.promptHint}</q>{" "}
            <RefModGuideLink section="prompt-hints" />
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
