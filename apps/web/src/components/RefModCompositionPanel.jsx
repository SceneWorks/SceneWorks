import React, { useId, useRef, useState } from "react";
import { useAppContext } from "../context/AppContext.js";
import { refModCompositionApi } from "../api/refModCompositionResources.js";
import { errorMessage } from "../errorMessage.js";
import { refModDisplayName } from "../refMods.js";
import { Icon } from "./Icons.jsx";
import { InfoTip } from "./InfoTip.jsx";
import { OverflowMenu } from "./OverflowMenu.jsx";
import { RefModField, RefModSlider } from "./RefModField.jsx";
import { RefModGuideLink } from "./RefModGuide.jsx";
import { frameCurveUnsent, refModFrameCount } from "../imageRefModSlots.js";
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
  describeRefModComposition,
  describeRefModOptions,
  editableRefModOptions,
  formatControlPoints,
  parseControlPoints,
  parsePerFrameValues,
  refModAxisIndex,
  retentionValue,
} from "../refModComposition.js";

// MiniMax-H3 RefMod composition controls for Video Studio (SW-6059) and Image Studio (SW-7368), in two
// parts the RefMod picker places:
//   RefModEntryOptions   one RefMod's copies, signed A/B axis membership and reference-frame curve,
//                        in that RefMod's own row;
//   RefModComposition    what acts on all of them: master retention, the denoising-step curve, A/B axis
//                        values and deterministic scrambling.
// Both start closed, and their header says what is set. `RefModPromptHint` is upstream's prompt hint,
// applied only when the user asks.
//
// Every number shown comes from the API's draft resolver (`preview`, which runs the engine
// resolver), never from math in the browser.
//
// `imageReferences` (Image Studio) is how many native reference images the request carries.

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
  axes:
    "Blend between RefMods. A RefMod on an axis is used only on the side the value points to: negative selects A, positive B. The size of the value scales its strength, and 0 uses neither.",
  scramble:
    "Shuffles the contributing RefMod entries (copies included; zero-strength and off-axis rows dropped first) and keeps a seeded subset of half (rounded down, at least one) to all of them, exactly as upstream does. The same seed always picks and orders the same RefMods.",
  stepCurve:
    "Re-mixes every visual condition row — native references, keyframes and RefMods — per denoising step between its pristine and blurred form. Condition audio is never re-mixed.",
  promptHint:
    "Built from the active RefMods' concepts and descriptions. It is never added to your prompt automatically: apply it if you want the text to name what the RefMods carry.",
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
function EnvelopeEditor({ curve, onChange, label, token, exportName, points, previewLabel }) {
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
      <div className="refmod-fields">
        <RefModField help={HELP.direction} label="Direction">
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
        </RefModField>
        <RefModField help={HELP.shape} label="Shape">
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
        </RefModField>
        <RefModField help={HELP.value} label="Value">
          <RefModSlider label={`${label} value`} onChange={(value) => onChange({ ...curve, value })} value={curve.value} />
        </RefModField>
        <div className="refmod-field">
          <span className="field-label">Graph</span>
          <CurvePreview label={previewLabel} points={points} />
        </div>
      </div>
      <div className="refmod-curve-presets">
        <OverflowMenu
          align="start"
          disabled={busy}
          items={[
            { label: "Import PNG or JSON…", onSelect: () => fileRef.current?.click() },
            ...LEGACY_CURVE_NAMES.map((name) => ({
              label: `Use legacy curve: ${name}`,
              onSelect: () => runImport({ legacyName: name }),
            })),
            { label: "Export PNG", onSelect: () => exportAs("png") },
            { label: "Export JSON", onSelect: () => exportAs("json") },
          ]}
          label="Curve presets"
          name={`${label} presets`}
        />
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
        {message ? <span className="refmod-note" role="status">{message}</span> : null}
      </div>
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

// `resolved` is the engine's curve for this RefMod, once it has answered.
function FrameCurveEditor({ curve, onChange, label, token, exportName, help, resolved }) {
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
  const points = resolved?.applies ? resolved.points : null;
  const previewLabel = `Frame curve preview for ${label}`;
  return (
    <>
      <RefModField help={help} label="Frame curve">
        <select aria-label={`${label} frame curve`} onChange={(event) => setType(event.target.value)} value={curve?.type ?? ""}>
          {FRAME_CURVE_TYPES.map(([value, text]) => (
            <option key={value} value={value}>
              {text}
            </option>
          ))}
        </select>
      </RefModField>
      {curve?.type === "envelope" ? (
        <EnvelopeEditor
          curve={curve}
          exportName={exportName}
          label={`${label} frame curve`}
          onChange={(next) => onChange({ type: "envelope", direction: next.direction, shape: next.shape, value: next.value })}
          points={points}
          previewLabel={previewLabel}
          token={token}
        />
      ) : null}
      {curve?.type === "controlPoints" ? (
        <RefModField className="refmod-field-wide" label="Points (x:y, …)">
          <input
            aria-label={`${label} control points`}
            onChange={(event) => {
              setPointsText(event.target.value);
              const parsed = parseControlPoints(event.target.value);
              setTextError(parsed ? "" : "Write points as x:y pairs separated by commas.");
              if (parsed) onChange({ type: "controlPoints", points: parsed });
            }}
            type="text"
            value={pointsText}
          />
        </RefModField>
      ) : null}
      {curve?.type === "perFrame" ? (
        <RefModField className="refmod-field-wide" label="One multiplier per latent frame">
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
        </RefModField>
      ) : null}
      {points && curve && curve.type !== "envelope" ? (
        <div className="refmod-field">
          <span className="field-label">Graph</span>
          <CurvePreview label={previewLabel} points={points} />
        </div>
      ) : null}
      {textError ? <p className="inline-warning refmod-fields-row">{textError}</p> : null}
      {resolved && !resolved.applies ? (
        <p className="refmod-note refmod-fields-row">This RefMod has one latent frame, so its frame curve has no effect.</p>
      ) : null}
    </>
  );
}

// A closed section as two siblings, so its button can sit in a row of other controls and its body take
// the full width under them. The body stays mounted: a half-typed curve survives closing it.
function Disclosure({ label, name, summary, children }) {
  const [open, setOpen] = useState(false);
  const bodyId = useId();
  return (
    <>
      <button
        aria-controls={bodyId}
        aria-expanded={open}
        aria-label={name}
        className="refmod-disclosure"
        onClick={() => setOpen((current) => !current)}
        type="button"
      >
        <span>{label}</span>
        <span className="refmod-disclosure-summary">{summary}</span>
        <Icon.ChevDown size={14} />
      </button>
      <div className="refmod-disclosure-body" hidden={!open} id={bodyId}>
        {children}
      </div>
    </>
  );
}

// One selected RefMod's own options, for its card in the picker. `index` is its place in the request,
// which is how the engine's preview names it.
export function RefModEntryOptions({ entry, index, refMod, axes, preview, onOptions, image }) {
  const { token } = useAppContext();
  const help = image ? IMAGE_HELP : HELP;
  const options = entry.options ?? {};
  const name = refModDisplayName(refMod, entry);
  const frameCurve = preview?.frameCurves?.find((curve) => curve.entry === index);
  // On a still, a one-frame RefMod has no frame to weight, so no curve is offered.
  const singleFrame = image && refModFrameCount(refMod) === 1;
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
    <Disclosure label="Options" name={`Options for ${name}`} summary={describeRefModOptions(options, axes)}>
      <div aria-label={`Composition for ${name}`} className="refmod-fields" role="group">
        <RefModField help={help.copies} label="Copies">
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
        </RefModField>
        {/* An axis is made under Composition; without one there is nothing to choose. */}
        {axes.length || options.axis ? (
          <RefModField help={help.axis} label="A/B axis">
            <select aria-label={`Axis for ${name}`} onChange={(event) => chooseAxis(event.target.value)} value={axisValue}>
              <option value="">No axis</option>
              {axes.map((axis, position) => (
                <option key={position} value={String(position)}>
                  {axis.id.trim() ? axis.id : `Axis ${position + 1} (unnamed)`}
                </option>
              ))}
              {undefinedAxis ? <option value="undefined">{undefinedAxis} (not defined)</option> : null}
            </select>
          </RefModField>
        ) : null}
        {options.axis ? (
          <RefModField help={help.side} label="Side">
            <select
              aria-label={`Axis side for ${name}`}
              onChange={(event) => update({ axis: { ...options.axis, side: event.target.value } })}
              value={options.axis.side}
            >
              <option value="a">A (negative values)</option>
              <option value="b">B (positive values)</option>
            </select>
          </RefModField>
        ) : null}
        {singleFrame ? (
          options.frameCurve ? (
            <p className="refmod-note refmod-fields-row">
              {frameCurveUnsent(entry, refMod)
                ? "Its frame curve isn't sent: this RefMod has one latent frame."
                : "Its frame curve came with the saved request. This RefMod has one latent frame, so the curve only turns it off if it is zero everywhere."}{" "}
              <button className="refmod-text-button" onClick={() => update({ frameCurve: undefined })} type="button">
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
            onChange={(next) => update({ frameCurve: next })}
            resolved={frameCurve}
            token={token}
          />
        )}
      </div>
    </Disclosure>
  );
}

// One request-level setting: its name and guide on the left, its controls on the right.
function CompositionRow({ title, help, helpLabel = `About ${title}`, guide, children }) {
  return (
    <div className="refmod-composition-row">
      <div className="refmod-composition-title">
        <span className="field-label">
          {title}
          <InfoTip label={helpLabel}>{help}</InfoTip>
        </span>
        <RefModGuideLink section={guide} />
      </div>
      <div className="refmod-composition-controls">{children}</div>
    </div>
  );
}

// The request-level composition. Renders nothing when there is nothing to compose and nothing set.
export function RefModComposition({
  selections,
  onSelectionsChange,
  composition,
  onCompositionChange,
  preview,
  imageReferences,
}) {
  const image = imageReferences !== undefined;
  const { token } = useAppContext();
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
  const retention = retentionValue(composition);
  const retentionPreset = RETENTION_PRESETS.find(([, , value]) => retention === value);
  const stepCurve = current.stepCurve;

  // Without a RefMod every setting that is set stays visible and can be reset: the step curve still
  // re-mixes native references and keyframes, and the rest would act on the next RefMod added. On an
  // image the step curve is also offered whenever there is a reference image to re-mix.
  const any = selections.length > 0;
  const showStepCurve = any || Boolean(stepCurve) || imageReferences > 0;
  const scrambled = Number.isInteger(current.scrambleSeed);
  const waiting = !any && (current.retention !== undefined || axes.length > 0 || scrambled);
  if (!showStepCurve && !composition) return null;
  return (
    <Disclosure label="Composition" summary={describeRefModComposition(composition)}>
      <div aria-label="RefMod composition" className="refmod-composition" role="group">
        {waiting ? <p className="refmod-note">Retention, axes and scramble are not sent without a RefMod.</p> : null}
        {image && !any && !imageReferences && stepCurve ? (
          <p className="refmod-note">The step curve is not sent without a RefMod or a reference image.</p>
        ) : null}
        {any || current.retention !== undefined ? (
          <CompositionRow guide="master-retention" help={HELP.retention} title="Master retention">
            <div className="refmod-control-line">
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
              <RefModSlider label="Master retention" onChange={(value) => setComposition({ retention: value })} value={retention} />
            </div>
          </CompositionRow>
        ) : null}
        {showStepCurve ? (
          <CompositionRow
            guide="denoising-step-curve"
            help={(image ? IMAGE_HELP : HELP).stepCurve}
            helpLabel="About the step curve"
            title="Denoising-step curve"
          >
            <label className="refmod-check">
              <input
                aria-label="Use a step curve"
                checked={Boolean(stepCurve)}
                onChange={(event) => setComposition({ stepCurve: event.target.checked ? { ...UPSTREAM_NODE_DEFAULT_CURVE } : undefined })}
                type="checkbox"
              />
              Re-mix every reference per denoising step
            </label>
            {image ? <p className="refmod-note">This also changes your reference images, not only the RefMods.</p> : null}
            {stepCurve ? (
              <>
                <EnvelopeEditor
                  curve={stepCurve}
                  exportName="step-curve"
                  label="Step curve"
                  onChange={(next) => setComposition({ stepCurve: next })}
                  points={resolved?.stepCurve}
                  previewLabel="Step curve preview"
                  token={token}
                />
                {resolved?.imageSlots?.stepMixes ? (
                  <p className="refmod-note">
                    Strength at each of the {resolved.imageSlots.stepMixes.length} denoising steps:{" "}
                    {resolved.imageSlots.stepMixes.map((mix) => mix.toFixed(2)).join(", ")}
                  </p>
                ) : null}
                {stepCurve.direction === FLAT_CURVE.direction && stepCurve.shape === FLAT_CURVE.shape && stepCurve.value >= 1 ? (
                  <p className="refmod-note">A flat curve at 1 leaves every step unchanged.</p>
                ) : null}
              </>
            ) : null}
          </CompositionRow>
        ) : null}
        {any || axes.length ? (
          <CompositionRow guide="ab-axes" help={HELP.axes} title="A/B axes">
            {axes.map((axis, index) => (
              <div className="refmod-axis" key={index}>
                <input
                  aria-label={`Axis ${index + 1} name`}
                  onChange={(event) => renameAxis(index, event.target.value)}
                  placeholder="Axis name"
                  type="text"
                  value={axis.id}
                />
                <RefModSlider
                  ends={["A", "B"]}
                  label={`Axis ${axis.id || index + 1} value`}
                  min="-1"
                  onChange={(value) => setComposition({ axes: axes.map((item, i) => (i === index ? { ...item, value } : item)) })}
                  value={axis.value}
                />
                <button aria-label={`Remove axis ${axis.id || index + 1}`} className="icon-btn" onClick={() => removeAxis(index)} type="button">
                  <Icon.Close size={15} />
                </button>
              </div>
            ))}
            {axes.length ? <p className="refmod-note">Put a RefMod on an axis in that RefMod&rsquo;s Options.</p> : null}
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
          </CompositionRow>
        ) : null}
        {any || scrambled ? (
          <CompositionRow guide="scramble" help={HELP.scramble} title="Scramble">
            <div className="refmod-control-line">
              <label className="refmod-check">
                <input
                  aria-label="Scramble RefMods"
                  checked={scrambled}
                  onChange={(event) => setComposition({ scrambleSeed: event.target.checked ? 0 : undefined })}
                  type="checkbox"
                />
                Shuffle the RefMods and keep a seeded subset
              </label>
              {scrambled ? (
                <label className="refmod-inline-field">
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
            </div>
          </CompositionRow>
        ) : null}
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
      </div>
    </Disclosure>
  );
}

export function RefModPromptHint({ hint, onApply }) {
  if (!hint) return null;
  return (
    <div className="refmod-prompt-hint">
      <span className="field-label">
        Prompt hint
        <InfoTip label="About the prompt hint">{HELP.promptHint}</InfoTip>
      </span>
      <q>{hint}</q>
      <RefModGuideLink section="prompt-hints" />
      <button className="secondary-action" onClick={() => onApply(hint)} type="button">
        Apply hint to prompt
      </button>
    </div>
  );
}
