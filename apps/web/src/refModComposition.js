// MiniMax-H3 RefMod composition in Video Studio (SW-6059) and Image Studio (SW-7368).
//
// The studio owns the EDITING state only. The wire objects are the engine's own types —
// `refModIds[i].options` is `RefModEntryOptions` ({ copies?, axis?: { axis, side }, frameCurve? }),
// `refModComposition` is `RefModComposition` ({ retention?, axes?, scrambleSeed?, stepCurve? }) —
// and every effective value the studio shows (blocks, token totals, curve samples, prompt hints)
// comes from the API's draft resolver (POST /api/v1/video/ref-mods/compose), which runs the
// engine resolver. Nothing here re-implements composition math: these helpers only keep a draft
// well-formed and canonical so a saved, restored or replayed request reads back identically.

// Upstream's curve vocabulary (`CURVE_DIRECTIONS` / `CURVE_SHAPES`), in upstream order — the menu
// choices; the engine validates the value.
export const CURVE_DIRECTIONS = Object.freeze([
  ["constant", "Constant"],
  ["concept_at_start", "Concept at start"],
  ["concept_at_middle", "Concept at middle"],
  ["concept_at_end", "Concept at end"],
  ["concept_at_ends", "Concept at both ends"],
]);
export const CURVE_SHAPES = Object.freeze([
  "linear",
  "ease",
  "sigmoid",
  "tanh",
  "quadratic",
  "cubic",
  "exponential",
  "stair",
  "elastic",
  "bump",
  "dip",
]);
// Upstream's master-retention presets (`fully_preserved` … `weak_reference`).
export const RETENTION_PRESETS = Object.freeze([
  ["fully_preserved", "Fully preserved", 1],
  ["partially_preserved", "Partially preserved", 0.7],
  ["attribute_transfer", "Attribute transfer", 0.4],
  ["weak_reference", "Weak reference", 0.15],
]);
// The pre-split single-name curves upstream still reads.
export const LEGACY_CURVE_NAMES = Object.freeze(["flat", "fade_in", "fade_out", "bump", "dip"]);
export const MAX_REF_MOD_COPIES = 10;
export const MAX_REF_MOD_AXES = 16;
export const MAX_SCRAMBLE_SEED = 2147483647;
// The flat curve (no weighting) and upstream's Apply/Step-Curve node default.
export const FLAT_CURVE = Object.freeze({ direction: "constant", shape: "linear", value: 1 });
export const UPSTREAM_NODE_DEFAULT_CURVE = Object.freeze({ direction: "concept_at_end", shape: "ease", value: 1 });

const SHA256 = /^[0-9a-f]{64}$/;
const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const finite = (value) => typeof value === "number" && Number.isFinite(value);

/** Whether a value is a 64-character lowercase hex SHA-256 (an `artifactSha256` pin). */
export function isArtifactSha256(value) {
  return typeof value === "string" && SHA256.test(value);
}

function normalizeEnvelope(value) {
  if (!isObject(value)) return null;
  if (typeof value.direction !== "string" || typeof value.shape !== "string") return null;
  const curve = { direction: value.direction, shape: value.shape, value: finite(value.value) ? value.value : 1 };
  return curve;
}

function normalizeFrameCurve(value) {
  if (!isObject(value)) return null;
  if (value.type === "envelope") {
    const envelope = normalizeEnvelope(value);
    return envelope ? { type: "envelope", ...envelope } : null;
  }
  // A malformed list is dropped whole, never thinned: a thinned curve would be a different curve.
  if (value.type === "controlPoints" && Array.isArray(value.points) && value.points.length) {
    const valid = value.points.every((point) => Array.isArray(point) && point.length === 2 && point.every(finite));
    return valid ? { type: "controlPoints", points: value.points.map(([x, y]) => [x, y]) } : null;
  }
  if (value.type === "perFrame" && Array.isArray(value.values) && value.values.length) {
    return value.values.every(finite) ? { type: "perFrame", values: [...value.values] } : null;
  }
  return null;
}

/**
 * A selection's per-RefMod options in canonical wire form, or `undefined` for the identity row
 * (one copy, no axis, no frame curve) so an untouched selection stays `{ id, strength }`.
 */
export function normalizeRefModOptions(value) {
  if (!isObject(value)) return undefined;
  const options = {};
  if (Number.isInteger(value.copies) && value.copies >= 1 && value.copies <= MAX_REF_MOD_COPIES && value.copies !== 1) {
    options.copies = value.copies;
  }
  if (isObject(value.axis) && typeof value.axis.axis === "string" && value.axis.axis.trim() && ["a", "b"].includes(value.axis.side)) {
    options.axis = { axis: value.axis.axis, side: value.axis.side };
  }
  const frameCurve = normalizeFrameCurve(value.frameCurve);
  if (frameCurve) options.frameCurve = frameCurve;
  return Object.keys(options).length ? options : undefined;
}

/**
 * A selection's per-RefMod options in EDITING form: canonical, except that an axis membership keeps
 * the index of the axis it belongs to (`axis: { axis, side, index }`), even while that axis has no
 * name. The composition panel tracks membership by that index, so renaming an axis — through an
 * empty name — never orphans its RefMods. `normalizeRefModOptions` drops the index and any unnamed
 * axis, and is what is sent, saved and replayed.
 */
export function editableRefModOptions(value) {
  const options = normalizeRefModOptions(value) ?? {};
  const axis = value?.axis;
  if (isObject(axis) && Number.isInteger(axis.index) && axis.index >= 0 && ["a", "b"].includes(axis.side)) {
    options.axis = { axis: typeof axis.axis === "string" ? axis.axis : "", side: axis.side, index: axis.index };
  }
  return Object.keys(options).length ? options : undefined;
}

/**
 * The index in `axes` of the axis a RefMod's `axis` membership names: its tracked index while that
 * axis exists, else the first axis with its name; `-1` when it is on no axis (or an undefined one).
 */
export function refModAxisIndex(axis, axes) {
  if (!isObject(axis)) return -1;
  const list = Array.isArray(axes) ? axes : [];
  if (Number.isInteger(axis.index) && axis.index >= 0 && axis.index < list.length) return axis.index;
  if (typeof axis.axis !== "string" || !axis.axis.trim()) return -1;
  return list.findIndex((item) => item?.id === axis.axis);
}

/**
 * The request-level composition in canonical wire form, or `null` for the identity composition
 * (full retention, no axes, scrambling off, no step curve) so an untouched request carries none.
 * A legacy retention preset name is kept as authored (the engine reads it); `-1` / absent scramble
 * seeds are off.
 */
export function normalizeRefModComposition(value) {
  if (!isObject(value)) return null;
  const composition = {};
  if (finite(value.retention) && value.retention !== 1) {
    composition.retention = value.retention;
  } else if (typeof value.retention === "string" && RETENTION_PRESETS.some(([name]) => name === value.retention)) {
    composition.retention = value.retention;
  }
  if (Array.isArray(value.axes)) {
    const axes = value.axes
      .filter((axis) => isObject(axis) && typeof axis.id === "string" && axis.id.trim() && finite(axis.value))
      .map((axis) => ({ id: axis.id, value: axis.value }));
    if (axes.length) composition.axes = axes;
  }
  if (Number.isInteger(value.scrambleSeed) && value.scrambleSeed >= 0) {
    composition.scrambleSeed = value.scrambleSeed;
  }
  const stepCurve = normalizeEnvelope(value.stepCurve);
  if (stepCurve) composition.stepCurve = stepCurve;
  return Object.keys(composition).length ? composition : null;
}

/**
 * The canonical composition a request or preset with `refModCount` RefMods carries. Retention, axes
 * and scrambling act on RefMods only; the step curve also re-mixes native references and keyframes,
 * so it is kept without any RefMod.
 */
export function outgoingRefModComposition(value, refModCount) {
  const composition = normalizeRefModComposition(value);
  if (refModCount > 0 || !composition) return composition;
  return composition.stepCurve ? { stepCurve: composition.stepCurve } : null;
}

/**
 * The request-level composition in EDITING form: canonical, except that axes the user is still
 * naming (an empty id) are kept, so undoing a preset puts an in-progress edit back unchanged.
 */
export function editableRefModComposition(value) {
  const composition = normalizeRefModComposition(value);
  if (!isObject(value) || !Array.isArray(value.axes)) return composition;
  const axes = value.axes
    .filter((axis) => isObject(axis) && typeof axis.id === "string" && finite(axis.value))
    .map((axis) => ({ id: axis.id, value: axis.value }));
  return axes.length ? { ...(composition ?? {}), axes } : composition;
}

/**
 * Why the draft cannot be sent while a RefMod sits on an axis that has no name, or "" (SW-6062).
 * The wire form drops an unnamed axis and its membership, which would send that RefMod at full
 * strength instead of on its axis side — so Generate is blocked until the axis is named or the
 * RefMod is taken off it. `names` maps a RefMod id to its display name.
 */
export function unnamedAxisRefModMessage(selections, composition, names = new Map()) {
  const axes = Array.isArray(composition?.axes) ? composition.axes : [];
  for (const entry of selections ?? []) {
    const index = refModAxisIndex(entry?.options?.axis, axes);
    if (index < 0 || String(axes[index]?.id ?? "").trim()) continue;
    const name = names.get(entry.id) || entry.id;
    return `“${name}” is on axis ${index + 1}, which has no name. Name axis ${index + 1} or set ${name}'s A/B axis to No axis — otherwise it would be sent at full strength, off its axis.`;
  }
  return "";
}

/** The retention a composition applies, as a number (a preset name resolved to its value). */
export function retentionValue(composition) {
  const retention = composition?.retention;
  if (finite(retention)) return retention;
  const preset = RETENTION_PRESETS.find(([name]) => name === retention);
  return preset ? preset[2] : 1;
}

/** The axis ids the composition defines, in order. */
export function compositionAxisIds(composition) {
  return (composition?.axes ?? []).map((axis) => axis.id);
}

/**
 * Append upstream's prompt hint to the prompt — ONLY on an explicit user action. Returns the prompt
 * unchanged when the hint is empty or already present.
 */
export function applyPromptHint(prompt, hint) {
  const text = String(hint ?? "").trim();
  const current = String(prompt ?? "");
  if (!text || current.includes(text)) return current;
  const base = current.trimEnd();
  return base ? `${base}${/[.!?;]$/.test(base) ? " " : ". "}${text}` : text;
}

/** An SVG polyline `points` string for curve samples (`[{ x, y }]`, both in 0..1). */
export function curvePolyline(points, width, height, pad = 4) {
  if (!Array.isArray(points) || !points.length) return "";
  const usableW = width - 2 * pad;
  const usableH = height - 2 * pad;
  const at = (point) => {
    const y = Math.min(1, Math.max(0, Number(point.y)));
    return `${(pad + Number(point.x) * usableW).toFixed(1)},${(pad + (1 - y) * usableH).toFixed(1)}`;
  };
  return (points.length === 1 ? [{ ...points[0], x: 0 }, { ...points[0], x: 1 }] : points).map(at).join(" ");
}

/** Parse "x:y, x:y" control points text; `null` when malformed. */
export function parseControlPoints(text) {
  const parts = String(text ?? "").split(/[,\n]/).map((part) => part.trim()).filter(Boolean);
  if (!parts.length) return null;
  const points = [];
  for (const part of parts) {
    const match = part.split(":").map((value) => Number(value.trim()));
    if (match.length !== 2 || !match.every(Number.isFinite)) return null;
    points.push(match);
  }
  return points;
}

/** Format control points as "x:y, x:y". */
export function formatControlPoints(points) {
  return (points ?? []).map(([x, y]) => `${x}:${y}`).join(", ");
}

/** Parse "v, v, v" per-frame values; `null` when malformed. */
export function parsePerFrameValues(text) {
  const parts = String(text ?? "").split(/[,\s]+/).map((part) => part.trim()).filter(Boolean);
  if (!parts.length) return null;
  const values = parts.map(Number);
  return values.every(Number.isFinite) ? values : null;
}

/** Decode a base64 string into a Blob of `mimeType` (an exported curve preset). */
export function base64Blob(data, mimeType) {
  const binary = atob(data);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type: mimeType });
}

/** Encode an ArrayBuffer as base64 (a curve preset file to import). */
export function arrayBufferBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

const FRAME_CURVE_LABELS = { envelope: "Envelope curve", controlPoints: "Control-point curve", perFrame: "Per-frame curve" };

/** One line for a RefMod's own options, so its closed card says what is set: "2 copies · mood B". */
export function describeRefModOptions(options, axes = []) {
  const parts = [];
  if ((options?.copies ?? 1) > 1) parts.push(`${options.copies} copies`);
  if (options?.axis) {
    const axis = axes[refModAxisIndex(options.axis, axes)];
    parts.push(`${axis?.id.trim() || options.axis.axis || "unnamed axis"} ${options.axis.side.toUpperCase()}`);
  }
  if (options?.frameCurve) parts.push(FRAME_CURVE_LABELS[options.frameCurve.type]);
  return parts.join(" · ") || "Default";
}

/** One line for the request-level composition: "Retention 0.40 · Step curve · 1 axis · Scramble 42". */
export function describeRefModComposition(composition) {
  const parts = [];
  if (composition?.retention !== undefined) parts.push(`Retention ${retentionValue(composition).toFixed(2)}`);
  if (composition?.stepCurve) parts.push("Step curve");
  if (composition?.axes?.length) parts.push(composition.axes.length === 1 ? "1 axis" : `${composition.axes.length} axes`);
  if (Number.isInteger(composition?.scrambleSeed)) parts.push(`Scramble ${composition.scrambleSeed}`);
  return parts.join(" · ") || "Default";
}
