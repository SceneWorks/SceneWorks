import React from "react";
import { useAppStatic } from "../context/AppContext.js";
import { useRefModCatalog } from "../hooks/useRefModCatalog.js";
import { CURVE_DIRECTIONS, retentionValue } from "../refModComposition.js";
import { refModChangedSincePin, refModDisplayName } from "../refMods.js";
import "./RefMods.css";

const curveText = ({ direction, shape, value }) =>
  `${(CURVE_DIRECTIONS.find(([id]) => id === direction)?.[1] ?? direction).toLowerCase()}, ${shape}, ${Number(value ?? 1).toFixed(2)}`;

const FRAME_CURVE_LABELS = { controlPoints: "control points", perFrame: "per frame" };

function selectionText(entry, refMod, status) {
  const { strength, options = {} } = entry;
  const value = Number(strength ?? 1);
  const { copies = 1, axis, frameCurve } = options;
  const parts = [
    value === 0 ? "off, strength 0" : `strength ${value.toFixed(2)}`,
    copies > 1 && `${copies} copies`,
    axis && `axis ${axis.axis} side ${String(axis.side).toUpperCase()}`,
    frameCurve && `frame curve ${FRAME_CURVE_LABELS[frameCurve.type] ?? curveText(frameCurve)}`,
    status === "ready" && !refMod ? "no longer saved" : refModChangedSincePin(refMod, entry) && "changed since",
  ];
  return `${refModDisplayName(refMod, entry)} (${parts.filter(Boolean).join(", ")})`;
}

function compositionText(composition) {
  const { retention, axes = [], scrambleSeed, stepCurve } = composition ?? {};
  return [
    retention !== undefined && `retention ${retentionValue(composition).toFixed(2)}`,
    ...axes.map(({ id, value }) => `axis ${id} ${Number(value).toFixed(2)}`),
    scrambleSeed >= 0 && `scramble seed ${scrambleSeed}`,
    stepCurve && `step curve ${curveText(stepCurve)}`,
  ]
    .filter(Boolean)
    .join("; ");
}

// The RefMods and composition a saved image or video was rendered with (SW-7367, SW-7368), from its
// recipe's `refModIds` and `refModComposition`. The catalog's current name wins over the recorded one,
// and a RefMod deleted or re-created since is marked, since replaying the recipe would be refused.
// Loaded lazily by the asset panels, for assets that record them.
export default function RefModsUsed({ asset }) {
  const { token } = useAppStatic();
  const { refModIds, refModComposition } = asset?.recipe?.normalizedSettings ?? {};
  const { refMods, status } = useRefModCatalog({ token, projectId: asset?.projectId ?? "" });
  const recorded = Array.isArray(refModIds) ? refModIds : [];
  const composition = compositionText(refModComposition);
  if (!recorded.length && !composition) return null;
  const catalog = new Map(refMods.map((refMod) => [refMod.id, refMod]));
  return (
    <div aria-label="RefMods used" className="refmods-used" role="note">
      {recorded.length ? (
        <div>{`RefMods: ${recorded.map((entry) => selectionText(entry, catalog.get(entry.id), status)).join(", ")}`}</div>
      ) : null}
      {composition ? <div>{`RefMod composition: ${composition}`}</div> : null}
    </div>
  );
}
