import { useEffect, useRef, useState } from "react";
import { editableRefModComposition, outgoingRefModComposition } from "../refModComposition.js";
import { workflowModelType } from "../presetUtils.js";
import { maxRefModsForModel, normalizeRefModSelections } from "../videoModelLimits.js";

// A RefMod composition preset names each RefMod by its catalog id with its strength and options,
// never what an accepted request recorded about it (the pinned file, its latent digest, the name it
// had): a preset is reused later, and the API records those again for whatever the id resolves to
// when the job is submitted (SW-6059, SW-7369). Replays keep them; presets do not.
function presetRefModSelections(selections) {
  return selections.map(({ artifactSha256: _pin, latentSha256: _latent, name: _name, ...selection }) => selection);
}

const sameJson = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// Preset-default setters receive an UPDATER (`applyPresetDefault` / `clearPresetDefault` hand
// them `current => next`). Each one below canonicalizes `next`, and keeps the very same object
// when it already is canonical, so "None" can still put the user's earlier value back.
function canonicalSetter(setState, canonical) {
  return (updater) =>
    setState((current) => {
      const next = typeof updater === "function" ? updater(current) : updater;
      if (next === current) return current;
      const value = canonical(next);
      return sameJson(value, next) ? next : value;
    });
}

/** The preset defaults that record a studio's RefMods and composition; none when neither is set. */
export function refModPresetDefaults(selections, composition) {
  const refModIds = presetRefModSelections(normalizeRefModSelections(selections));
  const refModComposition = outgoingRefModComposition(composition, refModIds.length);
  return {
    ...(refModIds.length ? { refModIds } : {}),
    ...(refModComposition ? { refModComposition } : {}),
  };
}

/**
 * The other studio's preset as this one offers it (SW-7368), or null when there is nothing to carry:
 * only its RefMods and composition, for a `model` that takes RefMods. A video preset's size, steps,
 * prompt and LoRAs mean nothing on an image, and the reverse.
 */
export function carriedRefModPreset(preset, model) {
  const { refModIds, refModComposition } = preset.defaults ?? {};
  if (
    preset.kind === "general" ||
    !maxRefModsForModel(model) ||
    !(refModIds?.length || refModComposition) ||
    workflowModelType(preset.workflow) === model.type
  ) {
    return null;
  }
  return {
    id: preset.id,
    name: `${preset.name} (RefMods only)`,
    scope: preset.scope,
    workflow: preset.workflow,
    refModsOnly: true,
    defaults: { ...(refModIds?.length ? { refModIds } : {}), ...(refModComposition ? { refModComposition } : {}) },
  };
}

/**
 * `defaults` as a studio applies them: its RefMods without pins, even from a preset file that has
 * some. A preset saved with RefMods and no composition means the default one, not whatever the
 * preset or draft before it left behind.
 */
export const appliedPresetDefaults = (defaults = {}) =>
  defaults.refModIds
    ? {
        ...defaults,
        refModIds: presetRefModSelections(normalizeRefModSelections(defaults.refModIds, { editing: true })),
        refModComposition: defaults.refModComposition ?? null,
      }
    : defaults;

/**
 * The preset a job names. A carried preset is not named: the API would merge the rest of it, which
 * belongs to the other studio's model.
 */
export const jobPresetId = (preset) => (preset && !preset.refModsOnly ? preset.id : null);

/**
 * How a studio restores the RefMods and composition of a saved preset (SW-6059; both studios since
 * SW-7368). `fields` are its `presetDefaultFields`. Once the catalog has loaded, the RefMods
 * are reduced to the ones it lists, and `notice` names the ones left out. More than the model takes are
 * all kept: the studio says how many to remove, and the user chooses which.
 */
export function useRefModPreset({ catalog, setSelections, setComposition }) {
  const [notice, setNotice] = useState("");
  const [check, setCheck] = useState(0);
  // The preset's value and what the catalog left of it. While the studio still holds the latter, preset
  // setters are given the former, which is the value "None" and the next preset compare against.
  const reduced = useRef(null);
  useEffect(() => {
    if (!check || catalog.status !== "ready") return;
    // A pinned RefMod came back with "None" from a replay, not from the preset. The studio itself
    // refuses it when it is gone or changed.
    const listed = new Set(catalog.refMods.map((refMod) => refMod.id));
    const kept = (entry) => entry.artifactSha256 || listed.has(entry.id);
    setSelections((current) => {
      const dropped = current.filter((entry) => !kept(entry)).map((entry) => entry.id);
      setNotice(
        dropped.length
          ? `This preset names RefMods that are not in your catalog, so they were left out: ${dropped.join(", ")}.`
          : "",
      );
      if (!dropped.length) return current;
      reduced.current = { applied: current, left: current.filter(kept) };
      return reduced.current.left;
    });
    setCheck(0);
  }, [check, catalog.status, catalog.refMods, setSelections]);
  const setPresetSelections = (updater) =>
    setSelections((current) => {
      const applied = reduced.current?.left === current ? reduced.current.applied : current;
      const next = updater(applied);
      return next === applied ? current : next;
    });
  const fields = [
    [
      "refModIds",
      canonicalSetter(setPresetSelections, (value) => {
        setCheck((n) => n + 1);
        // Editing form: "None" restores an in-progress edit, unnamed-axis membership and a replay's
        // pins included. A preset's own pins are already gone (`appliedPresetDefaults`).
        return normalizeRefModSelections(value, { editing: true });
      }),
    ],
    ["refModComposition", canonicalSetter(setComposition, editableRefModComposition)],
  ];
  return { notice, fields };
}
