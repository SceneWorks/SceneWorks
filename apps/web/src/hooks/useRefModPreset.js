import { useEffect, useState } from "react";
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
 * The preset a job names. A carried preset is not named: the API would merge the rest of it, which
 * belongs to the other studio's model.
 */
export const jobPresetId = (preset) => (preset && !preset.refModsOnly ? preset.id : null);

/**
 * How a studio restores the RefMods and composition of a saved preset (SW-6059; both studios since
 * SW-7368). `fields` are its `presetDefaultFields`. The RefMods are capped at `cap` (the model's
 * `limits.maxRefMods`) and, once the catalog has loaded, reduced to the ones it lists; `notice` then
 * names the ones left out.
 */
export function useRefModPreset({ catalog, cap, setSelections, setComposition }) {
  const [notice, setNotice] = useState("");
  const [check, setCheck] = useState(0);
  useEffect(() => {
    if (!check || catalog.status !== "ready") return;
    const listed = new Set(catalog.refMods.map((refMod) => refMod.id));
    setSelections((current) => {
      const dropped = current.filter((entry) => !listed.has(entry.id)).map((entry) => entry.id);
      setNotice(
        dropped.length
          ? `This preset names RefMods that are not in your catalog, so they were left out: ${dropped.join(", ")}.`
          : "",
      );
      return dropped.length ? current.filter((entry) => listed.has(entry.id)) : current;
    });
    setCheck(0);
  }, [check, catalog.status, catalog.refMods, setSelections]);
  const fields = [
    [
      "refModIds",
      canonicalSetter(setSelections, (value) => {
        setCheck((n) => n + 1);
        // Editing form: "None" restores an in-progress edit, unnamed-axis membership included.
        return presetRefModSelections(normalizeRefModSelections(value, cap, { editing: true }));
      }),
    ],
    ["refModComposition", canonicalSetter(setComposition, editableRefModComposition)],
  ];
  return { notice, fields };
}
