import React from "react";
import { useAppStatic } from "../context/AppContext.js";
import { useRefModCatalog } from "../hooks/useRefModCatalog.js";

// The RefMods a saved image or video was rendered with (SW-7367), from its recipe's `refModIds`. The
// record holds ids and strengths; names come from the catalog, and a RefMod deleted since keeps its
// id. Loaded lazily by the asset panels, for assets that record RefMods.
export default function RefModsUsed({ asset }) {
  const { token } = useAppStatic();
  const recorded = asset?.recipe?.normalizedSettings?.refModIds;
  const { refMods } = useRefModCatalog({ token, projectId: asset?.projectId ?? "" });
  if (!Array.isArray(recorded) || !recorded.length) return null;
  const names = new Map(refMods.map((refMod) => [refMod.id, refMod.name]));
  return (
    <div aria-label="RefMods used" className="refmods-used" role="note">
      {`RefMods: ${recorded
        .map(({ id, strength }) => {
          const value = Number(strength ?? 1);
          return `${names.get(id) || id} (${value === 0 ? "off, strength 0" : `strength ${value.toFixed(2)}`})`;
        })
        .join(", ")}`}
    </div>
  );
}
