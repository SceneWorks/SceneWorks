import React from "react";
import { useAppStatic } from "../context/AppContext.js";
import { useRefModCatalog } from "../hooks/useRefModCatalog.js";
import { refModChangedSincePin, refModDisplayName } from "../refMods.js";

// The RefMods a saved image or video was rendered with (SW-7367), from its recipe's `refModIds`. The
// record holds ids, strengths and names; the catalog's current name wins, and a RefMod deleted or
// re-created since is marked, since replaying the recipe would be refused. Loaded lazily by the asset
// panels, for assets that record RefMods.
export default function RefModsUsed({ asset }) {
  const { token } = useAppStatic();
  const recorded = asset?.recipe?.normalizedSettings?.refModIds;
  const { refMods, status } = useRefModCatalog({ token, projectId: asset?.projectId ?? "" });
  if (!Array.isArray(recorded) || !recorded.length) return null;
  const catalog = new Map(refMods.map((refMod) => [refMod.id, refMod]));
  return (
    <div aria-label="RefMods used" className="refmods-used" role="note">
      {`RefMods: ${recorded
        .map((entry) => {
          const refMod = catalog.get(entry.id);
          const value = Number(entry.strength ?? 1);
          const since =
            status === "ready" && !refMod ? ", no longer saved" : refModChangedSincePin(refMod, entry) ? ", changed since" : "";
          return `${refModDisplayName(refMod, entry)} (${value === 0 ? "off, strength 0" : `strength ${value.toFixed(2)}`}${since})`;
        })
        .join(", ")}`}
    </div>
  );
}
