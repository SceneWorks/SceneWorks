import { useEffect, useState } from "react";

// sc-13366: the per-style tailored subject prompts (also used to generate the preview thumbnails,
// sc-13135). Surfaced in the Image Studio as a single per-style "Try:" hint when a style is selected.
// They are 9 KB compressed and only that hint reads them, so they load when a style is first picked.
let prompts = null;
let loading = null;

export function loadStyleHints() {
  loading ??= import("./styleThumbnailPrompts.json").then((module) => {
    prompts = module.default.prompts;
  }).catch((error) => {
    loading = null; // a later pick tries again
    throw error;
  });
  return loading;
}

/**
 * The tailored subject prompt for a style id (the same prompt used to generate that style's preview
 * thumbnail), or null when the id is empty/unmapped or the prompts have not loaded. Resolves both
 * sub-style ids and group ids (the map covers all 286 catalog ids).
 */
export function styleHintForId(id) {
  const hint = id ? prompts?.[id] : null;
  return typeof hint === "string" && hint.trim() ? hint : null;
}

/** `styleHintForId`, loading the prompts for the first style picked. Null until they arrive. */
export function useStyleHint(id) {
  const [, setLoaded] = useState(prompts !== null);
  useEffect(() => {
    if (!id || prompts) return undefined;
    let live = true;
    // Without the prompts the studio keeps its general suggestions, so a failed load needs no notice.
    loadStyleHints().then(() => { if (live) setLoaded(true); }, () => {});
    return () => { live = false; };
  }, [id]);
  return styleHintForId(id);
}
