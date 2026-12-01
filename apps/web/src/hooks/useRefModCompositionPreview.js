import { useEffect, useMemo, useState } from "react";
import { refModCompositionApi } from "../api/refModCompositionResources.js";
import { isAbortError } from "../api.js";
import { errorMessage } from "../errorMessage.js";

// The engine-resolved preview of a draft RefMod composition (SW-6059): effective blocks, the
// expanded token total (copies and native references included), curve samples and the prompt
// hint, from POST /api/v1/video/ref-mods/compose. Re-resolved (debounced) whenever the draft
// changes; an older response never overwrites a newer draft's.
export const REF_MOD_PREVIEW_DEBOUNCE_MS = 250;

export function useRefModCompositionPreview({ token, draft, enabled = true }) {
  const [state, setState] = useState({ status: "idle", preview: null, error: "" });
  const key = useMemo(() => (enabled && draft ? JSON.stringify(draft) : ""), [enabled, draft]);

  useEffect(() => {
    if (!key) {
      setState({ status: "idle", preview: null, error: "" });
      return undefined;
    }
    const controller = new AbortController();
    setState((current) => ({ ...current, status: "loading" }));
    const timer = setTimeout(() => {
      refModCompositionApi
        .compose(token, JSON.parse(key), { signal: controller.signal })
        .then((preview) => setState({ status: "ready", preview, error: "" }))
        .catch((err) => {
          if (isAbortError(err)) return;
          setState({ status: "error", preview: null, error: errorMessage(err, "Couldn't resolve the RefMod composition.") });
        });
    }, REF_MOD_PREVIEW_DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [token, key]);

  return state;
}
