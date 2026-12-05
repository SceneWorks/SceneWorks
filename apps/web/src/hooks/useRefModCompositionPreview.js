import { useEffect, useMemo, useState } from "react";
import { refModCompositionApi } from "../api/refModCompositionResources.js";
import { isAbortError, isReauthenticating, isThrottled, isUnauthorized } from "../api.js";
import { errorMessage } from "../errorMessage.js";

// The engine-resolved preview of a draft RefMod composition (SW-6059, SW-7368): effective blocks, the
// expanded token total (copies and native references included), curve samples and the prompt
// hint, from POST /api/v1/video/ref-mods/compose. Re-resolved (debounced) whenever the draft
// changes; an older response never overwrites a newer draft's. `draft` is the draft `preview` is of,
// which while loading is the previous one. `refMods` is the studio's RefMod catalog: a selected entry that
// changes there (relinked, re-created, renamed) is resolved again.
//
// `error` is the API's refusal of the draft, and blocks the render. `unavailable` means it gave no
// verdict (not running, restarting, or failing): that blocks nothing, because submission checks the
// same rules, and the preview retries until it has an answer.
export const REF_MOD_PREVIEW_DEBOUNCE_MS = 250;
export const REF_MOD_PREVIEW_RETRY_MS = 2000;
const MAX_RETRY_MS = 30000;

const isRefusal = (err) =>
  err?.status >= 400 && err.status < 500 && err.status !== 408 && !isUnauthorized(err) && !isThrottled(err);

export function useRefModCompositionPreview({ token, draft, refMods, enabled = true }) {
  const [state, setState] = useState({ status: "idle", preview: null, draft: null, error: "" });
  const key = useMemo(() => (enabled && draft ? JSON.stringify(draft) : ""), [enabled, draft]);
  const selected = JSON.stringify(
    (key && draft.refModIds ? draft.refModIds : []).map(({ id }) => refMods.find((refMod) => refMod.id === id) ?? null),
  );

  useEffect(() => {
    if (!key) {
      setState({ status: "idle", preview: null, draft: null, error: "" });
      return undefined;
    }
    const controller = new AbortController();
    setState((current) => ({ ...current, status: "loading" }));
    const resolving = JSON.parse(key);
    let timer;
    const resolve = (retryMs) => {
      refModCompositionApi
        .compose(token, resolving, { signal: controller.signal })
        .then((preview) => setState({ status: "ready", preview, draft: resolving, error: "" }))
        .catch((err) => {
          if (isAbortError(err) || controller.signal.aborted) return;
          const failed = { preview: null, draft: null };
          if (isRefusal(err)) {
            setState({ ...failed, status: "error", error: errorMessage(err, "Couldn't resolve the RefMod composition.") });
            return;
          }
          setState({
            ...failed,
            status: "unavailable",
            error: "Couldn't check the composition just now. It is checked again when you generate.",
          });
          // The access gate has this one; a new token resolves again.
          if (isReauthenticating(err)) return;
          timer = setTimeout(() => resolve(Math.min(retryMs * 2, MAX_RETRY_MS)), retryMs);
        });
    };
    timer = setTimeout(() => resolve(REF_MOD_PREVIEW_RETRY_MS), REF_MOD_PREVIEW_DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [token, key, selected]);

  return state;
}
