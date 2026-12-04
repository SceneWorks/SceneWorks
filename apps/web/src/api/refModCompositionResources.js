import { apiFetch } from "../api.js";

// MiniMax-H3 RefMod composition routes (SW-6059): the draft resolver the studios' previews and
// totals come from, and the portable curve-preset import/export. Kept apart from the RefMod catalog
// routes (refModsResources.js): these never touch the catalog's own entries.
const post = (path, token, body, options = {}) =>
  apiFetch(path, token, { ...options, method: "POST", body: JSON.stringify(body) });

export const refModCompositionApi = {
  /** Resolve a draft video or H3-Image payload's RefMods and composition (blocks, tokens, curves, hint, image slots). */
  compose: (token, draft, options = {}) => post("/api/v1/video/ref-mods/compose", token, draft, options),
  /** Import a curve preset: `{ data }` (base64 PNG/JSON file bytes) or `{ legacyName }`. */
  importCurve: (token, body, options = {}) =>
    post("/api/v1/video/ref-mods/curves/import", token, body, options),
  /** Export a curve as `{ curve, format: "png" | "json", name? }` → `{ fileName, mimeType, data }`. */
  exportCurve: (token, body, options = {}) =>
    post("/api/v1/video/ref-mods/curves/export", token, body, options),
};
