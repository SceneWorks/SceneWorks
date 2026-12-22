import { apiFetch } from "../api.js";

// The server-side licence acknowledgment of any model. Kept out of api/yue2.js because the app shell
// checks it before every download and needs nothing else from the YuE2 client.

const enc = encodeURIComponent;

// GET/PUT/DELETE /api/v1/models/:id/license-acknowledgment → { modelId, required, termsSha256,
// terms, acknowledged, acknowledgment }. The acknowledgment is stored server-side for the entry's CURRENT
// terms, so it survives a relaunch and lapses when the terms change.
export function getLicenseAcknowledgment(modelId, token) {
  return apiFetch(`/api/v1/models/${enc(modelId)}/license-acknowledgment`, token);
}

// UIs pass the hydrated commitment so an old notice cannot accept unseen new terms.
export function putLicenseAcknowledgment(modelId, token, termsSha256) {
  return apiFetch(`/api/v1/models/${enc(modelId)}/license-acknowledgment`, token, {
    method: "PUT",
    ...(termsSha256 ? { headers: { "If-Match": `"${termsSha256}"` } } : {}),
  });
}

export function deleteLicenseAcknowledgment(modelId, token) {
  return apiFetch(`/api/v1/models/${enc(modelId)}/license-acknowledgment`, token, { method: "DELETE" });
}
