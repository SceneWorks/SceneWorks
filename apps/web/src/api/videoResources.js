import { apiFetch } from "../api.js";

const sequencePath = (projectId, tipId, family) =>
  `/api/v1/projects/${encodeURIComponent(projectId)}/assets/${encodeURIComponent(tipId)}/${family}-sequence`;

const loadSequence = (family) => (projectId, tipId, audioFeatherSamples, token, options = {}) =>
  apiFetch(`${sequencePath(projectId, tipId, family)}?audioFeatherSamples=${encodeURIComponent(audioFeatherSamples)}`, token, options);
const exportSequence = (family) => (projectId, tipId, audioFeatherSamples, token) =>
  apiFetch(sequencePath(projectId, tipId, family), token, { method: "POST", body: JSON.stringify({ audioFeatherSamples }) });

// Keep linked take review and continuous-video history with the lazily loaded Video Studio.
export const videoApi = {
  h3Sequence: loadSequence("h3"),
  exportH3Sequence: exportSequence("h3"),
  ltxSequence: loadSequence("ltx"),
  exportLtxSequence: exportSequence("ltx"),
  longVideoHistory: (projectId, token, { before, signal } = {}) => {
    const query = before ? `?before=${encodeURIComponent(before)}` : "";
    return apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/long-video${query}`, token, { signal });
  },
};
