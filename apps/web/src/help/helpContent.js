import { useEffect, useState } from "react";
import { bodies, searchShards, topics } from "virtual:help-topics";
import { trackHelpLoad } from "./helpLoads.js";

// Help topic text on demand (SW-F404). The Help screen's chunk carries only the topic index
// (`virtual:help-topics`: titles, summaries, anchors, contexts); each topic's body is its own
// lazy chunk, loaded when the topic opens, and the search corpus loads in a few chunks the first
// time the search box is used. Loads are tracked (helpLoads.js), so tests that settle
// lazy imports see the loaded text.

const loaded = new Map();
const pending = new Map();

// A topic's Markdown body, from cache or its chunk. A failed load is forgotten, so a retry
// fetches again.
export function loadTopicBody(id) {
  if (loaded.has(id)) return Promise.resolve(loaded.get(id));
  let request = pending.get(id);
  if (!request) {
    request = trackHelpLoad(bodies[id])
      .then(({ body }) => {
        loaded.set(id, body);
        return body;
      })
      .finally(() => pending.delete(id));
    pending.set(id, request);
  }
  return request;
}

// `{ body, error, retry }` for the topic `id` (or none): `body` is null until it loads, `error`
// is set when the load failed, and `retry()` loads it again.
export function useTopicBody(id) {
  const [result, setResult] = useState({ id: null, body: null, error: null });
  const [attempt, setAttempt] = useState(0);
  const cached = id ? loaded.get(id) : undefined;
  useEffect(() => {
    if (!id || loaded.has(id)) return undefined;
    let live = true;
    loadTopicBody(id).then(
      (body) => live && setResult({ id, body, error: null }),
      (error) => live && setResult({ id, body: null, error }),
    );
    return () => {
      live = false;
    };
  }, [id, attempt]);
  const own = result.id === id ? result : null;
  return {
    body: cached ?? own?.body ?? null,
    error: cached === undefined ? own?.error ?? null : null,
    retry: () => {
      setResult({ id: null, body: null, error: null });
      setAttempt((count) => count + 1);
    },
  };
}

let search = null;

// The help search function, `(query) => results`: loads the search code and every corpus shard,
// then builds the index. Loaded once; a failed load is forgotten, so the next use tries again.
export function loadHelpSearch() {
  search ??= trackHelpLoad(() => import("./helpSearchCorpus.js").then((module) => module.createHelpSearch(topics, searchShards)));
  search.catch(() => {
    search = null;
  });
  return search;
}
