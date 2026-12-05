import React, { useEffect, useMemo, useRef, useState } from "react";
import { jobsApi } from "../../api/jobsResources.js";
import { isAbortError } from "../../api.js";
import { errorMessage } from "../../errorMessage.js";
import { batchItemCounts, describeBatchItemStatus } from "../../refMods.js";

const PAGE_LIMIT = 100;

async function readAllItems(jobId, token, signal) {
  const items = [];
  let offset = 0;
  while (offset !== null && offset !== undefined) {
    const page = await jobsApi.resultItems(jobId, token, { offset, limit: PAGE_LIMIT }, { signal });
    items.push(...(page?.items ?? []));
    const next = page?.nextOffset;
    offset = Number.isInteger(next) && next > offset ? next : null;
  }
  return items;
}

// SW-6061: one RefMod batch's items — each dataset's state, progress, error and, once created, the
// RefMod itself (Use in Video Studio / Image Studio). The rows are the job's per-item results, re-read whenever the
// job moves; a new created item refreshes the RefMod catalog (`onCreated`), since each item is
// catalogued the moment it finishes.
export function RefModBatchItems({ job, token, refMods = [], onUse, onUseInImage, onCreated }) {
  const [items, setItems] = useState([]);
  const [error, setError] = useState("");
  const created = useRef(0);
  const refreshKey = `${job.id}:${job.status}:${job.progress}:${job.updatedAt ?? ""}`;
  useEffect(() => {
    const controller = new AbortController();
    readAllItems(job.id, token, controller.signal)
      .then((next) => {
        setItems(next);
        setError("");
      })
      .catch((err) => {
        if (isAbortError(err)) return;
        setError(errorMessage(err, "Couldn't read the batch items."));
      });
    return () => controller.abort();
  }, [job.id, token, refreshKey]);
  const counts = useMemo(() => batchItemCounts(items), [items]);
  useEffect(() => {
    if (counts.succeeded > created.current) {
      created.current = counts.succeeded;
      onCreated?.();
    }
  }, [counts.succeeded, onCreated]);
  const refModsById = useMemo(() => new Map(refMods.map((refMod) => [refMod.id, refMod])), [refMods]);
  // Before the worker records anything, list the queued datasets as waiting.
  const rows = items.length
    ? items
    : (job.payload?.items ?? []).map((item) => ({
        itemId: item.refModId,
        refModId: item.refModId,
        name: item.recipe?.name,
        datasetName: item.datasetName,
        status: "pending",
      }));
  return (
    <div className="refmod-batch-items">
      <p className="refmod-note" role="status">
        {counts.succeeded} of {rows.length} created
        {counts.failed ? ` · ${counts.failed} failed` : ""}
        {counts.canceled ? ` · ${counts.canceled} not finished` : ""}
      </p>
      {error ? <p className="inline-warning">{error}</p> : null}
      <ol aria-label="RefMod batch items" className="refmod-batch-item-list">
        {rows.map((item) => {
          const refMod = refModsById.get(item.refModId);
          return (
            <li className="refmod-batch-item" data-status={item.status} key={item.itemId}>
              <div className="refmod-catalog-summary">
                <strong>{item.name || item.refModId}</strong>
                <span className="refmod-meta">
                  {item.datasetName ? `${item.datasetName} · ` : ""}
                  {describeBatchItemStatus(item)}
                </span>
                {item.status === "running" && Number.isFinite(item.progress) ? (
                  <progress aria-label={`${item.name} progress`} max={1} value={item.progress} />
                ) : null}
                {item.error ? <span className="refmod-problem">{item.error}</span> : null}
                {item.status === "succeeded" && !(refMod && onUse) ? <span className="refmod-meta">{item.refModId}</span> : null}
              </div>
              {item.status === "succeeded" && refMod && onUse ? (
                <div className="refmod-actions">
                  <button aria-label={`Use ${item.name} in Video Studio`} className="secondary-action" onClick={() => onUse(refMod)} type="button">
                    Use in Video Studio
                  </button>
                  {onUseInImage ? (
                    <button
                      aria-label={`Use ${item.name} in Image Studio`}
                      className="secondary-action"
                      onClick={() => onUseInImage(refMod)}
                      type="button"
                    >
                      Use in Image Studio
                    </button>
                  ) : null}
                </div>
              ) : null}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
