import { useCallback, useMemo, useRef, useState } from "react";

import { cardinality, extractKeys, joinPromptLines, splitPromptLines } from "../../promptBatch.js";
import { formatAssetTags, parseAssetTags } from "../../assetTags.js";

export function useBatchPromptState({
  saved,
  createPromptBatch,
  updatePromptBatch,
  deletePromptBatch,
}) {
  const [batchMode, setBatchMode] = useState(saved.batchMode ?? false);
  const [batchPromptsText, setBatchPromptsText] = useState(saved.batchPromptsText ?? "");
  const [batchTagsText, setBatchTagsText] = useState(saved.batchTagsText ?? "");
  const [batchVariableValues, setBatchVariableValues] = useState(saved.batchVariableValues ?? {});
  // SW-7483: a Batch Roulette batch's own negative phrases per prompt line (`negativePrompts`). A
  // line edited away loses its entry; the runner adds a line's entry to the studio negative.
  const [batchNegativePrompts, setBatchNegativePrompts] = useState(saved.batchNegativePrompts ?? {});
  const [batchName, setBatchName] = useState(saved.batchName ?? "");
  const [batchScope, setBatchScope] = useState(saved.batchScope ?? "global");
  const [loadedBatchId, setLoadedBatchId] = useState(saved.loadedBatchId ?? null);
  const [batchError, setBatchError] = useState("");
  const [batchBusy, setBatchBusy] = useState(false);
  const [batchRun, setBatchRun] = useState(null);
  const [batchConfirmPending, setBatchConfirmPending] = useState(false);
  const batchAbortRef = useRef(false);

  const batchPrompts = useMemo(() => splitPromptLines(batchPromptsText), [batchPromptsText]);
  const batchVariables = useMemo(
    () =>
      extractKeys(batchPrompts).map((key) => ({
        key,
        values: (batchVariableValues[key] ?? []).filter((value) => value.trim() !== ""),
      })),
    [batchPrompts, batchVariableValues],
  );
  const batchJobCount = useMemo(
    () => cardinality(batchPrompts, batchVariables, 1),
    [batchPrompts, batchVariables],
  );

  const applyBatchContent = useCallback(({ prompts, variables, lastValues, name, tags, negativePrompts }) => {
    setBatchPromptsText(joinPromptLines(prompts));
    setBatchNegativePrompts(negativePromptsFor(prompts ?? [], negativePrompts));
    setBatchTagsText(formatAssetTags(tags ?? []));
    const values = {};
    for (const variable of variables ?? []) {
      if (variable?.key) values[variable.key] = Array.isArray(variable.values) ? variable.values : [];
    }
    for (const [key, vals] of Object.entries(lastValues ?? {})) {
      if (!(key in values) && Array.isArray(vals)) values[key] = vals;
    }
    setBatchVariableValues(values);
    if (name !== undefined) setBatchName(name ?? "");
    setBatchError("");
  }, []);

  const handleSaveBatch = useCallback(async () => {
    setBatchBusy(true);
    setBatchError("");
    try {
      const payload = {
        name: batchName.trim(),
        scope: batchScope,
        prompts: batchPrompts,
        negativePrompts: negativePromptsFor(batchPrompts, batchNegativePrompts),
        tags: parseAssetTags(batchTagsText, { quoted: true }),
        variables: batchVariables,
        lastValues: Object.fromEntries(batchVariables.map((variable) => [variable.key, variable.values])),
      };
      const result = loadedBatchId
        ? await updatePromptBatch(loadedBatchId, payload, batchScope)
        : await createPromptBatch(payload);
      if (result?.id) setLoadedBatchId(result.id);
    } catch (error) {
      setBatchError(error.message);
    } finally {
      setBatchBusy(false);
    }
  }, [batchName, batchScope, batchPrompts, batchNegativePrompts, batchTagsText, batchVariables, loadedBatchId, updatePromptBatch, createPromptBatch]);

  const handleLoadBatch = useCallback((batch) => {
    applyBatchContent(batch);
    setBatchScope(batch.scope === "project" ? "project" : "global");
    setLoadedBatchId(batch.id ?? null);
  }, [applyBatchContent]);
  const handleDeleteBatch = useCallback(async (batch) => {
    setBatchError("");
    try {
      await deletePromptBatch(batch.id, batch.scope);
      setLoadedBatchId((current) => (current === batch.id ? null : current));
    } catch (error) {
      setBatchError(error.message);
    }
  }, [deletePromptBatch]);
  const handleImportBatch = useCallback((payload) => {
    applyBatchContent(payload);
    setLoadedBatchId(null);
  }, [applyBatchContent]);
  const handleNewBatch = useCallback(() => {
    setBatchPromptsText("");
    setBatchNegativePrompts({});
    setBatchTagsText("");
    setBatchVariableValues({});
    setBatchName("");
    setLoadedBatchId(null);
    setBatchError("");
  }, []);

  return {
    batchMode, setBatchMode, batchPromptsText, setBatchPromptsText,
    batchTagsText, setBatchTagsText, batchNegativePrompts,
    batchVariableValues, setBatchVariableValues, batchName, setBatchName,
    batchScope, setBatchScope, loadedBatchId, setLoadedBatchId, batchError,
    setBatchError, batchBusy, batchRun, setBatchRun, batchConfirmPending,
    setBatchConfirmPending, batchAbortRef, batchPrompts, batchVariables,
    batchJobCount, handleSaveBatch, handleLoadBatch, handleDeleteBatch,
    handleImportBatch, handleNewBatch,
  };
}

// The per-prompt negatives that still belong to a line of `prompts`.
export function negativePromptsFor(prompts, negativePrompts) {
  if (!negativePrompts || typeof negativePrompts !== "object") return {};
  return Object.fromEntries(prompts
    .filter((prompt) => typeof negativePrompts[prompt] === "string" && negativePrompts[prompt])
    .map((prompt) => [prompt, negativePrompts[prompt]]));
}
