import { validatePortableRequest } from "./portableValidation.js";
import { isChainedDenoisePassesActive } from "./embeddedWorkflow.js";
import { workflowModelId } from "./workflowShare.js";

export async function validateChainedDenoiseImport(
  share,
  { report = null, substituteModelId = null, models = [], modelEntry = null, token = "", signal } = {},
) {
  const chained = share?.advanced?.chainedDenoisePasses;
  if (!isChainedDenoisePassesActive(chained)) return null;
  const modelId = modelEntry?.id ?? workflowModelId(report) ?? (substituteModelId || share?.model || "");
  const target =
    modelEntry ?? (Array.isArray(models) ? models.find((entry) => entry?.id === modelId) : null);
  const kind = share.sceneworksWorkflow === "audio" ? "audio" : "image";
  const model = target?.id ?? modelId;
  if (!model) return { state: "invalid", refusal: { field: "advanced.chainedDenoisePasses" } };
  const payload = {
    projectId: "workflow-import-validation",
    model,
    mode: share.mode || (kind === "audio" ? "text_to_audio" : "text_to_image"),
    prompt: typeof share.prompt === "string" && share.prompt.trim() ? share.prompt : "workflow",
    ...(kind === "image" && share.width > 0 ? { width: Math.trunc(share.width) } : {}),
    ...(kind === "image" && share.height > 0 ? { height: Math.trunc(share.height) } : {}),
    ...(Number.isInteger(share.count) && share.count > 0 ? { count: share.count } : {}),
  };
  payload["advanced"] = { ...share.advanced, chainedDenoisePasses: structuredClone(chained) };
  return validatePortableRequest({ kind, payload, token, signal });
}
