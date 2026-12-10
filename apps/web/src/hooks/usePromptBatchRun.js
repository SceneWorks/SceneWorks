import { useEffect, useRef, useState } from "react";
import { BATCH_ACTIVE_JOB_LIMIT, BATCH_RENDER_CAP } from "../constants.js";
import { portableFeedbackStatus } from "../portableFeedbackState.js";
import { useAppStaticOptional } from "../context/AppContext.js";

// SW-7479 (feature SW-F401 E18): a Batch Roulette run started from Video Studio, Character Studio or
// Simple Image Studio.
// The studio builds one request per returned prompt from its current settings; the run itself
// (render-cap confirmation, active-job limit, progress, Stop and Cancel remaining) is the same
// fan-out Image Studio's batch uses: the app's background batch controller for the studio
// (useBatchController) running the shared batchFanOut.js runtime, loaded the first time a batch runs.
const loadRuntime = () => import("../batchFanOut.js");

// A Prompt Builder result is a Batch Roulette list when its mode is PROMPT_BUILDER_BATCH
// (screens/promptBuilder/batchRoulette.js), written out here so a studio route never loads the
// builder's modules.
export const isPromptBatchResult = (result) => result?.mode === "batch";

export const PROMPT_BATCH_RUNNING = "Batch Roulette did not start: a batch is still queueing. Try again when it has finished queueing.";
export const PROMPT_BATCH_NO_PROJECT = "Batch Roulette did not start: no project is open. Open a project and generate again.";

// Why the studio's option check (usePortableFeedback, the one Generate obeys) refuses its current
// settings, or "" when it passes, does not apply, or has not answered yet. That check judges the
// studio's draft, prompt box included, but a batch sends its own prompts, so a refusal of the
// prompt (an empty or too-long box) does not stop a batch: the runtime checks each request as sent
// (batchFanOut.js), as Image Studio's batch does, and a prompt problem fails only its own entry.
export function portableBatchRefusal(feedback) {
  if (!feedback || feedback.state === "valid" || feedback.state === "pending") return "";
  if (/^prompts?\b/.test(feedback.refusal?.field ?? "")) return "";
  return feedback.refusal?.detail ?? portableFeedbackStatus(feedback) ?? "these options did not pass the studio's check.";
}

// The batch fields of a studio's Prompt Builder launch (batchRoulette.js): the studio runs a Batch
// Roulette and has no prompt-batch list, unless `reason` says why it cannot run one now, which the
// builder shows beside a disabled Generate.
export const promptBatchLaunch = (reason) => (reason
  ? { batch: false, batchReason: reason, batchList: false }
  : { batch: true, batchList: false });

/**
 * `controller` is the app's background batch controller for this studio. `settledKey` is the value
 * whose change makes the studio reset its defaults (its model id): a main-navigation return that
 * also switched the model renders once with those defaults still queued, so the run waits for the
 * next render. `portable` is the studio's option-check result for its current settings: the run
 * waits while it is pending and refuses, with its reason, where Generate would. `prepare(result)`
 * builds the run from the studio's current settings: `{ requests, renders, createJob,
 * fallbackError, kind }`, where `renders` is how many images or videos the requests make (the render-cap
 * confirmation counts them) and `kind` the option check each request is validated with as sent
 * ("video", "image", "characterTest"), or `{ error }` to refuse with a reason. `origin` names the panel that
 * starts a run when several panels share one controller (Character Studio's Test, Angles and Poses);
 * the run records it, and the other panels show a short notice instead of its controls.
 */
export function usePromptBatchRun({ controller, activeProject, settledKey, prepare, portable = null, origin }) {
  const [error, setError] = useState("");
  const [confirm, setConfirm] = useState(null);
  const [pending, setPending] = useState(null);
  const settledKeyRef = useRef(settledKey);
  const blocked = () => (controller?.batchRun?.submitting ? PROMPT_BATCH_RUNNING : activeProject ? "" : PROMPT_BATCH_NO_PROJECT);
  const token = useAppStaticOptional()?.token ?? "";
  function run(plan) {
    setConfirm(null);
    return controller.runBatch({
      loadRuntime, BATCH_ACTIVE_JOB_LIMIT, batchJobCount: plan.requests.length, origin,
      requests: plan.requests, createJob: plan.createJob, fallbackError: plan.fallbackError,
      kind: plan.kind, token,
    });
  }
  const portableState = portable?.state;
  useEffect(() => {
    if (!pending) return;
    if (settledKeyRef.current !== settledKey) {
      setPending({ ...pending });
      return;
    }
    // The option check for these settings has not answered: this effect runs again when it does.
    if (portableState === "pending") return;
    setPending(null);
    const reason = blocked() || (portableBatchRefusal(portable) && `Batch Roulette did not start: ${portableBatchRefusal(portable)}`);
    if (reason) return setError(reason);
    const plan = prepare(pending.result);
    if (plan.error) return setError(`Batch Roulette did not start: ${plan.error}`);
    if (plan.renders > BATCH_RENDER_CAP) return setConfirm(plan);
    run(plan);
    // Runs once per queued result, on a render whose settings have settled and been checked.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pending, portableState]);
  useEffect(() => {
    settledKeyRef.current = settledKey;
  });
  const batchRun = controller?.batchRun ?? null;
  return {
    batchRun,
    progress: controller?.batchRunProgress ?? null,
    // Another panel on the same controller started the current run (`origin`, above).
    elsewhere: Boolean(origin && batchRun?.origin && batchRun.origin !== origin),
    error,
    confirm,
    cancel: () => controller?.cancelBatchRun(),
    clear: () => {
      setError("");
      controller?.replaceBatchRun(null);
    },
    /** Start a Batch Roulette result, or say why it cannot start. */
    queue(result) {
      setConfirm(null);
      const reason = blocked();
      setError(reason);
      if (!reason) setPending({ result });
    },
    confirmRun() {
      const reason = blocked();
      if (reason) {
        setConfirm(null);
        setError(reason);
      } else if (confirm) {
        run(confirm);
      }
    },
    dismissConfirm: () => setConfirm(null),
  };
}
