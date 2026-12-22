import React, { useState } from "react";
import { lazyInteraction } from "./LazyScreen.jsx";

// The form loads on the click that opens it, so the app shell ships only the button.
const ContinueTrainingForm = lazyInteraction(() => import("./ContinueTrainingForm.jsx"), "ContinueTrainingForm", "Continue training");

export function completedTrainingSteps(job) {
  const recorded = job?.result?.stepsCompleted;
  return Number.isInteger(recorded) && recorded >= 0 ? recorded : job?.payload?.plan?.config?.steps;
}

export function canContinueTraining(job) {
  return job?.type === "lora_train" && job.status === "completed" &&
    job.payload?.dryRun === false && job.result?.dryRun !== true &&
    job.payload?.plan?.target?.outputKind === "lora" &&
    Number.isInteger(completedTrainingSteps(job)) && completedTrainingSteps(job) > 0;
}

export function ContinueTrainingAction({ job, onContinue }) {
  const [expanded, setExpanded] = useState(false);
  return expanded ? (
    <ContinueTrainingForm initialSteps={completedTrainingSteps(job)} job={job} onClose={() => setExpanded(false)} onContinue={onContinue} />
  ) : (
    <button className="secondary-action" type="button" onClick={() => setExpanded(true)}>Continue training</button>
  );
}
