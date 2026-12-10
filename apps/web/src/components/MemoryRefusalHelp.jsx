import React from "react";
import { HelpLink } from "../help/HelpLink.jsx";

// A job that memory admission refused links to the memory admission topic (SW-7505). The worker
// records every admission refusal on the failed job as `result.admissionRefusal` (`reasonCode`,
// `domain`, `neededBytes`, `availableBytes`); the link keys on that field alone, never on the
// failure's wording.
export function isAdmissionRefusal(job) {
  const refusal = job?.result?.admissionRefusal;
  return Boolean(refusal && typeof refusal === "object");
}

export function MemoryRefusalHelp({ job, className = "memory-refusal-help" }) {
  if (!isAdmissionRefusal(job)) return null;
  return (
    <p className={className}>
      <HelpLink anchor="if-a-job-is-refused" topic="memory-admission">Why a job is refused for memory</HelpLink>
    </p>
  );
}
