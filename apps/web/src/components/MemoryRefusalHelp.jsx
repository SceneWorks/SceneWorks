import React from "react";
import { HelpLink } from "../help/HelpLink.jsx";

// A failed job whose message reads as a memory refusal or an out-of-memory failure links to the
// memory admission topic (SW-7505). The worker sends an admission refusal as plain text, not a
// code, so this matches the words its messages use: "refused at run admission", "needs ~N GB of
// unified memory", "is safely available", "memory budget", "VRAM", "out of memory", and a language
// model's `request_resource_exhausted`. A false match costs only a help link.
const MEMORY_FAILURE = /admission|unified[- ]memory|out of memory|memory budget|\bvram\b|gpu memory|safely available|resource.?exhausted/i;

export function isMemoryFailure(message) {
  return MEMORY_FAILURE.test(String(message ?? ""));
}

export function MemoryRefusalHelp({ message, className = "memory-refusal-help" }) {
  if (!isMemoryFailure(message)) return null;
  return (
    <p className={className}>
      <HelpLink anchor="if-a-job-is-refused" topic="memory-admission">Why a job is refused for memory</HelpLink>
    </p>
  );
}
