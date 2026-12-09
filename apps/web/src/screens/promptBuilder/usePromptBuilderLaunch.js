import { useEffect, useRef } from "react";

// SW-7472: how a studio opens the full-window Prompt Builder. The launch carries an owner token
// unique to this studio instance, and the studio releases it when it unmounts, so the builder never
// outlives the studio its `onReturn` writes into. Returns null when the app offers no builder.
export function usePromptBuilderLaunch({ openPromptBuilder, releasePromptBuilder }) {
  const ownerRef = useRef(null);
  if (!ownerRef.current) ownerRef.current = {};
  const owner = ownerRef.current;
  useEffect(() => () => releasePromptBuilder?.(owner), [releasePromptBuilder, owner]);
  if (typeof openPromptBuilder !== "function") return null;
  return (launch) => openPromptBuilder({ ...launch, owner });
}
