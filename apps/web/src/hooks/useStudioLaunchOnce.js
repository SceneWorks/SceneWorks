import { useEffect } from "react";

const consumedIds = new Map();

// Runs `apply(launch)` once for a studio launch meant for `view`. A launch stays in app state after it is
// used, so a screen that mounts again would otherwise repeat it. Remember the last id for each
// consuming concern independently, and allow an explicit launch to wait for its source to resolve.
export function useStudioLaunchOnce(launch, matches, apply, { consumer = "default", ready = true } = {}) {
  useEffect(() => {
    if (!ready || !launch || launch.id === consumedIds.get(consumer) || !matches(launch)) return;
    consumedIds.set(consumer, launch.id);
    apply(launch);
    // Later renders, including another concern's prompt-builder return, cannot replay this launch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [launch?.id, consumer, ready]);
}
