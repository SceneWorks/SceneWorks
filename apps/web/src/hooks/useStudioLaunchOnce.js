import { useEffect } from "react";

let consumedId = null;

// Runs `apply(launch)` once for a studio launch meant for `view`. A launch stays in app state after it is
// used, so a screen that mounts again would otherwise repeat it; this remembers the last one consumed.
export function useStudioLaunchOnce(launch, matches, apply) {
  useEffect(() => {
    if (!launch || launch.id === consumedId || !matches(launch)) return;
    consumedId = launch.id;
    apply(launch);
    // Keyed on the launch id: later renders must not replay it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [launch?.id]);
}
