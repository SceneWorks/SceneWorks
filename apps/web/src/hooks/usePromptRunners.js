import { useAppDomainValue } from "../context/useAppDomainValue.js";
import { useMemo } from "react";
import { trackedLazyImport } from "../components/LazyScreen.jsx";
import { trackLazyWork } from "../lazyWork.js";

// The jobs themselves (promptJobs.js) load on the first request: every runner is an async call the
// user starts, so none of them is needed for first paint.
let jobsImport = null;

function importPromptJobs() {
  jobsImport ??= trackedLazyImport(() => import("./promptJobs.js")).catch((error) => {
    // A failed chunk load is retried by the next request rather than remembered.
    jobsImport = null;
    throw error;
  });
  return jobsImport;
}

const RUNNERS = [
  "refinePrompt",
  "qwenRewritePrompt",
  "h3ImageExpandPrompt",
  "magicPrompt",
  "imageCaption",
  "imageDescribe",
  "compareFaceLikeness",
];

// F-189: extracted from App along its existing concern boundary. Each runner takes the arguments
// documented on its job in promptJobs.js and returns the job's promise; a chunk-load failure rejects
// it like any other failure to start, so the studio shows it where it shows the job's own errors.
export function usePromptRunners({
  token
}) {
  const runners = useMemo(
    () => Object.fromEntries(
      RUNNERS.map((name) => [name, (args) => trackLazyWork(`promptJobs.${name}`, importPromptJobs().then((jobs) => jobs[name](token, args)))]),
    ),
    [token],
  );
  const context = useAppDomainValue(runners);
  return { ...context, context };
}
