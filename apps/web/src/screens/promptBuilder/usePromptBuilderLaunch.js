import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useStudioLaunchOnce } from "../../hooks/useStudioLaunchOnce.js";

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

// The `onReturn` a studio puts in its launch. App keeps the launch it was given while the studio
// under the builder goes on rendering: a batch finishes queueing, the model's negative-prompt
// support or the settings change. A return made then must be judged against the studio as it is
// now, so this hands the launch one stable function that calls the studio's newest `onReturn`.
export function usePromptBuilderReturn(onReturn) {
  const latest = useRef(onReturn);
  useLayoutEffect(() => {
    latest.current = onReturn;
  });
  return useCallback((result) => latest.current(result), []);
}

// SW-7473: the one rule for which models get the Prompt Builder button (and which models the
// main-navigation entry offers). SW-7474: the builder writes every model's format (phrases, tags or
// directive lines), so only promptless (image-conditioned) models, which have no prompt box to
// write into, are left out.
export function promptBuilderSupportsModel(model) {
  return !model?.promptless;
}

// SW-7473: a studio's side of the main-navigation entry. The entry has no studio behind it, so its
// return goes through the ordinary studio launch: `{ id, view, promptBuilder: { model, result } }`,
// where `model` is the model picked with the target studio and `result` is exactly the payload a
// studio's own `onReturn` receives (`{ prompt, negative, format, mode }`, SW-7474: `negative` is the
// picked options' negative phrases, `format` the PROMPT_FORMAT_* value the prompt was written in).
// The studio applies it with the same function its own button uses, so the two paths can never
// write differently. Applied once per launch id: a launch stays in app state, and a studio that
// remounts must not apply it again.
export function usePromptBuilderStudioLaunch(studioLaunch, view, apply) {
  useStudioLaunchOnce(
    studioLaunch,
    (launch) => launch.view === view && Boolean(launch.promptBuilder?.result),
    (launch) => apply(launch.promptBuilder),
  );
}

// SW-7473: the studio launch as every OTHER launch consumer in a studio should see it. A Prompt
// Builder return only writes the prompt (and picks the model), so it must not count as a new launch
// to the effects keyed on the launch: recipe replay, references, presets, the Structure tool's
// reveal and the edit-aspect scope would otherwise reset state the user still has on screen. While
// a prompt-builder launch is current this returns the launch before it, unchanged.
export function useLaunchOutsidePromptBuilder(studioLaunch) {
  const [kept, setKept] = useState(null);
  const launch = studioLaunch?.promptBuilder ? kept : studioLaunch ?? null;
  if (launch !== kept) setKept(launch);
  return launch;
}
