import { useEffect, useRef, useState } from "react";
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

// SW-7473: the one rule for which models get the Prompt Builder button (and which models the
// main-navigation entry offers). The builder writes plain prompt text, so models that take a
// structured prompt are left out until the builder can write their format (SW-7474), and so are
// promptless models (SVD and the like), which have no prompt box to write into.
export function promptBuilderSupportsModel(model) {
  return !model?.structuredPrompt && !model?.promptless;
}

// SW-7473: a studio's side of the main-navigation entry. The entry has no studio behind it, so its
// return goes through the ordinary studio launch: `{ id, view, promptBuilder: { model, result } }`,
// where `model` is the model picked with the target studio and `result` is exactly the payload a
// studio's own `onReturn` receives (`{ prompt, mode }` today). The studio applies it with the same
// function its own button uses, so the two paths can never write differently. Applied once per
// launch id: a launch stays in app state, and a studio that remounts must not apply it again.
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
