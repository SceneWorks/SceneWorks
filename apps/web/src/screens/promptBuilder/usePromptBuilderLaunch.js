import { useEffect, useRef } from "react";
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
// structured prompt are left out until the builder can write their format (SW-7474).
export function promptBuilderSupportsModel(model) {
  return !model?.structuredPrompt;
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
