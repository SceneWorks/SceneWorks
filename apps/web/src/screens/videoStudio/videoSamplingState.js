import { wanLightningAvailable } from "../../modelEligibility.js";
import { isMinimaxH3CatalogModel } from "../../minimaxH3Composition.js";
import { isLtx25VideoModel } from "./videoTierHelpers.js";
import { stepsMenuFromModel } from "../../samplerOptions.js";
import { nagCapabilityForModel, nagGuidanceOff, resolveNag } from "../../nagControls.js";
import { declaresNagVariantField, nagVariantBlock, nagVariantSelection } from "../../nagVariants.js";

// Resolve model-specific sampling capabilities once for UI controls and request assembly.
export function videoSamplingState({
  selectedModel, model, mode, lightning, schedulerShiftExplicit, scheduler,
  rawSchedulerShift, transformerVariant, guidanceOverride, nag, ltx25Dev, stepsOverride,
}) {
  // Lightning is only meaningful for the two Wan2.2 A14B MoE engines (T2V + I2V); the dense
  // 5B and every non-Wan engine ignore `advanced.lightning`, so hide the control there
  // (sc-10048, epic 10043). When it's shown and on, the worker governs steps/guidance with the
  // 4-step recipe, so the manual Steps/Guidance inputs are disabled to reflect that.
  const showLightning = wanLightningAvailable(selectedModel);
  const lightningActive = showLightning && lightning;
  // Clip-conditioning strength (`advanced.videoConditioningStrength`). The LTX/Wan IC-LoRA clip
  // modes always honor it, so those two modes show it for whichever model serves them.
  const showClipStrength =
    ["extend_clip", "video_bridge"].includes(mode) && !isMinimaxH3CatalogModel(model);
  // Which generation axes the selected engine actually has, declared in the manifest `video`
  // sub-block (sc-8445) — the video-lane mirror of how Audio Studio reads `audio.supportsGuidance`
  // / `audio.supportsNegativePrompt`. Neither an id check nor an engine link: the catalog says it.
  //
  // ⚠️ ABSENT MEANS TRUE, the opposite polarity to the audio block. Every other video model takes
  // both a CFG scale and a negative prompt and declares nothing, so `!== false` is what keeps them
  // byte-identical to their pre-sc-8445 behaviour; only an engine that genuinely lacks the axis
  // declares it false.
  //
  // HIDDEN, not disabled: the lightning precedent below disables Steps/Guidance because that
  // inertness is TRANSIENT (turn Lightning off and the control works again). A missing axis is
  // permanent for the model, so a forever-dead input is just clutter — Audio Studio hides these two
  // for the same reason (`showGuidance` / `showNegative`).
  // LTX-2.5 keeps guidance provider-owned on both packed variants. Only negative conditioning is
  // variant-specific: the distilled default has no negative branch, while dev consumes one through
  // its fixed native multimodal guider. Other catalog entries retain absent-means-true above.
  const schedulerShift = selectedModel?.video?.supportsSchedulerShift !== false && (schedulerShiftExplicit || Boolean(scheduler && scheduler !== "default"))
    ? rawSchedulerShift ?? selectedModel?.defaults?.schedulerShift ?? "" : "";
  const isLtx25 = isLtx25VideoModel(selectedModel);
  const supportsGuidance = selectedModel?.video?.supportsGuidance !== false;
  // SW-7523: NAG runs with classifier-free guidance off, from the model's declared capability. A
  // blank Guidance takes the route default, except under Lightning, whose 4-step recipe runs CFG off.
  // The capability is the selected mode's (`model.nagModes[mode]`), the one the server validates
  // against; a mode the model does not declare NAG on offers no control. On a model that declares NAG
  // per checkpoint variant (`model.nagVariants`), it is the selected variant's: the checkpoint-variant
  // options this request sends select it (`nagVariantSelection` reads the field the model declares
  // from `outgoingCheckpointVariants`, the same object the submission spreads into `advanced`), and a
  // variant declaring no NAG shows the control disabled with that reason. The variant picker's value
  // is sent on an LTX-2.5 entry (whose picker it is) and on any entry that declares it as its NAG
  // variant axis, so a declared axis is never dropped from the request the offer was judged on.
  const outgoingCheckpointVariants = isLtx25 || declaresNagVariantField(selectedModel, "transformerVariant")
    ? { transformerVariant }
    : {};
  const nagSelectedVariants = nagVariantSelection(selectedModel, outgoingCheckpointVariants);
  const nagCapability = nagCapabilityForModel(selectedModel, mode, nagSelectedVariants);
  const nagBlockedVariant = nagVariantBlock(selectedModel, nagSelectedVariants);
  const nagCfgOff = nagGuidanceOff(nagCapability, supportsGuidance ? guidanceOverride : "",
    lightningActive ? nagCapability?.cfgOffGuidance : nagCapability?.defaultGuidance);
  // The server judges a blank Guidance by the mode's declared default, which knows nothing of the
  // Lightning recipe, so an active NAG request whose CFG-off regime comes from that recipe sends the
  // CFG-off value explicitly (the Lightning sampler honors an explicit guidance).
  const nagGuidanceScale =
    supportsGuidance &&
    nagCapability &&
    (guidanceOverride === "" || guidanceOverride == null) &&
    nagCapability.defaultGuidance !== nagCapability.cfgOffGuidance
      ? nagCapability.cfgOffGuidance
      : null;
  const { block: outgoingNag, preset: presetNag, error: nagBlockMessage } = resolveNag({
    options: nag,
    capability: nagCapability,
    supported: true,
    blockedVariant: nagBlockedVariant,
    cfgOff: nagCfgOff,
    pagActive: false,
  });
  // While NAG is on with CFG off, the ordinary CFG negative prompt is inert, so it is neither shown
  // nor sent (the server refuses both together); its draft returns with CFG or with NAG off.
  const nagEngaged = Boolean(outgoingNag || (nagBlockMessage && nagCfgOff));
  const supportsNegativePrompt =
    !nagEngaged &&
    (isLtx25
      ? ltx25Dev
      : selectedModel?.video?.supportsNegativePrompt !== false);
  // `limits.steps` — the exact set of step counts the model can render (sc-19502). Distilled models
  // bake their sigma waypoints into training: LTX-2.3 runs 8 and nothing else, and BOTH backends now
  // refuse anything off the menu, so an unpinned Steps box here would let the user type a number the
  // enqueue gate 400s on.
  //
  // PINNED (disabled + the value shown), not hidden. The lightning precedent above disables because
  // the inertness is transient, and `supportsGuidance` hides because the axis is missing entirely.
  // This is a third case: the axis is real and the value is worth seeing — the user should know the
  // render is 8 steps — but it is not theirs to move. Hiding it would answer "why is there no Steps
  // control?" with nothing, and leaving it editable would be the silently-ignored knob this story
  // exists to remove.
  const stepsMenu = stepsMenuFromModel(selectedModel);
  const stepsPinnedValue =
    isLtx25
      ? ltx25Dev
        ? 30
        : 8
      : stepsMenu?.length === 1
        ? stepsMenu[0]
        : null;
  const stepsPinned = stepsPinnedValue !== null;
  // A menu with MORE than one entry is a CHOICE, not a pin — but the gate refuses off-menu counts
  // exactly as hard there, so a free-text box would be the same "UI looser than the gate" desync in
  // a different shape. Render the declared set as a picker, the way `fpsOptions` renders `limits.fps`
  // below. No shipped model declares a multi-entry menu today, so this path is latent; it exists
  // because every OTHER reader on this seam is already set-shaped (`allowed_steps` and
  // `humanized_number_menu` in crates/sceneworks-core/src/video_request.rs, `stepsMenuFromModel`,
  // `checkInMenu` in PresetManagerScreen, gen-core's `supported_steps`) and leaving this one
  // singleton-only would make the studio the single seam that silently reopens the defect.
  const stepsChoice =
    !isLtx25 && stepsMenu !== null && stepsMenu.length > 1
      ? stepsMenu
      : null;

  // Whether the override currently held is something the selected model can actually render. A
  // number typed against a PREVIOUS model survives the switch (the same staleness `stepsPinned`
  // suppresses), and a `<select>` whose `value` matches no `<option>` displays its first one — which
  // would quietly assert `limits.steps[0]` is the default. It is not; `defaults.steps` is, and the
  // manifest fixed-point invariant (`shipped_manifest_step_limits_are_what_core_reads`) guarantees
  // that default is itself on the menu. So an off-menu override falls back to the empty
  // "model default" option and, below, is kept out of the payload rather than 400ing.
  const stepsOffMenu =
    stepsChoice !== null && stepsOverride !== "" && !stepsChoice.includes(Number(stepsOverride));
  return {
    showLightning,
    lightningActive,
    showClipStrength,
    schedulerShift,
    supportsGuidance,
    outgoingCheckpointVariants,
    nagCapability,
    nagBlockedVariant,
    nagGuidanceScale,
    outgoingNag,
    presetNag,
    nagBlockMessage,
    supportsNegativePrompt,
    stepsPinnedValue,
    stepsPinned,
    stepsChoice,
    stepsOffMenu,
  };
}
