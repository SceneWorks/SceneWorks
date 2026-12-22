import { isIdeogram46, ideogram46Advanced } from "./ideogram46.js";
import { isMossImage, isMossEdit, mossWireOptions, mossAccelerated, mossFourStep, mossFlowSampling, buildMossEditJobAdvanced } from "./mossImage.js";
import { mossEnhancerWire } from "./mossPromptEnhancer.js";
import { buildStructuredPromptRecipe } from "./ideogramCaption.js";
import { tierQuantize, isConvRotTier, isNvfp4Tier, isFp8rTier, isW4a8Tier, sourcePrecisionLabel } from "./quantTier.js";
import { modelSupportsAlphaOutput } from "./qwenAlpha.js";
import { isFlux3ImageModel } from "./modelEligibility.js";

// sc-8854 (F-052): pure builder for the Image Studio job's `advanced` payload. Extracted
// verbatim from ImageStudio.submit() — the ~110-line object literal that assembled the
// payload from ~15 conditional spreads was the app's highest-drift surface (each new
// advanced knob threaded a new conditional through the middle of a 240-line async
// function). Pulling it into a pure state → payload function makes it independently
// unit-testable and keeps submit() focused on orchestration (prompt resolution, the API
// call, submitting-state). Behavior is preserved exactly: every conditional, guard, and
// omit-when-default rule (which keeps existing recipes byte-identical) is unchanged.
//
// The strict-control carriers exactly as `buildImageJobAdvanced` emits them (epic 8236): the pose
// set, the non-pose control type, the use-as-is control map and the trained overlay. Image Studio's
// NAG gate (SW-7523, `nagBlockingConditioning`) reads this same object, so the gate and the request
// agree on what is strict control. `controlScale` rides beside these but is not one of them.
export function imageStrictControlAdvanced({
  posePayload, controlActive, activeControlMode, controlPassthroughId, controlOverlayId,
}) {
  return {
    ...(posePayload?.length ? { poses: posePayload } : {}),
    ...(controlActive && activeControlMode !== "pose" ? { controlMode: activeControlMode } : {}),
    ...(controlPassthroughId ? { controlImage: controlPassthroughId } : {}),
    ...(controlActive && controlOverlayId ? { controlWeights: { overlayId: controlOverlayId } } : {}),
  };
}

// The worker clones `advanced` verbatim into the asset's rawAdapterSettings, so omitting a
// key when it equals the engine default is load-bearing — it keeps saved recipes stable
// across releases. Do not "simplify" a spread into an always-present key.
export function buildImageJobAdvanced(state) {
  const {
    resolution,
    flux3Layout,
    flux3ReferenceIds,
    // Structured-prompt recipe round-trip (sc-6147).
    sendStructured,
    submitIntent,
    submitCaption,
    submitBackend,
    // Sampler / scheduler (epic 1753 / 7114).
    sampler,
    scheduler,
    schedulerShift,
    // Shift is independent of the scheduler menu; an empty value retains the native grid.
    // sc-25681: the CFG interval `[start, end]` (already resolved by the studio: `null` when the
    // model does not offer one, the default full interval is selected, or CFG is off) and the
    // caption-overflow policy (`"default"` = the checkpoint's own).
    cfgInterval,
    captionOverflow,
    // SW-7106: MiniMax-H3-Image's sampler block, already resolved by the studio (null for every
    // other model).
    h3ImageSampler,
    // SW-7180: Perturbed-Attention Guidance block (`{ scale, layers?, start?, stop?, adaptiveScale? }`),
    // already resolved by the studio (`null` / `undefined` when off or unsupported).
    pag,
    nag,
    // SW-6942: Two-phase low-resolution start recipe (`{ version: 1, k, scale }`), already resolved
    // by the studio (`null` / `undefined` when off or unsupported).
    lowResStart,
    // SW-7048: Versioned chained denoise pass specification (`{ version: 1, passes: [...] }`),
    // already resolved by the studio (`null` / `undefined` when off or unsupported).
    chainedDenoisePasses,
    // SW-7444 / OPT-17: explicit user opt-in diffusion step caching (`{ enabled: true, strategy,
    // threshold?, firstStepsToKeep?, lastStepsToKeep?, maxConsecutiveSkips? }`), already resolved
    // by the studio (`null` / `undefined` when off or unsupported).
    stepCache,
    // Step / guidance overrides.
    stepsOverride,
    guidanceOverride,
    guidanceMethod,
    // Runtime-curated compatible language encoder substitution (sc-18314).
    supportsTextEncoderSelection,
    textEncoderModel,
    defaultTextEncoderId,
    // Flash attention (sc-3674).
    flashAttn,
    // SW-6132: lossy CUDA attention opt-in (`{ int8 }` / `{ sol: { topkRatio } }`), already resolved
    // by the studio (`null` / `undefined` when off, unsupported, or not on candle).
    lossyAttention,
    // Caption upsampling (sc-6135).
    promptEnhance,
    enhancePrompt,
    // Transparency / RGBA output (sc-24113). `selectedModel` is the CAPABILITY source: the
    // fragment is re-derived against the currently selected model, so a sticky `true` carried over
    // from an alpha-capable model can never leak onto one that would refuse it.
    selectedModel,
    transparentBackground,
    // Generation quant-tier selection.


    showTierPicker,
    quantTier,
    tierExplicit,
    // PiD decoder (epic 7840).
    showPidToggle,
    usePid,
    pidTarget,
    // Experimental load-time alternate decoder. `native` is the byte-exact default and omitted.
    showDecoderPicker,
    decoder,
    // Character-reference knobs.
    mode,
    referenceAssetId,
    hideReferenceStrength,
    ipAdapterScale,
    identityStructure,
    controlnetScale,
    variationStrength,
    trueCfgScale,
    // img2img reference-guided generation (epic 8588 slice A, sc-8593).
    supportsImg2img,
    img2imgReferenceAssetId,
    imageReferenceDetails,
    img2imgStrength,
    // Krea "text style" tap-reweight gain (sc-11878).
    supportsTextStyle,
    textStyleGain,
    viewAngles,
    viewAngle,
    // Pose library.
    posePayload,
    faceRestore,
    // Strict-control conditioning (epic 8236); its carriers come from `imageStrictControlAdvanced`.
    controlActive,
    effectiveControlScale,
    // Style Catalog recipe round-trip (sc-13132). Both are undefined unless a style is applied.
    styleId,
    styleUserPrompt,
    appearance,
    appearanceUserPrompt,
    appearanceUserPromptBatch,
    appearanceUserNegative,
    // Krea 2 multi-phase denoise (epic 13879 S5, sc-13885). `multiPhaseActive` is the resolved gate
    // (model advertises the acceleration compat + text-to-image mode + the editor enabled); `phases`
    // is the ALREADY-SERIALIZED emit-shape list (serializePhases runs in ImageStudio, where the
    // selected-LoRA list resolves each phase LoRA id → index). Emitted only when active AND non-empty.
    multiPhaseActive,
    phases,
  } = state;
  const selectablePrecision = !sourcePrecisionLabel(selectedModel);
  const moss = isMossImage(selectedModel ?? state.model);
  const mossEdit = isMossEdit(selectedModel ?? state.model, mode);
  // MOSS-Image's in-job enhancer: its knobs ride `mossImage.prompt_enhancer`, temperature and the
  // token budget the shared enhancement fields. Off sends none of them.
  const mossEnhancer = moss && !mossEdit && promptEnhance && enhancePrompt
    ? mossEnhancerWire(state.mossImage?.prompt_enhancer, { prompt: state.mossEnhancedPrompt ?? "", prompts: state.mossEnhancedPrompts })
    : null;
  const { enhancePrompt: ideogramEnhancePrompt, enhanceMaxTokens, enhanceTemperature, ideogram46 } =
    isIdeogram46(selectedModel ?? state.model) ? ideogram46Advanced(state.ideogram46)
      : mossEnhancer ? { enhanceMaxTokens: mossEnhancer.enhanceMaxTokens, enhanceTemperature: mossEnhancer.enhanceTemperature } : {};
  const editAdvanced = mossEdit ? buildMossEditJobAdvanced(state) : null;
  const dmd = moss && !mossEdit && mossAccelerated(state.mossImage);
  const flowTurbo = dmd && mossFlowSampling(state.mossImage);
  // DMD's fixed step codes take no CFG, shift or schedule. The 4-step, 8-step and DMD2 LoRAs sample
  // the ordinary flow schedule, so their own CFG and shift ride the request whenever the user set
  // one; blank leaves the mode's published default (CFG 1, its own shift).
  const fixedCodes = dmd && !flowTurbo;
  const accelSteps = state.mossDmdSteps ?? (mossFourStep(state.mossImage) ? 4 : 8);
  // DMD's fixed step codes exist only for 1-8 steps (a structural limit, not a recommendation).
  const effectiveSteps = dmd ? (fixedCodes && Number(accelSteps) > 8 ? 8 : accelSteps) : stepsOverride;
  const effectiveGuidance = flowTurbo ? state.mossAccelGuidance : dmd ? "" : guidanceOverride;
  const effectiveShift = flowTurbo ? state.mossAccelShift : dmd ? null : schedulerShift;
  const strictControl = imageStrictControlAdvanced(state);
  return {
    ...(appearance ? { appearance, appearancePrompt: appearanceUserPrompt ?? "", appearanceNegativePrompt: appearanceUserNegative ?? "", ...(appearanceUserPromptBatch?.length ? { appearancePromptBatch: appearanceUserPromptBatch } : {}) } : {}),
    ...(pag ? { pag } : {}),
    ...(nag ? { nag } : {}),
    ...(lowResStart ? { lowResStart } : {}),
    ...(chainedDenoisePasses ? { chainedDenoisePasses } : {}),
    ...(stepCache ? { stepCache } : {}),
    ...(mossEdit ? {
      resolution,
      mossImage: editAdvanced.mossImage,
      mossImageEdit: editAdvanced.mossImageEdit,
      ...(editAdvanced.mossImageAdvanced ? { mossImageAdvanced: editAdvanced.mossImageAdvanced } : {}),
      ...(editAdvanced.promptBatch ? { promptBatch: editAdvanced.promptBatch } : {}),
      ...(editAdvanced.sampler ? { sampler: editAdvanced.sampler } : {}),
      ...(editAdvanced.scheduler ? { scheduler: editAdvanced.scheduler } : {}),
      steps: editAdvanced.steps,
      ...(Object.hasOwn(editAdvanced, "guidanceScale") ? { guidanceScale: editAdvanced.guidanceScale } : {}),
      ...(Object.hasOwn(editAdvanced, "schedulerShift") ? { schedulerShift: editAdvanced.schedulerShift } : {}),
      ...(styleId ? { styleId: editAdvanced.styleId, ...(Object.hasOwn(editAdvanced, "stylePrompt") ? { stylePrompt: editAdvanced.stylePrompt } : {}) } : {}),

    } : {
    ...(moss ? { mossImage: { ...mossWireOptions(state.mossImage), ...(mossEnhancer && Object.keys(mossEnhancer.promptEnhancer).length ? { prompt_enhancer: mossEnhancer.promptEnhancer } : {}) } } : {}),
    ...(dmd && state.mossOrdinarySettings ? { mossOrdinarySettings: state.mossOrdinarySettings } : {}),
    resolution,
    ...(isFlux3ImageModel(selectedModel) && flux3Layout?.boxes?.length ? {
      // Preserve the original document and current attachment order, never a rounded table.
      flux3_layout: flux3Layout,
      flux3_reference_ids: flux3ReferenceIds ?? [],
    } : {}),
    // Structured-prompt recipe round-trip (sc-6147): persist the full caption +
    // original intent + magic-prompt backend alongside the job so "Use this recipe"
    // can rehydrate the builder rather than replay the serialized JSON as a plain
    // prompt. Rides in `advanced`, which the worker clones verbatim into the asset's
    // rawAdapterSettings — no backend change needed. Only for structured models.
    ...(sendStructured
      ? {
          structuredPrompt: buildStructuredPromptRecipe({
            intent: submitIntent,
            caption: submitCaption,
            magicPromptBackend: submitBackend,
            edited: !submitBackend,
          }),
        }
      : {}),
    // Configurable sampler / scheduler (epic 1753). Worker registry
    // falls back to model-native when given "default", so emitting the
    // values unconditionally is safe — invalid values are ignored.
    ...((!dmd || flowTurbo) && sampler && sampler !== "default" ? { sampler } : {}),
    ...((!dmd || flowTurbo) && scheduler && scheduler !== "default" ? { scheduler } : {}),
    // Guidance method (epic 7434). "cfg" is the engine-standard no-op, so it is
    // omitted — keeping existing recipes byte-identical; only a non-default
    // method (CFG++) rides the payload. The worker N3-falls an unadvertised
    // method back to the default, so an invalid value is harmless.
    ...(!fixedCodes && guidanceMethod && guidanceMethod !== "cfg" ? { guidanceMethod } : {}),
    // An explicit Shift overrides the native grid independently of scheduler selection.
    ...(effectiveShift !== "" && effectiveShift != null &&
    Number.isFinite(Number(effectiveShift))
      ? { schedulerShift: Number(effectiveShift) }
      : {}),
    // CFG interval (sc-25681): emitted only for a non-default interval on a model that offers
    // one, with CFG on — the studio resolves all three into `cfgInterval` (null otherwise), so a
    // default recipe stays byte-identical and an interval the engine would refuse never rides.
    ...(!fixedCodes && Array.isArray(cfgInterval) && cfgInterval.length === 2
      ? { cfgInterval: [Number(cfgInterval[0]), Number(cfgInterval[1])] }
      : {}),
    // Caption-overflow policy (sc-25681): "default" (the checkpoint's own) is omitted.
    ...(captionOverflow && captionOverflow !== "default" ? { captionOverflow } : {}),
    // MiniMax-H3-Image sampler (SW-7106): only a model offering it carries the block.
    ...(h3ImageSampler ? { h3ImageSampler } : {}),
    // Step / guidance overrides — empty string means "use the model
    // default", which the worker reads off MODEL_TARGETS.
    ...(effectiveSteps !== "" && Number.isFinite(Number(effectiveSteps))
      ? { steps: Number(effectiveSteps) }
      : {}),
    ...(effectiveGuidance !== "" && effectiveGuidance != null && Number.isFinite(Number(effectiveGuidance))
      ? { guidanceScale: Number(effectiveGuidance) }
      : {}),
    // The bundled/paired encoder is the byte-identical default. Only an explicit non-default
    // opaque catalog id rides the request; stale authored ids intentionally remain present so the
    // API can fail closed instead of silently substituting the builtin encoder.
    ...(supportsTextEncoderSelection &&
    textEncoderModel &&
    textEncoderModel !== defaultTextEncoderId
      ? { textEncoderModel }
      : {}),
    // Flash attention (sc-3674): only emitted when toggled OFF — the worker defaults to ON
    // when `advanced.flashAttn` is absent, so the default-on case adds nothing to the payload.
    // Only the candle (Windows/CUDA) SDXL backend reads it; every other backend ignores it.
    ...(moss || flashAttn ? {} : { flashAttn: false }),
    // SW-6132: only an explicit opt-in rides the request; absent is the exact attention path.
    ...(lossyAttention ? { lossyAttention } : {}),
    // FLUX.2-dev caption upsampling (sc-6135): emitted only when the model declares the
    // toggle AND it's on (off-by-default; the worker/engine ignore it for other models).
    ...(ideogram46 ? { enhancePrompt: ideogramEnhancePrompt } : promptEnhance && enhancePrompt ? { enhancePrompt: true } : {}),
    // Keep the authored keys visible to the workflow-share allow-list audit.
    ...(enhanceMaxTokens !== undefined ? { enhanceMaxTokens } : {}),
    ...(enhanceTemperature !== undefined ? { enhanceTemperature } : {}),
    ...(ideogram46 ? { ideogram46 } : {}),
    // Transparency (sc-24113). Emits `transparentBackground: true` ONLY for a genuine request on
    // an alpha-capable model; an opaque render puts nothing new on the wire, so every existing
    // lane's payload stays byte-identical.
    //
    // Written as a literal-key ternary rather than as `...transparencyAdvanced(...)` because the
    // `every_advanced_key_the_studio_can_emit_is_classified` coverage lint (workflow_share.rs)
    // reads this object's keys STATICALLY: a spread of a call expression hides every key it
    // contributes, so the knob would silently stop being classified — and a knob this lint cannot
    // see is a knob that can silently stop travelling. `qwenAlpha.js` still owns the CAPABILITY
    // predicate, which is the half that must not drift; `transparentBackground` is a stable
    // SceneWorks request axis (not one of the provisional engine-side names), so spelling it here
    // costs nothing.
    ...(transparentBackground && modelSupportsAlphaOutput(selectedModel)
      ? { transparentBackground: true }
      : {}),
    // Quant-tier A/B (sc-8515) + on-disk tier fidelity (sc-12090): send the resolved tier's
    // mlxQuantize (bf16→0, q8→8, q4→4) whenever the tier state maps to a known quant value —
    // NOT only when the picker is shown. A single installed tier hides the picker, but the tier
    // the state resolved (e.g. q4-only) must still ride the payload so the worker budgets/loads
    // that tier instead of defaulting to q8 against a tier the user never downloaded (#1516). A
    // non-matrix model keeps `quantTier` empty (`tierQuantize("") === null`), so no tier is emitted.
    ...(selectablePrecision && tierQuantize(quantTier) !== null
      ? {
          mlxQuantize: tierQuantize(quantTier),
          // sc-10733: mark a DELIBERATE per-(screen, model) tier pick (`tierExplicit` — a persisted
          // sticky or a this-session pick) so the worker's capability clamp HONORS it: it runs if it
          // fits, rejects+warns if it can't, but never silently downtiers it. The pure global/base
          // default (no sticky) omits this, so the worker may downtier it to the best installed tier
          // that fits. Additive + only-when-explicit ⇒ default recipes stay byte-identical.
          ...(tierExplicit ? { mlxQuantizeExplicit: true } : {}),
        }
      : {}),
    // Krea 2 INT8-ConvRot tier (sc-9300, epic 9083): the online-rotation int8 DiT is NOT a bits-based
    // quant, so it can't ride `mlxQuantize` (its `tierQuantize` is null, so the spread above omits it).
    // Instead send a distinct `convRot: true` the worker maps to the ConvRot LoadSpec construction
    // (weights = Dir(bf16 snapshot) + text_encoder = File(convrot DiT)). Emitted only when the picker
    // is shown AND the picked tier is int8-convrot — disjoint from the mlxQuantize spread above.
    ...(selectablePrecision && !isIdeogram46(selectedModel ?? state.model) && showTierPicker && isConvRotTier(quantTier) ? { convRot: true } : {}),
    // NVFP4 tier (sc-11042, epic 11037): like int8-convrot, NVFP4 is NOT a bits-based quant — E2M1
    // elements + FP8-E4M3 block scales, ~4.5 effective bits/weight — so it can't ride `mlxQuantize`
    // (its `tierQuantize` is null, so the spread above omits it and mlxQuantize stays out of the
    // payload entirely). Instead send the distinct `quantTier: "nvfp4"` label the worker's tier-select
    // reads (`nvfp4_requested` → the `nvfp4/` tier subdir + `Quant::Nvfp4`). sc-12006 already
    // established this exact key/value as the tier's identity on the asset record, so the signal the
    // studio sends and the telemetry the worker stores are the same string.
    //
    // Emitted ONLY when the picker is shown AND the user explicitly picked nvfp4 — disjoint from both
    // spreads above. This is the SC#5 opt-in at the payload layer: absent this deliberate pick no
    // request ever carries the label, so no q4 render can be silently upgraded to NVFP4 on Blackwell.
    // FP8R and W4A8 (SW-6135) must identify even a single installed tier (including Simple's hidden
    // picker). Unlike the legacy NVFP4 opt-in, omitting either would request a different format.
    ...(selectablePrecision &&
      ((isIdeogram46(selectedModel ?? state.model) && ["fp8","nf4","int8-convrot"].includes(quantTier)) || isFp8rTier(quantTier) || isW4a8Tier(quantTier) ||
        ((showTierPicker || tierExplicit) && isNvfp4Tier(quantTier)))
      ? { quantTier } : {}),
    // PiD decoder (epic 7840, sc-7851): emit usePid:true only when the toggle is shown
    // (model PiD-eligible AND checkpoint installed) AND on. The worker swaps the native
    // VAE for the PiD decode + 2K/4K super-resolve pass; it rides `advanced` (opaque
    // pass-through, zero contract-snapshot drift) and is cloned into the asset's
    // rawAdapterSettings — that recorded `usePid:true` is the output's non-commercial
    // marker. The worker independently no-ops to the native VAE if the checkpoint is gone.
    ...(showPidToggle && usePid ? { usePid: true } : {}),
    // PiD output tier (sc-10054): PiD super-resolves the base render 4×, so the tier sets the output
    // size by capping the effective base. Emit `pidTarget:"2k"` only when the PiD toggle is shown+on AND
    // 2K is picked; "4k" is the worker default, so omitting it keeps existing usePid recipes byte-identical.
    ...(showPidToggle && usePid && pidTarget === "2k" ? { pidTarget: "2k" } : {}),
    // Descriptor-derived alternate decoder. The UI exposes only ids from capability facts; the API
    // and worker independently revalidate eligibility/install state. Never emit alongside PiD.
    ...(showDecoderPicker && !usePid && decoder && decoder !== "native" ? { decoder } : {}),
    // IP-Adapter / InstantID reference strength only applies when a character
    // reference is attached AND the model uses the IP-Adapter knob; Qwen's
    // edit pipeline ignores this scalar (hideReferenceStrength gates it out).
    ...(mode === "character_image" && referenceAssetId && !hideReferenceStrength
      ? { ipAdapterScale }
      : {}),
    // Identity structure (controlnetConditioningScale) is InstantID-only — sent
    // only when the model exposes the control and a reference is attached.
    ...(mode === "character_image" && referenceAssetId && identityStructure
      ? { controlnetConditioningScale: controlnetScale }
      : {}),
    // Variation knob (trueCfgScale) — FLUX uses it alongside ipAdapterScale,
    // Qwen uses it as the only variation lever. Sent only when the model
    // declares a variationStrength slider AND a reference is attached.
    ...(mode === "character_image" && referenceAssetId && variationStrength
      ? { trueCfgScale }
      : {}),
    // img2img reference-guided generation (epic 8588 slice A, sc-8593): emit advanced.strength when an
    // img2img-capable model (Krea 2 Turbo) has a reference picked in the shared "Start from an image"
    // panel. The worker's krea arm routes referenceAssetId + this strength to generate_turbo_img2img.
    // Full 0.0–1.0 (default 0.5, the slider midpoint); always sent when a reference is attached so the
    // worker owns the band semantics (the usable window is model-specific — A0/sc-8589).
    ...(supportsImg2img && img2imgReferenceAssetId
      ? { strength: img2imgStrength }
      : {}),
    // Display context survives deletion while the job waits in the queue.
    ...(mode === "text_to_image" && supportsImg2img && img2imgReferenceAssetId && imageReferenceDetails?.assetId === img2imgReferenceAssetId
      ? { imageReference: imageReferenceDetails } : {}),
    // Krea "text style" tap-reweight gain (sc-11878): emit advanced.textStyleGain only when the model
    // declares the control AND it's off the 1.0 no-op default — keeps existing recipes byte-identical.
    // The worker clamps to [0.25, 1.75]; candle-gen-krea reweights the Qwen3-VL taps (Krea-only).
    ...(supportsTextStyle &&
    Number.isFinite(Number(textStyleGain)) &&
    Number(textStyleGain) !== 1
      ? { textStyleGain: Number(textStyleGain) }
      : {}),
    // View angle (InstantID) — only when a specific angle is chosen and no pose is
    // selected (a library pose drives the whole body, superseding the head angle).
    ...(mode === "character_image" && referenceAssetId && viewAngles && viewAngle && !posePayload.length
      ? { viewAngle }
      : {}),
    // Pose library (InstantID) — one image per selected pose; faceRestore toggles
    // the full-body face-restoration pass.
    ...("poses" in strictControl ? { poses: strictControl.poses, faceRestore } : {}),
    // Strict-control conditioning (epic 8236, sc-8245). The control type the worker's shared
    // strict-control driver reads (strict_control.rs `requested_control_kind`). Pose is the
    // engine default (omitted → byte-preserved), so only non-pose modes ride the payload. The
    // control-lock strength (`advanced.controlScale`) is sent whenever the panel is active.
    ...("controlMode" in strictControl ? { controlMode: strictControl.controlMode } : {}),
    // Use-as-is passthrough: a pre-made canny/depth map fed verbatim
    // (strict_control.rs `resolve_user_control_map`). Derive mode uses request.sourceAssetId.
    ...("controlImage" in strictControl ? { controlImage: strictControl.controlImage } : {}),
    ...(controlActive ? { controlScale: effectiveControlScale } : {}),
    // Trained ControlNet overlay selection (sc-10165 B4): the picked overlay id (pose backbones that
    // apply a registered overlay, e.g. Krea 2 Turbo). The API resolves it to the overlay's weights path
    // (`resolve_control_overlay_selection`); the worker strict-control lane loads that.
    ...("controlWeights" in strictControl ? { controlWeights: strictControl.controlWeights } : {}),
    // Style Catalog recipe round-trip (sc-13132): when a catalog style is applied client-side, the
    // outgoing top-level `prompt` is the COMPOSED string (styleComposer wraps it into a `Style:` /
    // `Subject:` template — see imageJobRequest.js). Recording only the composed prompt would lose
    // the two facts needed to reproduce the studio state on replay: WHICH style the user picked, and
    // the RAW pre-style prompt. Persist both here (they ride `advanced`, which the worker clones
    // verbatim into rawAdapterSettings — no backend change), so rehydrate can re-select the Style
    // picker AND restore the raw prompt box. Re-running then recomposes the IDENTICAL prompt (the
    // composer is pure) instead of re-wrapping the already-composed prompt into a second `Style:`
    // block. Emitted ONLY when a style is applied (styleId set), so styleless recipes stay
    // byte-identical. `stylePrompt` may be "" (a style with no user prose still round-trips exactly).
    ...(styleId ? { styleId, stylePrompt: styleUserPrompt ?? "" } : {}),
    // Krea 2 multi-phase denoise (epic 13879 S5, sc-13885): the ordered `advanced.phases` list the
    // worker's `parse_multiphase_specs` consumes (crates/sceneworks-worker/.../krea_multiphase.rs).
    // Emitted ONLY when the multi-phase editor is active (krea_2_raw + text-to-image + enabled) AND
    // carries at least one phase — so a normal single-phase Raw job (editor off/empty, or any other
    // model) adds NOTHING new and stays byte-for-byte unchanged. `phases` is already in the exact
    // { steps, guidance, loras:[{ index, weight? }] } shape the worker parses; the omit-when-inactive
    // rule keeps the round-trip lossless.
    ...(multiPhaseActive && Array.isArray(phases) && phases.length ? { phases } : {}),

    }),
  };
}
