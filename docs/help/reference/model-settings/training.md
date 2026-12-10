---
id: training-model-settings
title: Training Studio settings
kind: reference
summary: What each Training Studio setting does, its range and default, and which training targets offer it.
keywords: [training settings, LoRA training, learning rate, rank, optimizer]
related: [training-studio]
appliesTo: []
order: 160
---

This reference lists the settings Training Studio draws from each model's option schema. Which of them you see depends on the selected training target; each section names the targets that offer it. For the page itself, see [Training Studio](help:training-studio).

## targetId

- **Default:** required (no default)
- **Targets:** all 26 training targets.
- **Setting key:** `training.targetId`

## datasetId

- **Default:** required (no default)
- **Targets:** all 26 training targets.
- **Setting key:** `training.datasetId`

## rank

- **Default:** the training target's default (`defaults.rank`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.rank`

## alpha

- **Default:** the training target's default (`defaults.alpha`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.alpha`

## learningRate

- **Default:** the training target's default (`defaults.learningRate`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.learningRate`

## steps

- **Default:** the training target's default (`defaults.steps`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.steps`

## batchSize

- **Default:** the training target's default (`defaults.batchSize`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.batchSize`

## gradientAccumulation

- **Default:** the training target's default (`defaults.gradientAccumulation`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.gradientAccumulation`

## resolution (training.config.resolution)

- **Default:** the training target's default (`defaults.resolution`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.resolution`

## seed

- **Default:** the training target's default (`defaults.seed`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.seed`

## optimizer

- **Default:** the training target's default (`defaults.optimizer`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.optimizer`

## triggerWord

- **Default:** the training target's default (`defaults.triggerWord`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.triggerWord`

## baseTier

- **Default:** chosen by the model runtime (densest installed MiniMax-H3-Image tier)
- **Targets:** 2 of 26: MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.baseTier`

## weightDecay

- **Default:** the training target's default (`defaults.advanced.weightDecay`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.weightDecay`

## lrScheduler (training.advanced.lrScheduler)

- **Default:** the training target's default (`defaults.advanced.lrScheduler`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.lrScheduler`

## lrWarmupSteps

- **Default:** the training target's default (`defaults.advanced.lrWarmupSteps`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.lrWarmupSteps`

## networkType

- **Default:** the training target's default (`defaults.advanced.networkType`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.networkType`

## decomposeFactor

- **Default:** the training target's default (`defaults.advanced.decomposeFactor`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.decomposeFactor`

## loraTargetModules

- **Default:** the training target's default (`defaults.advanced.loraTargetModules`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.loraTargetModules`

## timestepType

- **Default:** the training target's default (`defaults.advanced.timestepType`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.timestepType`

## timestepBias

- **Default:** the training target's default (`defaults.advanced.timestepBias`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.timestepBias`

## lossType

- **Default:** the training target's default (`defaults.advanced.lossType`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.lossType`

## mixedPrecision

- **Default:** the training target's default (`defaults.advanced.mixedPrecision`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.mixedPrecision`

## gradientCheckpointing

- **Default:** the training target's default (`defaults.advanced.gradientCheckpointing`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.gradientCheckpointing`

## cacheLatents

- **Default:** the training target's default (`defaults.advanced.cacheLatents`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.cacheLatents`

## cacheTextEmbeddings

- **Default:** the training target's default (`defaults.advanced.cacheTextEmbeddings`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.cacheTextEmbeddings`

## controlType

- **Default:** the training target's default (`defaults.advanced.controlType`)
- **Targets:** 1 of 26: Krea 2 ControlNet.
- **Setting key:** `training.advanced.controlType`

## memoryLimitBytes

- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.memoryLimitBytes`

## memoryLimitFraction

- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.memoryLimitFraction`

## requestedGpu

- **Default:** the training target's default (`defaults.advanced.requestedGpu`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.requestedGpu`

## personGate

- **Default:** off
- **Targets:** 1 of 26: Krea 2 ControlNet.
- **Setting key:** `training.advanced.personGate`

## optimizerDCoef

- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.optimizerDCoef`

## numFrames

- **Default:** the training target's default (`defaults.advanced.numFrames`)
- **Targets:** 5 of 26: LTX-2.3 Video LoRA, LTX-2.5 Video LoRA, Wan2.2 14B I2V Video LoRA, Wan2.2 14B T2V Video LoRA, Wan2.2 Video LoRA.
- **Setting key:** `training.advanced.numFrames`

## `vae_posterior`

- **Default:** `posterior_mean_v1`
- **Targets:** 2 of 26: MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.modelOptions.vae_posterior`

## mode

- **Default:** the training target's default (`defaults.advanced.flux3.mode`)
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.mode`

## `caption_dropout`

- **Default:** `0`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.caption_dropout`

## `max_sequence_length`

- **Default:** `512`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.max_sequence_length`

## `center_crop`

- **Default:** off
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.center_crop`

## `random_flip`

- **Default:** off
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.random_flip`

## `weighting_scheme`

- **Default:** inherits the training.advanced.timestepType
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.weighting_scheme`

## `logit_mean`

- **Default:** `0`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.logit_mean`

## `logit_std`

- **Default:** `1`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.logit_std`

## `mode_scale`

- **Default:** `1.29`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.mode_scale`

## `max_grad_norm`

- **Default:** `1`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.max_grad_norm`

## `lr_scheduler (training.advanced.flux3.lr_scheduler)`

- **Default:** inherits the training.advanced.lrScheduler
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.lr_scheduler`

## `lr_num_cycles`

- **Default:** `1`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.lr_num_cycles`

## `lr_power`

- **Default:** `1`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.lr_power`

## `with_prior_preservation`

- **Default:** off
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.with_prior_preservation`

## `use_rslora`

- **Default:** off
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.use_rslora`

## `use_dora`

- **Default:** off
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.use_dora`

## `lora_dropout`

- **Default:** `0`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.lora_dropout`

## `rank_pattern`

- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.rank_pattern`

## `alpha_pattern`

- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.alpha_pattern`

## weightNoiseSigma

- **Default:** the training target's default (`defaults.advanced.weightNoiseSigma`)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet.
- **Setting key:** `training.advanced.weightNoiseSigma`

## gradientNoiseEta

- **Default:** the training target's default (`defaults.advanced.gradientNoiseEta`)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet.
- **Setting key:** `training.advanced.gradientNoiseEta`

## gradientNoiseGamma

- **Default:** the training target's default (`defaults.advanced.gradientNoiseGamma`)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet.
- **Setting key:** `training.advanced.gradientNoiseGamma`

## subjectMaskLoss

- **Default:** the training target's default (`defaults.advanced.subjectMaskLoss`)
- **Targets:** 17 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, LTX-2.5 Video LoRA, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.subjectMaskLoss`

## subjectMaskBackgroundWeight

- **Default:** the training target's default (`defaults.advanced.subjectMaskBackgroundWeight`)
- **Targets:** 17 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, LTX-2.5 Video LoRA, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.subjectMaskBackgroundWeight`

## subjectMaskSubjectWeight

- **Default:** the training target's default (`defaults.advanced.subjectMaskSubjectWeight`)
- **Targets:** 17 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, LTX-2.5 Video LoRA, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.subjectMaskSubjectWeight`

## depthAnchoringWeight

- **Default:** the training target's default (`defaults.advanced.depthAnchoringWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringWeight`

## depthAnchoringMinT

- **Default:** the training target's default (`defaults.advanced.depthAnchoringMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringMinT`

## depthAnchoringMaxT

- **Default:** the training target's default (`defaults.advanced.depthAnchoringMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringMaxT`

## depthAnchoringEvery

- **Default:** the training target's default (`defaults.advanced.depthAnchoringEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringEvery`

## bodyProportionWeight

- **Default:** the training target's default (`defaults.advanced.bodyProportionWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionWeight`

## bodyProportionMinT

- **Default:** the training target's default (`defaults.advanced.bodyProportionMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionMinT`

## bodyProportionMaxT

- **Default:** the training target's default (`defaults.advanced.bodyProportionMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionMaxT`

## bodyProportionEvery

- **Default:** the training target's default (`defaults.advanced.bodyProportionEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionEvery`

## bodyShapeWeight

- **Default:** the training target's default (`defaults.advanced.bodyShapeWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeWeight`

## bodyShapeMinT

- **Default:** the training target's default (`defaults.advanced.bodyShapeMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeMinT`

## bodyShapeMaxT

- **Default:** the training target's default (`defaults.advanced.bodyShapeMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeMaxT`

## bodyShapeEvery

- **Default:** the training target's default (`defaults.advanced.bodyShapeEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeEvery`

## normalWeight

- **Default:** the training target's default (`defaults.advanced.normalWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalWeight`

## normalMinT

- **Default:** the training target's default (`defaults.advanced.normalMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalMinT`

## normalMaxT

- **Default:** the training target's default (`defaults.advanced.normalMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalMaxT`

## normalEvery

- **Default:** the training target's default (`defaults.advanced.normalEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalEvery`

## identityLossWeight

- **Default:** the training target's default (`defaults.advanced.identityLossWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossWeight`

## identityLossMinT

- **Default:** the training target's default (`defaults.advanced.identityLossMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossMinT`

## identityLossMaxT

- **Default:** the training target's default (`defaults.advanced.identityLossMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossMaxT`

## identityLossEvery

- **Default:** the training target's default (`defaults.advanced.identityLossEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossEvery`

## faceLandmarkLossWeight

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossWeight`

## faceLandmarkLossMinT

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossMinT`

## faceLandmarkLossMaxT

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossMaxT`

## faceLandmarkLossEvery

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossEvery`

## vaeAnchorWeight

- **Default:** the training target's default (`defaults.advanced.vaeAnchorWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorWeight`

## vaeAnchorMinT

- **Default:** the training target's default (`defaults.advanced.vaeAnchorMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorMinT`

## vaeAnchorMaxT

- **Default:** the training target's default (`defaults.advanced.vaeAnchorMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorMaxT`

## vaeAnchorEvery

- **Default:** the training target's default (`defaults.advanced.vaeAnchorEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorEvery`

## latentLpipsWeight

- **Default:** the training target's default (`defaults.advanced.latentLpipsWeight`)
- **Targets:** 7 of 26: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsWeight`

## latentLpipsMinT

- **Default:** the training target's default (`defaults.advanced.latentLpipsMinT`)
- **Targets:** 7 of 26: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsMinT`

## latentLpipsMaxT

- **Default:** the training target's default (`defaults.advanced.latentLpipsMaxT`)
- **Targets:** 7 of 26: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsMaxT`

## latentLpipsEvery

- **Default:** the training target's default (`defaults.advanced.latentLpipsEvery`)
- **Targets:** 7 of 26: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsEvery`

## bodyProportionIncludeHead

- **Default:** the training target's default (`defaults.advanced.bodyProportionIncludeHead`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionIncludeHead`

## bodyShapeMinCos

- **Default:** the training target's default (`defaults.advanced.bodyShapeMinCos`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeMinCos`

## normalRestrictToSubject

- **Default:** the training target's default (`defaults.advanced.normalRestrictToSubject`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalRestrictToSubject`

## identityLossMinCos

- **Default:** the training target's default (`defaults.advanced.identityLossMinCos`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossMinCos`

## identityLossReference

- **Default:** the training target's default (`defaults.advanced.identityLossReference`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossReference`

## depthAnchoringModel

- **Default:** the training target's default (`defaults.advanced.depthAnchoringModel`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringModel`

## resolution (training.advanced.resolutionBuckets[].resolution)

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.resolutionBuckets[].resolution`

## width (training.advanced.resolutionBuckets[].width)

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.resolutionBuckets[].width`

## height (training.advanced.resolutionBuckets[].height)

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.resolutionBuckets[].height`

## repeats (training.advanced.resolutionBuckets[].repeats)

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.resolutionBuckets[].repeats`

## width (training.advanced.aspectRatioBuckets[].width)

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.aspectRatioBuckets[].width`

## height (training.advanced.aspectRatioBuckets[].height)

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.aspectRatioBuckets[].height`

## repeats (training.advanced.aspectRatioBuckets[].repeats)

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.aspectRatioBuckets[].repeats`

## trainingAdapterRepo

- **Targets:** 3 of 26: MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.trainingAdapterRepo`

## trainingAdapterVersion

- **Default:** inherits the `training_adapter::training_adapter_model (the repo's default version when a repo is selected)`
- **Targets:** 3 of 26: MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.trainingAdapterVersion`

## ltxWorkflow

- **Default:** the training target's default (`defaults.advanced.ltxWorkflow`)
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxWorkflow`

## isGenerated (training.advanced.ltxVideo.isGenerated)

- **Default:** inherits the target.ui.ltxWorkflowPlans[ltxWorkflow].video.isGenerated
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.isGenerated`

## type (training.advanced.ltxVideo.conditions[].type)

- **Default:** required (no default)
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].type`

## probability (training.advanced.ltxVideo.conditions[].probability)

- **Default:** required (no default)
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].probability`

## tensorKey (training.advanced.ltxVideo.conditions[].tensorKey)

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].tensorKey`

## temporalBoundary (training.advanced.ltxVideo.conditions[].temporalBoundary)

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].temporalBoundary`

## spatialRegion (training.advanced.ltxVideo.conditions[].spatialRegion)

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].spatialRegion`

## spatialScaleFactor (training.advanced.ltxVideo.conditions[].spatialScaleFactor)

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].spatialScaleFactor`

## temporalScaleFactor (training.advanced.ltxVideo.conditions[].temporalScaleFactor)

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].temporalScaleFactor`

## isGenerated (training.advanced.ltxAudio.isGenerated)

- **Default:** inherits the target.ui.ltxWorkflowPlans[ltxWorkflow].audio.isGenerated
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.isGenerated`

## type (training.advanced.ltxAudio.conditions[].type)

- **Default:** required (no default)
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].type`

## probability (training.advanced.ltxAudio.conditions[].probability)

- **Default:** required (no default)
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].probability`

## tensorKey (training.advanced.ltxAudio.conditions[].tensorKey)

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].tensorKey`

## temporalBoundary (training.advanced.ltxAudio.conditions[].temporalBoundary)

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].temporalBoundary`

## spatialRegion (training.advanced.ltxAudio.conditions[].spatialRegion)

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].spatialRegion`

## spatialScaleFactor (training.advanced.ltxAudio.conditions[].spatialScaleFactor)

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].spatialScaleFactor`

## temporalScaleFactor (training.advanced.ltxAudio.conditions[].temporalScaleFactor)

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].temporalScaleFactor`

## depthInit

- **Default:** the training target's default (`defaults.advanced.depthInit`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.depthInit`

## loadFromJobId

- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.loadFromJobId`

## Start from (training.advanced.iris.init)

- **Default:** the training target's default (`defaults.advanced.iris.init`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.init`

## Prediction target

- **Default:** inherits the Iris model config.flow.prediction
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.prediction`

## Flow shift

- **Default:** inherits the Iris model config.flow.shift
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.flow_shift`

## Shift law

- **Default:** inherits the `Iris model config.flow.shift_law`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.shift_law`

## Shift base tokens

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.shift_base_tokens`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.shift_base_tokens`

## Logit-normal mean

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.logit_mean`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.logit_mean`

## Logit-normal std

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.logit_std`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.logit_std`

## x-prediction sigma floor

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.x_pred_sigma_min`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.x_pred_sigma_min`

## Caption dropout

- **Default:** the training target's default (`defaults.advanced.iris.text_dropout`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.text_dropout`

## `Gradient clip (training.advanced.iris.gradient_clip)`

- **Default:** the training target's default (`defaults.advanced.iris.gradient_clip`)
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.gradient_clip`

## Betas (training.advanced.iris.betas)

- **Default:** the training target's default (`defaults.advanced.iris.betas`)
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.betas`

## Muon momentum

- **Default:** `0.95`
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.muon_momentum`

## Muon Nesterov

- **Default:** on
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.muon_nesterov`

## Muon LR adjustment

- **Default:** `rms_norm`
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.muon_adjust_lr`

## Auto LR scaling

- **Default:** `none`
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.auto_lr`

## Base batch size

- **Default:** `256`
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.base_batch_size`

## `EMA (training.advanced.iris.ema_enabled)`

- **Default:** the training target's default (`defaults.advanced.iris.ema_enabled`)
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.ema_enabled`

## `EMA decay (training.advanced.iris.ema_decay)`

- **Default:** the training target's default (`defaults.advanced.iris.ema_decay`)
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.ema_decay`

## `Epochs (training.advanced.iris.num_epochs)`

- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.num_epochs`

## Caption field

- **Default:** the training target's default (`defaults.advanced.iris.caption_field`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.caption_field`

## Caption fields

- **Default:** the training target's default (`defaults.advanced.iris.caption_fields`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.caption_fields`

## Caption overflow

- **Default:** the training target's default (`defaults.advanced.iris.on_caption_overflow`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.on_caption_overflow`

## Text conditioning

- **Default:** the training target's default (`defaults.advanced.iris.text_conditioning`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.text_conditioning`

## Override LR on resume

- **Default:** off
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.override_lr_on_resume`

## `Export weights (training.advanced.iris.export_weights)`

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve / DepthTrainPlan::resolve: artifact and EMA selection`)
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.export_weights`

## `Export precision (training.advanced.iris.export_dtype)`

- **Default:** the training target's default (`defaults.advanced.iris.export_dtype`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.export_dtype`

## Training size

- **Default:** the training target's default (`defaults.advanced.iris.depth_size`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.depth_size`

## Resize

- **Default:** the training target's default (`defaults.advanced.iris.resize`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.resize`

## Crop (training.advanced.iris.crop)

- **Default:** the training target's default (`defaults.advanced.iris.crop`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.crop`

## Horizontal flip probability

- **Default:** the training target's default (`defaults.advanced.iris.hflip_prob`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.hflip_prob`

## Gradient loss weight

- **Default:** the training target's default (`defaults.advanced.iris.gradient_weight`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.gradient_weight`

## Low percentile

- **Default:** the training target's default (`defaults.advanced.iris.low_percentile`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.low_percentile`

## High percentile

- **Default:** the training target's default (`defaults.advanced.iris.high_percentile`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.high_percentile`

## Clip the target to the percentiles

- **Default:** the training target's default (`defaults.advanced.iris.clip_target`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.clip_target`

## Loss reduction

- **Default:** the training target's default (`defaults.advanced.iris.loss_reduction`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.loss_reduction`

## Invalid examples

- **Default:** the training target's default (`defaults.advanced.iris.invalid_examples`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.invalid_examples`

## Minimum valid pixels

- **Default:** the training target's default (`defaults.advanced.iris.min_valid_pixels`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.min_valid_pixels`

## Depth head init

- **Default:** chosen by the model runtime (`gen_core_iris::train::depth::DepthTrainPlan::resolve`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.reducer_init`

## Curriculum stage

- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.stage`

## Parent stage

- **Default:** inherits the `gen_core_iris::train::upstream::stage_preset(stage).parent`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.parent_stage`

## Shape policy

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: fixed or translated stage shape`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.shape_policy`

## Aspect buckets

- **Default:** `shared21-512`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.aspect_ratio_bucket`

## Shape alignment

- **Default:** `32`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.shape_align`

## Max aspect ratio

- **Default:** `4`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.shape_max_ratio`

## RoPE law

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: model rope configuration`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.rope_aspect`

## Activation checkpointing

- **Default:** inherits the training.advanced.gradientCheckpointing: full when true, none when false
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.activation_checkpointing`

## Checkpoint every Nth block

- **Default:** `2`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.ac_selective_every`

## Expected global batch

- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.expected_global_batch`

## Scale warmup by rank count

- **Default:** on
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.scale_warmup_by_world`

## Resume optimizer state

- **Default:** `full`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.resume_optimizer`

## Pixel (L2) loss weight

- **Default:** the training target's default (`defaults.advanced.iris_restore.loss_l2`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.loss_l2`

## LPIPS loss weight

- **Default:** the training target's default (`defaults.advanced.iris_restore.loss_lpips`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.loss_lpips`

## GAN loss weight

- **Default:** the training target's default (`defaults.advanced.iris_restore.loss_gan`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.loss_gan`

## GAN real label

- **Default:** the training target's default (`defaults.advanced.iris_restore.gan_real_label`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.gan_real_label`

## Critic learning rate

- **Default:** inherits the training.config.learningRate
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.lr_critic`

## `Betas (training.advanced.iris_restore.betas)`

- **Default:** the training target's default (`defaults.advanced.iris_restore.betas`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.betas`

## Critic betas

- **Default:** inherits the `training.advanced.iris_restore.betas`
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_betas`

## Critic weight decay

- **Default:** inherits the training.advanced.weightDecay
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_weight_decay`

## `Gradient clip (training.advanced.iris_restore.gradient_clip)`

- **Default:** the training target's default (`defaults.advanced.iris_restore.gradient_clip`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.gradient_clip`

## Critic gradient clip

- **Default:** the training target's default (`defaults.advanced.iris_restore.critic_gradient_clip`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_gradient_clip`

## `EMA (training.advanced.iris_restore.ema_enabled)`

- **Default:** the training target's default (`defaults.advanced.iris_restore.ema_enabled`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.ema_enabled`

## `EMA decay (training.advanced.iris_restore.ema_decay)`

- **Default:** the training target's default (`defaults.advanced.iris_restore.ema_decay`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.ema_decay`

## `Crop (training.advanced.iris_restore.crop)`

- **Default:** the training target's default (`defaults.advanced.iris_restore.crop`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.crop`

## Critic precision

- **Default:** the training target's default (`defaults.advanced.iris_restore.critic_dtype`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_dtype`

## `Start from (training.advanced.iris_restore.init)`

- **Default:** the training target's default (`defaults.advanced.iris_restore.init`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.init`

## `Epochs (training.advanced.iris_restore.num_epochs)`

- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.num_epochs`

## `Export weights (training.advanced.iris_restore.export_weights)`

- **Default:** chosen by the model runtime (`gen_core_iris::restoration_train::RestoreTrainPlan::resolve.export_weights`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.export_weights`

## `Export precision (training.advanced.iris_restore.export_dtype)`

- **Default:** the training target's default (`defaults.advanced.iris_restore.export_dtype`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.export_dtype`

## Adapter init

- **Default:** chosen by the model runtime (`gen_core_iris::restoration_train::RestoreTrainPlan::resolve.lora_init`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.lora_init`

## REPA weight

- **Default:** `0`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.weight`

## REPA variant

- **Default:** `repa`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.variant`

## iREPA spatial-norm gamma

- **Default:** `1`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.spatial_norm_gamma`

## Projector width

- **Default:** `2048`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.proj_hidden_dim`

## Teacher image size

- **Default:** `224`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.teacher_image_size`

## Teacher sees the student's resolution

- **Default:** off
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.teacher_match_student`

## Aligned block

- **Default:** chosen by the model runtime (`gen_core_iris::train::repa::RepaPlan::parse: default layer`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.layer`

## Lazy sync (non-finite guard on the clipped norm)

- **Default:** off
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.perf.lazy_sync`

## Strategy

- **Default:** `ddp`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.strategy`

## Sharding

- **Default:** `full`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.sharding`

## Gathered parameter precision

- **Default:** `bf16`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.param_dtype`

## Reduction precision

- **Default:** `fp32`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.reduce_dtype`

## Reshard after forward

- **Default:** on
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.reshard_after_forward`

## Checkpoint writing

- **Default:** `auto`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.checkpoint_io`

## Ranks

- **Default:** chosen by the model runtime (`gen_core_iris::train::dist::parse_dist`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.world_size`

## Share one device between ranks

- **Default:** off
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.share_device`

## Rank timeout (s)

- **Default:** `5400`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.timeout_secs`

## Rank start-up timeout (s)

- **Default:** `600`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.rendezvous_timeout_secs`

## Cancel grace (s)

- **Default:** `120`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.cancel_grace_secs`

## Ranks per sharded copy

- **Default:** `0`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.mesh.dp_shard`

## Replicated copies

- **Default:** `0`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.mesh.dp_replicate`

## `final_sinc_prob`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.final_sinc_prob`

## `use_hflip`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.use_hflip`

## `use_rot`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.use_rot`

## `use_sharpener`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.use_sharpener`

## `second_blur_prob`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.second_blur_prob`

## `stage2_scale`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.stage2_scale`

## `resize_back`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.resize_back`

## `kernel_list`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.kernel_list`

## `kernel_prob`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.kernel_prob`

## `sinc_prob`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.sinc_prob`

## `blur_sigma`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.blur_sigma`

## `betag_range`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.betag_range`

## `betap_range`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.betap_range`

## `resize_prob`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.resize_prob`

## `resize_range`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.resize_range`

## `gaussian_noise_prob`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.gaussian_noise_prob`

## `noise_range`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.noise_range`

## `poisson_scale_range`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.poisson_scale_range`

## `gray_noise_prob`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.gray_noise_prob`

## `jpeg_range`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.jpeg_range`

## `kernel_list2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.kernel_list2`

## `kernel_prob2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.kernel_prob2`

## `sinc_prob2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.sinc_prob2`

## `blur_sigma2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.blur_sigma2`

## `betag_range2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.betag_range2`

## `betap_range2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.betap_range2`

## `resize_prob2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.resize_prob2`

## `resize_range2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.resize_range2`

## `gaussian_noise_prob2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.gaussian_noise_prob2`

## `noise_range2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.noise_range2`

## `poisson_scale_range2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.poisson_scale_range2`

## `gray_noise_prob2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.gray_noise_prob2`

## `jpeg_range2`

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.jpeg_range2`
