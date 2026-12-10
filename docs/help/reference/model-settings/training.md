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

This reference explains every setting Training Studio can send for a training run. Which settings you see depends on the selected **Target**; each section names the targets that offer it, and a cleared advanced field falls back to the preset's value. For the page itself, see [Training Studio](help:training-studio).

A few terms recur. A **step** runs one batch of images through the model; an **update** changes the trained weights and happens once every **Gradient accumulation** steps. A **LoRA** is a small add-on trained on top of a frozen base model. The **noise level** of a training example runs from 0 (the clean image) to 1 (pure noise); several settings choose or limit the noise levels a step trains on. The extra losses (depth, body, face, VAE anchor and E-LatentLPIPS) are off until you give them a weight.

## Target

The training target: the base model you train on and what the run produces, such as a LoRA, a LoKr, a full fine-tune or a ControlNet. The target decides which of the settings below appear, their limits and the preset values the form starts from.

- **Default:** required (no default)
- **Targets:** all 26 training targets.
- **Setting key:** `training.targetId`

## Dataset

The dataset whose images and captions the run trains on. The run also records which version of the dataset it was set up with.

- **Default:** required (no default)
- **Targets:** all 26 training targets.
- **Setting key:** `training.datasetId`

## Rank

The size of a LoRA adapter. A LoRA (low-rank adaptation) leaves the base model untouched and learns a small add-on made of two thin matrices per adapted layer; rank is their shared inner width. A higher rank gives the adapter more trainable values to learn with and makes a larger file.

- **Default:** the training target's default (`defaults.rank`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.rank`

## Alpha

Scales how strongly the LoRA adapter's output is added to the base model: the adapter's contribution is multiplied by alpha ÷ rank. With alpha equal to **Rank** the factor is 1; raising alpha relative to rank makes the adapter's effect stronger.

- **Default:** the training target's default (`defaults.alpha`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.alpha`

## Learning rate

How large each training update is. Too high can make training unstable; too low learns slowly. With the Prodigy optimizer (`prodigyopt`), which estimates its own step size, a value below 0.1 is replaced by 1.0 and acts as a multiplier on that estimate.

- **Default:** the training target's default (`defaults.learningRate`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.learningRate`

## Steps

How long the run trains, counted in training passes: each step runs one batch through the model and computes its gradients. The optimizer applies an update once every **Gradient accumulation** steps, so the number of updates is steps ÷ gradient accumulation.

- **Default:** the training target's default (`defaults.steps`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.steps`

## Batch size

How many training images go through the model together in one step. A larger batch averages more images into each gradient, which smooths training, but needs more memory.

- **Default:** the training target's default (`defaults.batchSize`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.batchSize`

## Gradient accumulation

How many steps' gradients are added together before the optimizer makes one update. It lets you train as if the batch were **Batch size** × this value without the memory a batch that large would need. **Steps**, **LR warmup steps** and checkpoint saves still count steps, not updates.

- **Default:** the training target's default (`defaults.gradientAccumulation`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.gradientAccumulation`

## Resolution

The training size in pixels. Most trainers keep each image's own aspect ratio and resize it to about this many pixels squared (1024 means about 1024 × 1024 pixels of area), never enlarging a smaller image; an image more elongated than 4:1 is cropped to 4:1 first. Higher resolutions keep more detail but need more memory and time per step.

- **Default:** the training target's default (`defaults.resolution`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.resolution`

## Seed

The starting number for the trainer's random choices, such as the noise added to each image and the noise level picked for each step. The same seed with the same settings and dataset repeats the same run. The Studio shows it only for MOSS targets, where it must be a whole number of 0 or more and has a **Randomize** button; other targets use their preset's seed.

- **Default:** the training target's default (`defaults.seed`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.seed`

## Optimizer

The method that turns gradients into weight updates. `adamw` is the standard choice; `adam` is the same without weight decay. `adamw8bit` is accepted for compatibility but the SceneWorks native trainers run it as ordinary full-precision AdamW. `prodigyopt` (Prodigy) estimates its own learning rate, and `rose` keeps no per-weight optimizer state; FLUX.3 targets accept only `adamw`.

- **Default:** the training target's default (`defaults.optimizer`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.optimizer`

## Trigger phrase

A word or phrase the run teaches the model to link with your subject or style. It is added to the start of every caption ("trigger, caption") unless the caption already contains it, ignoring case, and it is saved in the finished model's metadata. Use the same phrase in your prompts to bring out what the run learned.

- **Default:** the training target's default (`defaults.triggerWord`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.config.triggerWord`

## Base tier

Which installed version of the MiniMax-H3-Image base model the adapter trains on; the base stays frozen. `auto` picks the densest (highest-precision) tier you have installed, while the packed `q8` and `q4` tiers fit in less memory. An explicit tier must be installed; the run never swaps it for another.

- **Default:** chosen by the model runtime (densest installed MiniMax-H3-Image tier)
- **Targets:** 2 of 26: MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.baseTier`

## Weight decay

A gentle pull of the trained weights toward zero at every update, which keeps them from growing large. AdamW and Rose apply it separately from the gradient step; the `adam` optimizer trains without it.

- **Default:** the training target's default (`defaults.advanced.weightDecay`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.weightDecay`

## LR scheduler

How the learning rate changes over the run. `constant` holds it fixed, `linear` lowers it in a straight line to 0 by the end, and `cosine` lowers it along a half cosine curve to 0. All three start after the **LR warmup steps**.

- **Default:** the training target's default (`defaults.advanced.lrScheduler`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.lrScheduler`

## LR warmup steps

How many steps the learning rate takes to ramp up from a small fraction to its full value at the start of the run, which avoids large, unsteady first updates. It counts steps; with **Gradient accumulation** above 1 the ramp covers that many steps divided by the accumulation, rounded up, in updates. 0 turns warmup off.

- **Default:** the training target's default (`defaults.advanced.lrWarmupSteps`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.lrWarmupSteps`

## Network type

What the run trains. `lora` learns a small low-rank add-on, `lokr` learns a LoKr add-on (built from a Kronecker product of two small matrices), and `full` fine-tunes the base model's own weights and produces a new base checkpoint instead of an adapter. A full fine-tune needs much more memory and cannot use the extra losses below.

- **Default:** the training target's default (`defaults.advanced.networkType`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.networkType`

## LoKr factor

How a LoKr adapter splits each layer into its two Kronecker factors. `-1` lets the trainer pick the largest factor automatically; per the Studio's guidance, larger values trade adapter size for capacity. Plain LoRA ignores it.

- **Default:** the training target's default (`defaults.advanced.decomposeFactor`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.decomposeFactor`

## MOSS target modules

Which layers of the model receive an adapter. Leave it empty to use the trainer's own selection of supported projections. The Studio shows this list only for MOSS targets, where each entry must be an exact, case-sensitive native layer path; other targets use their preset's list.

- **Default:** the training target's default (`defaults.advanced.loraTargetModules`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.loraTargetModules`

## Timestep type

How the trainer picks the noise level for each training example, from 0 (clean) to 1 (pure noise). `sigmoid` favors the middle of the range, `uniform` and `linear` pick every level equally often, and `weighted` averages the two. Some targets offer their own types, such as `shift` and `moss_stage3_v1` for MOSS or `logit_normal` for SD3 and FLUX.3.

- **Default:** the training target's default (`defaults.advanced.timestepType`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.timestepType`

## Timestep bias

Tilts the chosen noise levels after **Timestep type**. `high_noise` trains more often on noisy steps (it takes the square root of each level), `low_noise` trains more often on nearly clean steps (it squares each level), and `balanced` leaves them as drawn.

- **Default:** the training target's default (`defaults.advanced.timestepBias`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.timestepBias`

## Loss type

How the difference between the model's prediction and the target is scored. `mse` (mean squared error) squares each difference, so large mistakes count much more; `mae` (mean absolute error) counts every difference in proportion to its size.

- **Default:** the training target's default (`defaults.advanced.lossType`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.lossType`

## Precision

The number format the model's computations run in during training. `bf16` roughly halves the memory for intermediate results compared with `f32`; the adapter weights, gradients and optimizer state stay in full precision either way. LTX on CUDA always trains in `f32`, and Iris keeps `fp16` when you choose it.

- **Default:** the training target's default (`defaults.advanced.mixedPrecision`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.mixedPrecision`

## Gradient checkpointing

Saves memory by recomputing parts of the model during the backward pass instead of keeping them from the forward pass. The training result is the same; each step takes longer. On CUDA it is always on for Z-Image-Turbo, Krea 2, Krea 2 ControlNet, LTX-2.3, Wan2.2 14B and Qwen Image 2.1.

- **Default:** the training target's default (`defaults.advanced.gradientCheckpointing`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.gradientCheckpointing`

## Cache VAE latents

Encodes every training image with the VAE (the model's image encoder) once and keeps the results in memory for the whole run. Turned off, images are encoded again each time they are used, which keeps the VAE loaded and adds work to every step. The Studio shows this toggle only for MOSS targets.

- **Default:** the training target's default (`defaults.advanced.cacheLatents`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.cacheLatents`

## Cache text embeddings

Encodes every caption with the text encoder once and keeps the results in memory, so the text encoder does not have to stay loaded while training. Turned off, captions are encoded on demand during training. The Studio shows this toggle only for MOSS targets.

- **Default:** the training target's default (`defaults.advanced.cacheTextEmbeddings`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.cacheTextEmbeddings`

## Control type

The kind of guide image a ControlNet learns to follow. Krea 2 ControlNet offers only `pose`: SceneWorks renders a pose image from each training image and trains the ControlNet to reproduce the image from it. The Studio names the type in its ControlNet note rather than offering a choice.

- **Default:** the training target's default (`defaults.advanced.controlType`)
- **Targets:** 1 of 26: Krea 2 ControlNet.
- **Setting key:** `training.advanced.controlType`

## Memory limit (bytes)

An optional cap, in bytes, on the GPU or unified memory the trainer plans to use. It can only lower the budget the trainer finds on the device, never raise it. The Studio has no control for it.

- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.memoryLimitBytes`

## Memory limit (fraction)

An optional cap on training memory as a fraction, above 0 and up to 1, of the selected device's total memory (not its free memory). The Studio has no control for it.

- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.memoryLimitFraction`

## Requested GPU

Which GPU the run should use. `auto` lets SceneWorks choose; the other choices (**GPU 0**, **GPU 1** and so on) ask for that specific GPU.

- **Default:** the training target's default (`defaults.advanced.requestedGpu`)
- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.requestedGpu`

## Person gate

For Krea 2 ControlNet, skips training images in which a person detector finds no person, so a pose ControlNet is not trained on empty pose images. Off by default; the Studio has no control for it.

- **Default:** off
- **Targets:** 1 of 26: Krea 2 ControlNet.
- **Setting key:** `training.advanced.personGate`

## Prodigy d coefficient

A Prodigy optimizer setting carried by one built-in Prodigy preset (set to 1.0). The SceneWorks native trainers do not read it, so it has no effect, and the Studio has no control for it.

- **Targets:** all 26 training targets.
- **Setting key:** `training.advanced.optimizerDCoef`

## Frames per item

The number of frames each training item holds for the video targets. Their presets set it to 1, so each image trains as a one-frame clip. The Studio has no control for it.

- **Default:** the training target's default (`defaults.advanced.numFrames`)
- **Targets:** 5 of 26: LTX-2.3 Video LoRA, LTX-2.5 Video LoRA, Wan2.2 14B I2V Video LoRA, Wan2.2 14B T2V Video LoRA, Wan2.2 Video LoRA.
- **Setting key:** `training.advanced.numFrames`

## VAE posterior (MOSS)

How a MOSS trainer turns the VAE's output into training latents. The only accepted value is `posterior_mean_v1`, which uses the mean of the VAE's encoding; MOSS trainers refuse any other value. The Studio has no control for it.

- **Default:** `posterior_mean_v1`
- **Targets:** 2 of 26: MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.modelOptions.vae_posterior`

## FLUX.3 mode

Which FLUX.3 recipe the run follows: `captioned` (also `text_to_image`) learns from captioned images, and `edit` (also `image_to_image`) learns from pairs of one reference image and a result. It must match the dataset: a dataset where every item has exactly one reference image is an edit dataset, otherwise a captioned one. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** the training target's default (`defaults.advanced.flux3.mode`)
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.mode`

## FLUX.3 caption dropout

The chance, from 0 to 1, that a training example uses an empty prompt instead of its caption, which keeps the model able to generate without a prompt. 0 turns it off. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** `0`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.caption_dropout`

## FLUX.3 max sequence length

The most caption tokens (word pieces) the text encoder reads per prompt; must be a positive whole number. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** `512`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.max_sequence_length`

## FLUX.3 center crop

Crops each image from its center to the training size; off, the crop position is picked at random (repeatably, from the seed). It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** off
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.center_crop`

## FLUX.3 random flip

Mirrors each training image left to right half the time, which adds variety. Leave it off when left and right matter, such as for text or asymmetric designs. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** off
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.random_flip`

## FLUX.3 weighting scheme

How noise levels are chosen and weighted. `logit_normal` and `mode` pick some noise levels more often than others (shaped by **FLUX.3 logit mean**, **FLUX.3 logit std** and **FLUX.3 mode scale**); `sigma_sqrt` and `cosmap` pick levels evenly but weight the loss differently at each level; `none` picks evenly with equal weight. When it is not given, it follows **Timestep type**. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** inherits the training.advanced.timestepType
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.weighting_scheme`

## FLUX.3 logit mean

With the `logit_normal` weighting scheme, shifts where the chosen noise levels cluster: positive values favor noisier steps, negative values cleaner ones. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** `0`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.logit_mean`

## FLUX.3 logit std

With the `logit_normal` weighting scheme, sets how widely the chosen noise levels spread around **FLUX.3 logit mean**; must be 0 or more. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** `1`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.logit_std`

## FLUX.3 mode scale

With the `mode` weighting scheme, sets how strongly the chosen noise levels lean away from an even spread. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** `1.29`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.mode_scale`

## FLUX.3 max gradient norm

Caps the overall size of each update: when the combined length (norm) of all gradients exceeds this value, they are scaled down to it. Must be 0 or more. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** `1`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.max_grad_norm`

## FLUX.3 LR scheduler

The FLUX.3 learning-rate schedule: `constant`, `constant_with_warmup`, `linear`, `cosine`, `cosine_with_restarts` or `polynomial`. When it is not given, it follows **LR scheduler**. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** inherits the training.advanced.lrScheduler
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.lr_scheduler`

## FLUX.3 LR cycles

With the `cosine_with_restarts` schedule, how many times the learning rate falls along a cosine curve and jumps back up over the run. Other schedules ignore it. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** `1`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.lr_num_cycles`

## FLUX.3 LR power

With the `polynomial` schedule, the curve of the decay from the full learning rate to a final 0.0000001: 1 is a straight line, higher values drop faster early. Other schedules ignore it; must be 0 or more. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** `1`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.lr_power`

## FLUX.3 prior preservation

Prior preservation mixes in generic class images to keep the base model's general knowledge. The FLUX.3 trainer does not implement it and refuses the run rather than substitute something else, so leave it at its default. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** off
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.with_prior_preservation`

## FLUX.3 rsLoRA

rsLoRA scales the adapter by alpha ÷ the square root of rank instead of alpha ÷ rank. The FLUX.3 trainer does not implement it and refuses the run rather than substitute something else, so leave it at its default. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** off
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.use_rslora`

## FLUX.3 DoRA

DoRA splits each adapted weight into a size and a direction and trains them separately. The FLUX.3 trainer does not implement it and refuses the run rather than substitute something else, so leave it at its default. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** off
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.use_dora`

## FLUX.3 LoRA dropout

LoRA dropout randomly switches off parts of the adapter during training; only 0 is accepted. The FLUX.3 trainer does not implement it and refuses the run rather than substitute something else, so leave it at its default. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Default:** `0`
- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.lora_dropout`

## FLUX.3 rank pattern

A rank pattern gives chosen layers their own **Rank**; only an empty pattern is accepted. The FLUX.3 trainer does not implement it and refuses the run rather than substitute something else, so leave it at its default. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.rank_pattern`

## FLUX.3 alpha pattern

An alpha pattern gives chosen layers their own **Alpha**; only an empty pattern is accepted. The FLUX.3 trainer does not implement it and refuses the run rather than substitute something else, so leave it at its default. It is set as a key in the **Source options (JSON)** box shown for FLUX.3 targets.

- **Targets:** 2 of 26: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3.alpha_pattern`

## Weight noise sigma

Turns on weight noise and sets its strength. After every update, each adapter weight gets a small random nudge scaled by this value and by the typical size of that weight, Turning **Weight noise** on fills in 0.0125; 0 or empty is off.

- **Default:** the training target's default (`defaults.advanced.weightNoiseSigma`)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet.
- **Setting key:** `training.advanced.weightNoiseSigma`

## Gradient noise eta

Turns on gradient noise and sets its starting strength. Random noise is added to every adapter gradient after clipping, and it fades as training goes on (see **Gradient noise gamma**). Turning **Gradient noise** on fills in 0.01; 0 or empty is off.

- **Default:** the training target's default (`defaults.advanced.gradientNoiseEta`)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet.
- **Setting key:** `training.advanced.gradientNoiseEta`

## Gradient noise gamma

How fast gradient noise fades: at update t its strength is eta ÷ (1 + t) raised to gamma, so a higher gamma fades it sooner. Used only when **Gradient noise eta** is above 0.

- **Default:** the training target's default (`defaults.advanced.gradientNoiseGamma`)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet.
- **Setting key:** `training.advanced.gradientNoiseGamma`

## Subject-masked loss

Weights the training loss by a mask of the subject in each image, so the model concentrates on the subject rather than the background. SceneWorks makes the masks with SAM3 when the dataset does not already have them. The strength of each part is set by **Background weight** and **Subject weight**.

- **Default:** the training target's default (`defaults.advanced.subjectMaskLoss`)
- **Targets:** 17 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, LTX-2.5 Video LoRA, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.subjectMaskLoss`

## Background weight

How much the background counts in the loss when **Subject-masked loss** is on, from 0 to 1. 0 ignores the background completely, and 1 with a **Subject weight** of 1 is the same as no mask. Lower values also lower the overall size of each update, roughly in proportion to how much of the image is background.

- **Default:** the training target's default (`defaults.advanced.subjectMaskBackgroundWeight`)
- **Targets:** 17 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, LTX-2.5 Video LoRA, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.subjectMaskBackgroundWeight`

## Subject weight

How much the subject counts in the loss when **Subject-masked loss** is on: above 0 and at most 1. Edge areas that are partly subject get a weight between this and **Background weight**.

- **Default:** the training target's default (`defaults.advanced.subjectMaskSubjectWeight`)
- **Targets:** 17 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, LTX-2.5 Video LoRA, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.subjectMaskSubjectWeight`

## Depth anchoring weight

Turns on depth anchoring and sets its strength. The model's prediction is decoded into an image, a frozen Depth Anything V2 model estimates its depth, and the loss pulls that depth toward the training image's, which helps keep a subject's 3D shape consistent. Turning **Depth anchoring** on fills in 0.1, the suggested weight for the Small depth model; use a much smaller weight with Large. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.depthAnchoringWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringWeight`

## Depth window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the depth anchoring loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.depthAnchoringMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringMinT`

## Depth window max

The highest noise level, from 0 to 1, at which the depth anchoring loss is used. Near pure noise the decoded prediction is too blurry to judge, so the default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.depthAnchoringMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringMaxT`

## Depth every N steps

How the depth anchoring loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the depth anchoring loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.depthAnchoringEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringEvery`

## Body proportion weight

Turns on the body proportion loss and sets its strength. A frozen ViTPose model finds the body joints in the decoded prediction and in the training image, and the loss compares the ratios of bone lengths, which helps keep a character's proportions. Images with no detected person are skipped; turning it on fills in 0.1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.bodyProportionWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionWeight`

## Body proportion window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the body proportion loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.bodyProportionMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionMinT`

## Body proportion window max

The highest noise level, from 0 to 1, at which the body proportion loss is used. Near pure noise the decoded prediction is too blurry to judge, so the default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.bodyProportionMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionMaxT`

## Body proportion every N steps

How the body proportion loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the body proportion loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.bodyProportionEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionEvery`

## Body shape weight

Turns on the body shape loss and sets its strength. A frozen HybrIK model estimates a 3D body-shape description from the decoded prediction and from the training image, and the loss pulls the two together. Images with no detected person are skipped; turning it on fills in 0.1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.bodyShapeWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeWeight`

## Body shape window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the body shape loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.bodyShapeMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeMinT`

## Body shape window max

The highest noise level, from 0 to 1, at which the body shape loss is used. The default window is 0.4 to 0.8.

- **Default:** the training target's default (`defaults.advanced.bodyShapeMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeMaxT`

## Body shape every N steps

How the body shape loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the body shape loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.bodyShapeEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeEvery`

## Surface normals weight

Turns on the surface normals loss and sets its strength. A frozen Sapiens model estimates which way each surface faces in the decoded prediction and in the training image, and the loss pulls the two together, Images with no detected person are skipped; turning it on fills in 0.1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.normalWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalWeight`

## Surface normals window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the surface normals loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.normalMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalMinT`

## Surface normals window max

The highest noise level, from 0 to 1, at which the surface normals loss is used. The default window is 0.4 to 0.8.

- **Default:** the training target's default (`defaults.advanced.normalMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalMaxT`

## Surface normals every N steps

How the surface normals loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the surface normals loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.normalEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalEvery`

## Identity loss weight

Turns on the identity loss and sets its strength. The face in the decoded prediction is compared with the reference face by a frozen ArcFace face-recognition model, and the loss pulls the prediction toward that identity. Images with no detected face are skipped; turning it on fills in 0.1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.identityLossWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossWeight`

## Identity loss window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the identity loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.identityLossMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossMinT`

## Identity loss window max

The highest noise level, from 0 to 1, at which the identity loss is used. Near pure noise the decoded prediction is too blurry to judge, so the default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.identityLossMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossMaxT`

## Identity loss every N steps

How the identity loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the identity loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.identityLossEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossEvery`

## Face landmark loss weight

Turns on the face landmark loss and sets its strength. A frozen MediaPipe FaceMesh model places 478 points on the face in the decoded prediction, and the loss pulls them toward the reference face's points, with the jaw and lips counted most, which helps keep the face shape. Turning it on fills in 0.1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossWeight`

## Face landmark loss window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the face landmark loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossMinT`

## Face landmark loss window max

The highest noise level, from 0 to 1, at which the face landmark loss is used. Near pure noise the decoded prediction is too blurry to judge, so the default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossMaxT`

## Face landmark loss every N steps

How the face landmark loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the face landmark loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossEvery`

## VAE anchor weight

Turns on the VAE anchor loss and sets its strength. The model's prediction is decoded and re-encoded by a frozen FLUX.2 VAE encoder, and its features at several scales are matched with the training image's. Turning it on fills in 1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.vaeAnchorWeight`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorWeight`

## VAE anchor window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the VAE anchor loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.vaeAnchorMinT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorMinT`

## VAE anchor window max

The highest noise level, from 0 to 1, at which the VAE anchor loss is used. The default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.vaeAnchorMaxT`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorMaxT`

## VAE anchor every N steps

How the VAE anchor loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the VAE anchor loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.vaeAnchorEvery`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorEvery`

## E-LatentLPIPS weight

Turns on the E-LatentLPIPS loss and sets its strength. It is a learned measure of how different two images look, applied directly to the model's latents rather than to decoded pixels. Turning it on fills in 1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.latentLpipsWeight`)
- **Targets:** 7 of 26: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsWeight`

## E-LatentLPIPS window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the E-LatentLPIPS loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.latentLpipsMinT`)
- **Targets:** 7 of 26: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsMinT`

## E-LatentLPIPS window max

The highest noise level, from 0 to 1, at which the E-LatentLPIPS loss is used. The default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.latentLpipsMaxT`)
- **Targets:** 7 of 26: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsMaxT`

## E-LatentLPIPS every N steps

How the E-LatentLPIPS loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the E-LatentLPIPS loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.latentLpipsEvery`)
- **Targets:** 7 of 26: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsEvery`

## Include head proportions

Adds two head measurements (nose-to-shoulder height and ear-to-ear width) to the eight body ratios the body proportion loss compares. Off by default.

- **Default:** the training target's default (`defaults.advanced.bodyProportionIncludeHead`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionIncludeHead`

## Body shape cosine gate

The body shape loss only counts on a step where the predicted body shape already resembles the reference by more than this similarity (a cosine, where 1 is identical). This keeps the loss from pushing on a prediction that is not yet a recognizable body.

- **Default:** the training target's default (`defaults.advanced.bodyShapeMinCos`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeMinCos`

## Normals on the subject only

Averages the surface normals loss over each image's subject mask only, so the background does not count. Every image needs a subject mask.

- **Default:** the training target's default (`defaults.advanced.normalRestrictToSubject`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalRestrictToSubject`

## Identity gate (min similarity)

A step whose predicted face resembles the reference by this similarity or less (a cosine, where 1 is identical) gets no identity loss, so the loss does not push on a face that is not really there yet. When the identity loss is on, the face landmark loss uses the same gate.

- **Default:** the training target's default (`defaults.advanced.identityLossMinCos`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossMinCos`

## Identity reference

What the identity loss compares each face with. `dataset_average` (**Average of all images**) uses the average face of all your images, pulling toward the person rather than one photo's pose or lighting; `per_image` (**Each image's own face**) uses each image's own face.

- **Default:** the training target's default (`defaults.advanced.identityLossReference`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossReference`

## Depth model

Which Depth Anything V2 model judges depth for **Depth anchoring**: `small` (fastest), `base` or `large`. The chosen model must be installed; Large needs a much smaller **Depth anchoring weight** than Small.

- **Default:** the training target's default (`defaults.advanced.depthAnchoringModel`)
- **Targets:** 16 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringModel`

## Resolution (square bucket)

One row of **Multi-resolution buckets**: a training resolution, from those the target offers. With square rows every image trains at each listed resolution, so a mix of sizes teaches the model to work at all of them. Up to 8 rows; each resolution must be a multiple of 32.

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.resolutionBuckets[].resolution`

## Width (width × height bucket)

The width in pixels of one width × height bucket. With width × height rows each image trains only in the bucket whose shape is closest to its own; when two buckets are equally close, the first row wins. The Studio offers width × height rows only for MOSS targets (**Use width × height buckets**).

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.resolutionBuckets[].width`

## Height (width × height bucket)

The height in pixels of one width × height bucket; see **Width (width × height bucket)**.

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.resolutionBuckets[].height`

## Repeats (bucket)

How many times each image in this bucket is used per pass over the dataset, from 1 to 100. For square rows, repeats of 16, 4 and 1 at 512, 768 and 1024 train each image in a 16:4:1 mix of those sizes.

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.resolutionBuckets[].repeats`

## Width (aspect ratio bucket list)

The width of one row in the separate aspect ratio bucket list, which works like width × height rows in **Multi-resolution buckets**. The Studio does not write this list; a request that sends both lists is refused.

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.aspectRatioBuckets[].width`

## Height (aspect ratio bucket list)

The height of one row in the separate aspect ratio bucket list; see **Width (aspect ratio bucket list)**.

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.aspectRatioBuckets[].height`

## Repeats (aspect ratio bucket list)

How many times each image assigned to this row of the aspect ratio bucket list is used per pass over the dataset.

- **Default:** required (no default)
- **Targets:** 20 of 26, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.aspectRatioBuckets[].repeats`

## De-distill adapter repository

Which de-distill adapter the run uses, named by its Hugging Face repository; blank turns it off. A de-distill adapter is a frozen helper LoRA for a step-distilled (few-step) base model: the trainer trains against the base plus this adapter at full strength, then renders previews and saves your LoRA without it. Z-Image-Turbo uses ostris' adapter; MiniMax-H3-Image uses ostris' adapter by default and also accepts ShootTheSound's Fizgig adapter. The target's preset sets it; the Studio has no separate control for it.

- **Targets:** 3 of 26: MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.trainingAdapterRepo`

## De-distill adapter

Which version of the de-distill adapter the run trains with. For Z-Image-Turbo the Studio offers `v1` (the stable one) and `v2` (the presets' default); each MiniMax-H3-Image adapter has a single `v1`, so the choice is fixed there. Blank uses the adapter's default version.

- **Default:** inherits the `training_adapter::training_adapter_model (the repo's default version when a repo is selected)`
- **Targets:** 3 of 26: MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.trainingAdapterVersion`

## Workflow

The LTX-2.5 task the LoRA learns, such as text-to-video, image-to-video, video or audio extension, inpainting, outpainting or in-context (IC) transforms. Each workflow fixes which of the video and audio streams the model generates, which are given as conditioning, and the conditions below; choosing a workflow fills them in.

- **Default:** the training target's default (`defaults.advanced.ltxWorkflow`)
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxWorkflow`

## Generated (video)

Shown as **generated** or **conditioning only** next to **Video**. A generated stream is one the model learns to produce and is scored on; a conditioning-only stream is given to the model clean, with no noise and no loss. The **Workflow** sets it and the trainer refuses any other value.

- **Default:** inherits the target.ui.ltxWorkflowPlans[ltxWorkflow].video.isGenerated
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.isGenerated`

## Condition type (video)

The kind of one video condition: `firstFrame` keeps the first frame clean, `prefix` and `suffix` keep the first or last frames clean, `spatialCrop` keeps a region clean, `mask` keeps the areas a per-item mask marks clean, and `reference` adds a separate clean reference clip. The **Workflow** sets the conditions; they are not chosen separately.

- **Default:** required (no default)
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].type`

## Condition probability (video)

The chance that this condition is applied to a training example (its label starts with the condition's type). The trainer refuses any value other than the workflow's own, so leave it as the **Workflow** fills it.

- **Default:** required (no default)
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].probability`

## Tensor key (video)

For a `mask` or `reference` condition, the name of the tensor in the prepared dataset that holds the mask or the reference clip. It is required for those two types.

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].tensorKey`

## Temporal boundary (video)

For a `prefix` or `suffix` condition, how many latent frames (compressed frames) at the start or end are kept clean. The trainer refuses any value other than the workflow's own.

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].temporalBoundary`

## Spatial region (y1,x1,y2,x2) (video)

For a `spatialCrop` condition, the box kept clean, given in pixels as top, left, bottom, right (y1,x1,y2,x2). The trainer refuses any value other than the workflow's own.

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].spatialRegion`

## Spatial scale factor (video)

For a `reference` condition, the scale the trainer uses to place the reference's positions across the frame. It must equal the fixed value (32 for video) and is filled in when left blank.

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].spatialScaleFactor`

## Temporal scale factor (video)

For a `reference` condition, the scale the trainer uses to place the reference's positions in time. It must equal the fixed value (8 for video) and is filled in when left blank.

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo.conditions[].temporalScaleFactor`

## Generated (audio)

Shown as **generated** or **conditioning only** next to **Audio**. A generated stream is one the model learns to produce and is scored on; a conditioning-only stream is given to the model clean, with no noise and no loss. The **Workflow** sets it and the trainer refuses any other value.

- **Default:** inherits the target.ui.ltxWorkflowPlans[ltxWorkflow].audio.isGenerated
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.isGenerated`

## Condition type (audio)

The kind of one audio condition: `firstFrame` keeps the first frame clean, `prefix` and `suffix` keep the first or last frames clean, `spatialCrop` keeps a region clean, `mask` keeps the areas a per-item mask marks clean, and `reference` adds a separate clean reference clip. The **Workflow** sets the conditions; they are not chosen separately.

- **Default:** required (no default)
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].type`

## Condition probability (audio)

The chance that this condition is applied to a training example (its label starts with the condition's type). The trainer refuses any value other than the workflow's own, so leave it as the **Workflow** fills it.

- **Default:** required (no default)
- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].probability`

## Tensor key (audio)

For a `mask` or `reference` condition, the name of the tensor in the prepared dataset that holds the mask or the reference clip. It is required for those two types.

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].tensorKey`

## Temporal boundary (audio)

For a `prefix` or `suffix` condition, how many latent frames (compressed frames) at the start or end are kept clean. The trainer refuses any value other than the workflow's own.

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].temporalBoundary`

## Spatial region (y1,x1,y2,x2) (audio)

For a `spatialCrop` condition, the box kept clean, given in pixels as top, left, bottom, right (y1,x1,y2,x2). The trainer refuses any value other than the workflow's own.

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].spatialRegion`

## Spatial scale factor (audio)

For a `reference` condition, the scale the trainer uses to place the reference's positions across the frame. It must equal the fixed value (1 for audio) and is filled in when left blank.

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].spatialScaleFactor`

## Temporal scale factor (audio)

For a `reference` condition, the scale the trainer uses to place the reference's positions in time. It must equal the fixed value (4 for audio) and is filled in when left blank.

- **Targets:** 1 of 26: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio.conditions[].temporalScaleFactor`

## Start from (Iris depth)

Chooses the weights an Iris 3B Depth run begins with. **Iris 3B Depth export (fine-tune)** (`export`, the default) keeps training the installed depth model. **Generation backbone (paper start)** (`parent`) starts from the Iris 3B generation model as the paper does: the trainer widens its input layer, adds a new depth head (see **Depth head init**) and conditions it on an empty prompt, read from the depth install when it carries one or else encoded once with the generation text encoder. The backbone start cannot be combined with **Start from a previous run's weights**.

- **Default:** the training target's default (`defaults.advanced.depthInit`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.depthInit`

## Start from a previous run's weights

Starts a new run from the trained weights of an earlier run that has ended, with a fresh optimizer state, instead of continuing that run the way **Resume a previous run** does; the two cannot be combined. On Iris 3B it appears under **Resume / continue** only when **Network type** is `full`, lists earlier full fine-tunes in this project, and is disabled while resuming or when **Initialization** is random init. On Iris 3B Depth it is under **Resume / continue** in **Iris depth options**, lists earlier depth runs, and replaces the depth export start, so it is disabled while resuming or when **Start from** is the generation backbone. Leave it at **Released weights** (Iris 3B) or **The selected start** (Iris 3B Depth) to begin from the model's own weights.

- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.loadFromJobId`

## Initialization

For an Iris 3B full fine-tune, chooses whether training starts from **Released weights** (`weights`, the default) or from **Random init (train from scratch)** (`random`), which trains a new model from nothing. Shown only when **Network type** is `full`; LoRA and LoKr adapters always train on top of the released weights. Random init cannot be combined with **Start from a previous full run's weights**.

- **Default:** the training target's default (`defaults.advanced.iris.init`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.init`

## Prediction target

Chooses what the model learns to predict from a noisy image: `v` (**v-prediction**, the velocity between noise and image, which the released model uses) or `x` (**x-prediction**, the clean image itself). With `x` the loss is still measured as a velocity, using **x-prediction sigma floor** to avoid dividing by a near-zero noise level. Empty uses the backbone's own setting; the field is in the **Flow objective (advanced)** section of **Iris training options**.

- **Default:** inherits the Iris model config.flow.prediction
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.prediction`

## Flow shift

Shifts the noise levels the model trains on: values above 1 push training toward noisier steps, values below 1 toward cleaner ones. With **Shift law** `sd3` this is the shift at **Shift base tokens** and it grows with image size; the `flux` law ignores it. Must be greater than 0; empty uses the backbone's own value.

- **Default:** inherits the Iris model config.flow.shift
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.flow_shift`

## Shift law

Decides how the flow shift adapts to the training image size, measured in 16-pixel patches. `none` uses **Flow shift** as is; `sd3` multiplies it by the square root of the image's patch count divided by **Shift base tokens**, so larger images train at noisier steps; `flux` computes the shift from the patch count alone with a fixed formula. Empty uses the backbone's own law.

- **Default:** inherits the `Iris model config.flow.shift_law`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.shift_law`

## Shift base tokens

The image size, as a count of 16-pixel patches, at which the `sd3` **Shift law** uses **Flow shift** unchanged; larger images get a proportionally bigger shift. For example, a 256×256 image is 256 patches. It has no effect with the `none` or `flux` laws; empty uses the backbone's own value.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.shift_base_tokens`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.shift_base_tokens`

## Logit-normal mean

Centers the logit-normal timestep sampler, which picks how noisy each training example is: positive values favor noisier steps, negative values cleaner ones. Shown only when **Timestep type** is `logit_normal`; empty uses the backbone's value. It is in **Flow objective (advanced)**.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.logit_mean`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.logit_mean`

## Logit-normal std

Sets how widely the logit-normal timestep sampler spreads training across noise levels: larger values reach the very noisy and very clean ends more often, smaller values concentrate on the middle. Shown only when **Timestep type** is `logit_normal`; empty uses the backbone's value.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.logit_std`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.logit_std`

## x-prediction sigma floor

Only matters when **Prediction target** is `x`: the trainer turns the predicted clean image back into a velocity by dividing by the noise level, and this floor keeps that division from blowing up on almost-clean steps. With `v` prediction it has no effect, although the field is still shown. Empty uses the backbone's value.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.x_pred_sigma_min`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.x_pred_sigma_min`

## Caption dropout

The chance that a training image is trained with its caption dropped, which teaches the model to generate without a prompt too, so classifier-free guidance (the prompt-strength setting at generation time) works. The trainer draws it separately for each image in a batch. Range 0 to 1; 0 turns it off.

- **Default:** the training target's default (`defaults.advanced.iris.text_dropout`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.text_dropout`

## Gradient clip

Caps the size of each update: when the combined length (norm) of all the gradients exceeds this value, the trainer scales them down to it, which keeps one bad batch from wrecking the model. Iris 3B defaults to the upstream 0.5 and Iris 3B Depth to the paper's 1.0. Must be greater than 0. It is in **Iris training options** on Iris 3B and under **Optimizer** in **Iris depth options** on Iris 3B Depth.

- **Default:** the training target's default (`defaults.advanced.iris.gradient_clip`)
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.gradient_clip`

## Betas

The two AdamW momentum settings: the first controls how closely each update follows the recent average gradient, the second how long the average of squared gradients (which sets each weight's step size) remembers. Iris 3B defaults to 0.9 / 0.95 and Iris 3B Depth to the paper's 0.9 / 0.999. Both must be at least 0 and below 1; with the Muon optimizer they still apply to the weights Muon does not update.

- **Default:** the training target's default (`defaults.advanced.iris.betas`)
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.betas`

## Muon momentum

The momentum of the Muon optimizer (an optimizer that orthogonalizes each weight matrix's update), from 0 up to but not including 1. Shown only when **Optimizer** is `muon`, on both Iris 3B and Iris 3B Depth. Empty uses the trainer default.

- **Default:** `0.95`
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.muon_momentum`

## Muon Nesterov

Turns Nesterov momentum (momentum applied with a one-step look-ahead) on or off for the Muon optimizer; the trainer default is on. Shown only when **Optimizer** is `muon`. On Iris 3B it is a **Trainer default / On / Off** choice; on Iris 3B Depth it is a checkbox that sends nothing until you change it, so an untouched unchecked box still means the trainer default (on).

- **Default:** on
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.muon_nesterov`

## Muon LR adjustment

How Muon scales the **Learning rate** for each weight matrix from its shape: `rms_norm` (the trainer default and the released recipe) multiplies it by 0.2 × the square root of the matrix's larger side, `spectral_norm` by the square root of its output size over its input size, and `none` uses the learning rate unchanged. Shown only when **Optimizer** is `muon`.

- **Default:** `rms_norm`
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.muon_adjust_lr`

## Auto LR scaling

Scales the **Learning rate** with the batch actually trained per step: `sqrt` multiplies it by the square root of (effective batch ÷ **Base batch size**), `linear` by that ratio, and `none` (the default) leaves it as typed. The effective batch is **Batch size** × **Gradient accumulation**, times **Ranks** on a multi-rank Iris 3B run. Use it when you reuse a learning rate tuned for a different batch.

- **Default:** `none`
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.auto_lr`

## Base batch size

The batch size your **Learning rate** was tuned for; **Auto LR scaling** compares the run's effective batch with it. Shown only when **Auto LR scaling** is `sqrt` or `linear`. Whole number of at least 1.

- **Default:** `256`
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.base_batch_size`

## EMA of the trained weights

Keeps an EMA (exponential moving average: a smoothed copy of the weights that trails the training updates) beside the raw weights, for previews and the export. It is on by default for Iris 3B and off for Iris 3B Depth, where the checkbox is labeled **EMA** (the paper evaluates the raw weights). When it is off, **EMA decay** is hidden and the EMA choice in **Preview weights** and **Export weights** is unavailable.

- **Default:** the training target's default (`defaults.advanced.iris.ema_enabled`)
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.ema_enabled`

## EMA decay

How slowly the EMA follows the training weights. Values closer to 1 average over more steps (roughly the last 1 ÷ (1 − decay) steps), so 0.9999 averages over about 10,000 steps and trails a short run well behind. Shown only when **EMA of the trained weights** (**EMA** on Iris 3B Depth) is on. Range 0 to 1.

- **Default:** the training target's default (`defaults.advanced.iris.ema_decay`)
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.ema_decay`

## Epochs

Optionally stops the run after this many full passes over the dataset, or at **Steps**, whichever comes first. Leave it empty to train for **Steps** alone. Applies to both Iris 3B and Iris 3B Depth.

- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.num_epochs`

## Caption field

Chooses which caption each image trains on: `caption` is the item's ordinary caption, and the other choices are the named captions items in the active dataset carry. Every item must have the chosen field (or one of the ticked **Caption fields**), or the run is refused before it starts. It is in the **Captions** part of **Iris training options**.

- **Default:** the training target's default (`defaults.advanced.iris.caption_field`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.caption_field`

## Caption fields

Tick several named caption fields to have the trainer pick one at random, from those an item has, each time it trains on that image, which varies the wording the model sees. An item with none of the ticked fields uses **Caption field** instead. The checkboxes appear only when the active dataset has named captions.

- **Default:** the training target's default (`defaults.advanced.iris.caption_fields`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.caption_fields`

## Caption overflow

What happens when a caption is longer than the text encoder can read: **Warn and truncate** (`warn`, the default) cuts it and logs a warning, **Stop the run** (`error`) fails the run, and **Truncate silently** (`silent`) cuts it without a warning.

- **Default:** the training target's default (`defaults.advanced.iris.on_caption_overflow`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.on_caption_overflow`

## Text conditioning

**Cached** (the SceneWorks default) encodes each distinct caption once before training and then unloads the text encoder, freeing about 8.9 GB for training. **On the fly** keeps the encoder loaded and encodes captions batch by batch, as the upstream trainer does. Both give identical training results.

- **Default:** the training target's default (`defaults.advanced.iris.text_conditioning`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.text_conditioning`

## Use this form's learning rate on resume

When resuming a run, uses the **Learning rate** in this form instead of the one stored in the checkpoint. It is off by default, so a resumed run keeps its original learning rate. Shown only when **Resume a previous run** names a run; on Iris 3B the label reads **Use this form's learning rate instead of the checkpoint's**.

- **Default:** off
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.override_lr_on_resume`

## Export weights

Chooses which weights the finished model is saved with: **Raw weights** (`raw`, the weights as last trained) or **EMA weights** (`ema`, the smoothed copy). Left at **Trainer default**, an Iris 3B full fine-tune with the EMA on exports EMA weights and an adapter exports raw weights, because an adapter's EMA trails far behind a typical run; Iris 3B Depth exports raw weights, as the paper evaluates them. `ema` needs **EMA of the trained weights** (**EMA** on Iris 3B Depth) turned on.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve / DepthTrainPlan::resolve: artifact and EMA selection`)
- **Targets:** 2 of 26: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.export_weights`

## Export precision

The number precision of the exported weights: `fp32` (full precision, the default) or `bf16`, which halves the file size at slightly lower precision. Iris 3B only.

- **Default:** the training target's default (`defaults.advanced.iris.export_dtype`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.export_dtype`

## Training size

The height and width, in pixels, every Iris 3B Depth training example is cut to; the default 480 × 640 is the paper's native size. Each side must be a multiple of 16 between 64 and 2048, and the Studio sets **Resolution** to the larger side for you. Larger sizes need more memory: the run's memory requirement is looked up by batch size × height × width. It sits in the **Iris depth training** section next to **Start from**.

- **Default:** the training target's default (`defaults.advanced.iris.depth_size`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.depth_size`

## Resize

How an example whose size differs from **Training size** gets there before cropping. `cover` (the default) scales it until it covers the training size, smoothly for the photo and nearest-neighbour for the depth map and mask so their values stay exact; `none` never resamples and crops at native size, refusing any image smaller than the training size. The photo, depth map and mask are always transformed together.

- **Default:** the training target's default (`defaults.advanced.iris.resize`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.resize`

## Crop (Iris depth)

How the resized example is cut to **Training size**: `center` (the default) takes the middle, and `random` takes a random window each time, which adds variety. The photo, depth map and mask are cut together. It is in **Iris depth options** under **Paired transforms**.

- **Default:** the training target's default (`defaults.advanced.iris.crop`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.crop`

## Horizontal flip probability

The chance that an example is mirrored left to right each time it is used, together with its depth map and mask; the default 0.5 follows the paper. Set 0 to turn flipping off. Range 0 to 1.

- **Default:** the training target's default (`defaults.advanced.iris.hflip_prob`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.hflip_prob`

## Gradient loss weight

How much the loss also compares the edges of the predicted and true depth (how depth changes from one pixel to the next) on top of the per-pixel depth error. The default 5 is the paper's weight; 0 trains on the per-pixel error alone. Must be at least 0.

- **Default:** the training target's default (`defaults.advanced.iris.gradient_weight`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.gradient_weight`

## Low percentile

Each target depth map is normalized per image on a log scale: the depth at this percentile of its valid pixels becomes −1 and the depth at **High percentile** becomes +1. The default 2 (with 98) is the paper's. It must be between 0 and 100 and below **High percentile**.

- **Default:** the training target's default (`defaults.advanced.iris.low_percentile`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.low_percentile`

## High percentile

The partner of **Low percentile**: the depth at this percentile of an image's valid pixels becomes +1 in the normalized log-depth target. The default 98 is the paper's. It must be between 0 and 100 and above **Low percentile**.

- **Default:** the training target's default (`defaults.advanced.iris.high_percentile`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.high_percentile`

## Clip the target to the percentiles

Clamps the normalized target to the −1 to +1 range, so pixels nearer than the **Low percentile** depth or farther than the **High percentile** depth count as exactly at those limits. It is off by default because the paper's mapping does not clip.

- **Default:** the training target's default (`defaults.advanced.iris.clip_target`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.clip_target`

## Loss reduction

How the loss is averaged over a batch. `valid_pixels` (the default, the paper's formula read literally) averages over every valid pixel in the batch, so images with more valid pixels count more; `per_image` averages each image first, then averages the images. The two differ only when **Batch size** is above 1.

- **Default:** the training target's default (`defaults.advanced.iris.loss_reduction`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.loss_reduction`

## Invalid examples

What an item that cannot be normalized does. An item is invalid when it has fewer than **Minimum valid pixels** valid depth pixels or its depth is flat (for example a constant plane). `reject` (the default) refuses to start the run and names the first invalid item; `skip` drops invalid items with a warning. The control sits in the **Iris depth training** section, and **Check dataset** shows which items are invalid before you train.

- **Default:** the training target's default (`defaults.advanced.iris.invalid_examples`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.invalid_examples`

## Minimum valid pixels

The fewest valid depth pixels (pixels the mask allows that have a usable depth value) an item needs to count as valid; items below it are handled by **Invalid examples**. Whole number of at least 2, since two values are needed to normalize depth.

- **Default:** the training target's default (`defaults.advanced.iris.min_valid_pixels`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.min_valid_pixels`

## Depth head init

How the new depth head (the 1×1 layer that turns the backbone's output into a single depth channel) starts when **Start from** is **Generation backbone (paper start)**. `torch_default` (the default) uses PyTorch's standard random initialization; `channel_mean` starts depth as the average of the backbone's output channels. Hidden for the depth export start, which already has a trained head.

- **Default:** chosen by the model runtime (`gen_core_iris::train::depth::DepthTrainPlan::resolve`)
- **Targets:** 1 of 26: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.reducer_init`

## Curriculum stage

Names the curriculum stage this run is, such as the official `stage1_256`, `stage2_512`, `stage3_1024` or `sft_1024`, or your own name (up to 64 letters, digits, `_`, `-` or `.`). The name is recorded on the checkpoints and the run; when resuming, the checkpoint must come from this same stage or, with **Data policy** `new_phase`, from its **Parent stage**. Choosing a stage in **Official stage preset** loads that stage's settings. It is in the **Curriculum, alignment and ranks** disclosure.

- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.stage`

## Parent stage

The stage this run continues from. For an official stage it must be that stage's official parent (for example `stage2_512` continues `stage1_256`), and left empty it defaults to that parent; it must differ from **Curriculum stage**. Shown only when **Curriculum stage** is set; it is what lets a resume with **Data policy** `new_phase` start from the parent stage's checkpoint.

- **Default:** inherits the `gen_core_iris::train::upstream::stage_preset(stage).parent`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.parent_stage`

## Shape policy

Decides the shape each image trains at. `fixed` (the default) resizes every image to a **Resolution** square and center-crops it; `bucket` snaps each image to the closest aspect ratio in **Aspect buckets**; `area` keeps each image's own aspect ratio at about the pixel count of a **Resolution** square, rounded to **Shape alignment** and limited by **Max aspect ratio**.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: fixed or translated stage shape`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.shape_policy`

## Aspect buckets

The table of 21 shapes the `bucket` **Shape policy** snaps images to. `shared21-512` (the default) runs from 256×1024 to 1024×256 pixels (height × width) and includes 512×512; `shared21-1024` doubles every shape. These sizes take the place of **Resolution**. Shown only when **Shape policy** is `bucket`.

- **Default:** `shared21-512`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.aspect_ratio_bucket`

## Shape alignment

Under the `area` **Shape policy**, both sides of each training shape are rounded to a multiple of this many pixels. The trainer needs it to be a multiple of the 16-pixel patch size. Shown only when **Shape policy** is `area`.

- **Default:** `32`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.shape_align`

## Max aspect ratio

Under the `area` **Shape policy**, limits how stretched a training shape may be: the long side is at most this many times the short side, so very tall or wide images are clamped. Must be at least 1. Shown only when **Shape policy** is `area`.

- **Default:** `4`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.shape_max_ratio`

## RoPE law

Chooses the RoPE law (rotary position encoding: how the model tells where each patch sits in the image) the run trains and exports with, `square` or `isotropic`. Empty uses the backbone's own law; the official first stage (`stage1_256`) trains `square`.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: model rope configuration`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.rope_aspect`

## Activation checkpointing

Saves memory by recomputing parts of the model during the backward pass instead of storing them; the training result is the same, but each step does more work. `none` stores everything, `full` and `selective_op` recompute every block (on these trainers `selective_op` behaves like `full`), and `selective_layer` recomputes every Nth block, set by **Checkpoint every Nth block**. On a full fine-tune, `full` and `selective_op` let the run use the lower memory requirement SceneWorks measured with checkpointing. Empty follows the shared **Gradient checkpointing** switch, which Iris 3B keeps off.

- **Default:** inherits the training.advanced.gradientCheckpointing: full when true, none when false
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.activation_checkpointing`

## Checkpoint every Nth block

With **Activation checkpointing** `selective_layer`, recomputes one block in every N (blocks 0, N, 2N and so on, counted separately for the main blocks and the pixel blocks). Smaller values save more memory and cost more time. Shown only for `selective_layer`.

- **Default:** `2`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.ac_selective_every`

## Expected global batch

An optional safety check: the run is refused unless **Batch size** × **Ranks** × **Gradient accumulation** equals this number, so a changed rank count or accumulation cannot silently change the batch. The disclosure shows the current global batch on its **Global batch** line. Leave it empty to skip the check.

- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.expected_global_batch`

## Scale warmup by rank count

On a run with several ranks, keeps **LR warmup steps** and the cosine learning-rate schedule measured in optimizer steps, as on a single rank. Turned off, the schedule advances once per rank on every step, so warmup and the cosine decay finish that many times sooner. It has no effect with one rank; on by default.

- **Default:** on
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.scale_warmup_by_world`

## Resume optimizer state

When resuming, `full` (the default) restores the whole optimizer state; `core` restores it for the model itself but starts extra training-only parts, such as the REPA projector, fresh. Shown only when **Resume a previous run** names a run; the `fsdp2` **Strategy** requires `full`.

- **Default:** `full`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.resume_optimizer`

## Pixel (L2) loss weight

How strongly the restorer is pushed to match the clean image pixel by pixel (the mean squared difference of every color value). The run adds this term to the **LPIPS loss weight** and **GAN loss weight** terms, so the three weights set the balance between exact color fidelity, perceived detail and realistic texture. Must be 0 or more.

- **Default:** the training target's default (`defaults.advanced.iris_restore.loss_l2`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.loss_l2`

## LPIPS loss weight

How strongly the restorer is pushed to look like the clean image to a person. LPIPS (learned perceptual image patch similarity) compares the two images through the features of a frozen VGG16 image network, so it scores texture and detail differences rather than exact pixel values. Raise it to favor perceived detail over exact colors; at 0 the run skips this term.

- **Default:** the training target's default (`defaults.advanced.iris_restore.loss_lpips`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.loss_lpips`

## GAN loss weight

How strongly the restorer is rewarded for fooling the critic, a second network that learns to tell restored images from real clean ones (a GAN, generative adversarial network). This term pushes outputs toward realistic texture. At 0 the restorer ignores the critic's score.

- **Default:** the training target's default (`defaults.advanced.iris_restore.loss_gan`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.loss_gan`

## GAN real label

The score the critic is taught to give real clean images, and the score the restorer aims for; restored images are taught as 0. A value below 1 (label smoothing) keeps the critic from becoming overconfident. Must be between 0 and 1; it sits in the **Loss (pixel + LPIPS + GAN)** group.

- **Default:** the training target's default (`defaults.advanced.iris_restore.gan_real_label`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.gan_real_label`

## Critic learning rate

How fast the critic learns. The critic is a frozen OpenCLIP ConvNeXt-XXL image network with a small trainable head; only the head is trained, with its own AdamW optimizer. Leave it blank to use the run's **Learning rate**; must be 0 or more.

- **Default:** inherits the training.config.learningRate
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.lr_critic`

## Betas (restoration)

The two AdamW momentum settings for the restorer, entered as **Betas 1** and **Betas 2**: the first sets how much each update follows the average direction of recent steps, the second how long the optimizer remembers the typical size of past gradients. Both must be at least 0 and below 1. **Critic betas** copies these values when left blank.

- **Default:** the training target's default (`defaults.advanced.iris_restore.betas`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.betas`

## Critic betas

The two AdamW momentum settings for the critic's optimizer, in the same form as **Betas (restoration)**. Leave both fields blank to use the restorer's betas; both values must be at least 0 and below 1.

- **Default:** inherits the `training.advanced.iris_restore.betas`
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_betas`

## Critic weight decay

How strongly the critic's trainable weights are pulled toward zero at each step, which keeps them from growing too large. Leave it blank to use the run's **Weight decay**; must be 0 or more.

- **Default:** inherits the training.advanced.weightDecay
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_weight_decay`

## Gradient clip (restoration)

Caps the overall size of the restorer's update signal (the gradient norm) at each step, so one unusual batch cannot cause a sudden large change. Lower values make training more cautious. Must be greater than 0.

- **Default:** the training target's default (`defaults.advanced.iris_restore.gradient_clip`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.gradient_clip`

## Critic gradient clip

The same cap as **Gradient clip (restoration)**, applied to the critic's updates. Each network is clipped separately. Must be greater than 0.

- **Default:** the training target's default (`defaults.advanced.iris_restore.critic_gradient_clip`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_gradient_clip`

## EMA (restoration)

Keeps an EMA (exponential moving average): a slowly updated running average of the restorer's weights, refreshed after every restorer update, which is usually steadier than the latest weights. On by default, and the finished model uses the EMA weights unless you change **Export weights**. Turning it off hides **EMA decay** and makes `ema` unavailable for **Export weights** and **Preview weights**.

- **Default:** the training target's default (`defaults.advanced.iris_restore.ema_enabled`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.ema_enabled`

## EMA decay (restoration)

How slowly the EMA follows training: values closer to 1 average over a longer stretch of recent steps, so the EMA is smoother but reflects new learning later. Must be between 0 and 1. Shown only when **EMA** is checked.

- **Default:** the training target's default (`defaults.advanced.iris_restore.ema_decay`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.ema_decay`

## Crop (restoration)

How each image becomes the square training patch of **Resolution** size. `random` (the paper's recipe) resizes the short side to a random size from **Resolution** up to about 1.43 times it, then cuts a square at a random spot; `center` resizes the short side to **Resolution** and takes the middle square; `none` uses images as they are and refuses the run unless every image is exactly **Resolution** by **Resolution**. For aligned degraded/clean pairs, `random` takes a matching window at a random spot and the other two take the middle.

- **Default:** the training target's default (`defaults.advanced.iris_restore.crop`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.crop`

## Critic precision

The number format the critic's large frozen image network runs in. `bf16` (the recipe) stores each value in half the bytes of `fp32`, so it uses less memory; choose `fp32` only if you want full precision and have the memory for it.

- **Default:** the training target's default (`defaults.advanced.iris_restore.critic_dtype`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_dtype`

## Start from (restoration)

Which weights the restorer starts from. `export` continues fine-tuning the installed Iris 3B Restoration model; `parent` starts from the Iris 3B generation backbone (the paper's "parent checkpoint") and needs the Iris 3B model installed. This control sits in the main **Iris restoration training** panel, outside the options disclosure.

- **Default:** the training target's default (`defaults.advanced.iris_restore.init`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.init`

## Epochs (restoration)

An optional cap on how many full passes the run makes over your dataset. The run stops at whichever comes first, **Steps** or this many passes; leave it blank to let **Steps** alone decide. Must be a whole number of at least 1.

- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.num_epochs`

## Export weights (restoration)

Which copy of the weights goes into the finished restoration model: `ema` (the smoothed running average, the default when **EMA** is on) or `raw` (the weights from the last training step). With **EMA** off, `ema` is unavailable and the export uses `raw`. The export is always a complete restoration model; a LoRA or LoKr run is merged into it.

- **Default:** chosen by the model runtime (`gen_core_iris::restoration_train::RestoreTrainPlan::resolve.export_weights`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.export_weights`

## Export precision (restoration)

The number format of the saved model file. `fp32` matches the released Iris export; `bf16` stores each weight in half the bytes, so the file is about half the size at lower precision.

- **Default:** the training target's default (`defaults.advanced.iris_restore.export_dtype`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.export_dtype`

## Adapter init

How a new LoRA adapter (a small add-on trained instead of the full weights, then merged into the export) gets its starting values. `gaussian` (HYPIR's choice) draws the adapter's first matrix from a normal distribution with spread 1/rank; `kaiming` uses the standard uniform draw; either way the adapter starts with no effect on the model. Shown only when **Network type** is `lora` or `lokr`, but only `lora` adapters use it.

- **Default:** chosen by the model runtime (`gen_core_iris::restoration_train::RestoreTrainPlan::resolve.lora_init`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.lora_init`

## REPA weight

Turns on REPA (representation alignment: an extra loss that nudges the model's internal features toward those of a frozen DINOv2 image model, the teacher) and sets its strength; 0, the default, turns it off. The total loss is the normal loss plus this weight times the alignment loss. REPA needs **Iris REPA Teacher — DINOv2-B/14** installed from the Model Manager and adds a declared 4 GiB to the run's memory requirement; the other REPA fields appear only when the weight is above 0.

- **Default:** `0`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.weight`

## REPA variant

`repa` (the default) maps the model's features onto the teacher's with a small 3-layer network; `irepa` uses a 3×3 convolution over the image grid and first normalizes the teacher's features across the image, tuned by **iREPA spatial-norm gamma**. Shown only when **REPA weight** is above 0.

- **Default:** `repa`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.variant`

## iREPA spatial-norm gamma

For the `irepa` **REPA variant**, how much of each image's average teacher feature is subtracted before normalizing: 1 (the default) removes it fully and 0 keeps it. Shown only when **REPA weight** is above 0 and **REPA variant** is `irepa`.

- **Default:** `1`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.spatial_norm_gamma`

## Projector width

The width of the hidden layers in the `repa` variant's 3-layer projector, the small trainable network that maps the model's features onto the teacher's; larger widths add trainable parameters. The `irepa` variant's projector has no hidden layer, so this setting does not change it. Shown only when **REPA weight** is above 0.

- **Default:** `2048`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.proj_hidden_dim`

## Teacher image size

The square size, in pixels, the teacher sees each image at; the teacher works in 14-pixel patches, so the default 224 gives it a 16 × 16 grid. At least 14. Ignored when **Teacher sees the student's resolution** is on.

- **Default:** `224`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.teacher_image_size`

## Teacher sees the student's resolution

Gives the teacher the same patch grid as the model being trained, instead of the fixed **Teacher image size**, so the two feature maps line up one to one. Off by default; when the grids differ, the two feature maps are resized to the smaller grid before they are compared.

- **Default:** off
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.teacher_match_student`

## Aligned block

Which transformer block of the model, counted from 1, has its output aligned with the teacher. Empty uses the backbone's own setting; it must be within the model's number of blocks. Shown only when **REPA weight** is above 0.

- **Default:** chosen by the model runtime (`gen_core_iris::train::repa::RepaPlan::parse: default layer`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.layer`

## Lazy sync (non-finite guard on the clipped norm)

The trainer skips any step whose values turn NaN or infinite. Off (the default), it checks the loss for this; on, it checks the clipped gradient norm instead, which upstream requires for runs that span several machines.

- **Default:** off
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.perf.lazy_sync`

## Strategy

How a multi-rank Iris 3B run shares the work (a rank is one training process, usually on its own GPU). `ddp` (the default) gives every rank a full copy of the model and averages their gradients; `fsdp2` (fully sharded data parallel) splits the weights, gradients, optimizer state and EMA across ranks to save memory per device and gathers the weights when needed. Both take the same training step; `fsdp2` unlocks **Sharding** and the related controls.

- **Default:** `ddp`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.strategy`

## Sharding

With `fsdp2`, what is split across ranks: `full` (the default) splits weights, gradients and optimizer state; `grad_op` splits gradients and optimizer state but keeps the weights whole; `hybrid` and `hybrid_grad_op` do the same inside groups of ranks and keep a copy in each group, sized by **Ranks per sharded copy** and **Replicated copies**. Shown only when **Strategy** is `fsdp2`.

- **Default:** `full`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.sharding`

## Gathered parameter precision

With `fsdp2`, the precision the split weights are gathered in for the forward pass: `bf16` (the default), `fp16` or `fp32`. Shown only when **Strategy** is `fsdp2`.

- **Default:** `bf16`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.param_dtype`

## Reduction precision

The precision used when gradients are averaged across ranks: `fp32` (the default) or `bf16`, which rounds the gradients to bfloat16 while they are combined. It applies to both strategies and has no effect with one rank.

- **Default:** `fp32`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.reduce_dtype`

## Reshard after forward

With `fsdp2`, frees the gathered weights after each forward pass and gathers them again for every micro-batch (on, the default), which saves memory; off, the weights stay gathered for the whole accumulation window, using more memory but less communication. Shown only when **Strategy** is `fsdp2`.

- **Default:** on
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.reshard_after_forward`

## Checkpoint writing

How a multi-rank run writes checkpoints: `rank0` writes one combined checkpoint from the first rank, `dcp` has every rank write its own piece (only with **Strategy** `fsdp2`), and `auto` (the default) picks `rank0` on a single machine.

- **Default:** `auto`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.checkpoint_io`

## Ranks

The number of training processes (ranks) the run uses, usually one per GPU; empty means 1 and the most is 16. Each rank trains on its own share of the data, so the global batch is **Batch size** × ranks × **Gradient accumulation**. More ranks than the worker has GPUs need **Share one device between ranks**.

- **Default:** chosen by the model runtime (`gen_core_iris::train::dist::parse_dist`)
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.world_size`

## Share one device between ranks

Lets several ranks run on the same GPU when the worker has fewer GPUs than **Ranks**: the training is the same, but the ranks share that GPU's memory and compute, so the run's memory requirement grows with the ranks on each device. Off by default, in which case such a run is refused.

- **Default:** off
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.share_device`

## Rank timeout (s)

How long, in seconds, a rank waits for the others during training before the run fails with a lost-rank error instead of hanging. The default 5400 matches upstream's process-group timeout. At least 1.

- **Default:** `5400`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.timeout_secs`

## Rank start-up timeout (s)

How long, in seconds, the ranks wait for each other to start and connect when the run launches, so a rank that never starts is reported sooner than **Rank timeout (s)** would. It is never longer than **Rank timeout (s)**. At least 1.

- **Default:** `600`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.rendezvous_timeout_secs`

## Cancel grace (s)

After you cancel the run, how long, in seconds, a rank keeps waiting for the other ranks to reach the shared stop at their next step; past it the wait ends and the run stops as canceled. At least 1.

- **Default:** `120`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.cancel_grace_secs`

## Ranks per sharded copy

With `hybrid` or `hybrid_grad_op` **Sharding**, how many ranks share one split copy of the model; required there. **Replicated copies** × this value must equal **Ranks**. Shown only when **Strategy** is `fsdp2` and **Sharding** is a hybrid mode.

- **Default:** `0`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.mesh.dp_shard`

## Replicated copies

With hybrid **Sharding**, how many copies of the model the ranks form; 0 (the default) works it out as **Ranks** ÷ **Ranks per sharded copy**. The two values must multiply to **Ranks**. Shown only when **Strategy** is `fsdp2` and **Sharding** is a hybrid mode.

- **Default:** `0`
- **Targets:** 1 of 26: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.mesh.dp_replicate`

## Final sinc filter probability (degradation)

The chance that the second stage finishes with a sinc filter, a sharp cut-off filter that leaves ringing halos around edges like those from over-sharpening or compression. It runs at the small, downscaled size, before or after the second JPEG step in random order. Must be between 0 and 1. Set only by adding `"final_sinc_prob": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.final_sinc_prob`

## Random horizontal flip (degradation)

Mirrors each training image left to right half the time, which adds variety without changing content. This is the only degradation key an aligned-pair dataset accepts; there the clean and degraded images flip together. Set it in the **Synthetic degradation overrides** JSON box in **Iris restoration options**.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.use_hflip`

## Random vertical flip and transpose (degradation)

When on, each image is also flipped top to bottom half the time and mirrored across its diagonal (swapping width and height) half the time. Leave it off for images that have a clear up direction. Set only by adding `"use_rot": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.use_rot`

## Sharpen the target (degradation)

Applies an unsharp-mask sharpening to the clean image before it is degraded, and the restorer learns to produce that sharpened version. Turn it off if you want results no sharper than your source images. Set only by adding `"use_sharpener": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.use_sharpener`

## Second blur probability (degradation)

The chance that the second stage starts with another blur, drawn from the second-stage blur keys (`kernel_list2`, `blur_sigma2` and the others). Must be between 0 and 1. Set only by adding `"second_blur_prob": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.second_blur_prob`

## Total downscale factor (degradation)

How far the degraded image is shrunk overall: the second stage brings it to the training patch size divided by this number, and it is then scaled back up for training. The default matches the restorer's 4x upscaling; larger values remove more detail and make the task harder. Must be at least 1, and a value too large for the **Resolution** is refused. Set only by adding `"stage2_scale": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.stage2_scale`

## Resize back to full size (degradation)

Scales the degraded image back up to the clean image's size at the end. It must stay `true`: the run refuses `false`, because the restorer always enlarges its input to the output size first. Set only by adding `"resize_back": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.resize_back`

## First-stage blur kernel types (degradation)

The blur shapes the first-stage blur can pick from: `iso` (round), `aniso` (stretched at a random angle), `generalized_iso` / `generalized_aniso` (the same with a softer or harder edge), and `plateau_iso` / `plateau_aniso` (flat-topped). Give the same number of entries, in the same order, as **First-stage blur kernel weights (degradation)**. Set only by adding `"kernel_list": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.kernel_list`

## First-stage blur kernel weights (degradation)

Relative weights for picking each entry of **First-stage blur kernel types (degradation)**, in the same order and of the same length. They need not add up to 1, but must be 0 or more with a total above 0. Set only by adding `"kernel_prob": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.kernel_prob`

## First-stage sinc blur probability (degradation)

The chance that the first-stage blur uses a sinc filter, which leaves ringing halos around edges, instead of a shape from **First-stage blur kernel types (degradation)**. Must be between 0 and 1. Set only by adding `"sinc_prob": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.sinc_prob`

## First-stage blur strength range (degradation)

The `[low, high]` range the first-stage blur width (the Gaussian sigma, in pixels) is drawn from; higher values blur more. Stretched kernels draw the width separately for each axis. Set only by adding `"blur_sigma": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.blur_sigma`

## First-stage generalized blur shape range (degradation)

The `[low, high]` range of the shape value for `generalized_*` kernels: below 1 gives a sharp peak with long soft tails, above 1 a flatter center with a harder edge. The range must include 1; half the draws come from below 1 and half from above. Set only by adding `"betag_range": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.betag_range`

## First-stage plateau blur shape range (degradation)

The `[low, high]` range of the shape value for `plateau_*` kernels: higher values give a flatter top with a steeper drop-off. The range must include 1; half the draws come from below 1 and half from above. Set only by adding `"betap_range": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.betap_range`

## First-stage resize odds (degradation)

Three relative weights `[up, down, keep]` for whether the first stage enlarges, shrinks or keeps the image size; this resize changes the image's actual size before the second stage. Each resize uses area, bilinear or bicubic resampling at random. Set only by adding `"resize_prob": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.resize_prob`

## First-stage resize scale range (degradation)

The `[low, high]` scale factors for the first stage resize: a shrink draws between low and 1, an enlargement between 1 and high. The range must include 1. Set only by adding `"resize_range": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.resize_range`

## First-stage Gaussian noise probability (degradation)

The first stage always adds noise: with this chance it is Gaussian noise (even grain everywhere), otherwise Poisson noise (shot noise that grows with brightness). Must be between 0 and 1. Set only by adding `"gaussian_noise_prob": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.gaussian_noise_prob`

## First-stage Gaussian noise strength range (degradation)

The `[low, high]` range of Gaussian noise strength in the first stage, measured in 8-bit color levels (0 to 255); higher is grainier. Set only by adding `"noise_range": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.noise_range`

## First-stage Poisson noise strength range (degradation)

The `[low, high]` range of the multiplier applied to Poisson (brightness-dependent) noise in the first stage; higher is noisier. Set only by adding `"poisson_scale_range": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.poisson_scale_range`

## First-stage gray noise probability (degradation)

The chance that the first stage noise is the same in all three color channels (colorless grain) rather than separate colored speckles. It applies to both Gaussian and Poisson noise. Must be between 0 and 1. Set only by adding `"gray_noise_prob": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.gray_noise_prob`

## First-stage JPEG quality range (degradation)

The first stage always compresses the image as JPEG at a quality drawn from this `[low, high]` range; lower quality gives more blocky compression artifacts. Values must lie between 1 and 100. Set only by adding `"jpeg_range": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.jpeg_range`

## Second-stage blur kernel types (degradation)

The blur shapes the second-stage blur (used only when **Second blur probability (degradation)** fires) can pick from: `iso` (round), `aniso` (stretched at a random angle), `generalized_iso` / `generalized_aniso` (the same with a softer or harder edge), and `plateau_iso` / `plateau_aniso` (flat-topped). Give the same number of entries, in the same order, as **Second-stage blur kernel weights (degradation)**. Set only by adding `"kernel_list2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.kernel_list2`

## Second-stage blur kernel weights (degradation)

Relative weights for picking each entry of **Second-stage blur kernel types (degradation)**, in the same order and of the same length. They need not add up to 1, but must be 0 or more with a total above 0. Set only by adding `"kernel_prob2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.kernel_prob2`

## Second-stage sinc blur probability (degradation)

The chance that the second-stage blur uses a sinc filter, which leaves ringing halos around edges, instead of a shape from **Second-stage blur kernel types (degradation)**. Must be between 0 and 1. Set only by adding `"sinc_prob2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.sinc_prob2`

## Second-stage blur strength range (degradation)

The `[low, high]` range the second-stage blur width (the Gaussian sigma, in pixels) is drawn from; higher values blur more. Stretched kernels draw the width separately for each axis. Set only by adding `"blur_sigma2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.blur_sigma2`

## Second-stage generalized blur shape range (degradation)

The `[low, high]` range of the shape value for `generalized_*` kernels in the second stage: below 1 gives a sharp peak with long soft tails, above 1 a flatter center with a harder edge. The range must include 1; half the draws come from below 1 and half from above. Set only by adding `"betag_range2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.betag_range2`

## Second-stage plateau blur shape range (degradation)

The `[low, high]` range of the shape value for `plateau_*` kernels in the second stage: higher values give a flatter top with a steeper drop-off. The range must include 1; half the draws come from below 1 and half from above. Set only by adding `"betap_range2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.betap_range2`

## Second-stage resize odds (degradation)

Three relative weights `[up, down, keep]` for whether the second stage enlarges, shrinks or keeps the image size; this resize is applied to the downscaled image (training patch divided by **Total downscale factor (degradation)**), which is then resampled back to that size, adding resampling artifacts. Each resize uses area, bilinear or bicubic resampling at random. Set only by adding `"resize_prob2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.resize_prob2`

## Second-stage resize scale range (degradation)

The `[low, high]` scale factors for the second stage resize: a shrink draws between low and 1, an enlargement between 1 and high. The range must include 1. Set only by adding `"resize_range2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.resize_range2`

## Second-stage Gaussian noise probability (degradation)

The second stage always adds noise: with this chance it is Gaussian noise (even grain everywhere), otherwise Poisson noise (shot noise that grows with brightness). Must be between 0 and 1. Set only by adding `"gaussian_noise_prob2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.gaussian_noise_prob2`

## Second-stage Gaussian noise strength range (degradation)

The `[low, high]` range of Gaussian noise strength in the second stage, measured in 8-bit color levels (0 to 255); higher is grainier. Set only by adding `"noise_range2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.noise_range2`

## Second-stage Poisson noise strength range (degradation)

The `[low, high]` range of the multiplier applied to Poisson (brightness-dependent) noise in the second stage; higher is noisier. Set only by adding `"poisson_scale_range2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.poisson_scale_range2`

## Second-stage gray noise probability (degradation)

The chance that the second stage noise is the same in all three color channels (colorless grain) rather than separate colored speckles. It applies to both Gaussian and Poisson noise. Must be between 0 and 1. Set only by adding `"gray_noise_prob2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.gray_noise_prob2`

## Second-stage JPEG quality range (degradation)

The second stage always compresses the image as JPEG at a quality drawn from this `[low, high]` range; lower quality gives more blocky compression artifacts. Values must lie between 1 and 100. Set only by adding `"jpeg_range2": ...` to the **Synthetic degradation overrides** JSON box in **Iris restoration options**; it applies only to clean-image datasets.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default (HYPIR sd2_train recipe)`)
- **Targets:** 1 of 26: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation.jpeg_range2`
