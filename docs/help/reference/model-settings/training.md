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
- **Targets:** all 28 training targets.
- **Setting key:** `training.targetId`

## Dataset

The dataset whose images and captions the run trains on. The run also records which version of the dataset it was set up with.

- **Default:** required (no default)
- **Targets:** all 28 training targets.
- **Setting key:** `training.datasetId`

## Preset

A saved set of starting values for the selected **Target**, such as rank, learning rate, steps and resolution. Choosing a preset refills the form; a target without presets shows **Target defaults**. The run records which preset and preset version it started from.

- **Targets:** all 28 training targets.
- **Setting key:** `training.presetId`

## LoRA name

The name the trained result is saved under; it is required. The label reads **Base checkpoint name** for a full fine-tune and **Control branch name** for a ControlNet target. The Studio suggests the dataset's name followed by the output kind.

- **Default:** required (no default)
- **Targets:** all 28 training targets.
- **Setting key:** `training.outputName`

## Output scope

Where the trained adapter is stored: in this project only (`project`) or in the global library, available in every project (`global`). A full fine-tune always goes to the global model library, so the Studio replaces the choice with a note for those targets.

- **Targets:** 26 of 28, all except Iris 3B Depth, Iris 3B Restoration.
- **Setting key:** `training.outputScope`

## Requested GPU

Which GPU the run should use. `auto` lets SceneWorks choose; the other choices (**GPU 0**, **GPU 1** and so on) ask for that specific GPU.

- **Targets:** all 28 training targets.
- **Setting key:** `training.requestedGpu`

## Quality

Switches between sibling versions of the chosen preset, such as **Balanced**, **Conservative** or **Low VRAM**; each carries its own rank, learning rate, steps and resolution. Most presets have only one quality level. The run records the choice, but the values that matter are the ones the preset fills into the form.

- **Targets:** all 28 training targets.
- **Setting key:** `training.qualityPreset`

## Rank

The size of a LoRA adapter. A LoRA (low-rank adaptation) leaves the base model untouched and learns a small add-on made of two thin matrices per adapted layer; rank is their shared inner width. A higher rank gives the adapter more trainable values to learn with and makes a larger file.

- **Default:** the training target's default (`defaults.rank`)
- **Targets:** 27 of 28, all except Iris 3B Depth.
- **Setting key:** `training.config.rank`

## Alpha

Scales how strongly the LoRA adapter's output is added to the base model: the adapter's contribution is multiplied by alpha ÷ rank. With alpha equal to **Rank** the factor is 1; raising alpha relative to rank makes the adapter's effect stronger.

- **Default:** the training target's default (`defaults.alpha`)
- **Targets:** 27 of 28, all except Iris 3B Depth.
- **Setting key:** `training.config.alpha`

## Learning rate

How large each training update is. Too high can make training unstable; too low learns slowly. With the Prodigy optimizer (`prodigyopt`), which estimates its own step size, a value below 0.1 is replaced by 1.0 and acts as a multiplier on that estimate.

- **Default:** the training target's default (`defaults.learningRate`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.config.learningRate`

## Steps

How long the run trains, counted in training passes: each step runs one batch through the model and computes its gradients. The optimizer applies an update once every **Gradient accumulation** steps, so the number of updates is steps ÷ gradient accumulation.

- **Default:** the training target's default (`defaults.steps`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.config.steps`

## Batch size

How many training images go through the model together in one step. A larger batch averages more images into each gradient, which smooths training, but needs more memory.

- **Default:** the training target's default (`defaults.batchSize`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.config.batchSize`

## Gradient accumulation

How many steps' gradients are averaged into one optimizer update. It lets you train as if the batch were **Batch size** × this value without the memory a batch that large would need. **Steps**, **LR warmup steps** and checkpoint saves still count steps, not updates.

- **Default:** the training target's default (`defaults.gradientAccumulation`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.config.gradientAccumulation`

## Resolution

The training size in pixels. Most trainers keep each image's own aspect ratio and resize it to about this many pixels squared (1024 means about 1024 × 1024 pixels of area), never enlarging a smaller image; an image more elongated than 4:1 is cropped to 4:1 first. Higher resolutions keep more detail but need more memory and time per step.

- **Default:** the training target's default (`defaults.resolution`)
- **Targets:** 27 of 28, all except Iris 3B Depth.
- **Setting key:** `training.config.resolution`

## Checkpoint cadence

How often the run saves an intermediate checkpoint, counted in steps; 0 saves none before the end. Checkpoints let a stopped run be resumed and let you compare earlier states of the adapter.

- **Default:** the training target's default (`defaults.saveEvery`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.config.saveEvery`

## Seed

The starting number for the trainer's random choices, such as the noise added to each image and the noise level picked for each step. The same seed with the same settings and dataset repeats the same run. The Studio shows it only for MOSS targets, where it must be a whole number of 0 or more and has a **Randomize** button; other targets use their preset's seed.

- **Default:** the training target's default (`defaults.seed`)
- **Targets:** 2 of 28: MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.config.seed`

## Optimizer

The method that turns gradients into weight updates. `adamw` is the standard choice; `adam` is the same without weight decay. `adamw8bit` is AdamW that keeps its optimizer state in 8 bits, which saves memory; a run started with it resumes only with it. `prodigyopt` (Prodigy) estimates its own learning rate (scaled by **Prodigy d_coef**), and `rose` keeps no per-weight optimizer state; FLUX.3 targets and Krea 2 Control accept only `adamw`.

- **Default:** the training target's default (`defaults.optimizer`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.config.optimizer`

## Trigger phrase

A word or phrase the run teaches the model to link with your subject or style. It is added to the start of every caption ("trigger, caption") unless the caption already contains it, ignoring case, and it is saved in the finished model's metadata. Use the same phrase in your prompts to bring out what the run learned.

- **Default:** the training target's default (`defaults.triggerWord`)
- **Targets:** 26 of 28, all except Iris 3B Depth, Iris 3B Restoration.
- **Setting key:** `training.config.triggerWord`

## Base tier

Which installed version of the MiniMax-H3-Image base model the adapter trains on; the base stays frozen. `auto` picks the densest (highest-precision) tier you have installed, while the packed `q8` and `q4` tiers fit in less memory. An explicit tier must be installed; the run never swaps it for another.

- **Default:** chosen by the model runtime (densest installed MiniMax-H3-Image tier)
- **Targets:** 2 of 28: MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.baseTier`

## Weight decay

A gentle pull of the trained weights toward zero at every update, which keeps them from growing large. AdamW and Rose apply it separately from the gradient step; the `adam` optimizer trains without it.

- **Default:** the training target's default (`defaults.advanced.weightDecay`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.advanced.weightDecay`

## LR scheduler

How the learning rate changes over the run. `constant` holds it fixed, `linear` lowers it in a straight line to 0 by the end, and `cosine` lowers it along a half cosine curve to 0. All three start after the **LR warmup steps**.

- **Default:** the training target's default (`defaults.advanced.lrScheduler`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.advanced.lrScheduler`

## LR warmup steps

How many steps the learning rate takes to ramp up from a small fraction to its full value at the start of the run, which avoids large, unsteady first updates. It counts steps; with **Gradient accumulation** above 1 the ramp covers that many steps divided by the accumulation, rounded up, in updates. 0 turns warmup off.

- **Default:** the training target's default (`defaults.advanced.lrWarmupSteps`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.advanced.lrWarmupSteps`

## Network type

What the run trains. `lora` learns a small low-rank add-on, `lokr` learns a LoKr add-on (built from a Kronecker product of two small matrices), and `full` fine-tunes the base model's own weights and produces a new base checkpoint instead of an adapter. A full fine-tune needs much more memory and cannot use the extra losses below.

- **Default:** the training target's default (`defaults.advanced.networkType`)
- **Targets:** 18 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B Depth, Krea 2 ControlNet, LTX-2.3 Video LoRA, LTX-2.5 Video LoRA, Wan2.2 14B I2V Video LoRA, Wan2.2 Video LoRA.
- **Setting key:** `training.advanced.networkType`

## LoKr factor

How a LoKr adapter splits each layer's size into its two Kronecker factors. `-1` (auto) picks the most balanced pair of divisors, so a size of 320 splits into 16 × 20. A positive value asks for blocks of that size when it divides the layer's size, and otherwise caps the balanced split at that value. Plain LoRA ignores it.

- **Default:** the training target's default (`defaults.advanced.decomposeFactor`)
- **Targets:** 18 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B Depth, Krea 2 ControlNet, LTX-2.3 Video LoRA, LTX-2.5 Video LoRA, Wan2.2 14B I2V Video LoRA, Wan2.2 Video LoRA.
- **Setting key:** `training.advanced.decomposeFactor`

## MOSS target modules

Which layers of the model receive an adapter. Leave it empty to use the trainer's own selection of supported projections. The Studio shows this list only for MOSS targets, where each entry must be an exact, case-sensitive native layer path; other targets use their preset's list.

- **Default:** the training target's default (`defaults.advanced.loraTargetModules`)
- **Targets:** 2 of 28: MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.loraTargetModules`

## Timestep type

How the trainer picks the noise level for each training example, from 0 (clean) to 1 (pure noise). `sigmoid` favors the middle of the range, `uniform` and `linear` pick every level equally often, and `weighted` averages the two. Some targets offer their own types, such as `shift` and `moss_stage3_v1` for MOSS or `logit_normal` for SD3 and FLUX.3.

- **Default:** the training target's default (`defaults.advanced.timestepType`)
- **Targets:** 26 of 28, all except Iris 3B Depth, Iris 3B Restoration.
- **Setting key:** `training.advanced.timestepType`

## Timestep bias

Tilts the chosen noise levels after **Timestep type**. `high_noise` trains more often on noisy steps (it takes the square root of each level), `low_noise` trains more often on nearly clean steps (it squares each level), and `balanced` leaves them as drawn.

- **Default:** the training target's default (`defaults.advanced.timestepBias`)
- **Targets:** 26 of 28, all except Iris 3B Depth, Iris 3B Restoration.
- **Setting key:** `training.advanced.timestepBias`

## Loss type

How the difference between the model's prediction and the target is scored. `mse` (mean squared error) squares each difference, so large mistakes count much more; `mae` (mean absolute error) counts every difference in proportion to its size. Iris 3B Depth offers only `l1`, which the trainer treats as `mae`.

- **Default:** the training target's default (`defaults.advanced.lossType`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.advanced.lossType`

## Precision

The number format the model's computations run in during training. `bf16` roughly halves the memory for intermediate results compared with `f32`; the adapter weights, gradients and optimizer state stay in full precision either way. LTX on CUDA always trains in `f32`, and Iris keeps `fp16` when you choose it.

- **Default:** the training target's default (`defaults.advanced.mixedPrecision`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.advanced.mixedPrecision`

## Gradient checkpointing

Saves memory by recomputing parts of the model during the backward pass instead of keeping them from the forward pass. The training result is the same; each step takes longer. On CUDA it is always on for Z-Image-Turbo, Krea 2, Krea 2 ControlNet, LTX-2.3, Wan2.2 14B and Qwen Image 2.1.

- **Default:** the training target's default (`defaults.advanced.gradientCheckpointing`)
- **Targets:** 24 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Iris 3B, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.gradientCheckpointing`

## Cache VAE latents

Encodes every training image with the VAE (the model's image encoder) once and keeps the results in memory for the whole run. Turned off, images are encoded again each time they are used, which keeps the VAE loaded and adds work to every step. The Studio shows this toggle only for MOSS targets.

- **Default:** the training target's default (`defaults.advanced.cacheLatents`)
- **Targets:** 2 of 28: MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.cacheLatents`

## Cache text embeddings

Encodes every caption with the text encoder once and keeps the results in memory, so the text encoder does not have to stay loaded while training. Turned off, captions are encoded on demand during training. The Studio shows this toggle only for MOSS targets.

- **Default:** the training target's default (`defaults.advanced.cacheTextEmbeddings`)
- **Targets:** 2 of 28: MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.cacheTextEmbeddings`

## Sample cadence

How often the run renders preview images from **Sample prompts** to show what the model has learned, counted in steps. 0 turns previews off, even when sample prompts are set.

- **Default:** the training target's default (`defaults.advanced.sampleEvery`)
- **Targets:** all 28 training targets.
- **Setting key:** `training.advanced.sampleEvery`

## Sample steps

How many denoising steps each preview image uses. More steps take longer per preview; on MOSS SFT, 8 steps uses the fast DMD route with guidance 1, while 30 or 50 with guidance 3 suits ordinary checkpoint checks.

- **Default:** the training target's default (`defaults.advanced.sampleSteps`)
- **Targets:** 26 of 28, all except Iris 3B Depth, Iris 3B Restoration.
- **Setting key:** `training.advanced.sampleSteps`

## Guidance scale

How strongly preview images follow their prompt (classifier-free guidance). Models distilled to run without guidance, such as Z-Image-Turbo, ignore it and render at their fixed schedule.

- **Default:** the training target's default (`defaults.advanced.sampleGuidanceScale`)
- **Targets:** 26 of 28, all except Iris 3B Depth, Iris 3B Restoration.
- **Setting key:** `training.advanced.sampleGuidanceScale`

## Sample count

How many of the **Sample prompts** are rendered at each preview; the target sets the most it allows.

- **Default:** the training target's default (`defaults.advanced.sampleCount`)
- **Targets:** 26 of 28, all except Iris 3B Depth, Iris 3B Restoration.
- **Setting key:** `training.advanced.sampleCount`

## Sample prompts

The prompts for preview images, one per line. Left blank, the Studio uses default prompts built from the **Trigger phrase**. On Iris 3B, **Use Iris' seven built-in validation prompts** replaces them.

- **Default:** the training target's default (`defaults.advanced.samplePrompts`)
- **Targets:** 26 of 28, all except Iris 3B Depth, Iris 3B Restoration.
- **Setting key:** `training.advanced.samplePrompts`

## `Prodigy d_coef`

Scales the step size the Prodigy optimizer estimates from the run: below 1 trains more cautiously, above 1 more aggressively. Empty uses 1, the trainer default. Shown only when **Optimizer** is `prodigyopt`, and it must be greater than 0.

- **Targets:** 18 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, LTX-2.3 Video LoRA, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.optimizerDCoef`

## MOSS caption dropout

For MOSS targets, the fraction of training examples, from 0 to 1, that train with their caption left out, so 0.05 means 5%.

- **Default:** the training target's default (`defaults.advanced.modelOptions`)
- **Targets:** 2 of 28: MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.modelOptions`

## Source options (JSON)

A JSON object of FLUX.3 trainer options, shown for FLUX.3 targets; any key outside this list is refused. `mode` is `captioned` (also `text_to_image`) or `edit` (also `image_to_image`) and must match the dataset: every item with exactly one reference image makes an edit dataset. `caption_dropout` (0 to 1) trains that share of examples with an empty prompt, `max_sequence_length` caps caption tokens (512 by default), `center_crop` crops from the center instead of a seeded random spot, and `random_flip` mirrors half the images. `weighting_scheme` chooses how noise levels are picked and weighted: `logit_normal` and `mode` pick some levels more often (shaped by `logit_mean`, `logit_std` and `mode_scale`), `sigma_sqrt` and `cosmap` reweight the loss per level, and `none` treats all levels alike; when absent it follows **Timestep type**. `max_grad_norm` clips the gradient size (1 by default). `lr_scheduler` adds `constant_with_warmup`, `cosine_with_restarts` (with `lr_num_cycles`) and `polynomial` (with `lr_power`) to the usual schedules and otherwise follows **LR scheduler**. `with_prior_preservation`, `use_rslora` and `use_dora` set to true, a nonzero `lora_dropout`, or a nonempty `rank_pattern` or `alpha_pattern` are refused, because the trainer does not implement them.

- **Default:** the training target's default (`defaults.advanced.flux3`)
- **Targets:** 2 of 28: FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA.
- **Setting key:** `training.advanced.flux3`

## Weight noise sigma

Turns on weight noise and sets its strength. After every update, each adapter weight gets a small random nudge scaled by this value and by the typical size of that weight, Turning **Weight noise** on fills in 0.0125; 0 or empty is off.

- **Default:** the training target's default (`defaults.advanced.weightNoiseSigma`)
- **Targets:** 20 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet.
- **Setting key:** `training.advanced.weightNoiseSigma`

## Gradient noise eta

Turns on gradient noise and sets its starting strength. Random noise is added to every adapter gradient after clipping, and it fades as training goes on (see **Gradient noise gamma**). Turning **Gradient noise** on fills in 0.01; 0 or empty is off.

- **Default:** the training target's default (`defaults.advanced.gradientNoiseEta`)
- **Targets:** 20 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet.
- **Setting key:** `training.advanced.gradientNoiseEta`

## Gradient noise gamma

How fast gradient noise fades: at update t its strength is eta ÷ (1 + t) raised to gamma, so a higher gamma fades it sooner. Used only when **Gradient noise eta** is above 0.

- **Default:** the training target's default (`defaults.advanced.gradientNoiseGamma`)
- **Targets:** 20 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet.
- **Setting key:** `training.advanced.gradientNoiseGamma`

## Subject-masked loss

Weights the training loss by a mask of the subject in each image, so the model concentrates on the subject rather than the background. SceneWorks makes the masks with SAM3 when the dataset does not already have them. The strength of each part is set by **Background weight** and **Subject weight**.

- **Default:** the training target's default (`defaults.advanced.subjectMaskLoss`)
- **Targets:** 17 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, LTX-2.5 Video LoRA, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.subjectMaskLoss`

## Background weight

How much the background counts in the loss when **Subject-masked loss** is on, from 0 to 1. 0 ignores the background completely, and 1 with a **Subject weight** of 1 is the same as no mask. Lower values also lower the overall size of each update, roughly in proportion to how much of the image is background.

- **Default:** the training target's default (`defaults.advanced.subjectMaskBackgroundWeight`)
- **Targets:** 17 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, LTX-2.5 Video LoRA, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.subjectMaskBackgroundWeight`

## Subject weight

How much the subject counts in the loss when **Subject-masked loss** is on: above 0 and at most 1. Edge areas that are partly subject get a weight between this and **Background weight**.

- **Default:** the training target's default (`defaults.advanced.subjectMaskSubjectWeight`)
- **Targets:** 17 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, LTX-2.5 Video LoRA, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA.
- **Setting key:** `training.advanced.subjectMaskSubjectWeight`

## Depth anchoring weight

Turns on depth anchoring and sets its strength. The model's prediction is decoded into an image, a frozen Depth Anything V2 model estimates its depth, and the loss pulls that depth toward the training image's, which helps keep a subject's 3D shape consistent. Turning **Depth anchoring** on fills in 0.1, the suggested weight for the Small depth model; use a much smaller weight with Large. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.depthAnchoringWeight`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringWeight`

## Depth window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the depth anchoring loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.depthAnchoringMinT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringMinT`

## Depth window max

The highest noise level, from 0 to 1, at which the depth anchoring loss is used. Near pure noise the decoded prediction is too blurry to judge, so the default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.depthAnchoringMaxT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringMaxT`

## Depth every N steps

How the depth anchoring loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the depth anchoring loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.depthAnchoringEvery`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringEvery`

## Body proportion weight

Turns on the body proportion loss and sets its strength. A frozen ViTPose model finds the body joints in the decoded prediction and in the training image, and the loss compares the ratios of bone lengths, which helps keep a character's proportions. Images with no detected person are skipped; turning it on fills in 0.1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.bodyProportionWeight`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionWeight`

## Body proportion window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the body proportion loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.bodyProportionMinT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionMinT`

## Body proportion window max

The highest noise level, from 0 to 1, at which the body proportion loss is used. Near pure noise the decoded prediction is too blurry to judge, so the default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.bodyProportionMaxT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionMaxT`

## Body proportion every N steps

How the body proportion loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the body proportion loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.bodyProportionEvery`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionEvery`

## Body shape weight

Turns on the body shape loss and sets its strength. A frozen HybrIK model estimates a 3D body-shape description from the decoded prediction and from the training image, and the loss pulls the two together. Images with no detected person are skipped; turning it on fills in 0.1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.bodyShapeWeight`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeWeight`

## Body shape window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the body shape loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.bodyShapeMinT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeMinT`

## Body shape window max

The highest noise level, from 0 to 1, at which the body shape loss is used. The default window is 0.4 to 0.8.

- **Default:** the training target's default (`defaults.advanced.bodyShapeMaxT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeMaxT`

## Body shape every N steps

How the body shape loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the body shape loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.bodyShapeEvery`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeEvery`

## Surface normals weight

Turns on the surface normals loss and sets its strength. A frozen Sapiens model estimates which way each surface faces in the decoded prediction and in the training image, and the loss pulls the two together, Images with no detected person are skipped; turning it on fills in 0.1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.normalWeight`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalWeight`

## Surface normals window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the surface normals loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.normalMinT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalMinT`

## Surface normals window max

The highest noise level, from 0 to 1, at which the surface normals loss is used. The default window is 0.4 to 0.8.

- **Default:** the training target's default (`defaults.advanced.normalMaxT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalMaxT`

## Surface normals every N steps

How the surface normals loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the surface normals loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.normalEvery`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalEvery`

## Identity loss weight

Turns on the identity loss and sets its strength. The face in the decoded prediction is compared with the reference face by a frozen ArcFace face-recognition model, and the loss pulls the prediction toward that identity. Images with no detected face are skipped; turning it on fills in 0.1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.identityLossWeight`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossWeight`

## Identity loss window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the identity loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.identityLossMinT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossMinT`

## Identity loss window max

The highest noise level, from 0 to 1, at which the identity loss is used. Near pure noise the decoded prediction is too blurry to judge, so the default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.identityLossMaxT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossMaxT`

## Identity loss every N steps

How the identity loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the identity loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.identityLossEvery`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossEvery`

## Face landmark loss weight

Turns on the face landmark loss and sets its strength. A frozen MediaPipe FaceMesh model places 478 points on the face in the decoded prediction, and the loss pulls them toward the reference face's points, with the jaw and lips counted most, which helps keep the face shape. Turning it on fills in 0.1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossWeight`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossWeight`

## Face landmark loss window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the face landmark loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossMinT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossMinT`

## Face landmark loss window max

The highest noise level, from 0 to 1, at which the face landmark loss is used. Near pure noise the decoded prediction is too blurry to judge, so the default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossMaxT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossMaxT`

## Face landmark loss every N steps

How the face landmark loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the face landmark loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.faceLandmarkLossEvery`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.faceLandmarkLossEvery`

## VAE anchor weight

Turns on the VAE anchor loss and sets its strength. The model's prediction is decoded and re-encoded by a frozen FLUX.2 VAE encoder, and its features at several scales are matched with the training image's. Turning it on fills in 1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.vaeAnchorWeight`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorWeight`

## VAE anchor window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the VAE anchor loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.vaeAnchorMinT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorMinT`

## VAE anchor window max

The highest noise level, from 0 to 1, at which the VAE anchor loss is used. The default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.vaeAnchorMaxT`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorMaxT`

## VAE anchor every N steps

How the VAE anchor loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the VAE anchor loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.vaeAnchorEvery`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.vaeAnchorEvery`

## E-LatentLPIPS weight

Turns on the E-LatentLPIPS loss and sets its strength. It is a learned measure of how different two images look, applied directly to the model's latents rather than to decoded pixels. Turning it on fills in 1. It needs a LoRA or LoKr run (not a full fine-tune) and, on LTX-2.5, a workflow that generates video.

- **Default:** the training target's default (`defaults.advanced.latentLpipsWeight`)
- **Targets:** 7 of 28: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsWeight`

## E-LatentLPIPS window min

The lowest noise level, from 0 (clean) to 1 (pure noise), at which the E-LatentLPIPS loss is used. Together with the window max it limits the loss to steps whose noise level falls inside that range.

- **Default:** the training target's default (`defaults.advanced.latentLpipsMinT`)
- **Targets:** 7 of 28: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsMinT`

## E-LatentLPIPS window max

The highest noise level, from 0 to 1, at which the E-LatentLPIPS loss is used. The default window stops at 0.5.

- **Default:** the training target's default (`defaults.advanced.latentLpipsMaxT`)
- **Targets:** 7 of 28: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsMaxT`

## E-LatentLPIPS every N steps

How the E-LatentLPIPS loss shares updates with the normal training loss. 1 adds it to the normal loss on every step inside the window; N of 2 or more makes about every Nth update train the E-LatentLPIPS loss alone and the others train the normal loss alone.

- **Default:** the training target's default (`defaults.advanced.latentLpipsEvery`)
- **Targets:** 7 of 28: Illustrious-XL v1.0 LoRA, Illustrious-XL v2.0 LoRA, Kolors LoRA, SD3.5 Large LoRA, SD3.5 Medium LoRA, Stable Diffusion XL LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.latentLpipsEvery`

## Include head proportions

Adds two head measurements (nose-to-shoulder height and ear-to-ear width) to the eight body ratios the body proportion loss compares. Off by default.

- **Default:** the training target's default (`defaults.advanced.bodyProportionIncludeHead`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyProportionIncludeHead`

## Body shape cosine gate

The body shape loss only counts on a step where the predicted body shape already resembles the reference by more than this similarity (a cosine, where 1 is identical). This keeps the loss from pushing on a prediction that is not yet a recognizable body.

- **Default:** the training target's default (`defaults.advanced.bodyShapeMinCos`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.bodyShapeMinCos`

## Normals on the subject only

Averages the surface normals loss over each image's subject mask only, so the background does not count. Every image needs a subject mask.

- **Default:** the training target's default (`defaults.advanced.normalRestrictToSubject`)
- **Targets:** 15 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, LTX-2.5 Video LoRA, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.normalRestrictToSubject`

## Identity gate (min similarity)

A step whose predicted face resembles the reference by this similarity or less (a cosine, where 1 is identical) gets no identity loss, so the loss does not push on a face that is not really there yet. When the identity loss is on, the face landmark loss uses the same gate.

- **Default:** the training target's default (`defaults.advanced.identityLossMinCos`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossMinCos`

## Identity reference

What the identity loss compares each face with. `dataset_average` (**Average of all images**) uses the average face of all your images, pulling toward the person rather than one photo's pose or lighting; `per_image` (**Each image's own face**) uses each image's own face.

- **Default:** the training target's default (`defaults.advanced.identityLossReference`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.identityLossReference`

## Depth model

Which Depth Anything V2 model judges depth for **Depth anchoring**: `small` (fastest), `base` or `large`. The chosen model must be installed; Large needs a much smaller **Depth anchoring weight** than Small.

- **Default:** the training target's default (`defaults.advanced.depthAnchoringModel`)
- **Targets:** 16 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, Krea 2 ControlNet, MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, MOSS-Image Base LoRA / LoKr, MOSS-Image SFT LoRA / LoKr.
- **Setting key:** `training.advanced.depthAnchoringModel`

## Multi-resolution buckets

Trains each image at more than one size. With square rows (**Resolution** and **Repeats**) every image trains at each listed resolution, so repeats of 16, 4 and 1 at 512, 768 and 1024 give a 16:4:1 mix. With width × height rows (**Use width × height buckets**, offered for MOSS targets) each image trains only in the row closest to its shape, the first row winning a tie. Up to 8 rows; resolutions are multiples of 32 and repeats run from 1 to 100.

- **Targets:** 20 of 28, all except FLUX.3 Klein Base Edit LoRA, FLUX.3 Klein Base LoRA, Ideogram 4.6 Dev Edit LoRA, Ideogram 4.6 Dev LoRA, Iris 3B, Iris 3B Depth, Iris 3B Restoration, LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.resolutionBuckets`

## De-distill adapter

Which version of the de-distill adapter the run trains with. For Z-Image-Turbo the Studio offers `v1` (the stable one) and `v2` (the presets' default); each MiniMax-H3-Image adapter has a single `v1`, so the choice is fixed there. Blank uses the adapter's default version.

- **Default:** inherits the `training_adapter::training_adapter_model (the repo's default version when a repo is selected)`
- **Targets:** 3 of 28: MiniMax-H3-Image Edit LoRA, MiniMax-H3-Image LoRA, Z-Image-Turbo LoRA.
- **Setting key:** `training.advanced.trainingAdapterVersion`

## Workflow

The LTX-2.5 task the LoRA learns, such as text-to-video, image-to-video, video or audio extension, inpainting, outpainting or in-context (IC) transforms. Each workflow fixes which of the video and audio streams the model generates, which are given as conditioning, and the conditions below; choosing a workflow fills them in.

- **Default:** the training target's default (`defaults.advanced.ltxWorkflow`)
- **Targets:** 1 of 28: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxWorkflow`

## Video conditions

The video stream of an LTX-2.5 **Workflow**: whether it is **generated** (the model learns to produce it) or **conditioning only** (given clean, with no loss), and its conditions, which mark parts of each example as clean input. `firstFrame` keeps the first frame, `prefix` and `suffix` keep the first or last **Temporal boundary** latent frames, `spatialCrop` keeps the **Spatial region** box (y1,x1,y2,x2 in pixels), `mask` keeps what a per-item mask marks, and `reference` adds a clean reference clip; `mask` and `reference` need a **Tensor key** naming the tensor in the prepared dataset. Each condition applies to an example with its **probability**. The workflow fills all of these in, and the trainer refuses any probability, boundary, region or generated setting that differs from the workflow's own, so the Studio shows them read-only; only **Tensor key** is editable. A reference's scale factors are 32 (spatial) and 8 (temporal).

- **Default:** inherits the target.ui.ltxWorkflowPlans[ltxWorkflow].video
- **Targets:** 1 of 28: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxVideo`

## Audio conditions

The audio stream of an LTX-2.5 **Workflow**: whether it is **generated** (the model learns to produce it) or **conditioning only** (given clean, with no loss), and its conditions, which mark parts of each example as clean input. `firstFrame` keeps the first frame, `prefix` and `suffix` keep the first or last **Temporal boundary** latent frames, `spatialCrop` keeps the **Spatial region** box (y1,x1,y2,x2 in pixels), `mask` keeps what a per-item mask marks, and `reference` adds a clean reference clip; `mask` and `reference` need a **Tensor key** naming the tensor in the prepared dataset. Each condition applies to an example with its **probability**. The workflow fills all of these in, and the trainer refuses any probability, boundary, region or generated setting that differs from the workflow's own, so the Studio shows them read-only; only **Tensor key** is editable. A reference's scale factors are 1 (spatial) and 4 (temporal).

- **Default:** inherits the target.ui.ltxWorkflowPlans[ltxWorkflow].audio
- **Targets:** 1 of 28: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxAudio`

## Validation recipe

The settings of the validation video an LTX-2.5 run renders at each **Sample cadence**: width, height, frames, FPS, steps, video and audio CFG scales, video and audio STG scales with their **STG block**, guidance rescale, video and audio modality guidance, and **Generate validation audio**. The guidance terms stay separate because each is a different pass of the model in the LTX sampler. The target's preset fills them in.

- **Default:** the training target's default (`defaults.advanced.ltxValidation`)
- **Targets:** 1 of 28: LTX-2.5 Video LoRA.
- **Setting key:** `training.advanced.ltxValidation`

## Start from (Iris depth)

Chooses the weights an Iris 3B Depth run begins with. **Iris 3B Depth export (fine-tune)** (`export`, the default) keeps training the installed depth model. **Generation backbone (paper start)** (`parent`) starts from the Iris 3B generation model as the paper does: the trainer widens its input layer, adds a new depth head (see **Depth head init**) and conditions it on an empty prompt, read from the depth install when it carries one or else encoded once with the generation text encoder. The backbone start cannot be combined with **Start from a previous run's weights**.

- **Default:** the training target's default (`defaults.advanced.depthInit`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.depthInit`

## Resume a previous run

Continues an earlier Iris run (generation, depth or restoration) from its newest saved checkpoint, picking up its saved training state and step count. **Start a new run** leaves it off. While resuming, **Data policy** chooses how the dataset continues.

- **Targets:** 3 of 28: Iris 3B, Iris 3B Depth, Iris 3B Restoration.
- **Setting key:** `training.advanced.resumeFromJobId`

## Start from a previous run's weights

Starts a new run from the trained weights of an earlier run that has ended, with a fresh optimizer state, instead of continuing that run the way **Resume a previous run** does; the two cannot be combined. On Iris 3B it appears under **Resume / continue** only when **Network type** is `full`, lists earlier full fine-tunes in this project, and is disabled while resuming or when **Initialization** is random init. On Iris 3B Depth it is under **Resume / continue** in **Iris depth options**, lists earlier depth runs, and replaces the depth export start, so it is disabled while resuming or when **Start from** is the generation backbone. Leave it at **Released weights** (Iris 3B) or **The selected start** (Iris 3B Depth) to begin from the model's own weights.

- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.loadFromJobId`

## Initialization

For an Iris 3B full fine-tune, chooses whether training starts from **Released weights** (`weights`, the default) or from **Random init (train from scratch)** (`random`), which trains a new model from nothing. Shown only when **Network type** is `full`; LoRA and LoKr adapters always train on top of the released weights. Random init cannot be combined with **Start from a previous full run's weights**.

- **Default:** the training target's default (`defaults.advanced.iris.init`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.init`

## Prediction target

Chooses what the model learns to predict from a noisy image: `v` (**v-prediction**, the velocity between noise and image, which the released model uses) or `x` (**x-prediction**, the clean image itself). With `x` the loss is still measured as a velocity, using **x-prediction sigma floor** to avoid dividing by a near-zero noise level. Empty uses the backbone's own setting; the field is in the **Flow objective (advanced)** section of **Iris training options**.

- **Default:** inherits the Iris model config.flow.prediction
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.prediction`

## Flow shift

Shifts the noise levels the model trains on: values above 1 push training toward noisier steps, values below 1 toward cleaner ones. With **Shift law** `sd3` this is the shift at **Shift base tokens** and it grows with image size; the `flux` law ignores it. Must be greater than 0; empty uses the backbone's own value.

- **Default:** inherits the Iris model config.flow.shift
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.flow_shift`

## Shift law

Decides how the flow shift adapts to the training image size, measured in 16-pixel patches. `none` uses **Flow shift** as is; `sd3` multiplies it by the square root of the image's patch count divided by **Shift base tokens**, so larger images train at noisier steps; `flux` computes the shift from the patch count alone with a fixed formula. Empty uses the backbone's own law.

- **Default:** inherits the `Iris model config.flow.shift_law`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.shift_law`

## Shift base tokens

The image size, as a count of 16-pixel patches, at which the `sd3` **Shift law** uses **Flow shift** unchanged; larger images get a proportionally bigger shift. For example, a 256×256 image is 256 patches. It has no effect with the `none` or `flux` laws; empty uses the backbone's own value.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.shift_base_tokens`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.shift_base_tokens`

## Logit-normal mean

Centers the logit-normal timestep sampler, which picks how noisy each training example is: positive values favor noisier steps, negative values cleaner ones. Shown only when **Timestep type** is `logit_normal`; empty uses the backbone's value. It is in **Flow objective (advanced)**.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.logit_mean`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.logit_mean`

## Logit-normal std

Sets how widely the logit-normal timestep sampler spreads training across noise levels: larger values reach the very noisy and very clean ends more often, smaller values concentrate on the middle. Shown only when **Timestep type** is `logit_normal`; empty uses the backbone's value.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.logit_std`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.logit_std`

## x-prediction sigma floor

Only matters when **Prediction target** is `x`: the trainer turns the predicted clean image back into a velocity by dividing by the noise level, and this floor keeps that division from blowing up on almost-clean steps. With `v` prediction it has no effect, although the field is still shown. Empty uses the backbone's value.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: flow_defaults.x_pred_sigma_min`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.x_pred_sigma_min`

## Caption dropout

The chance that a training image is trained with its caption dropped, which teaches the model to generate without a prompt too, so classifier-free guidance (the prompt-strength setting at generation time) works. The trainer draws it separately for each image in a batch. Range 0 to 1; 0 turns it off.

- **Default:** the training target's default (`defaults.advanced.iris.text_dropout`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.text_dropout`

## Gradient clip

Caps the size of each update: when the combined length (norm) of all the gradients exceeds this value, the trainer scales them down to it, which keeps one bad batch from wrecking the model. Iris 3B defaults to the upstream 0.5 and Iris 3B Depth to the paper's 1.0. Must be greater than 0. It is in **Iris training options** on Iris 3B and under **Optimizer** in **Iris depth options** on Iris 3B Depth.

- **Default:** the training target's default (`defaults.advanced.iris.gradient_clip`)
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.gradient_clip`

## Betas

The two AdamW momentum settings: the first controls how closely each update follows the recent average gradient, the second how long the average of squared gradients (which sets each weight's step size) remembers. Iris 3B defaults to 0.9 / 0.95 and Iris 3B Depth to the paper's 0.9 / 0.999. Both must be at least 0 and below 1; with the Muon optimizer they still apply to the weights Muon does not update.

- **Default:** the training target's default (`defaults.advanced.iris.betas`)
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.betas`

## Muon momentum

The momentum of the Muon optimizer (an optimizer that orthogonalizes each weight matrix's update), from 0 up to but not including 1. Shown only when **Optimizer** is `muon`, on both Iris 3B and Iris 3B Depth. Empty uses the trainer default.

- **Default:** `0.95`
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.muon_momentum`

## Muon Nesterov

Turns Nesterov momentum (momentum applied with a one-step look-ahead) on or off for the Muon optimizer; the trainer default is on. Shown only when **Optimizer** is `muon`. On Iris 3B it is a **Trainer default / On / Off** choice; on Iris 3B Depth it is a checkbox that starts checked, matching the trainer default, and sends nothing until you change it.

- **Default:** on
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.muon_nesterov`

## Muon LR adjustment

How Muon scales the **Learning rate** for each weight matrix from its shape: `rms_norm` (the trainer default and the released recipe) multiplies it by 0.2 × the square root of the matrix's larger side, `spectral_norm` by the square root of its output size over its input size, and `none` uses the learning rate unchanged. Shown only when **Optimizer** is `muon`.

- **Default:** `rms_norm`
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.muon_adjust_lr`

## Auto LR scaling

Scales the **Learning rate** with the batch actually trained per step: `sqrt` multiplies it by the square root of (effective batch ÷ **Base batch size**), `linear` by that ratio, and `none` (the default) leaves it as typed. The effective batch is **Batch size** × **Gradient accumulation**, times **Ranks** on a multi-rank Iris 3B run. Use it when you reuse a learning rate tuned for a different batch.

- **Default:** `none`
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.auto_lr`

## Base batch size

The batch size your **Learning rate** was tuned for; **Auto LR scaling** compares the run's effective batch with it. Shown only when **Auto LR scaling** is `sqrt` or `linear`. Whole number of at least 1.

- **Default:** `256`
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.base_batch_size`

## EMA of the trained weights

Keeps an EMA (exponential moving average: a smoothed copy of the weights that trails the training updates) beside the raw weights, for previews and the export. It is on by default for Iris 3B and off for Iris 3B Depth, where the checkbox is labeled **EMA** (the paper evaluates the raw weights). When it is off, **EMA decay** is hidden and the EMA choice in **Preview weights** and **Export weights** is unavailable.

- **Default:** the training target's default (`defaults.advanced.iris.ema_enabled`)
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.ema_enabled`

## EMA decay

How slowly the EMA follows the training weights. Values closer to 1 average over more steps (roughly the last 1 ÷ (1 − decay) steps), so 0.9999 averages over about 10,000 steps and trails a short run well behind. Shown only when **EMA of the trained weights** (**EMA** on Iris 3B Depth) is on. Range 0 to 1.

- **Default:** the training target's default (`defaults.advanced.iris.ema_decay`)
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.ema_decay`

## Epochs

Optionally stops the run after this many full passes over the dataset, or at **Steps**, whichever comes first. Leave it empty to train for **Steps** alone. Applies to both Iris 3B and Iris 3B Depth.

- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.num_epochs`

## NaN-loss tolerance

How many steps with a broken loss (NaN or infinite) the run skips before it stops with an error; on Iris 3B a broken gradient norm counts too. The count covers the whole run, carries over a resume, and is 20 by default. Iris 3B and Iris 3B Depth.

- **Default:** the training target's default (`defaults.advanced.iris.nan_loss_tolerance`)
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.nan_loss_tolerance`

## Caption field

Chooses which caption each image trains on: `caption` is the item's ordinary caption, and the other choices are the named captions items in the active dataset carry. Every item must have the chosen field (or one of the ticked **Caption fields**), or the run is refused before it starts. It is in the **Captions** part of **Iris training options**.

- **Default:** the training target's default (`defaults.advanced.iris.caption_field`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.caption_field`

## Caption fields

Tick several named caption fields to have the trainer pick one at random, from those an item has, each time it trains on that image, which varies the wording the model sees. An item with none of the ticked fields uses **Caption field** instead. The checkboxes appear only when the active dataset has named captions.

- **Default:** the training target's default (`defaults.advanced.iris.caption_fields`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.caption_fields`

## Caption overflow

What happens when a caption is longer than the text encoder can read: **Warn and truncate** (`warn`, the default) cuts it and logs a warning, **Stop the run** (`error`) fails the run, and **Truncate silently** (`silent`) cuts it without a warning.

- **Default:** the training target's default (`defaults.advanced.iris.on_caption_overflow`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.on_caption_overflow`

## Text conditioning

**Cached** (the SceneWorks default) encodes each distinct caption once before training and then unloads the text encoder, freeing about 8.9 GB for training. **On the fly** keeps the encoder loaded and encodes captions batch by batch, as the upstream trainer does. Both give identical training results.

- **Default:** the training target's default (`defaults.advanced.iris.text_conditioning`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.text_conditioning`

## Keep last checkpoints

How many of the newest checkpoints to keep; older ones are deleted as new ones are saved. The Studio starts both Iris 3B and Iris 3B Depth at 2, which keeps the two newest. 0 keeps every checkpoint, and a full-model checkpoint is about 48 GB on Iris 3B.

- **Default:** the training target's default (`defaults.advanced.iris.keep_last_checkpoints`)
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.keep_last_checkpoints`

## Milestone optimizer steps

Optimizer steps (updates, not steps) whose checkpoints are always kept, whatever **Keep last checkpoints** says, entered as a comma-separated list such as 1000, 5000.

- **Default:** the training target's default (`defaults.advanced.iris.milestone_steps`)
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.milestone_steps`

## Data policy

When resuming, `exact` (the default) continues the dataset exactly where the checkpoint left off; `new_phase` keeps the model, optimizer, schedule and step count but starts the current dataset from its first epoch, as a new curriculum stage does. Shown only while resuming.

- **Default:** `exact`
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.resume_data_policy`

## Use this form's learning rate on resume

When resuming a run, uses the **Learning rate** in this form instead of the one stored in the checkpoint. It is off by default, so a resumed run keeps its original learning rate. Shown only when **Resume a previous run** names a run; on Iris 3B the label reads **Use this form's learning rate instead of the checkpoint's**.

- **Default:** off
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.override_lr_on_resume`

## Preview weights

Which weights render the preview images: `raw` (as last trained) or `ema` (the smoothed copy). **Trainer default** uses EMA for an Iris 3B full fine-tune with EMA on and raw weights for adapters and for Iris 3B Depth. `ema` needs the EMA turned on.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve / DepthTrainPlan::resolve: artifact and EMA selection`)
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.preview_weights`

## Preview negative prompt

A negative prompt for Iris 3B preview images: what the previews should steer away from. Empty by default.

- **Default:** the training target's default (`defaults.advanced.iris.preview_negative_prompt`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.preview_negative_prompt`

## Export weights

Chooses which weights the finished model is saved with: **Raw weights** (`raw`, the weights as last trained) or **EMA weights** (`ema`, the smoothed copy). Left at **Trainer default**, an Iris 3B full fine-tune with the EMA on exports EMA weights and an adapter exports raw weights, because an adapter's EMA trails far behind a typical run; Iris 3B Depth exports raw weights, as the paper evaluates them. `ema` needs **EMA of the trained weights** (**EMA** on Iris 3B Depth) turned on.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve / DepthTrainPlan::resolve: artifact and EMA selection`)
- **Targets:** 2 of 28: Iris 3B, Iris 3B Depth.
- **Setting key:** `training.advanced.iris.export_weights`

## Export precision

The number precision of the exported weights: `fp32` (full precision, the default) or `bf16`, which halves the file size at slightly lower precision. Iris 3B only.

- **Default:** the training target's default (`defaults.advanced.iris.export_dtype`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.export_dtype`

## Use Iris' seven built-in validation prompts

Renders the upstream Iris trainer's seven built-in validation prompts as previews instead of **Sample prompts**, which the Studio then disables. Previews still need a **Sample cadence** above 0.

- **Default:** the training target's default (`defaults.advanced.iris.upstream_validation_prompts`)
- **Choices:** `boolean or string list`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.upstream_validation_prompts`

## Training size

The height and width, in pixels, every Iris 3B Depth training example is cut to; the default 480 × 640 is the paper's native size. Each side must be a multiple of 16 between 64 and 2048, and the Studio sets **Resolution** to the larger side for you. Larger sizes need more memory: the run's memory requirement is looked up by batch size × height × width. It sits in the **Iris depth training** section next to **Start from**.

- **Default:** the training target's default (`defaults.advanced.iris.depth_size`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.depth_size`

## Resize

How an example whose size differs from **Training size** gets there before cropping. `cover` (the default) scales it until it covers the training size, smoothly for the photo and nearest-neighbour for the depth map and mask so their values stay exact; `none` never resamples and crops at native size, refusing any image smaller than the training size. The photo, depth map and mask are always transformed together.

- **Default:** the training target's default (`defaults.advanced.iris.resize`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.resize`

## Crop (Iris depth)

How the resized example is cut to **Training size**: `center` (the default) takes the middle, and `random` takes a random window each time, which adds variety. The photo, depth map and mask are cut together. It is in **Iris depth options** under **Paired transforms**.

- **Default:** the training target's default (`defaults.advanced.iris.crop`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.crop`

## Horizontal flip probability

The chance that an example is mirrored left to right each time it is used, together with its depth map and mask; the default 0.5 follows the paper. Set 0 to turn flipping off. Range 0 to 1.

- **Default:** the training target's default (`defaults.advanced.iris.hflip_prob`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.hflip_prob`

## Gradient loss weight

How much the loss also compares the edges of the predicted and true depth (how depth changes from one pixel to the next) on top of the per-pixel depth error. The default 5 is the paper's weight; 0 trains on the per-pixel error alone. Must be at least 0.

- **Default:** the training target's default (`defaults.advanced.iris.gradient_weight`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.gradient_weight`

## Low percentile

Each target depth map is normalized per image on a log scale: the depth at this percentile of its valid pixels becomes −1 and the depth at **High percentile** becomes +1. The default 2 (with 98) is the paper's. It must be between 0 and 100 and below **High percentile**.

- **Default:** the training target's default (`defaults.advanced.iris.low_percentile`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.low_percentile`

## High percentile

The partner of **Low percentile**: the depth at this percentile of an image's valid pixels becomes +1 in the normalized log-depth target. The default 98 is the paper's. It must be between 0 and 100 and above **Low percentile**.

- **Default:** the training target's default (`defaults.advanced.iris.high_percentile`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.high_percentile`

## Clip the target to the percentiles

Clamps the normalized target to the −1 to +1 range, so pixels nearer than the **Low percentile** depth or farther than the **High percentile** depth count as exactly at those limits. It is off by default because the paper's mapping does not clip.

- **Default:** the training target's default (`defaults.advanced.iris.clip_target`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.clip_target`

## Loss reduction

How the loss is averaged over a batch. `valid_pixels` (the default, the paper's formula read literally) averages over every valid pixel in the batch, so images with more valid pixels count more; `per_image` averages each image first, then averages the images. The two differ only when **Batch size** is above 1.

- **Default:** the training target's default (`defaults.advanced.iris.loss_reduction`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.loss_reduction`

## Invalid examples

What an item that cannot be normalized does. An item is invalid when it has fewer than **Minimum valid pixels** valid depth pixels or its depth is flat (for example a constant plane). `reject` (the default) refuses to start the run and names the first invalid item; `skip` drops invalid items with a warning. The control sits in the **Iris depth training** section, and **Check dataset** shows which items are invalid before you train.

- **Default:** the training target's default (`defaults.advanced.iris.invalid_examples`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.invalid_examples`

## Minimum valid pixels

The fewest valid depth pixels (pixels the mask allows that have a usable depth value) an item needs to count as valid; items below it are handled by **Invalid examples**. Whole number of at least 2, since two values are needed to normalize depth.

- **Default:** the training target's default (`defaults.advanced.iris.min_valid_pixels`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.min_valid_pixels`

## Depth head init

How the new depth head (the 1×1 layer that turns the backbone's output into a single depth channel) starts when **Start from** is **Generation backbone (paper start)**. `torch_default` (the default) uses PyTorch's standard random initialization; `channel_mean` starts depth as the average of the backbone's output channels. Hidden for the depth export start, which already has a trained head.

- **Default:** chosen by the model runtime (`gen_core_iris::train::depth::DepthTrainPlan::resolve`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.reducer_init`

## Preview items

For Iris 3B Depth, how many dataset images the run predicts depth for at each preview; previews show depth predictions, not prompts. The default is 4, capped by the dataset size.

- **Default:** the training target's default (`defaults.advanced.iris.preview_items`)
- **Targets:** 1 of 28: Iris 3B Depth.
- **Setting key:** `training.advanced.iris.preview_items`

## Curriculum stage

Names the curriculum stage this run is, such as the official `stage1_256`, `stage2_512`, `stage3_1024` or `sft_1024`, or your own name (up to 64 letters, digits, `_`, `-` or `.`). The name is recorded on the checkpoints and the run; when resuming, the checkpoint must come from this same stage or, with **Data policy** `new_phase`, from its **Parent stage**. Choosing a stage in **Official stage preset** loads that stage's settings. It is in the **Curriculum, alignment and ranks** disclosure.

- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.stage`

## Parent stage

The stage this run continues from. For an official stage it must be that stage's official parent (for example `stage2_512` continues `stage1_256`), and left empty it defaults to that parent; it must differ from **Curriculum stage**. Shown only when **Curriculum stage** is set; it is what lets a resume with **Data policy** `new_phase` start from the parent stage's checkpoint.

- **Default:** inherits the `gen_core_iris::train::upstream::stage_preset(stage).parent`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.parent_stage`

## Run name

A name recorded in the run's state and metrics files, up to 200 characters, to help you tell runs apart. It does not change training.

- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.run_name`

## Shape policy

Decides the shape each image trains at. `fixed` (the default) resizes every image to a **Resolution** square and center-crops it; `bucket` snaps each image to the closest aspect ratio in **Aspect buckets**; `area` keeps each image's own aspect ratio at about the pixel count of a **Resolution** square, rounded to **Shape alignment** and limited by **Max aspect ratio**.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: fixed or translated stage shape`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.shape_policy`

## Aspect buckets

The table of 21 shapes the `bucket` **Shape policy** snaps images to. `shared21-512` (the default) runs from 256×1024 to 1024×256 pixels (height × width) and includes 512×512; `shared21-1024` doubles every shape. These sizes take the place of **Resolution**. Shown only when **Shape policy** is `bucket`.

- **Default:** `shared21-512`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.aspect_ratio_bucket`

## Shape alignment

Under the `area` **Shape policy**, both sides of each training shape are rounded to a multiple of this many pixels. The trainer needs it to be a multiple of the 16-pixel patch size. Shown only when **Shape policy** is `area`.

- **Default:** `32`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.shape_align`

## Max aspect ratio

Under the `area` **Shape policy**, limits how stretched a training shape may be: the long side is at most this many times the short side, so very tall or wide images are clamped. Must be at least 1. Shown only when **Shape policy** is `area`.

- **Default:** `4`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.shape_max_ratio`

## RoPE law

Chooses the RoPE law (rotary position encoding: how the model tells where each patch sits in the image) the run trains and exports with, `square` or `isotropic`. Empty uses the backbone's own law; the official first stage (`stage1_256`) trains `square`.

- **Default:** chosen by the model runtime (`gen_core_iris::IrisTrainPlan::resolve: model rope configuration`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.rope_aspect`

## Activation checkpointing

Saves memory by recomputing parts of the model during the backward pass instead of storing them; the training result is the same, but each step does more work. `none` stores everything, `full` and `selective_op` recompute every block (on these trainers `selective_op` behaves like `full`), and `selective_layer` recomputes every Nth block, set by **Checkpoint every Nth block**. On a full fine-tune, `full` and `selective_op` let the run use the lower memory requirement SceneWorks measured with checkpointing. Empty follows the shared **Gradient checkpointing** switch, which Iris 3B keeps off.

- **Default:** inherits the training.advanced.gradientCheckpointing: full when true, none when false
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.activation_checkpointing`

## Checkpoint every Nth block

With **Activation checkpointing** `selective_layer`, recomputes one block in every N (blocks 0, N, 2N and so on, counted separately for the main blocks and the pixel blocks). Smaller values save more memory and cost more time. Shown only for `selective_layer`.

- **Default:** `2`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.ac_selective_every`

## Expected global batch

An optional safety check: the run is refused unless **Batch size** × **Ranks** × **Gradient accumulation** equals this number, so a changed rank count or accumulation cannot silently change the batch. The disclosure shows the current global batch on its **Global batch** line. Leave it empty to skip the check.

- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.expected_global_batch`

## Scale warmup by rank count

On a run with several ranks, keeps **LR warmup steps** and the cosine learning-rate schedule measured in optimizer steps, as on a single rank. Turned off, the schedule advances once per rank on every step, so warmup and the cosine decay finish that many times sooner. It has no effect with one rank; on by default.

- **Default:** on
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.scale_warmup_by_world`

## Resume optimizer state

When resuming, `full` (the default) restores the whole optimizer state; `core` restores it for the model itself but starts extra training-only parts, such as the REPA projector, fresh. Shown only when **Resume a previous run** names a run; the `fsdp2` **Strategy** requires `full`.

- **Default:** `full`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.resume_optimizer`

## Save every N epochs

Also saves a checkpoint after every N full passes over the dataset, and after the last epoch when **Epochs** is set. 0 (the default) turns epoch saves off; **Checkpoint cadence** still applies.

- **Default:** `0`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.save_every_epochs`

## Log every (optimizer steps)

How often, in optimizer steps, the run writes its average loss, gradient size and learning rate to its metrics file and log. The default is 20.

- **Default:** `20`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.log_every`

## Log per-block gradient norms

Also logs the gradient size of each block of the model before clipping. Off by default. It requires the `ddp` **Strategy**: a run with `fsdp2` is refused while it is on, because each rank holds only part of each gradient.

- **Default:** off
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.log_block_grad_norms`

## Validate every (optimizer steps)

How often, in optimizer steps, the run measures its loss on the dataset items marked as holdout, which it never trains on. The measurement uses a fixed set of noise levels, so results are comparable across steps and runs. 0 (the default) turns it off.

- **Default:** `0`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.val_every_steps`

## Holdout samples per validation

How many holdout items each validation measures, taken from the start of the holdout set (8192 by default); 0 measures all of them. Shown only when **Validate every (optimizer steps)** is above 0.

- **Default:** `8192`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.val_samples`

## Also preview at step 1

Also renders previews after the first optimizer step, as the upstream trainer does, so you have an early baseline to compare against.

- **Default:** off
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.preview_at_step_one`

## Preview solver order

The order of the solver that renders Iris 3B previews (the upstream trainer's `sample.order`). The default is 2; it must be at least 1.

- **Default:** `2`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.preview_order`

## Pixel (L2) loss weight

How strongly the restorer is pushed to match the clean image pixel by pixel (the mean squared difference of every color value). The run adds this term to the **LPIPS loss weight** and **GAN loss weight** terms, so the three weights set the balance between exact color fidelity, perceived detail and realistic texture. Must be 0 or more.

- **Default:** the training target's default (`defaults.advanced.iris_restore.loss_l2`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.loss_l2`

## LPIPS loss weight

How strongly the restorer is pushed to look like the clean image to a person. LPIPS (learned perceptual image patch similarity) compares the two images through the features of a frozen VGG16 image network, so it scores texture and detail differences rather than exact pixel values. Raise it to favor perceived detail over exact colors; at 0 the run skips this term.

- **Default:** the training target's default (`defaults.advanced.iris_restore.loss_lpips`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.loss_lpips`

## GAN loss weight

How strongly the restorer is rewarded for fooling the critic, a second network that learns to tell restored images from real clean ones (a GAN, generative adversarial network). This term pushes outputs toward realistic texture. At 0 the restorer ignores the critic's score.

- **Default:** the training target's default (`defaults.advanced.iris_restore.loss_gan`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.loss_gan`

## GAN real label

The score the critic is taught to give real clean images, and the score the restorer aims for; restored images are taught as 0. A value below 1 (label smoothing) keeps the critic from becoming overconfident. Must be between 0 and 1; it sits in the **Loss (pixel + LPIPS + GAN)** group.

- **Default:** the training target's default (`defaults.advanced.iris_restore.gan_real_label`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.gan_real_label`

## Critic learning rate

How fast the critic learns. The critic is a frozen OpenCLIP ConvNeXt-XXL image network with a small trainable head; only the head is trained, with its own AdamW optimizer. Leave it blank to use the run's **Learning rate**; must be 0 or more.

- **Default:** inherits the training.config.learningRate
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.lr_critic`

## Betas (restoration)

The two AdamW momentum settings for the restorer, entered as **Betas 1** and **Betas 2**: the first sets how much each update follows the average direction of recent steps, the second how long the optimizer remembers the typical size of past gradients. Both must be at least 0 and below 1. **Critic betas** copies these values when left blank.

- **Default:** the training target's default (`defaults.advanced.iris_restore.betas`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.betas`

## Critic betas

The two AdamW momentum settings for the critic's optimizer, in the same form as **Betas (restoration)**. Leave both fields blank to use the restorer's betas; both values must be at least 0 and below 1.

- **Default:** inherits the `training.advanced.iris_restore.betas`
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_betas`

## Critic weight decay

How strongly the critic's trainable weights are pulled toward zero at each step, which keeps them from growing too large. Leave it blank to use the run's **Weight decay**; must be 0 or more.

- **Default:** inherits the training.advanced.weightDecay
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_weight_decay`

## Gradient clip (restoration)

Caps the overall size of the restorer's update signal (the gradient norm) at each step, so one unusual batch cannot cause a sudden large change. Lower values make training more cautious. Must be greater than 0.

- **Default:** the training target's default (`defaults.advanced.iris_restore.gradient_clip`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.gradient_clip`

## Critic gradient clip

The same cap as **Gradient clip (restoration)**, applied to the critic's updates. Each network is clipped separately. Must be greater than 0.

- **Default:** the training target's default (`defaults.advanced.iris_restore.critic_gradient_clip`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_gradient_clip`

## EMA (restoration)

Keeps an EMA (exponential moving average): a slowly updated running average of the restorer's weights, refreshed after every restorer update, which is usually steadier than the latest weights. On by default, and the finished model uses the EMA weights unless you change **Export weights**. Turning it off hides **EMA decay** and makes `ema` unavailable for **Export weights** and **Preview weights**.

- **Default:** the training target's default (`defaults.advanced.iris_restore.ema_enabled`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.ema_enabled`

## EMA decay (restoration)

How slowly the EMA follows training: values closer to 1 average over a longer stretch of recent steps, so the EMA is smoother but reflects new learning later. Must be between 0 and 1. Shown only when **EMA** is checked.

- **Default:** the training target's default (`defaults.advanced.iris_restore.ema_decay`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.ema_decay`

## Crop (restoration)

How each image becomes the square training patch of **Resolution** size. `random` (the paper's recipe) resizes the short side to a random size from **Resolution** up to about 1.43 times it, then cuts a square at a random spot; `center` resizes the short side to **Resolution** and takes the middle square; `none` uses images as they are and refuses the run unless every image is exactly **Resolution** by **Resolution**. For aligned degraded/clean pairs, `random` takes a matching window at a random spot and the other two take the middle.

- **Default:** the training target's default (`defaults.advanced.iris_restore.crop`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.crop`

## Synthetic degradation overrides

A JSON object that changes how an Iris 3B Restoration run damages clean images to make its training inputs; it applies only to datasets of clean images, and a dataset of aligned degraded/clean pairs accepts only `use_hflip`. The damage runs in two stages. Each stage blurs (`kernel_list`, `kernel_prob`, `sinc_prob`, `blur_sigma`, `betag_range`, `betap_range`; the second stage's keys end in `2` and its blur runs with `second_blur_prob`), resizes (`resize_prob` as up/down/keep odds, `resize_range`), adds Gaussian or Poisson noise (`gaussian_noise_prob`, `noise_range`, `poisson_scale_range`, `gray_noise_prob`) and compresses as JPEG (`jpeg_range`, quality 1 to 100). The image is shrunk overall by `stage2_scale`, may get a final ringing sinc filter (`final_sinc_prob`), and is scaled back up; `resize_back` must stay `true`. `use_hflip` adds left-right flips, `use_rot` adds top-bottom flips and transposes, and `use_sharpener` sharpens the clean target the restorer learns to produce.

- **Default:** chosen by the model runtime (`gen_core_iris::degradation::DegradationConfig::default`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.degradation`

## Critic precision

The number format the critic's large frozen image network runs in. `bf16` (the recipe) stores each value in half the bytes of `fp32`, so it uses less memory; choose `fp32` only if you want full precision and have the memory for it.

- **Default:** the training target's default (`defaults.advanced.iris_restore.critic_dtype`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.critic_dtype`

## Start from (restoration)

Which weights the restorer starts from. `export` continues fine-tuning the installed Iris 3B Restoration model; `parent` starts from the Iris 3B generation backbone (the paper's "parent checkpoint") and needs the Iris 3B model installed. This control sits in the main **Iris restoration training** panel, outside the options disclosure.

- **Default:** the training target's default (`defaults.advanced.iris_restore.init`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.init`

## Epochs (restoration)

An optional cap on how many full passes the run makes over your dataset. The run stops at whichever comes first, **Steps** or this many passes; leave it blank to let **Steps** alone decide. Must be a whole number of at least 1.

- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.num_epochs`

## NaN-loss tolerance (restoration)

How many steps with a broken loss (NaN or infinite) an Iris 3B Restoration run skips before it stops with an error. The count covers the whole run and carries over a resume.

- **Default:** the training target's default (`defaults.advanced.iris_restore.nan_loss_tolerance`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.nan_loss_tolerance`

## Keep last checkpoints (restoration)

How many of the newest restoration checkpoints to keep; older ones are deleted as new ones are saved. The Studio starts it at 2, which keeps the two newest; 0 keeps every checkpoint.

- **Default:** the training target's default (`defaults.advanced.iris_restore.keep_last_checkpoints`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.keep_last_checkpoints`

## Milestone steps (restoration)

Steps whose restoration checkpoints are always kept, whatever **Keep last checkpoints (restoration)** says, as a list of whole numbers.

- **Default:** the training target's default (`defaults.advanced.iris_restore.milestone_steps`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.milestone_steps`

## Resume data policy (restoration)

When resuming a restoration run, `exact` continues the dataset exactly where the checkpoint left off; `new_phase` keeps the model, optimizer, schedule and step count but starts the dataset from its first epoch. Shown only while resuming.

- **Default:** `exact`
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.resume_data_policy`

## Export weights (restoration)

Which copy of the weights goes into the finished restoration model: `ema` (the smoothed running average, the default when **EMA** is on) or `raw` (the weights from the last training step). With **EMA** off, `ema` is unavailable and the export uses `raw`. The export is always a complete restoration model; a LoRA or LoKr run is merged into it.

- **Default:** chosen by the model runtime (`gen_core_iris::restoration_train::RestoreTrainPlan::resolve.export_weights`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.export_weights`

## Export precision (restoration)

The number format of the saved model file. `fp32` matches the released Iris export; `bf16` stores each weight in half the bytes, so the file is about half the size at lower precision.

- **Default:** the training target's default (`defaults.advanced.iris_restore.export_dtype`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.export_dtype`

## Preview weights (restoration)

Which restorer weights render the preview images: `ema` (the smoothed copy, the default when **EMA** is on) or `raw` (as last trained). `ema` needs the EMA turned on.

- **Default:** chosen by the model runtime (`gen_core_iris::restoration_train::RestoreTrainPlan::resolve.preview_weights`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.preview_weights`

## Adapter init

How a new LoRA adapter (a small add-on trained instead of the full weights, then merged into the export) gets its starting values. `gaussian` (HYPIR's choice) draws the adapter's first matrix from a normal distribution with spread 1/rank; `kaiming` uses the standard uniform draw; either way the adapter starts with no effect on the model. Shown only when **Network type** is `lora`; a `lokr` adapter does not use it, so the run refuses it there.

- **Default:** chosen by the model runtime (`gen_core_iris::restoration_train::RestoreTrainPlan::resolve.lora_init`)
- **Targets:** 1 of 28: Iris 3B Restoration.
- **Setting key:** `training.advanced.iris_restore.lora_init`

## Tracking project

A project name recorded with the run's state and metrics, up to 200 characters, for grouping runs. It does not change training.

- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.tracking.project`

## Tracking tags

Labels recorded with the run's state and metrics, for grouping and finding runs. They do not change training.

- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.tracking.tags`

## REPA weight

Turns on REPA (representation alignment: an extra loss that nudges the model's internal features toward those of a frozen DINOv2 image model, the teacher) and sets its strength; 0, the default, turns it off. The total loss is the normal loss plus this weight times the alignment loss. REPA needs **Iris REPA Teacher — DINOv2-B/14** installed from the Model Manager and adds a declared 4 GiB to the run's memory requirement; the other REPA fields appear only when the weight is above 0.

- **Default:** `0`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.weight`

## REPA variant

`repa` (the default) maps the model's features onto the teacher's with a small 3-layer network; `irepa` uses a 3×3 convolution over the image grid and first normalizes the teacher's features across the image, tuned by **iREPA spatial-norm gamma**. Shown only when **REPA weight** is above 0.

- **Default:** `repa`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.variant`

## iREPA spatial-norm gamma

For the `irepa` **REPA variant**, how much of each image's average teacher feature is subtracted before normalizing: 1 (the default) removes it fully and 0 keeps it. Shown only when **REPA weight** is above 0 and **REPA variant** is `irepa`.

- **Default:** `1`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.spatial_norm_gamma`

## Projector width

The width of the hidden layers in the `repa` variant's 3-layer projector, the small trainable network that maps the model's features onto the teacher's; larger widths add trainable parameters. The `irepa` variant's projector has no hidden layer, so this setting does not change it. Shown only when **REPA weight** is above 0.

- **Default:** `2048`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.proj_hidden_dim`

## Teacher image size

The square size, in pixels, the teacher sees each image at; the teacher works in 14-pixel patches, so the default 224 gives it a 16 × 16 grid. At least 14. Ignored when **Teacher sees the student's resolution** is on.

- **Default:** `224`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.teacher_image_size`

## Teacher sees the student's resolution

Gives the teacher the same patch grid as the model being trained, instead of the fixed **Teacher image size**, so the two feature maps line up one to one. Off by default; when the grids differ, the two feature maps are resized to the smaller grid before they are compared.

- **Default:** off
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.teacher_match_student`

## Aligned block

Which transformer block of the model, counted from 1, has its output aligned with the teacher. Empty uses the backbone's own setting; it must be within the model's number of blocks. Shown only when **REPA weight** is above 0.

- **Default:** chosen by the model runtime (`gen_core_iris::train::repa::RepaPlan::parse: default layer`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.repa.layer`

## Lazy sync (non-finite guard on the clipped norm)

The trainer skips any step whose values turn NaN or infinite. Off (the default), it checks the loss for this; on, it checks the clipped gradient norm instead, which upstream requires for runs that span several machines.

- **Default:** off
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.perf.lazy_sync`

## Strategy

How a multi-rank Iris 3B run shares the work (a rank is one training process, usually on its own GPU). `ddp` (the default) gives every rank a full copy of the model and averages their gradients; `fsdp2` (fully sharded data parallel) splits the weights, gradients, optimizer state and EMA across ranks to save memory per device and gathers the weights when needed. Both take the same training step; `fsdp2` unlocks **Sharding** and the related controls.

- **Default:** `ddp`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.strategy`

## Sharding

With `fsdp2`, what is split across ranks: `full` (the default) splits weights, gradients and optimizer state; `grad_op` splits gradients and optimizer state but keeps the weights whole; `hybrid` and `hybrid_grad_op` do the same inside groups of ranks and keep a copy in each group, sized by **Ranks per sharded copy** and **Replicated copies**. Shown only when **Strategy** is `fsdp2`.

- **Default:** `full`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.sharding`

## Gathered parameter precision

With `fsdp2`, the precision the split weights are gathered in for the forward pass: `bf16` (the default), `fp16` or `fp32`. Shown only when **Strategy** is `fsdp2`.

- **Default:** `bf16`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.param_dtype`

## Reduction precision

The precision used when gradients are averaged across ranks: `fp32` (the default) or `bf16`, which rounds the gradients to bfloat16 while they are combined. It applies to both strategies and has no effect with one rank.

- **Default:** `fp32`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.reduce_dtype`

## Reshard after forward

With `fsdp2`, frees the gathered weights after each forward pass and gathers them again for every micro-batch (on, the default), which saves memory; off, the weights stay gathered for the whole accumulation window, using more memory but less communication. Shown only when **Strategy** is `fsdp2`.

- **Default:** on
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.reshard_after_forward`

## Checkpoint writing

How a multi-rank run writes checkpoints: `rank0` writes one combined checkpoint from the first rank, `dcp` has every rank write its own piece (only with **Strategy** `fsdp2`), and `auto` (the default) picks `rank0` on a single machine.

- **Default:** `auto`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.checkpoint_io`

## Ranks

The number of training processes (ranks) the run uses, usually one per GPU; empty means 1 and the most is 16. Each rank trains on its own share of the data, so the global batch is **Batch size** × ranks × **Gradient accumulation**. More ranks than the worker has GPUs need **Share one device between ranks**.

- **Default:** chosen by the model runtime (`gen_core_iris::train::dist::parse_dist`)
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.world_size`

## Share one device between ranks

Lets several ranks run on the same GPU when the worker has fewer GPUs than **Ranks**: the training is the same, but the ranks share that GPU's memory and compute, so the run's memory requirement grows with the ranks on each device. Off by default, in which case such a run is refused.

- **Default:** off
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.share_device`

## Rank timeout (s)

How long, in seconds, a rank waits for the others during training before the run fails with a lost-rank error instead of hanging. The default 5400 matches upstream's process-group timeout. At least 1.

- **Default:** `5400`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.timeout_secs`

## Rank start-up timeout (s)

How long, in seconds, the ranks wait for each other to start and connect when the run launches, so a rank that never starts is reported sooner than **Rank timeout (s)** would. It is never longer than **Rank timeout (s)**. At least 1.

- **Default:** `600`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.rendezvous_timeout_secs`

## Cancel grace (s)

After you cancel the run, how long, in seconds, a rank keeps waiting for the other ranks to reach the shared stop at their next step; past it the wait ends and the run stops as canceled. At least 1.

- **Default:** `120`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.world.cancel_grace_secs`

## Ranks per sharded copy

With `hybrid` or `hybrid_grad_op` **Sharding**, how many ranks share one split copy of the model; required there. **Replicated copies** × this value must equal **Ranks**. Shown only when **Strategy** is `fsdp2` and **Sharding** is a hybrid mode.

- **Default:** `0`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.mesh.dp_shard`

## Replicated copies

With hybrid **Sharding**, how many copies of the model the ranks form; 0 (the default) works it out as **Ranks** ÷ **Ranks per sharded copy**. The two values must multiply to **Ranks**. Shown only when **Strategy** is `fsdp2` and **Sharding** is a hybrid mode.

- **Default:** `0`
- **Targets:** 1 of 28: Iris 3B.
- **Setting key:** `training.advanced.iris.dist.mesh.dp_replicate`
