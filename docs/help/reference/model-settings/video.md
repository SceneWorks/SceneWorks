---
id: video-model-settings
title: Video Studio model settings
kind: reference
summary: What each Video Studio setting does, its range and default, and which models offer it.
keywords: [video settings, sampling, steps, guidance, duration, frames]
related: [video-studio]
appliesTo: []
order: 140
---

This reference explains the settings Video Studio shows in its settings tabs, the **Upscale video** panel and the model-specific editors. Most of them appear only for some models, so each section lists the models that offer it, the default, and the allowed range or choices where the model's option schema states them. For the page itself, see [Video Studio](help:video-studio). Leaving a field blank uses the selected model's own default, which the field shows as its placeholder.

## Model & output

### Resolution

The clip's width and height. The menu lists only the sizes the selected model renders, so it changes when you switch models; the default is the model's own default size. Larger sizes take longer and need more memory. In the Simple UI the **Size & aspect** sheet sets it.

- **Default:** the selected model's default (`defaults.resolution`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.resolution`

### Enhance prompt

Shown as **Enhance prompt before generation**: rewrites your prompt with a language model before the video model reads it. On LTX-2.5 (Mac only) it uses LTX-2.5's separately downloaded stock enhancer; on other models it uses the encoder chosen in **Text encoder model**, so it appears only when this machine has a fitting encoder installed. It is off by default.

- **Default:** off
- **Models:** LTX-2.5 on a Mac, through its separately downloaded stock enhancer, and any other video model once SceneWorks finds an installed text encoder that fits it.
- **Setting key:** `advanced.enhancePrompt`

### Flash attention

Uses FlashAttention-2 for the model's attention on NVIDIA (CUDA) machines, which is faster and uses less graphics memory. It is on by default, and parts of the model that cannot use it fall back to the standard path on their own. Mac (MLX) runs do not use it, so the switch is hidden there; turn it off only to troubleshoot a render.

- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.flashAttn`

### Lossy attention

An experimental speed option for NVIDIA (CUDA) machines that replaces exact attention with an approximate kernel for this job, so the clip differs from a normal render. **INT8 QK attention** is the recommended kernel and gives nearly identical output; **Sol-Attn sparse attention** skips work and visibly changes the result. It is off by default; leave it off when you need exact, repeatable results.

- **Models:** 11 of 13, all except Krea Realtime 14B, LTX-2.3 10Eros.
- **Setting key:** `advanced.lossyAttention`

### Quant tier

Chooses which installed precision of the model renders the clip. It appears on Mac, and on NVIDIA machines for models that ship separate tiers there, when the model has more than one tier. Higher precision uses more memory, and switching to a heavy tier reloads it before the next run; the studio notes that the higher tiers may run out of memory on long or high-resolution clips. Tiers you have not downloaded are shown but disabled; install them from [Models](help:models).

- **Default:** chosen by the model runtime (available checkpoint tiers)
- **Models:** 10 of 13, all except LTX-2.3 10Eros, Stable Video Diffusion, Wan2.2 VACE-Fun (A14B).
- **Setting key:** `advanced.quantTier`

### Text encoder model

Chooses the text encoder model that rewrites your prompt when **Enhance prompt before generation** is on; the field stays disabled until you turn that on. Whether it appears depends on this machine: SceneWorks lists only complete encoders already staged for this worker that fit the selected model, and LTX-2.5 never shows it. If a recipe names an encoder that is not staged, a warning asks you to choose the shipped default or stage that encoder first.

- **Default:** chosen by the model runtime (bundled text encoder)
- **Models:** depends on this machine: the field appears when SceneWorks finds an installed text encoder that fits the selected model.
- **Setting key:** `advanced.textEncoderModel`

### Model

The video model that renders the clip. The list shows the installed models that support the current mode, and the other settings change with the model you pick. Any attribution the model's licence requires shows under the picker. When a recipe was made with a model that is no longer installed, its settings are restored and the studio asks you to pick a model.

- **Default:** LTX-2.3 (`ltx_2_3`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `video.model`

### Frames

The clip's frame rate, in frames per second. The menu lists only the rates the selected model supports, often a single rate (16 fps for the Wan2.2 14B models, 24 fps for MiniMax-H3); the default is the model's own rate. Stable Video Diffusion makes a fixed number of frames, so for it the rate sets playback speed.

- **Default:** the selected model's default (`defaults.fps`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `video.fps`

## Sampling

### Sampler

The method the engine uses to step from noise to the clip. **Model default** uses the engine's own sampler; the other choices are the ones the model's catalog entry lists. If the engine that runs the job does not support the chosen sampler, it uses its default instead.

- **Default:** the selected model's default (`defaults.sampler`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.sampler`

### Scheduler

How the engine spaces its steps along the noise schedule. **Model default** uses the engine's own schedule; the other choices depend on the model. As with **Sampler**, a scheduler the engine does not support falls back to its default.

- **Default:** the selected model's default (`defaults.scheduler`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.scheduler`

### Schedule shift

Shifts the timesteps of the model's flow-matching noise schedule. Leave it blank for the model's default, which the field shows. Models without a native shift (Krea Realtime 14B, LTX-2.5 and Stable Video Diffusion) show the field disabled. Change it only when a model's prompt guide recommends a value.

- **Default:** the selected model's default (`defaults.schedulerShift`)
- **Range:** 0 or more
- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.schedulerShift`

### Steps

How many denoising steps the model takes. More steps can add detail but take longer; leave it blank for the model's default, shown as the placeholder. Distilled models run a fixed schedule and lock the field: LTX-2.3 always runs 8 steps, and LTX-2.5 runs 8 with the Distilled transformer or 30 with Dev. **Lightning** sets 4 steps while it is on, and a MiniMax-H3 **Turbo** adapter supplies its own count, which you can still change. Bernini runs 40 steps when the field is blank.

- **Default:** the selected model's default (`defaults.steps`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.steps`

### Guidance

How strongly the clip follows your prompt (classifier-free guidance). Higher values follow the prompt more closely but can look harsh; leave it blank for the model's default, shown as the placeholder. With **Lightning** on, it defaults to 1 (guidance off). Models with fixed guidance hide the field, including LTX-2.3 and LTX-2.3 10Eros, whose distilled engines have guidance built in. Bernini uses 4.0 when the field is blank.

- **Default:** the selected model's default (`defaults.guidanceScale`)
- **Models:** 6 of 13: Bernini, SCAIL-2, Wan2.2, Wan2.2 14B (I2V), Wan2.2 14B (T2V), Wan2.2 VACE-Fun (A14B).
- **Setting key:** `advanced.guidanceScale`

### Diffusion step caching

Optional TeaCache / First-Block Cache acceleration for supported multi-step diffusion transformers. Off by default; skips transformer block evaluations on low-change denoising steps for faster renders with slight output differences.

- **Models:** 7 of 13, all except Bernini, Krea Realtime 14B, MiniMax-H3, MiniMax-H3 References, SCAIL-2, Stable Video Diffusion.
- **Setting key:** `advanced.stepCache`

### Transformer

Chooses the LTX-2.5 transformer, and appears when LTX-2.5 is selected. **Distilled (default, 8 steps)** is the fast default. **Dev (guided, 30 steps)** runs the guided 30-step transformer followed by the bundled distilled refinement pass, so it is slower; it is also the only LTX-2.5 choice that shows **Negative prompt**.

- **Default:** `distilled`
- **Choices:** `distilled`, `dev`
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.transformerVariant`

### VAE decoder

Chooses how LTX-2.5 turns the finished render into frames, and appears when LTX-2.5 is selected. **Conv VAE (default, faster)** is the standard decoder. **DiffVAE (higher fidelity, slower)** runs a separate diffusion decode for finer faces, textures and on-screen detail.

- **Default:** `conv`
- **Choices:** `conv`, `diffusion`
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.vaeDecoder`

### Choose duration from the prompt

Lets LTX-2.5 choose the clip length from your prompt with its optional duration predictor, between the minimum and maximum below. It appears when LTX-2.5 is selected and is off by default. Choosing a **Duration** under **Model & output** turns it off and sends that length instead.

- **Default:** off
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.autoDuration`

### Auto duration minimum (seconds)

The shortest clip, in whole seconds, that **Choose duration from the prompt** may pick: 4 to 15, default 4. Raising it above the maximum raises the maximum too. The field is disabled while that option is off.

- **Range:** 4 to 15, in steps of 1
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.autoDurationMinSeconds`

### Auto duration maximum (seconds)

The longest clip, in whole seconds, that **Choose duration from the prompt** may pick: 4 to 15, default 15. Lowering it below the minimum lowers the minimum too. The field is disabled while that option is off.

- **Range:** 4 to 15, in steps of 1
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.autoDurationMaxSeconds`

### Temporal upsampling

Multiplies the number of frames in an LTX-2.5 clip with temporal upsampling, and appears when LTX-2.5 is selected. **1 round (2× frames)** doubles the frame count and **2 rounds (4× frames)** quadruples it. **Off (default)** leaves the clip as rendered.

- **Default:** `0`
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.temporalUpsampleRounds`

### Lightning (fast 4-step)

Runs the Wan2.2 14B models with their Lightning distillation: 4 steps with guidance off, which is much faster at a small cost in quality. It is on by default. While it is on, **Steps** is locked to 4 and **Guidance** defaults to 1; turn it off for the full multi-step render with guidance.

- **Default:** the selected model's default (`video.supportsLightning`)
- **Models:** 2 of 13: Wan2.2 14B (I2V), Wan2.2 14B (T2V).
- **Setting key:** `advanced.lightning`

### Clip strength

How closely the new footage holds to your source clip. In **Extend** and in **Bridge**, where it reads **Left clip strength**, 1 (the default) keeps the source frames fixed and lower values let the model change them. In **Video → Video** with Krea Realtime 14B it works the other way round: lower values keep more of the source. MiniMax-H3 does not show it.

- **Default:** `1`
- **Range:** 0 to 1, in steps of 0.05
- **Models:** 6 of 13: Krea Realtime 14B, LTX-2.3, LTX-2.3 10Eros, LTX-2.5, Wan2.2, Wan2.2 14B (I2V).
- **Setting key:** `advanced.videoConditioningStrength`

### Right clip strength

The same setting for the **Right clip** in **Bridge** mode. At 1 (the default) the right clip's frames stay fixed; lower values let the model change them.

- **Default:** `1`
- **Range:** 0 to 1, in steps of 0.05
- **Models:** 5 of 13: LTX-2.3, LTX-2.3 10Eros, LTX-2.5, Wan2.2, Wan2.2 14B (I2V).
- **Setting key:** `advanced.bridgeRightVideoConditioningStrength`

### Veda sparse attention

Speeds up MiniMax-H3 by letting each attention step look at only part of the clip, chosen by a trained predictor. It is off by default and changes the result. When it is on, **Generated sparsity** and **Reference sparsity** set how much to skip for the new frames and for the reference material: a percentage below 100 (default 90%, which keeps about a tenth), or a whole number of key tiles to keep; 0% keeps everything. **Full-attention layers** (0 to 49) and **Full-attention steps** list zero-based layers and steps that use full attention instead, as numbers or ranges such as `0, 2-4`.

- **Models:** 2 of 13: MiniMax-H3, MiniMax-H3 References.
- **Setting key:** `advanced.veda`

### Negative prompt

Describes what to keep out of the clip, such as blur or distorted hands. Models that do not use one hide the field, including LTX-2.3 and LTX-2.3 10Eros, and LTX-2.5 shows it only with the **Dev** transformer.

- **Default:** empty
- **Models:** 7 of 13, all except Krea Realtime 14B, LTX-2.3, LTX-2.3 10Eros, MiniMax-H3, MiniMax-H3 References, Stable Video Diffusion.
- **Setting key:** `video.negativePrompt`

### Quality

A step-count preset for Stable Video Diffusion, shown as **Draft**, **Balanced** (the default) and **Final**, which run 15, 25 and 30 steps. A value in **Steps** overrides it. No other model reads it.

- **Default:** `balanced`
- **Models:** 1 of 13: Stable Video Diffusion.
- **Setting key:** `video.quality`

### Seed

The starting value for the model's random noise. Leave it empty for a random seed each run; enter the seed of a clip you liked, with the same model and settings, to make it again or to compare one change at a time.

- **Models:** all 13 Video Studio models.
- **Setting key:** `video.seed`

## Simple UI settings

### Duration

The clip length. The menu lists only the lengths the selected model renders, each with its frame count; the default is the model's own default length. Some models use a fixed spacing of frame counts: MiniMax-H3 renders 5.17 to 20.04 seconds in steps of 17 frames. The tip beside the label gives the model's advice on length. In the Simple UI it is the row of duration choices.

- **Default:** the selected model's default (`defaults.duration`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `video.duration`

## Upscale

### Softness

Shown in **Upscale video**, which uses SeedVR2. At 0 (the default) the upscale stays faithful to the source clip; raising it toward 1 softens the input first so SeedVR2 restores more fine detail itself, which helps soft or low-quality footage.

- **Default:** `0`
- **Range:** 0 to 1, in steps of 0.05
- **Models:** all 13 Video Studio models.
- **Setting key:** `videoUpscale.softness`

## Model-specific editors

### Appearance

Adds photographic recipes to your prompt without writing them yourself: pick a **Camera**, **Film**, one or more **Looks**, and **Lighting** in the **Style & look** tab. SceneWorks adds the matching wording (and negative wording where the model uses it), and the preview shows the **Prompt sent**. Nothing is selected by default, and models that take no prompt, such as Stable Video Diffusion, do not show it.

- **Models:** 12 of 13, all except Stable Video Diffusion.
- **Setting key:** `advanced.appearance`

### Person track id

In **Replace person** mode, the saved track of the person to replace, picked from the **Person track** list after you analyze the source clip and save a track. A replace run needs one.

- **Models:** 6 of 13: LTX-2.3, LTX-2.3 10Eros, LTX-2.5, SCAIL-2, Wan2.2, Wan2.2 VACE-Fun (A14B).
- **Setting key:** `video.personTrackId`

### Replacement mode

In **Replace person** mode, how much of the tracked person changes: **Face Only** (the default) replaces just the face, **Full Person, Keep Outfit** replaces the person but keeps their clothes, and **Full Person, Replace Outfit** replaces the person and their clothes. SCAIL-2 always re-renders the whole person from the character, so it hides this choice.

- **Default:** `face_only`
- **Models:** 5 of 13: LTX-2.3, LTX-2.3 10Eros, LTX-2.5, Wan2.2, Wan2.2 VACE-Fun (A14B).
- **Setting key:** `video.replacementMode`
