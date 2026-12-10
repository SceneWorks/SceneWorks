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

This reference lists the settings Video Studio draws from each model's option schema. Which of them you see depends on the selected model; each section names the models that offer it. For the page itself, see [Video Studio](help:video-studio).

## Model & output

### Resolution

- **Default:** the selected model's default (`defaults.resolution`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.resolution`

### Enhance prompt

- **Default:** off
- **Models:** LTX-2.5 on a Mac, through its separately downloaded stock enhancer, and any other video model once SceneWorks finds an installed text encoder that fits it.
- **Setting key:** `advanced.enhancePrompt`

### Flash attention

- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.flashAttn`

### Lossy attention

- **Models:** 11 of 13, all except Krea Realtime 14B, LTX-2.3 10Eros.
- **Setting key:** `advanced.lossyAttention`

### Quant tier

- **Default:** chosen by the model runtime (available checkpoint tiers)
- **Models:** 10 of 13, all except LTX-2.3 10Eros, Stable Video Diffusion, Wan2.2 VACE-Fun (A14B).
- **Setting key:** `advanced.quantTier`

### Text encoder model

- **Default:** chosen by the model runtime (bundled text encoder)
- **Models:** depends on this machine: the field appears when SceneWorks finds an installed text encoder that fits the selected model.
- **Setting key:** `advanced.textEncoderModel`

### Quantization

- **Default:** `auto`
- **Models:** none of the catalog's video models on this version: the Wan 2.2 models that list torch quantization variants use the quality tier picker instead. It appears on Windows or Linux for a video model that lists torch quantization variants but ships no Windows or Linux tier downloads, such as an imported checkpoint.
- **Setting key:** `advanced.quantization`

### Model

- **Default:** LTX-2.3 (`ltx_2_3`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `video.model`

### Frames

- **Default:** the selected model's default (`defaults.fps`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `video.fps`

## Sampling

### Sampler

- **Default:** the selected model's default (`defaults.sampler`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.sampler`

### Scheduler

- **Default:** the selected model's default (`defaults.scheduler`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.scheduler`

### Schedule shift

- **Default:** the selected model's default (`defaults.schedulerShift`)
- **Range:** 0 or more
- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.schedulerShift`

### Steps

- **Default:** the selected model's default (`defaults.steps`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.steps`

### Guidance

- **Default:** the selected model's default (`defaults.guidanceScale`)
- **Models:** 8 of 13, all except Krea Realtime 14B, LTX-2.5, MiniMax-H3, MiniMax-H3 References, Stable Video Diffusion.
- **Setting key:** `advanced.guidanceScale`

### LTX pipeline

- **Default:** `auto`
- **Models:** 1 of 13: LTX-2.3.
- **Setting key:** `advanced.ltxPipeline`

### Distilled variant

- **Default:** `1.1`
- **Models:** 1 of 13: LTX-2.3.
- **Setting key:** `advanced.distilledVariant`

### Precision

- **Default:** `fp8`
- **Models:** 1 of 13: LTX-2.3.
- **Setting key:** `advanced.precision`

### Transformer

- **Default:** `distilled`
- **Choices:** `distilled`, `dev`
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.transformerVariant`

### VAE decoder

- **Default:** `conv`
- **Choices:** `conv`, `diffusion`
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.vaeDecoder`

### Choose duration from the prompt

- **Default:** off
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.autoDuration`

### Auto duration minimum (seconds)

- **Range:** 4 to 15, in steps of 1
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.autoDurationMinSeconds`

### Auto duration maximum (seconds)

- **Range:** 4 to 15, in steps of 1
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.autoDurationMaxSeconds`

### Temporal upsampling

- **Default:** `0`
- **Models:** 1 of 13: LTX-2.5.
- **Setting key:** `advanced.temporalUpsampleRounds`

### Lightning (fast 4-step)

- **Default:** the selected model's default (`video.supportsLightning`)
- **Models:** 2 of 13: Wan2.2 14B (I2V), Wan2.2 14B (T2V).
- **Setting key:** `advanced.lightning`

### Video CFG

- **Range:** 0 to 30, in steps of 0.1
- **Models:** 2 of 13: LTX-2.3, LTX-2.3 10Eros.
- **Setting key:** `advanced.videoCfgGuidanceScale`

### Video STG

- **Range:** 0 or more, in steps of 0.1
- **Models:** 2 of 13: LTX-2.3, LTX-2.3 10Eros.
- **Setting key:** `advanced.videoStgGuidanceScale`

### Video rescale

- **Range:** 0 to 2, in steps of 0.05
- **Models:** 2 of 13: LTX-2.3, LTX-2.3 10Eros.
- **Setting key:** `advanced.videoRescaleScale`

### Clip strength

- **Default:** `1`
- **Range:** 0 to 1, in steps of 0.05
- **Models:** 8 of 13, all except Bernini, SCAIL-2, Stable Video Diffusion, Wan2.2 14B (T2V), Wan2.2 VACE-Fun (A14B).
- **Setting key:** `advanced.videoConditioningStrength`

### Right clip strength

- **Default:** `1`
- **Range:** 0 to 1, in steps of 0.05
- **Models:** 5 of 13: LTX-2.3, LTX-2.3 10Eros, LTX-2.5, Wan2.2, Wan2.2 14B (I2V).
- **Setting key:** `advanced.bridgeRightVideoConditioningStrength`

### Veda sparse attention

- **Models:** 2 of 13: MiniMax-H3, MiniMax-H3 References.
- **Setting key:** `advanced.veda`

### Negative prompt

- **Default:** empty
- **Models:** 9 of 13, all except Krea Realtime 14B, MiniMax-H3, MiniMax-H3 References, Stable Video Diffusion.
- **Setting key:** `video.negativePrompt`

### Quality

- **Default:** `balanced`
- **Models:** 1 of 13: Stable Video Diffusion.
- **Setting key:** `video.quality`

### Seed

- **Models:** all 13 Video Studio models.
- **Setting key:** `video.seed`

## Simple UI settings

### Duration

- **Default:** the selected model's default (`defaults.duration`)
- **Models:** all 13 Video Studio models.
- **Setting key:** `video.duration`

## Upscale

### Softness

- **Default:** `0`
- **Range:** 0 to 1, in steps of 0.05
- **Models:** all 13 Video Studio models.
- **Setting key:** `videoUpscale.softness`

## Model-specific editors

### Appearance

- **Models:** all 13 Video Studio models.
- **Setting key:** `advanced.appearance`

### Person track id

- **Models:** 6 of 13: LTX-2.3, LTX-2.3 10Eros, LTX-2.5, SCAIL-2, Wan2.2, Wan2.2 VACE-Fun (A14B).
- **Setting key:** `video.personTrackId`

### Replacement mode

- **Default:** `face_only`
- **Models:** 5 of 13: LTX-2.3, LTX-2.3 10Eros, LTX-2.5, Wan2.2, Wan2.2 VACE-Fun (A14B).
- **Setting key:** `video.replacementMode`
