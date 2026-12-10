---
id: character-model-settings
title: Characters model settings
kind: reference
summary: What each Characters model setting does, its range and default, and which models offer it.
keywords: [character test, angle set, pose, reference strength, identity structure, resolution]
related: [characters]
appliesTo: []
order: 130
---

This reference explains the generation settings of [Characters](help:characters): the **Test** tab, which queues sample images of a character, and the advanced options of the **Angles** and **Poses** tabs, which generate an angle set or posed images from an approved reference. The test runs as an ordinary image job: your prompt is sent as written with the LoRAs attached under **Character adapters**, and the character's reference images are not used to condition the result. Angle set and pose generation do use the reference. Each section lists the models that offer the setting; leaving a field blank uses the selected model's own default.

## Test tab

### Prompt

Describes the test images to make, such as framing, setting and lighting; it is required and can be up to 4000 characters. It starts with a neutral reference-portrait prompt. Your text is sent as written; the test adds nothing from the character's description.

- **Default:** required (no default)
- **Models:** all 51 image models.
- **Setting key:** `characterTest.prompt`

### Model

The image model that renders the test. Any installed image model can be used; the Test tab starts with the first available one. A badge marks a model with an update available.

- **Default:** Z-Image-Turbo (`z_image_turbo`)
- **Models:** all 51 image models.
- **Setting key:** `characterTest.model`

### Count

How many test images one run makes, from 1 to 8 (default 4).

- **Default:** `4`
- **Range:** 1 to 8
- **Models:** all 51 image models.
- **Setting key:** `characterTest.count`

### Look

Files the test under one of the character's saved looks, so its images are recorded with that look; **Character defaults** uses none. The look is recorded only: its description is not added to your prompt, so describe the outfit or styling in the prompt if you want it to show.

- **Models:** all 51 image models.
- **Setting key:** `characterTest.lookId`

### Resolution

The size of the test images: 768 x 768, 1024 x 1024 (the default), 1280 x 720 or 720 x 1280.

- **Default:** `1024x1024`
- **Models:** all 51 image models.
- **Setting key:** `characterTest.resolution`

## Angle set and pose generation

### Sampler

The method the model uses to step from noise to an image. **Model default** keeps the model's own sampler; the other choices depend on the model.

- **Default:** the selected model's default (`defaults.sampler`)
- **Models:** 20 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), SenseNova-U1 8B Fast, SenseNova-U1 8B Infographic V2 Fast, SenseNova-U1 8B Infographic V3 Fast, Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.sampler`

### Scheduler

How the denoising steps are spaced. **Model default** keeps the model's own schedule.

- **Default:** the selected model's default (`defaults.scheduler`)
- **Models:** 20 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), SenseNova-U1 8B Fast, SenseNova-U1 8B Infographic V2 Fast, SenseNova-U1 8B Infographic V3 Fast, Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.scheduler`

### Schedule shift

Shifts the timesteps of the model's flow-matching noise schedule (0 or more). Leave it blank for the model's default; change it only when a model's prompt guide recommends a value. Models that do not support it ignore the value.

- **Default:** the selected model's default (`defaults.schedulerShift`)
- **Range:** 0 or more
- **Models:** 20 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), SenseNova-U1 8B Fast, SenseNova-U1 8B Infographic V2 Fast, SenseNova-U1 8B Infographic V3 Fast, Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.schedulerShift`

### Steps

How many denoising steps each image takes, from 1 to 80. The placeholder shows the model's default; more steps can add detail but take longer.

- **Default:** the selected model's default (`defaults.steps`)
- **Models:** 20 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), SenseNova-U1 8B Fast, SenseNova-U1 8B Infographic V2 Fast, SenseNova-U1 8B Infographic V3 Fast, Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.steps`

### Guidance

How closely the images follow the prompt. The field shows the model's default as its placeholder; leave it blank to keep that. Models that run without guidance hide it.

- **Default:** the selected model's default (`defaults.guidanceScale`)
- **Models:** 20 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), SenseNova-U1 8B Fast, SenseNova-U1 8B Infographic V2 Fast, SenseNova-U1 8B Infographic V3 Fast, Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.guidanceScale`

### Variation (prompt strength)

How much weight the prompt gets against the reference, on models that expose it. The model names the slider: **Prompt strength** on FLUX.2 and Qwen-Image-Edit-2511, **Variation** on FLUX.1 Dev, **Reference strength** on SenseNova-U1. The range and default come from the model, for example 1 to 10 with a default of 4.

- **Default:** the selected model's default (`ui.variationStrength.default`)
- **Models:** 9 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Qwen Image Edit (2511) Lightning, SenseNova-U1 8B Fast, SenseNova-U1 8B Infographic V2 Fast, SenseNova-U1 8B Infographic V3 Fast.
- **Setting key:** `advanced.trueCfgScale`

### PiD decoder

Decodes the images with NVIDIA's PiD decoder, which renders them directly at a larger size with extra detail. It is slower and uses more memory than the normal decoder, and PiD output is licensed for non-commercial research or evaluation only. It appears for supported models once the matching PiD checkpoint is installed.

- **Default:** off
- **Models:** 17 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.usePid`

### Output

How large the PiD result is: **4K · max detail** (the default) renders four times the chosen size and can take several minutes; **2K · faster** caps the result at about 2048 pixels and uses less memory. Shown while the **PiD decoder** is on.

- **Default:** `4k`
- **Choices:** `2k`, `4k`
- **Models:** 17 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.pidTarget`

### Reference strength

How strongly the generated images keep the look of the approved reference. Higher values hold the likeness more tightly; lower values let the prompt change more. It runs from 0 to 1 unless the model sets its own range, and starts at the model's default (0.8 for most models). On InstantID it is called **Identity strength**. Models that take the reference another way hide it.

- **Default:** the selected model's default (`ui.referenceStrengthDefault`)
- **Models:** 16 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.ipAdapterScale`

### Identity structure

How firmly the face geometry of the reference is locked, on models with an identity network (InstantID, PuLID FLUX). On InstantID it runs from 0.3 to 1 and starts lower for an angle set than for a single image, because a softer lock sharpens the off-axis views. PuLID FLUX shows it as **Identity start step** (0 to 8, default 4), the step from which identity is applied.

- **Default:** the selected model's default (`ui.identityStructure.default`)
- **Models:** 1 of 51: InstantID (RealVisXL).
- **Setting key:** `advanced.controlnetConditioningScale`

### Poses

On the **Poses** tab, the poses from the pose library to render the character in. Each selected pose makes one image.

- **Models:** 17 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.poses`

### faceRestore

On the **Poses** tab, restores the face after each pose renders, which sharpens the character's identity. Off (the default) keeps the raw render, which has fewer blend artifacts.

- **Default:** off
- **Models:** 17 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.faceRestore`

### Pose lock strength

On the **Poses** tab, how strictly each image follows the selected pose. Higher values hold the pose more exactly; lower values let the model adjust it. The range and default come from the model (0 to 2 on most models, default 0.6 to 1).

- **Default:** the selected model's default (`ui.controlScale.default`)
- **Range:** 0 to 2, in steps of 0.05
- **Models:** 11 of 51: FLUX.1 [dev], FLUX.2 [dev], Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), Krea 2 Turbo, Qwen Image, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.controlScale`

### Negative prompt

What the images should avoid. It starts with the character panel's default negative wording; edit it to steer away from specific defects. Models that ignore negative prompts hide it.

- **Default:** empty
- **Models:** 15 of 51: FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `image.negativePrompt`

### Seed

The starting noise. Leave it blank (**Random**) for a new result each run, or enter a number to repeat a result with the same settings.

- **Models:** 20 of 51: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), SenseNova-U1 8B Fast, SenseNova-U1 8B Infographic V2 Fast, SenseNova-U1 8B Infographic V3 Fast, Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `image.seed`
