---
id: image-model-settings
title: Image Studio model settings
kind: reference
summary: What each Image Studio setting does, its range and default, and which models offer it.
keywords: [image settings, sampling, steps, guidance, sampler, scheduler, seed, upscale, hires fix]
related: [image-studio]
appliesTo: []
order: 110
---

This reference explains the settings Image Studio shows in its settings tabs and model-specific editors. Most of them appear only for some models, so each section lists the models that offer it, the default, and the allowed range or choices where the model's option schema states them. For the page itself, see [Image Studio](help:image-studio). Leaving a field blank uses the selected model's own default, which the field shows as its placeholder.

## Model & output

### Resolution

The size and shape of the image. Choose an **Aspect** first, then a **Size** or the megapixel stepper; a model with only one supported size shows it as **Fixed by this model**. The default is the selected model's own default size.

- **Default:** the selected model's default (`defaults.resolution`)
- **Models:** all 44 Image Studio models.
- **Setting key:** `advanced.resolution`

### Enhance prompt

Asks the model's own prompt enhancer to rewrite your prompt before it generates. FLUX 3 uses its separately installed optional upsampler; MOSS-Image captions the prompt with the text encoder it already loads. The saved recipe records both your original prompt and the one that was used. It is off by default and is separate from **Refine**.

- **Default:** off
- **Models:** 5 of 44: FLUX 3 Image Klein, FLUX 3 Image Klein Base, FLUX.2 [dev], MOSS-Image Base, MOSS-Image SFT.
- **Setting key:** `advanced.enhancePrompt`

### Flash attention

Uses FlashAttention-2 for the model's attention on NVIDIA (CUDA) machines, which is faster and uses less graphics memory. It is on by default, and parts of the model that cannot use it fall back to the standard path on their own. Mac (MLX) runs do not use it, so the switch is hidden there; turn it off only to troubleshoot a render.

- **Models:** 42 of 44, all except MOSS-Image Base, MOSS-Image SFT.
- **Setting key:** `advanced.flashAttn`

### Lossy attention

An experimental speed option for NVIDIA (CUDA) machines that replaces exact attention with an approximate kernel for this job, so the result differs from a normal render. **INT8 QK attention** is the recommended kernel and gives nearly identical images; **Sol-Attn sparse attention** skips work and visibly changes the image, more so as its top-k ratio goes down (default 0.5). It is off by default; leave it off when you need exact, repeatable results.

- **Models:** 36 of 44, all except Ideogram 4, Ideogram 4 Turbo, Ideogram 4.6 Dev, SANA 1600M, SANA-Sprint 1.6B, SenseNova-U1 8B Infographic V3, SenseNova-U1 8B Infographic V3 Fast, Supra2-IMG.
- **Setting key:** `advanced.lossyAttention`

### Quant tier

Chooses which installed precision of the model generates, for example to compare tiers. Higher precision uses more memory, and switching to a heavy tier reloads it before the next run. Tiers you have not downloaded are shown but disabled; install them from [Models](help:models). The studio warns when a tier is below the quality floor recommended for the model.

- **Default:** chosen by the model runtime (available checkpoint tiers)
- **Models:** 37 of 44, all except Anima 2B, Anima 2B Aesthetic, Anima 2B Turbo, FLUX.2 [klein] 9B True V2, MOSS-Image Base, MOSS-Image SFT, Supra2-IMG.
- **Setting key:** `advanced.quantTier`

### Text encoder model

Chooses the text encoder that reads your prompt. The model's own encoder is the default; only compatible installed encoders that the model's engine accepts are listed. If a recipe names an encoder that is no longer installed, the studio asks you to pick the default or restore that encoder.

- **Default:** chosen by the model runtime (bundled text encoder)
- **Models:** depends on this machine: the field appears when SceneWorks finds an installed text encoder that fits the selected model.
- **Setting key:** `advanced.textEncoderModel`

### Acceleration

Switches MOSS-Image from its normal render to a distilled **8-step**, **8-step DMD2** or **4-step** mode that finishes much faster. It appears only when the model offers an acceleration package, and the package must be downloaded once (**Download acceleration components**). While it is on, **Guidance**, **Schedule shift**, **Negative prompt** and the skip-layer controls are locked to the mode's settings; choose **Off** to get them back. **Acceleration precision** then picks standard precision (less memory) or full precision (more memory).

- **Default:** `off`
- **Choices:** `off`, `unmerged_bf16`, `full_fp32`, `turbo4_bf16`, `turbo4_fp32`, `turbo8_bf16`, `turbo8_fp32`, `dmd2_bf16`
- **Models:** 2 of 44: MOSS-Image Base, MOSS-Image SFT.
- **Setting key:** `advanced.mossImage.acceleration`

### Prompt enhancer

Shown for MOSS-Image while **Enhance prompt** is on. MOSS writes a detailed caption from your prompt with the text encoder its render already loads, then draws from that caption, so no extra model loads. It needs a one-time 5.3 GB download of that encoder's output head. Every setting is editable: the system prompt (empty sends none), sampling or greedy decoding, temperature, the token budget (up to 32768), top-k, top-p, min-p, the repetition and presence penalties, a caption seed (defaults to the image seed) and thinking. The defaults match ComfyUI's MOSS workflow. The caption is saved with the image, and **Use this recipe** or **Regenerate** reuses it while the prompt is unchanged.

- **Models:** 2 of 44: MOSS-Image Base, MOSS-Image SFT.
- **Setting key:** `advanced.mossImage.prompt_enhancer`

### Model

The model that generates the image. The list shows the installed image models that support the current mode; if none does, the studio links to [Models](help:models). A badge marks a model with an update available.

- **Default:** Z-Image-Turbo (`z_image_turbo`)
- **Models:** all 44 Image Studio models.
- **Setting key:** `image.model`

### Variations

How many images one run makes, from 1 to 8. The default comes from the selected model, and some models allow only certain counts.

- **Default:** the selected model's default (`defaults.count`)
- **Range:** 1 to 8
- **Models:** all 44 Image Studio models.
- **Setting key:** `image.count`

## Sampling

### Chained denoise passes

Runs the image through several denoising passes in a row, for example a full pass followed by a lighter refining pass. Each pass has its own **Steps** and **Denoise** (1 starts from pure noise; lower values only partly re-noise the image), and **Transition** sets whether a pass adds fresh noise (**Re-noise**) or continues where the last one stopped (**Continue**). A pass's overrides can change **Sampler**, **Scheduler**, **Guidance** or the seed; anything left blank uses your main settings. Up to 16 passes; it cannot be combined with **Multi-phase denoise**.

- **Models:** 29 of 44, all except FLUX 3 Image Klein, FLUX 3 Image Klein Base, Ideogram 4, Ideogram 4 Turbo, Ideogram 4.6 Dev, InstantID (RealVisXL), Iris 3B, MiniMax-H3-Image, MOSS-Image Base, MOSS-Image SFT, PuLID-FLUX (FLUX.1 [dev]), SANA-Sprint 1.6B, SenseNova-U1 8B Infographic V3, SenseNova-U1 8B Infographic V3 Fast, Supra2-IMG.
- **Setting key:** `advanced.chainedDenoisePasses`

### Sampler

The method the model uses to step from noise to an image. **Model default** uses the model's own sampler; the other choices depend on the model. Change it when a model's prompt guide recommends a different sampler or you want to compare results.

- **Default:** the selected model's default (`defaults.sampler`)
- **Models:** 43 of 44, all except MiniMax-H3-Image.
- **Setting key:** `advanced.sampler`

### Scheduler

How the model spaces its steps along the noise schedule. **Model default** uses the model's own schedule; the other choices (such as **Karras** or **Simple (uniform)**) depend on the model.

- **Default:** the selected model's default (`defaults.scheduler`)
- **Models:** all 44 Image Studio models.
- **Setting key:** `advanced.scheduler`

### Schedule shift

Shifts the timesteps of the model's flow-matching noise schedule. Leave it blank for the model's default, which the field shows (for example 3 for Stable Diffusion 3.5 or 5 for MOSS-Image). Change it only when a model's prompt guide recommends a value.

- **Default:** the selected model's default (`defaults.schedulerShift`)
- **Range:** 0 or more
- **Models:** all 44 Image Studio models.
- **Setting key:** `advanced.schedulerShift`

### Normalized Attention Guidance

Steers the image away from things you do not want while guidance is off, using its own **NAG negative prompt** (for example `blurry text, distorted logo`). Set **Guidance** to its off value, keep Perturbed-Attention Guidance off, and leave the ordinary **Negative prompt** empty. **Phi**, **Tau** and **Alpha** start at 4.0, 2.5 and 0.25; setting Phi or Alpha to 0 turns the effect off.

- **Models:** 41 of 44, all except InstantID (RealVisXL), PuLID-FLUX (FLUX.1 [dev]), Z-Image.
- **Setting key:** `advanced.nag`

### Steps

How many denoising steps the model takes. More steps can add detail but take longer; leave it blank for the model's default, shown as the placeholder. Fast distilled models (Turbo, Lightning) are trained for a small step count, and going above it can make results worse. A model that supports only one step count hides this field.

- **Default:** the selected model's default (`defaults.steps`)
- **Models:** 43 of 44, all except MiniMax-H3-Image.
- **Setting key:** `advanced.steps`

### Guidance

How strongly the image follows your prompt (classifier-free guidance). Higher values follow the prompt more closely but can look over-saturated or harsh; lower values give the model more freedom. Leave it blank for the model's default, shown as the placeholder; some fast models run with guidance off and fix this value.

- **Default:** the selected model's default (`defaults.guidanceScale`)
- **Models:** 39 of 44, all except FLUX 3 Image Klein, FLUX.1 [schnell], Ideogram 4 Turbo, Ideogram 4.6 Dev, MiniMax-H3-Image.
- **Setting key:** `advanced.guidanceScale`

### Guidance method

How the model applies **Guidance**. **CFG (standard)** is ordinary classifier-free guidance. **CFG rescale** scales the guided result back toward the prompt-free one, which tames the washed-out, over-saturated look of high guidance. **APG (adaptive)** removes the part of the guidance push that only raises saturation, so higher guidance stays usable. **CFG++** reworks the guidance step; use a low **Guidance** with it (about 1.5 to 2.5), because high values over-saturate. The picker appears only when the model offers more than one method on this machine's engine.

- **Default:** chosen by the model runtime (generator default guidance method)
- **Models:** 4 of 44: Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), RealVisXL (photoreal SDXL), Stable Diffusion XL.
- **Setting key:** `advanced.guidanceMethod`

### Diffusion step caching

Optional TeaCache / First-Block Cache acceleration for supported multi-step diffusion transformers. Off by default; skips transformer block evaluations on low-change denoising steps for faster renders with slight output differences.

- **Models:** 5 of 44: FLUX.2 [dev], Ideogram 4, Qwen Image 2.1, Stable Diffusion 3.5 Large, Stable Diffusion 3.5 Medium.
- **Setting key:** `advanced.stepCache`

### Low-res start

Runs the first part of the render on a smaller canvas, then enlarges it, adds fresh noise and finishes at full size. **Low-res steps (K)** sets how many steps run small (by default half the steps), and **Low-res scale** sets how small, from 0.25 to 0.9 (default 0.5). The scale multiplies the width and the height, not the megapixels, so 0.5 runs the first steps at a quarter of the pixels and 0.7 at about half. The **Resolved grid** line shows both sizes in pixels and megapixels. It is available in Text mode and turns off when multi-phase denoise, structure control or poses are in use. Krea 2 Turbo and imported Krea 2 checkpoints also have it, on Windows and Linux only, so the model list here leaves them out. There it also turns off with a reference image or chained passes. The same seed gives a different picture with it on.

- **Models:** 25 of 44, all except FLUX 3 Image Klein, FLUX 3 Image Klein Base, Ideogram 4, Ideogram 4 Turbo, Ideogram 4.6 Dev, InstantID (RealVisXL), Iris 3B, Krea 2 Raw, Krea 2 Turbo, MiniMax-H3-Image, MOSS-Image Base, MOSS-Image SFT, PuLID-FLUX (FLUX.1 [dev]), Qwen Image Edit (2511), Qwen Image Edit (2511) Lightning, SANA-Sprint 1.6B, SenseNova-U1 8B Infographic V3, SenseNova-U1 8B Infographic V3 Fast, Supra2-IMG.
- **Setting key:** `advanced.lowResStart`

### Context limit

The context length MOSS-Image works with, from 1 to 4096. The default, 4096, is the full length; SceneWorks also sizes its memory estimate for the run from this value. Keep the default unless you are deliberately experimenting.

- **Default:** `4096`
- **Range:** 1 to 4096
- **Models:** 2 of 44: MOSS-Image Base, MOSS-Image SFT.
- **Setting key:** `advanced.mossImage.max_sequence_length`

### Unconditional skip layers

Lists the model layers (0 to 41) that MOSS-Image skips in its unconditional pass. Leave it at the default `[22]`, the model author's choice, or enter `[]` to turn skipping off. The same group holds **Training shift** and an optional **Skip-layer guidance** pass with its own layers, scale and start/stop window (0 to 1), which uses more memory. These controls are locked while **Acceleration** is on.

- **Default:** chosen by the model runtime (ordinary [22], DMD no skipping)
- **Models:** 2 of 44: MOSS-Image Base, MOSS-Image SFT.
- **Setting key:** `advanced.mossImage.uncond_skip_layers`

### Training shift

Adjusts the training timestep grid that MOSS-Image's step schedule snaps to. It is separate from **Schedule shift**. Keep the default of 1 unless you are deliberately experimenting; the value must be above 0. The 4-step, 8-step and DMD2 accelerations use it too; only the original 8-step sampler ignores it.

- **Default:** `1`
- **Range:** 0 or more
- **Models:** 2 of 44: MOSS-Image Base, MOSS-Image SFT.
- **Setting key:** `advanced.mossImage.training_shift`

### Guidance interval

Limits when guidance runs during the render. Enter two numbers, start and end, from 0 to 1, where 1 is the noisy beginning and 0 is the finished image; the default `0, 1` applies guidance the whole time. It only works while **Guidance** is above 1.

- **Default:** chosen by the model runtime (checkpoint CFG interval)
- **Models:** 1 of 44: Iris 3B.
- **Setting key:** `advanced.cfgInterval`

### Long prompts

What happens when a prompt is longer than this model's text encoder can read. **Truncate + warn** cuts it off and tells you, **Truncate** cuts it off quietly, and **Refuse** stops the run so you can shorten the prompt. **Default** uses the model's own policy.

- **Default:** chosen by the model runtime (checkpoint caption policy)
- **Choices:** `warn`, `error`, `silent`
- **Models:** 1 of 44: Iris 3B.
- **Setting key:** `advanced.captionOverflow`

### Sampler (MiniMax-H3-Image)

How MiniMax-H3-Image steps from noise to image. The default, **LCM (stochastic re-noise)**, adds fresh noise at each step, starting at **Noise scale start** (default 1.1) and easing to **Noise scale end** (default 0.9); **Noise clip** caps extreme noise values (0 is off). **Euler (official)** is the model's released deterministic method, and **Euler ancestral** is a variant with no extra settings.

- **Models:** 1 of 44: MiniMax-H3-Image.
- **Setting key:** `advanced.h3ImageSampler`

### Perturbed-Attention Guidance

An extra guidance method that is off at a scale of 0. To try it, enter the recommended scale shown in the tip next to **PAG scale**; the scale cannot exceed the model's maximum. **Advanced PAG overrides** choose which model blocks it affects, an adaptive scale, and the part of the render (0 to 1) it runs in. Turn it off before using Normalized Attention Guidance.

- **Models:** 22 of 44: FLUX 3 Image Klein, FLUX 3 Image Klein Base, FLUX.1 [dev], FLUX.1 [schnell], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Krea 2 Raw, Krea 2 Turbo, MiniMax-H3-Image, MOSS-Image Base, MOSS-Image SFT, PuLID-FLUX (FLUX.1 [dev]), Qwen Image, Qwen Image 2.1, Qwen Image 2.1 Turbo, Qwen Image Edit (2511), Qwen Image Edit (2511) Lightning, Z-Image, Z-Image-Edit, Z-Image-Turbo.
- **Setting key:** `advanced.pag`

### Text style

Changes how Krea 2 weighs the layers of its text encoder when reading your prompt. Above 1.00 it favors lower-level detail for a warmer, richer look; below 1.00 it leans on the prompt's overall meaning. The range is 0.25 to 1.75, and the default 1.00 has no effect. It only nudges the look; it does not copy a reference image.

- **Default:** `1`
- **Range:** 0.25 to 1.75, in steps of 0.05
- **Models:** 2 of 44: Krea 2 Raw, Krea 2 Turbo.
- **Setting key:** `advanced.textStyleGain`

### Multi-phase denoise

Splits one Krea 2 Raw render into phases, each with its own steps, guidance (0 turns guidance off) and active LoRAs, in Text mode. **Turbo finish (4+4)** sets up 4 steps at guidance 3.5 without LoRAs, then 4 steps at guidance 0 with the acceleration LoRA, so select that LoRA first in the LoRAs tab. While it is on, the main **Steps** and **Guidance** are replaced by the phases, and PiD, Hires.fix, reference images and poses are not available. It is marked Experimental; up to 8 phases and 150 steps in total.

- **Models:** 1 of 44: Krea 2 Raw.
- **Setting key:** `advanced.phases`

### Negative prompt

Things you do not want in the image, for models that accept a negative prompt. It works through guidance, so it has little or no effect when a model runs with guidance off; use Normalized Attention Guidance there where it is offered. It is empty by default.

- **Default:** empty
- **Models:** 31 of 44, all except FLUX 3 Image Klein, FLUX.1 [dev], FLUX.1 [schnell], FLUX.2 [dev], Ideogram 4, Ideogram 4 Turbo, Ideogram 4.6 Dev, MiniMax-H3-Image, PuLID-FLUX (FLUX.1 [dev]), SANA-Sprint 1.6B, SenseNova-U1 8B Infographic V3, SenseNova-U1 8B Infographic V3 Fast, Supra2-IMG.
- **Setting key:** `image.negativePrompt`

### Seed

The starting noise for the image. Leave it blank (**Random**) for a new image each time, or enter a number to repeat a result with the same settings.

- **Models:** all 44 Image Studio models.
- **Setting key:** `image.seed`

### Width override

Sets an exact width in pixels, overriding the size from **Resolution**. The placeholder shows the width the size picker would use, and the allowed range and multiple come from the selected model. Use it with **Height override** for a size the picker does not offer.

- **Default:** the selected model's default (`defaults.resolution.width`)
- **Models:** all 44 Image Studio models.
- **Setting key:** `image.width`

### Height override

Sets an exact height in pixels, overriding the size from **Resolution**. The placeholder shows the height the size picker would use, and the allowed range and multiple come from the selected model. Use it with **Width override** for a size the picker does not offer.

- **Default:** the selected model's default (`defaults.resolution.height`)
- **Models:** all 44 Image Studio models.
- **Setting key:** `image.height`

## Upscale & finish

### Transparent background (RGBA)

Keeps the model's transparency (alpha channel) and saves the image as an RGBA PNG, for cut-outs, logos and stickers. The setting alone does not remove the background: your prompt must also ask for a transparent background, and the studio offers to add that wording for you. It is off by default.

- **Default:** off
- **Models:** 2 of 44: Qwen Image 2.1, Qwen Image 2.1 Turbo.
- **Setting key:** `advanced.transparentBackground`

### Decoder

Experimental. Swaps the final decoding step, which turns the model's output into pixels, for an alternate decoder. **Native VAE (default)** keeps the model's own decoder; alternates that are not installed are marked to install first, and choosing one turns off the **PiD decoder**.

- **Default:** `native`
- **Models:** 5 of 44: Krea 2 Raw, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511), Qwen Image Edit (2511) Lightning.
- **Setting key:** `advanced.decoder`

### PiD decoder

Decodes the image with NVIDIA's PiD decoder, which renders it directly at a larger size with extra detail in one step. It is slower and uses more memory than the normal decoder, and PiD output is licensed for non-commercial research or evaluation only. It appears for supported models once the matching PiD checkpoint is installed, and it cannot be combined with **Upscale** or **Hires.fix**.

- **Default:** off
- **Models:** 23 of 44, all except Anima 2B, Anima 2B Aesthetic, Anima 2B Turbo, FLUX 3 Image Klein, FLUX 3 Image Klein Base, Ideogram 4.6 Dev, Iris 3B, MiniMax-H3-Image, MOSS-Image Base, MOSS-Image SFT, PuLID-FLUX (FLUX.1 [dev]), Qwen Image 2.1, Qwen Image 2.1 Turbo, SANA 1600M, SANA-Sprint 1.6B, SenseNova-U1 8B Infographic V3, SenseNova-U1 8B Infographic V3 Fast, Stable Diffusion 3.5 Large, Stable Diffusion 3.5 Large Turbo, Stable Diffusion 3.5 Medium, Supra2-IMG.
- **Setting key:** `advanced.usePid`

### Output

How large the PiD result is. **4K · max detail** renders four times your chosen size (a 1024 image becomes about 4096 pixels) and can take several minutes; **2K · faster** caps the result at about 2048 pixels and uses less memory. Shown while the **PiD decoder** is on; the default is 4K.

- **Default:** `4k`
- **Choices:** `2k`, `4k`
- **Models:** 23 of 44, all except Anima 2B, Anima 2B Aesthetic, Anima 2B Turbo, FLUX 3 Image Klein, FLUX 3 Image Klein Base, Ideogram 4.6 Dev, Iris 3B, MiniMax-H3-Image, MOSS-Image Base, MOSS-Image SFT, PuLID-FLUX (FLUX.1 [dev]), Qwen Image 2.1, Qwen Image 2.1 Turbo, SANA 1600M, SANA-Sprint 1.6B, SenseNova-U1 8B Infographic V3, SenseNova-U1 8B Infographic V3 Fast, Stable Diffusion 3.5 Large, Stable Diffusion 3.5 Large Turbo, Stable Diffusion 3.5 Medium, Supra2-IMG.
- **Setting key:** `advanced.pidTarget`

### Upscale

Enlarges the finished image with the engine you choose under **Engine**. Upscale and **Hires.fix** exclude each other: turning one on turns the other off, and when a restored recipe or workflow arrives with both on, Image Studio keeps Hires.fix and turns Upscale off. Upscale is disabled while the **PiD decoder** is on. It is off by default.

- **Default:** off
- **Models:** all 44 Image Studio models.
- **Setting key:** `image.upscale.enabled`

### Scale

How much larger the upscaled image is: **2x** (the default) or **4x** the generated size. It is hidden when **Iris restore** is the engine, which has its own scale control.

- **Default:** `2`
- **Choices:** `2`, `4`
- **Models:** all 44 Image Studio models.
- **Setting key:** `image.upscale.factor`

### Engine

Picks the upscaler. **Real-ESRGAN** is the default and works everywhere. **SeedVR2** is a diffusion upscaler with an extra **Detail** control, and **Iris restore** restores and resizes by any scale when its model is installed; both appear only where the platform supports them.

- **Default:** `real-esrgan`
- **Models:** all 44 Image Studio models.
- **Setting key:** `image.upscale.engine`

### Hires.fix

Renders the image, enlarges it, then runs a second pass that redraws it at the higher resolution, which adds real detail instead of only stretching pixels. It works in Text mode on models that support a second pass, and it switches off **Upscale** and the **PiD decoder**; when it is unavailable, the switch explains why.

- **Default:** off
- **Models:** 19 of 44: FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Ideogram 4, Ideogram 4 Turbo, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Krea 2 Raw, Krea 2 Turbo, RealVisXL (photoreal SDXL), SANA 1600M, SANA-Sprint 1.6B, Stable Diffusion 3.5 Large, Stable Diffusion 3.5 Large Turbo, Stable Diffusion 3.5 Medium, Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `image.hiresFix.enabled`

### Hires Steps

How many steps the second pass uses, from 0 to 150. The default, 0, reuses your main **Steps**; raise it for a more thorough refinement at the cost of time.

- **Default:** `0`
- **Range:** 0 to 150, in steps of 1
- **Models:** 19 of 44: FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Ideogram 4, Ideogram 4 Turbo, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Krea 2 Raw, Krea 2 Turbo, RealVisXL (photoreal SDXL), SANA 1600M, SANA-Sprint 1.6B, Stable Diffusion 3.5 Large, Stable Diffusion 3.5 Large Turbo, Stable Diffusion 3.5 Medium, Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `image.hiresFix.steps`

### Denoising Strength

How much the second pass may change the image, from 0 to 1 (default 0.7). Lower values keep the composition and mostly sharpen it; higher values add more new detail but can drift from the first result.

- **Default:** `0.7`
- **Range:** 0 to 1, in steps of 0.05
- **Models:** 19 of 44: FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Ideogram 4, Ideogram 4 Turbo, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Krea 2 Raw, Krea 2 Turbo, RealVisXL (photoreal SDXL), SANA 1600M, SANA-Sprint 1.6B, Stable Diffusion 3.5 Large, Stable Diffusion 3.5 Large Turbo, Stable Diffusion 3.5 Medium, Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `image.hiresFix.denoisingStrength`

### Upscale by

How much larger the final image is than your chosen size, from 1.25x to 4x (default 2x). The resulting output size is shown below the field, and a side cannot exceed 4096 pixels.

- **Default:** `2`
- **Models:** 19 of 44: FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Ideogram 4, Ideogram 4 Turbo, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Krea 2 Raw, Krea 2 Turbo, RealVisXL (photoreal SDXL), SANA 1600M, SANA-Sprint 1.6B, Stable Diffusion 3.5 Large, Stable Diffusion 3.5 Large Turbo, Stable Diffusion 3.5 Medium, Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `image.hiresFix.upscaleBy`

### Hires CFG Scale

Guidance for the second pass, from 0 to 60. Leave it blank (**Inherit**) to reuse your main **Guidance**; set a value only if you want the refinement to follow the prompt more loosely or more strictly. It is disabled for models that do not use guidance.

- **Default:** inherits the first-pass guidance
- **Range:** 0 to 60, in steps of 0.1
- **Models:** 19 of 44: FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Ideogram 4, Ideogram 4 Turbo, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Krea 2 Raw, Krea 2 Turbo, RealVisXL (photoreal SDXL), SANA 1600M, SANA-Sprint 1.6B, Stable Diffusion 3.5 Large, Stable Diffusion 3.5 Large Turbo, Stable Diffusion 3.5 Medium, Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `image.hiresFix.cfgScale`

### Detail

Shown when **SeedVR2** is the upscale engine. At 0 (the default) the upscale stays faithful to your image; raise it toward 1 to let SeedVR2 restore more fine detail, which helps soft or degraded images.

- **Default:** `0`
- **Range:** 0 to 1, in steps of 0.05
- **Models:** all 44 Image Studio models.
- **Setting key:** `image.upscale.softness`

### Iris restoration settings

Shown when **Iris 3B Restoration** is the upscale engine. Choose the trained Iris restoration model (the release model is the default), then the **Scale**: 1×, 2× or 4× (the default), or type any positive factor. **Iris input sizing** decides what the model reads: **Budgeted input** (the default) first fits the source into 512 px on the short side and 1024 px on the long side, the size the model was trained on; **Original input** works at the source's own size, which is sharper on large sources but slower and uses more memory. **Colour correction**, on by default, corrects colour shifts the restoration introduces. The panel checks the plan before you generate and says when a setting cannot run.

- **Default:** the selected model's default (`Iris restoration declared scale default`)
- **Models:** all 44 Image Studio models.
- **Setting key:** `image.upscale.scale`

### Creativity

Shown when **Kandinsky ImageSR 2.0** is the upscale engine (once installed from the Model Manager). Picks one of nine calibrated one-step flow presets from 0 to 8 (default 4): 0 stays closest to the source, 4 is balanced, and 8 synthesizes the most new fine detail.

- **Default:** `4`
- **Range:** 0 to 8, in steps of 1
- **Models:** all 44 Image Studio models.
- **Setting key:** `image.upscale.creativity`

## Model-specific editors

### Appearance

Adds photographic recipes to your prompt without writing them yourself: pick a **Camera**, **Film**, one or more **Looks**, and **Lighting** in the **Style & look** tab. SceneWorks adds the matching wording (and negative wording where the model uses it), the preview shows exactly what will be sent, and notes warn when choices pull in different directions. Nothing is selected by default.

- **Models:** all 44 Image Studio models.
- **Setting key:** `advanced.appearance`

### Poses

Picks one or more poses from the pose library to control how a character stands, in **With character** mode for models that support poses. Each selected pose makes one image, which replaces the **Variations** count. Poses cannot be combined with **Hires.fix**.

- **Models:** 17 of 44: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.poses`

### faceRestore

Shown with the pose picker for models that use the pose library. When on, SceneWorks restores the face after each pose renders, which sharpens the character's identity; off (the default) keeps the raw render.

- **Default:** off
- **Models:** 17 of 44: FLUX.1 [dev], FLUX.2 [dev], FLUX.2 [klein] 9B, FLUX.2 [klein] 9B True V2, FLUX.2 [klein] 9B-KV, Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), InstantID (RealVisXL), Kolors, Krea 2 Turbo, Qwen Image, Qwen Image Edit (2511) Lightning, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.faceRestore`

### Control strength

How strictly the image follows the control reference (a pose, edges or depth) you attach in the ControlNet panel. Higher values lock the output closer to the reference; lower values let the prompt move away from it. The range and default come from the model: 0 to 2 for most models, with defaults from 0.6 to 1, and 0 to 0.85 for Krea 2 Turbo.

- **Default:** the selected model's default (`ui.controlScale.default`)
- **Range:** 0 to 2, in steps of 0.05
- **Models:** 11 of 44: FLUX.1 [dev], FLUX.2 [dev], Illustrious-XL v1.0 (anime), Illustrious-XL v2.0 (anime), Krea 2 Turbo, Qwen Image, RealVisXL (photoreal SDXL), RealVisXL Lightning (fast photoreal SDXL), Stable Diffusion XL, Z-Image, Z-Image-Turbo.
- **Setting key:** `advanced.controlScale`

### Structured prompt

Replaces the prompt box for Ideogram 4, which follows a structured description much more closely than free text. Use the **Builder** to set the overall style and list each object or piece of text with a box showing where it goes, or start in **Plain text** and let the magic-prompt expander draft a caption to edit. For legible lettering, give the text its own element with a tight box.

- **Models:** 2 of 44: Ideogram 4, Ideogram 4 Turbo.
- **Setting key:** `advanced.structuredPrompt`

### Layout

Draws boxes that suggest where things should appear in a FLUX 3 image. **Add placement box** adds a box, and **Box label** describes what goes there; with reference images attached, **Add source edit** moves or removes an object from a reference. Boxes are soft guidance, not exact masks.

- **Models:** 2 of 44: FLUX 3 Image Klein, FLUX 3 Image Klein Base.
- **Setting key:** `advanced.flux3_layout`

### MOSS references

The MOSS-Image edit panel, shown in Edit mode. Install the MOSS edit adapter once (its license is unspecified, so the panel asks you to acknowledge that), add one to four reference images in order, and write a prompt. **Advanced (optional)** holds three more settings. **Reference maximum edge** is how large, in pixels along the long side, MOSS-Image reads the references (16 to 4096); they keep their proportions, and a larger value costs more memory and time. Leave it empty to match the output's longer side: a reference much smaller than the output can shrink the picture or change the scene. **Cache reference K/V** reuses the references' attention data across the edit instead of recomputing it; it is a speed and memory setting, on by default. The NPY roles supply precomputed prompt embeddings, per-prompt negative strings or starting noise, or ask for raw latents instead of images; leave every role at None for normal editing, and note that supplied noise replaces the seed.

- **Default:** chosen by the model runtime (AuthoredEditOptions::resolve)
- **Models:** 2 of 44: MOSS-Image Base, MOSS-Image SFT.
- **Setting key:** `advanced.mossImageEdit`

### Prompt batch

The list of prompts a batch runs. Choose **Batch** and enter one prompt per line; `{{name}}` variables and `{{red|blue}}` choices expand one line into several prompts, and a `[832x1216]` or `[16:9]` prefix sets a line's size. Models that support it, such as Iris 3B, render several prompts in one pass; other models queue one job per prompt. See [Batch](help:image-studio#batch).

- **Models:** all 44 Image Studio models.
- **Setting key:** `advanced.promptBatch`
