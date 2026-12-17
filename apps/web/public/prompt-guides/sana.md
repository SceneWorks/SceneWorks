# SANA Prompt Guide

## Best For

Fast, efficient 1024×1024 text-to-image and reference-guided image-to-image. SANA 1600M is NVIDIA's Linear-DiT model — a 1.6B linear-attention transformer paired with a deep-compression 32× DC-AE autoencoder and a Gemma-2 instruction text encoder. It uses **real classifier-free guidance** (positive *and* negative prompt) and renders quickly with a comfortably small memory footprint.

The SANA transformer and VAE are licensed by NVIDIA under the Apache License 2.0; the bundled gemma-2-2b-it text encoder is governed by Google's Gemma Terms of Use and Prohibited Use Policy.

## Prompt Shape

SANA's text encoder is the Gemma-2 instruction model run over a Complex-Human-Instruction (CHI) wrapper, so it responds well to fluent, natural-language descriptions rather than tag lists. Write a sentence or two describing the finished image:

`subject + setting + visual details + style + composition + lighting`

Use the positive prompt to describe what you want and the negative prompt to push away what you don't. Recommended defaults: **~20 steps at guidance 4.5**.

## Build The Prompt

### Subject

Describe the subject as if captioning a finished photo — type, action, position, distinguishing features.

Good: `a red fox curled asleep on a mossy log in a misty forest`

### Setting And Details

Add the environment, materials, and any small details you want emphasized. SANA follows descriptive language closely.

### Style And Lighting

Name the medium (photo, oil painting, 3D render), the mood, and the lighting (golden hour, soft studio light, dramatic rim light).

## Settings

- **Steps**: ~20 (the diffusers reference default). More steps add little once the image converges.
- **Guidance**: ~4.5. Lower for more natural/varied results, higher for stricter prompt adherence.
- **Resolution**: native 1024×1024; width and height must be multiples of 32 (the DC-AE compression factor).
- **Negative prompt**: supported — use it to remove unwanted elements or artifacts.
- **Image reference**: add one reference image for non-edit img2img. Reference strength defaults to **0.5**; higher values retain more of the source structure, while **0** uses the normal txt2img path.

## Normalized Attention Guidance (NAG)

NAG steers the result away from a separate **NAG negative prompt** inside the model's attention, so
it works with classifier-free guidance (CFG) off. Enable **Normalized Attention Guidance (NAG)** in
**Sampling** and list what to avoid in **NAG negative prompt**, such as
`blurry, distorted hands, watermark`.

- On SANA 1600M, set **Guidance** to **1** (CFG off); while NAG is on, the ordinary Negative prompt
  is hidden and not sent. SANA Sprint's Guidance is a distilled embedding, not CFG, so NAG works at
  any Guidance value there.
- **Phi** sets the strength (initial **4.0**), **Alpha** blends the guided result with the unguided
  one (initial **0.25**), and **Tau** caps how far a step can be pushed (initial **2.5**). Setting
  Phi or Alpha to **0** turns NAG off.
- Keep PAG off while NAG is on.

## Notes

SANA ships dense (bf16); there is no quantized variant. Generations are for non-commercial use only.
