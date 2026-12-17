# FLUX.2 [klein] 9B Prompt Guide

## Best For

A 9B-parameter Black Forest Labs FLUX.2 [klein] checkpoint, 4-step distilled — fast, high-quality text-to-image AND reference-driven editing in a single model. It runs through native MLX on Apple Silicon and Candle/CUDA on Windows/Linux, and ships in two variants:

- **FLUX.2 [klein] 9B** — text-to-image and reference editing.
- **FLUX.2 [klein] 9B-KV** — text-to-image and reference editing, plus KV-cache acceleration that makes editing ~2.4× faster than the base 9B edit path. The cache engages automatically when you attach a reference; without one it runs plain text-to-image on par with the base 9B.

> **License:** FLUX Non-Commercial License. SceneWorks provides a public, ungated re-host, so download does not require a Hugging Face token or separate license acceptance. Generations are for non-commercial use only.

> **Hardware:** The MLX bf16 path peaks around 36 GB at 1024² on M5 Max; Q8 reduces that footprint. Off-Mac, the native Candle/CUDA lane uses the selected GPU tier.

## Prompt Shape

FLUX.2 uses an 8B Qwen3 text embedder, so write a fluent natural-language description rather than tag lists:

`subject + setting + visual details + style + composition + lighting + any text`

There is no negative prompt — FLUX.2 disallows it. Keep everything in the positive prompt and describe what you DO want.

## Build The Prompt

### Subject

Describe the subject as if captioning a finished photo. Include type, action, position, and distinguishing features.

Good: `a marine biologist examining a glowing jellyfish in a research lab tank`

### Details

Add material, texture, and atmosphere:

- `brushed copper helmet`
- `wet kelp glinting under fluorescents`
- `late-afternoon golden light through high windows`

### Style + Composition

Pick concrete style cues (photo, illustration, render) and a composition (medium shot, low angle, etc.). The model handles photoreal and stylized equally well, but doesn't infer them — say what you want.

### Text

FLUX.2 [klein] renders short legible text well. Wrap exact strings in double quotes:

`a vintage tea-tin labeled "Earl Grey No. 3"`

## Reference Editing

When you attach a reference image, the model switches to `Flux2KleinEdit` and conditions on the reference at every step (or on cached reference KV for the -kv variant). Write the prompt as a description of the *target* image, not as an instruction:

Good: `a portrait of a black cat wearing a tall purple wizard hat with gold stars, sitting on a stack of vintage books, photoreal`

Avoid: `add a wizard hat to the cat`

The 4-step distillation means the cache-on -kv variant produces results in ~13 s on M5 Max, ~2.4× faster than the base 9B at the same prompt and reference.

## Normalized Attention Guidance (NAG)

NAG steers the result away from a separate **NAG negative prompt** inside the model's attention, so
it works with classifier-free guidance (CFG) off. Enable **Normalized Attention Guidance (NAG)** in
**Sampling** and list what to avoid in **NAG negative prompt**, such as
`blurry text, extra fingers, watermark`.

- Klein runs at Guidance **1** (CFG off) by default. Keep it there: NAG needs CFG off and takes the
  place of the negative prompt.
- **Phi** sets the strength (initial **4.0**), **Alpha** blends the guided result with the unguided
  one (initial **0.25**), and **Tau** caps how far a step can be pushed (initial **2.5**). Setting
  Phi or Alpha to **0** turns NAG off.
- Keep PAG off while NAG is on.

## Defaults

- Resolution: 1024×1024 (also 768×768, 1280×720, 720×1280)
- Steps: 4 (the distillation target; longer runs don't help and aren't supported on -kv)
- Guidance: 1.0 (must stay at 1.0 on distilled klein variants)
- Quantization: Q8 (sweet spot — bf16 speed, lower memory)

## Sources

- [FLUX.2 [klein] 9B model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)
- [FLUX.2 [klein] 9B-KV model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-kv)
- [FLUX.2 blog post](https://bfl.ai/blog/flux2-klein-towards-interactive-visual-intelligence)
