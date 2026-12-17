# Qwen Image Prompt Guide

## Best For

Detailed image composition, posters, illustration, realistic photography, complex layouts, and readable text.

## Prompt Shape

Use the official Qwen-style structure:

`subject + setting + style + camera + atmosphere + detail modifiers`

For quick ideas, the simpler shape also works:

`subject + setting + style`

## Build The Prompt

### Subject

Start with the main subject and include count, age or type, action, pose, clothing, expression, and distinguishing traits.

Good: `a ceramic fox figurine wearing a tiny raincoat, standing beside a puddle`

### Details

Add concrete environmental and object details. Qwen Image benefits from precise layout and text instructions.

For text, quote the exact words and describe typography, size, and placement.

### Style

Name the visual language: `realistic photography`, `watercolor`, `3D cartoon`, `ink painting`, `post-apocalyptic`, `surreal`, `flat editorial poster`.

### Camera And Composition

Use shot size, angle, lens, and layout words:

- `extreme close-up`
- `medium shot`
- `long shot`
- `eye-level perspective`
- `bird's-eye view`
- `low angle`
- `macro lens`
- `telephoto lens`

### Lighting And Atmosphere

Describe lighting as part of the scene:

- `natural morning light`
- `soft backlight`
- `neon light after rain`
- `ambient lantern glow`

Add mood only when it maps to visible details: `serene`, `dramatic`, `playful`, `lonely`.

### Negative Prompt

Use a short negative prompt for common failures: `low resolution, blurry text, distorted hands, malformed fingers, chaotic composition, warped lettering`.

## Normalized Attention Guidance (NAG)

NAG steers the result away from a separate **NAG negative prompt** inside the model's attention, so
it works with classifier-free guidance (CFG) off. Enable **Normalized Attention Guidance (NAG)** in
**Sampling** and list what to avoid in **NAG negative prompt**, such as
`blurry text, distorted hands, warped lettering`.

- NAG replaces CFG and the ordinary negative prompt: set **Guidance** to **1** (CFG off). While NAG
  is on, the ordinary Negative prompt is hidden and not sent; your draft returns when you turn NAG
  off.
- **Phi** sets the strength (initial **4.0**), **Alpha** blends the guided result with the unguided
  one (initial **0.25**), and **Tau** caps how far a step can be pushed (initial **2.5**). Setting
  Phi or Alpha to **0** turns NAG off.
- Keep PAG off while NAG is on.

## Example Prompts

`A hand-drawn poster of three puppies playing with a blue ball on lush green grass. The top headline reads "COME PLAY BALL!" in bold rounded blue letters. A smaller subtitle below reads "Show Off Your Skills" in green. Fresh greens and sky blues, cheerful childlike illustration, centered poster layout, soft sunlight, decorative birds and stars.`

`A macro photograph of cherries in sparkling water, bubbles clinging to the fruit, clean sharp focus, commercial product lighting, cool red and clear glass color palette, shallow depth of field, high-detail realistic texture.`

## Sources

- [Qwen Cloud image prompt guide](https://docs.qwencloud.com/developer-guides/accuracy-tuning/image-generation)
- [Qwen Cloud text-to-image docs](https://docs.qwencloud.com/developer-guides/image-generation/text-to-image)
- Supplemental Qwen-style reference: [Qimagine prompt guide](https://www.qwenimagen.com/prompt-guide)
