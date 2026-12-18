# Anima Prompt Guide

Anima 2B (CircleStone Labs) is an anime text-to-image model. It follows the
**danbooru / booru tag convention** rather than natural-language sentences.

## Convention

- Write **comma-separated tags**, not prose.
- **Lowercase**, and use **spaces, not underscores** (`blue hair`, not `blue_hair`).
- Prefix **artists** with `@` (`@artist_name` → `@artistname`).
- Order tags roughly as:

  `[quality / meta / year / safety] [character count] [character] [series] [@artist] [general tags]`

## Prefixes

- **Positive prefix:** `masterpiece, best quality, score_7, safe,`
- **Negative prefix:** `worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration`

The negative prefix is pre-seeded into the negative-prompt box; the positive prefix
is a good way to open your prompt.

## Prompt weighting

Weighting works and needs to be **strong** to register — e.g. `(chibi:2)`. Weights
are applied to the model's T5 query tokens, so a heavier multiplier than you might use
on other models is expected.

## Variants

- **Anima 2B** — the base model (30 steps, CFG 4.5).
- **Anima 2B Aesthetic** — aesthetic fine-tune (30 steps, CFG 4.5).
- **Anima 2B Turbo** — merged CFG-free few-step student (10 steps).

Default sampler is ER-SDE-3 (`er_sde`) with a flow-match schedule (shift 3.0).

## Normalized Attention Guidance (NAG)

NAG steers the result away from a separate **NAG negative prompt** inside the model's attention, so
it works with classifier-free guidance (CFG) off. Enable **Normalized Attention Guidance (NAG)** in
**Sampling** and list what to avoid in **NAG negative prompt**, such as
`worst quality, low quality, extra fingers, watermark`.

- NAG replaces CFG and the ordinary negative prompt: on Anima Base and Aesthetic set **Guidance** to
  **1** (CFG off); Anima Turbo already runs at Guidance 1. While NAG is on, the ordinary Negative
  prompt is hidden and not sent; your draft returns when you turn NAG off.
- **Phi** sets the strength (initial **4.0**), **Alpha** blends the guided result with the unguided
  one (initial **0.25**), and **Tau** caps how far a step can be pushed (initial **2.5**). Setting
  Phi or Alpha to **0** turns NAG off.
- Keep PAG off while NAG is on.

## License

Distributed under the CircleStone Labs Non-Commercial License v1.2 — generations are
for non-commercial use only.

- [Anima model card (CircleStone Labs)](https://huggingface.co/circlestone-labs/Anima)
