# LTX-2.3 Prompt Guide

## Best For

Short cinematic clips, image-to-video, text-to-video, first/last-frame transitions, clip extension, and scenes with clear camera movement or dialogue.

## Prompt Shape

Write a single flowing paragraph:

`shot + scene + action over time + character details + camera movement + lighting/atmosphere + audio or dialogue`

Aim for 4 to 8 descriptive sentences. Use present tense verbs.

## Build The Prompt

### Subject

Define the character or object with visible details: age, clothing, hair, posture, facial cues, and distinguishing features.

Use physical cues instead of internal labels. Prefer `her shoulders tense and her eyes glance toward the door` over `she is nervous`.

### Scene Details

Describe surfaces, colors, weather, time of day, props, and background activity.

### Style

Use cinematic categories and visual style markers:

- `documentary`
- `film noir`
- `modern romance`
- `stop-motion`
- `hand-drawn animation`
- `fashion editorial`

### Camera Angle And Movement

Be explicit about camera behavior:

- `slow dolly in`
- `handheld tracking shot`
- `camera pans right`
- `over-the-shoulder shot`
- `static frame`

Describe what the subject looks like after the movement so the motion has a destination.

### Motion

Write action as a sequence from beginning to end. Avoid too many simultaneous actions. Keep chaotic physics simple.

### Audio And Dialogue

If the workflow supports audio/dialogue, put spoken words in quotes. Add delivery details: language, accent, volume, and tone.

### What To Avoid

Avoid overloaded scenes, conflicting lighting, too many characters, complex physics, and relying on readable logos or text.

### Normalized Attention Guidance (NAG)

NAG steers the result away from a separate **NAG negative prompt** inside the model's attention, so
it works with classifier-free guidance (CFG) off. Enable **Normalized Attention Guidance (NAG)** in
the **Sampling** tab and list what to avoid in **NAG negative prompt**, such as
`flicker, warped hands, subtitles`.

- LTX-2.3 has no Guidance control and no ordinary negative prompt; it already runs CFG off, so NAG
  is the way to push something away.
- **Phi** sets the strength (initial **4.0**), **Alpha** blends the guided result with the unguided
  one (initial **0.25**), and **Tau** caps how far a step can be pushed (initial **2.5**). Setting
  Phi or Alpha to **0** turns NAG off.
- Keep PAG off while NAG is on.

## Example Prompts

`A medium shot opens on a chef standing alone in a quiet restaurant kitchen before dawn, white jacket sleeves rolled up, flour on her hands. Warm light from the prep counter glows against stainless steel while blue morning light enters through a small window. She presses dough flat, pauses, then smiles as it rises under her palms. The camera slowly pushes in from the doorway to a close view of her hands and face. Soft room tone, a low refrigerator hum, and the faint scrape of dough on wood fill the scene.`

`A wide establishing shot shows a cyclist crossing a rain-slick bridge at night, red jacket bright against the dark river. Neon signs reflect in long streaks across the wet pavement. The rider moves from left to right while the camera tracks beside them, then gently pulls back to reveal the city skyline. Fine rain drifts through the light, with realistic motion blur and a calm cinematic mood.`

## Sources

- [LTX official prompting guide](https://docs.ltx.video/api-documentation/guides/prompting-guide)
- [LTX-2.3 prompt guide blog](https://ltx.io/model/model-blog/ltx-2-3-prompt-guide)
