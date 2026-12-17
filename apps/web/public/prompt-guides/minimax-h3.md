# MiniMax-H3 Prompt Guide

## Best For

**Short clips that need sound.** MiniMax-H3 (Hailuo 3.0) is a flow-matching diffusion transformer
that generates the video **and a synchronized stereo soundtrack in the same pass** — dialogue,
footsteps, room tone, music — rather than dubbing audio on afterwards. The clip arrives already
muxed. If a shot only needs pictures, a cheaper model will get you there faster; if the sound has to
match what is on screen, this is the one that does it natively.

Two entries ship from the same family:

| Entry | What it does |
|---|---|
| **MiniMax-H3** | Text-to-video, and first and/or last frame conditioning. |
| **MiniMax-H3 References** | Reference-driven video — up to 9 images, 3 video clips and 3 audio clips (12 files total). |

> **This is the open-weights model, not the hosted Hailuo product.** Four things MiniMax's own stack
> has, these weights do not, and each one changes how you should prompt:
>
> - **H3-Context-IR**, the hosted prompt-understanding front end. Prompts here go to the model
>   verbatim, so **prompt adherence differs from the API** no matter how the port is written. Write
>   more explicitly than you would for the hosted product.
> - **H3-Regenerate-2K**, the in-context 2K upscaler. **No render from these weights is natively
>   2K.** The checkpoint's canvas budget is about 1.03 megapixels — 1344x768 at 16:9 — and a request
>   over the budget is refused rather than refitted. A 2K frame is more than twice that area, so plan
>   the shot at the sizes below — and note that the bound is the AREA, so a wider canvas buys you a
>   shorter one rather than more pixels. There is a separate video upscaler in the Studio that will
>   take a finished clip past 2K; it is a different operation with different trade-offs, and *Past
>   the canvas — the upscale route* below is where they are set out.
> - **Sparse-attention inference.** The open weights run *dense* attention, which is why renders are
>   measured in hours at the large canvas. The duration range is a separate policy;
>   dense attention makes the longer options expensive.
> - **The `<d>` dialogue markers**, and the six other special tokens the model card's examples use.
>   They are declared in the tokenizer and **do nothing** against these weights — see *Markers from
>   the upstream examples that do nothing*, below.

## Canvas And Clip Length Both Affect Cost

This is the single most important thing to internalise before your first render. Measured 50-step
timings on real weights:

| Canvas | Clip | Approx. render time |
|---|---|---|
| 576x320 | 5.17 s | ~14 minutes |
| 576x320 | 14.38 s | ~43 minutes |
| 1344x768 | 5.17 s | **~2 hours** |
| 1344x768 | 14.38 s | many hours |

The *shortest* clip at the default 1344x768 canvas already costs about two hours. The original measured
duration range is cheaper at 576x320; the added longer lengths have not been timed. **Choose the small canvas while you are still iterating on
the prompt**, and move up only once you have a shot you want at full size.

Those are **dense 50-step** timings, and they are the reference numbers — not the ones you will
usually see. The **Turbo** control is on by default and is the mitigation for exactly this table: the
same 1344x768 / 5.17 s shot that takes about two hours dense was measured at **12.6 minutes** with
the 4-step 768p adapter. It is a different sample rather than the same picture faster — see
*Turbo — The Control That Changes The Cost Table* below before you rely on it.

**Render cost and supported length are separate.** Turbo changes the number of evaluations;
longer clips still require more memory and time. The measurements above cover the original
124–345-frame range; they are not measurements of the newly admitted longer clips.

## Clip Lengths Through 20 Seconds

H3's video autoencoder requires `17n + 5` frames. SceneWorks supports twenty-two lengths from
**124 to 481 frames** at **24 fps**, or **5.17 to 20.04 seconds**. Select **481 frames** for a clip
at least 20 seconds long. A 20-second duration request aligns upward to that frame count.

The Duration menu displays the exact valid frame counts. The longer options are 362, 379, 396,
413, 430, 447, 464 and 481 frames; an explicit frame count off the lattice is rejected.
Requests above 481 frames or below 124 frames are refused. There is no still-image mode.

These longer lengths extend the original reference pipeline's 15-second policy. Canvas and
memory admission checks still apply; no new runtime or quality measurements are claimed here.

## Sizes

There is no aspect-ratio control. The canvas comes from your first keyframe's shape, or defaults to
16:9 when there is no keyframe, and every side is rounded to a multiple of 32 inside a fixed area
budget. Ratios between 1:4 and 4:1 are accepted.

| Bucket | Use |
|---|---|
| 576x320 / 320x576 | **Start here.** Fast enough to iterate on. |
| 1024x768 / 768x1024 | 4:3 and 3:4. |
| 768x768 | Square. |
| 1344x768 / 768x1344 | Full size, 16:9 and 9:16. The default, and the expensive one. |
| 1536x672 / 672x1536 | 21:9 and its transpose. Same pixel budget as full size, same cost. |

Every bucket in the table is the same fixed area budget or less — the 21:9 pair is 1,032,192 px,
byte for byte what 1344x768 is. **The bound is the area, not the long edge**, which is why a wider
canvas is not automatically a bigger one.

A keyframe is **stretched** onto the canvas, not letterboxed — crop your reference to the target
shape first or the subject will distort.

### Past The Canvas — The Upscale Route

Video Studio's **Advanced** panel carries a **Video upscale** card, and it accepts a finished H3
clip. That is the route to a frame larger than the canvas above, and it is worth being precise about
what it is: **an upscale of a sub-2K render, not native 2K.** `H3-Regenerate-2K` upsampled *inside*
the diffusion, with the model resolving detail it had generated; this runs SeedVR2 over the finished
pixels afterwards. Different operation, different artifact.

Three things to know before you reach for it:

- **The factors are 2x and 4x, and nothing between.** Two times the full 1344x768 canvas is
  2688x1536 — **larger than 2K on both axes**, not a way to land on it. There is no ~1.5x rung, so
  2K is not a target you can hit; it is a number you pass.
- **The audio is re-encoded.** H3's whole point is that the soundtrack arrives with the picture, and
  the upscale path demuxes, re-encodes to AAC and re-muxes. The clip keeps its full length — the
  truncation bug that used to shorten it was fixed — but the audio is no longer the original stream.
- **Start from a clip you have already accepted.** An upscale costs its own render and cannot fix
  composition, motion or sound, so iterate at 576x320, settle the shot at the canvas you want, and
  upscale once at the end.

This is an interim route rather than the shape of the feature. MiniMax has stated publicly, on the
model's Hugging Face discussion board, that `H3-Regenerate-2K` will be open-sourced "once this set of
technologies becomes stable" — no date attached. If that lands, native in-context 2K becomes possible
and this section is what gets replaced.

## No Negative Prompt, No Guidance

The pipeline's entire input surface is the prompt, the conditioning media, the geometry, the step
count and a seed. There is **no guidance scale and no negative prompt** — so the Video Studio shows
neither control for this model, and that is correct rather than missing. Everything you want has to
be stated positively:

- Instead of a negative "blurry, low quality" → say **"sharp, crisp focus, clean detail"**.
- Instead of a negative "no music" → say **"no non-diegetic music, room tone only"**.
- Instead of a negative "not cluttered" → say **"minimal background, single subject"**.

### Normalized Attention Guidance (NAG)

NAG is a separate kind of negative prompt that needs no unconditional pass: it pushes the clip away
from a **NAG negative prompt** inside the model's attention. Enable **Normalized Attention
Guidance (NAG)** in the **Sampling** tab and list what to avoid in **NAG negative prompt**, such as `blurry, flicker, on-screen text`.

- Guidance stays fixed; NAG does not bring it back. Positive phrasing is still the first tool.
- **Phi** sets the strength (initial **4.0**), **Alpha** blends the guided result with the unguided
  one (initial **0.25**), and **Tau** caps how far a step can be pushed (initial **2.5**). Setting
  Phi or Alpha to **0** turns NAG off.
- Keep PAG off while NAG is on.

## Writing The Prompt

Write one continuous paragraph rather than a keyword list, and — because the hosted prompt-rewriter
is not in the loop — say the quiet parts out loud. A prompt that works well names, in roughly this
order:

1. **Subject** — who or what, concretely.
2. **Action** — one clear motion that can start and finish inside the clip.
3. **Setting** — where, and the light.
4. **Camera** — shot size and movement.
5. **Look** — film stock, palette, rendering style.
6. **Sound** — see below. This is the part people forget.

> *A street violinist in a worn green coat draws a long slow bow across her instrument, standing
> under a subway station arch as commuters blur past behind her, warm tungsten light against cold
> tile, medium shot slowly pushing in, grainy 35mm film look. Audio: a single sustained violin note
> over station reverb, distant train rumble, footsteps passing close to camera.*

### Prompt the audio explicitly

The soundtrack is generated from the same prompt as the picture, so **whatever you do not describe,
the model invents**. Naming the sound is the difference between a usable take and a clip with
plausible-but-wrong ambience. Useful things to state:

- **Diegetic sound** — what the visible action makes. *Footsteps on gravel. A knife on a board.*
- **Ambience** — the space. *Empty warehouse reverb. Rain on a car roof. Quiet room tone.*
- **Voice** — if someone speaks, give the line and the delivery. *She says "not tonight", quietly,
  half-turned away.* Eleven languages are stable; short lines land better than long ones.
- **Music** — instrumentation and mood, if you want any. Say **"no music"** if you do not.
- **Perspective** — *close-miked* versus *distant and roomy* changes the mix noticeably.

## The Structured Schema — Worth Learning

MiniMax's own writing guides describe a labelled prompt format, and it is **not cosmetic**. In a
controlled A/B on identical seed, geometry and step count, the structured form produced things the
prose form could not:

- **Timed shot changes.** A prompt asking for `[Shot 2] At 00:03.000, the shot cuts to a closer
  low-angle view…` produced a hard cut within one frame of 3.000 s. The prose version of the same
  request produced no cut anywhere. **This has no prose equivalent** — it is the single strongest
  reason to use the schema.
- Measurably sharper frames, more motion, and a louder, wider, brighter soundtrack.

The useful labels:

| Label | What goes in it |
|---|---|
| `[Shot N] At MM:SS.mmm` | A timed shot. Framing, angle, and what changes at that moment. |
| `integrated_multimodal_description:` | The scene as a whole — picture and sound together. |
| `overall_soundscape:` | Diegetic sound and ambience. |
| `non_diegetic_music:` | Score, if any. *"Sustained low strings."* |
| `(S1)`, `(S2)` | Speaker identities, when more than one character talks. |

> `integrated_multimodal_description: A red fox picks its way along a snow-covered log in a spruce
> forest at dusk, snow-laden branches passing through the foreground.`
> `[Shot 1] At 00:00.000, a slow tracking medium shot follows the fox from the left.`
> `[Shot 2] At 00:03.000, the shot cuts to a closer low-angle view of the fox pausing, ears
> swivelling toward an off-screen sound.`
> `overall_soundscape: crunching snow underfoot, wind through branches, one distant crow.`
> `non_diegetic_music: sustained low strings, quiet.`

Part of the schema's advantage is simply that a structured prompt tends to be longer and more
specific, and you would get some of that from a detailed paragraph too. The timed cuts are the part
you cannot get any other way.

### Markers from the upstream examples that do nothing

The model card's prompt examples use a `<d>[English] …</d>` dialogue syntax, and its tokenizer
declares seven special markers in total:

`<d>` · `</d>` · `<|cutoff|>` · `<|lyrics_start|>` · `<|lyrics_end|>` · `<|caption_start|>` ·
`<|caption_end|>`

**None of them do anything here.** They are declared as strings in the tokenizer config, but the
open text encoder has no trained representation for them — the embedding rows they resolve to are
indistinguishable from the model's unused padding. They almost certainly belong to the withheld
H3-Context-IR front end, which is not in this loop.

**At submit time nothing strips or repairs the markers.** Whatever is in the box goes to the text
encoder as you typed it — not removed, not rewritten and not warned about. Two features can still
change what the text encoder sees, and both are things you switched on yourself:

- The **Refine** button hands your prompt *and this guide* to a language model and shows you the
  rewrite as a suggestion. The box does not change until you press **Apply** — *Keep original*
  leaves it exactly as you typed it. **A rewrite you apply is guaranteed marker-free**: the H3
  refiner is instructed never to write them, and the worker strips any that survive that instruction
  before the suggestion is shown to you. So this is the one path that removes a marker, it removes
  every one of them rather than most, and it only runs because you asked for a rewrite and then
  accepted it.
- A **Style Catalog** entry or a **preset stack** is folded into the outgoing prompt at submit time.
  There is no confirmation step: the Studio previews the composed string above the Generate button,
  and then sends it.

With no style, no stack and no applied refinement, whatever is in the box is exactly what the text
encoder sees. Either way the markers cost you prompt space and contribute nothing. **Write dialogue
as plain text instead** — name the speaker, give the line, give the delivery, exactly as in the
*Prompt the audio explicitly* section above. That works; the markup does not.

### Keep the action inside the clip

At 5–14 seconds, one completed beat is the right amount of story. "Turns and smiles" works. "Walks
across the room, opens the door, and steps outside" does not — you will get a fragment of it. If the
audio has dialogue, count it out loud: a line that takes eight seconds to say will not fit in a
5.17-second clip.

## First And Last Frame

Supply a first frame, a last frame, or both. With both, the model interpolates a plausible motion
between them; the prompt still governs style, camera and — importantly — all of the sound. Keep the
two frames in the same scene and the same shape: a large jump between them reads as a cut rather than
a move.

## References

The **MiniMax-H3 References** entry conditions on media instead:

- Up to **9 images** — subjects, characters, wardrobe, locations.
- Up to **3 video clips** — motion and pacing to imitate.
- Up to **3 audio clips** — a voice to match, or a sound bed to sit in.
- **12 files in total**, so the three lists cannot all be filled at once.

**Order is meaningful.** References are labelled in the order you supply them — `<Picture 1>`,
`<Picture 2>`, `<Audio 1>`, `<Video 1>` — and the labels are what the prompt can refer to, so
reordering the same files is a genuinely different request rather than a shuffle. Name in the prompt
what each reference is *for*: "the woman from `<Picture 1>`, in the alley from `<Picture 2>`,
speaking with the voice from `<Audio 1>`" gives the model an assignment; a bare pile of files gives
it a guess.

Unlike a first/last frame, **references do not set the canvas shape** — they are encoded at their own
resolution and the output falls back to 16:9 unless you choose a size.

## In The Film Harness

Everything above is written for the Video Studio, where you supply the references and write the
prompt yourself. The **Film** workspace and the `film-harness` CLI work differently, and the
difference matters if you are writing a shot's prompt there.

**Do not write `<Picture 1>`, `<Audio 1>` or `<Video 1>` into a film shot's prompt.** In a film the
compiler owns those labels. It writes one binding sentence per bound reference role — "The courier
is the person shown in `<Picture 1>`." — after any refinement rewrite, numbered from the shot's own
reference list, which is the same order the images are supplied in. A label written by hand or by a
rewrite names a picture the request may never supply, and cannot be checked against anything. Say
what the subject is in plain words instead; the sentence that ties it to its picture is added for
you. The same goes for a role's description: the pack states it once, and the compiler repeats it
word for word into every shot that names the role, so a shot's prompt should spend its words on what
happens rather than restating who somebody is.

**The audio sentence is added too.** Every film shot carries a required `audio` field saying what it
sounds like, written the way *Prompt the audio explicitly* above asks: the diegetic sound, the
ambience, and "No music." unless music is wanted. The compiler appends it to the dispatched prompt
as a trailing `Audio: …` sentence, so the value itself must not begin with that label or it would be
sent twice. Stating silence outright is a complete answer.

**Speech in a film shot.** When a shot places a dialogue clip, the harness speaks that line itself
onto the dialogue bus, so the words of the line stay out of `audio`; the compiler then appends a
fixed sentence — "No spoken dialogue in the generated audio; no voices on the soundtrack." — that
keeps H3 from scoring a second voice over the one already placed. It constrains the soundtrack only,
not the picture: these are exactly the shots where somebody is speaking on camera. When a shot has a
spoken line and no clip, the opposite holds and the *Voice* bullet above applies as written — the
speaker, the line and the delivery belong in `audio`, because that is the only text a voice is
scored from.

## Turbo — The Control That Changes The Cost Table

The **Turbo** control in the Advanced panel swaps in a step-distilled adapter and switches the render
to the schedule that adapter was trained on. It is **on by default**, and the reason is the table
above: at 1344x768 a measured base render took **2 h 25 m**, and the same shot with the 4-step 768p
adapter took **12.6 minutes**. On a matched 576x320 pair the measured floor was 7x.

Turbo is not "the same picture, faster". It is a **different sample** of the same prompt and seed —
on the validated shot it carried *more* detail and *more* motion than the 50-step base, but the
adapters are distilled at 544p/768p and MiniMax's own roadmap lists improving Turbo's fine detail as
open work. Turn it off for the reference schedule; leave it on for everything else.

Turbo keeps the same supported 124–481-frame range. It reduces the number of evaluations, not
the number of video or audio tokens needed for a given clip length.

Each published adapter carries its own schedule, which is why the control is a menu rather than a
switch:

| Variant | Steps | Trained for |
|---|---|---|
| **Turbo (4-step, 768p)** | 4 | The default 1344x768 canvas. The validated one, and the default pick. |
| **Turbo (8-step)** | 8 | 544p, mixed aspect ratios. Two more steps of headroom. |
| **Turbo (4-step, v0.1)** | 4 | 544p, the earlier release. |
| **Ref2VA Turbo (4-step)** | 4 | The **References** entry — it distils the reference-conditioned path. |

Two notes worth knowing:

- The menu only lists adapters you have **installed**. If it says none are installed, fetch one from
  the LoRA library — nothing else about the model changes.
- Selecting a Turbo adapter from the ordinary **LoRA picker** does exactly the same thing. They are
  one selection shown in two places, not two settings that can disagree.

## Steps

Fifty steps is the reference default and what the timings above assume. Fewer steps scale the cost
almost linearly, so 25 steps roughly halves the render — a reasonable trade while you are drafting.
Below about 20 the motion starts to smear and the audio loses definition — **unless** a Turbo adapter
is on, which is the whole point of it: those weights are distilled to land in 4 or 8.

Leaving the Steps box blank runs the model's own 50, or the selected Turbo adapter's own count. You
can still type a number over either. The 8-step adapter is documented to work at 4 as well, so that
override is a real option rather than a way to break it; the *sigma shift* is not overridable while
Turbo is on, because sampling a distilled checkpoint on a schedule it was not distilled for is
precisely what makes it look wrong.

The count is **model evaluations**. "4 steps" means the transformer runs four times.

## Quant Tiers

Three tiers ship. All three render coherently; the difference is disk and, once block streaming
lands, memory:

- **q4** (default) — smallest. Measurably softer and a little darker than bf16, but sound.
- **q8** — visually equivalent to bf16 at about half the bytes. The value pick.
- **bf16** — full precision, and by far the largest download.

The text encoder and both autoencoders are shared across every tier and across both entries, so they
download once no matter how many tiers you install.

## Sources

- [MiniMax-H3 model card](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- [Hailuo 3.0 prompting guide](https://hailuoai.video/)
- [MiniMax platform video generation docs](https://platform.minimax.io/docs/api-reference/video-generation)

Written for SceneWorks against the open-weights checkpoints. The cost table and structured-schema A/B describe measured cases. The supported frame range is
a validated geometry and admission policy; the added lengths have no new performance or quality
measurements in this guide.
