---
id: audio-model-settings
title: Audio Studio model settings
kind: reference
summary: What each Audio Studio setting does, its range and default, and which models offer it.
keywords: [audio settings, speech, music, steps, guidance, lyrics]
related: [audio-studio]
appliesTo: []
order: 150
---

This reference explains the settings Audio Studio shows in its settings bar, its **Source track (extend / edit)** band and its **Advanced** section. Which of them you see depends on the tab (**Speech**, **Sound FX**, **Music** or **Voice Clone**) and on the selected model, so each section lists the models that offer it, the default, and the allowed range or choices where the model's option schema states them. For the page itself, see [Audio Studio](help:audio-studio). Leaving a field blank uses the model's own default. The **Song Lab** has its own settings, described on the Audio Studio page.

## Main settings

### Model

The audio model that makes the clip. The list shows the installed models for the current tab, and the other settings change with the model you pick. Kokoro 82M, a speech model, is the default.

- **Default:** Kokoro 82M (`kokoro_82m`)
- **Models:** 13 of 15, all except Chatterbox Voice Encoder, YuE2 (Experimental).
- **Setting key:** `audio.model`

### Voice

The speaker, for **Speech** models that ship a voice bank (today Kokoro 82M). Voices are grouped by accent and gender, and the studio selects the first voice until you choose another. For Kokoro, a voice's accent also sets American or British pronunciation.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 1 of 15: Kokoro 82M.
- **Setting key:** `audio.voice`

### Duration

Shown as **Length (s)**: how long the clip should be, in whole seconds, up to the model's maximum (for example 30 seconds for Kokoro 82M and 600 for ACE-Step v1.5 XL Turbo). Kokoro fits the speech to the length by speaking faster or slower, within half to double its natural pace. For an ACE-Step **extend** edit it is the new total length. **Voice Clone** follows the reference recording instead, and YuE songs hide it because their length follows the lyrics and **Sections**.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 5 of 15: ACE-Step v1.5 XL Turbo, Kokoro 82M, MOSS SoundEffect v2, MOSS-TTS-Realtime (Streaming), MOSS-TTSD v0.5 (Multi-Speaker).
- **Setting key:** `audio.targetDurationSecs`

## Music and edit

### Language

The language of your text: the script, the sound description or the lyrics. It appears on the **Speech**, **Sound FX** and **Music** tabs when the model lists languages, and starts on the model's first listed language. For ACE-Step it tells the model which language the lyrics are in.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 11 of 15, all except Chatterbox Clone-TTS, Chatterbox Voice Encoder, OpenVoice V2, YuE2 (Experimental).
- **Setting key:** `audio.language`

### BPM

An optional tempo in beats per minute for ACE-Step music on the **Music** tab. Leave it empty and the model picks its own tempo. YuE songs hide it.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 1 or more, in steps of 1
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.bpm`

### Key

An optional musical key for ACE-Step music on the **Music** tab, typed as text such as `C minor`. Leave it empty and the model picks its own key. YuE songs hide it.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.musicalKey`

### Lyrics

Words for ACE-Step to sing. Mark the parts with tags such as `[verse]` and `[chorus]`, or leave the box empty for an instrumental. YuE songs replace this box with their own editor of labelled sections (intro, verse, chorus, bridge, outro), which fills the lyrics the same way.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.lyrics`

### Region start (s)

For an **inpaint** or **repaint** edit of a source track, where the part to change begins, in seconds from the start of the clip. It appears once you pick a source track and one of those edits.

- **Default:** chosen by the model runtime (source clip / edit mode default)
- **Range:** 0 or more, in steps of 0.1
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.editRegionStartSecs`

### Region end (s)

For an **inpaint** or **repaint** edit, where the part to change ends, in seconds. Leave it empty to run to the end of the clip; it must be later than **Region start (s)**.

- **Default:** chosen by the model runtime (source clip / edit mode default)
- **Range:** 0 or more, in steps of 0.1
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.editRegionEndSecs`

### Edit strength

An optional weight from 0 to 1 for an edit of a source track, shown once you pick a source track. ACE-Step v1.5 XL Turbo, the only model with edits today, does not read it, so SceneWorks only saves the value with the take.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 0 to 1, in steps of 0.05
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.editStrength`

### Sections

How many of your lyric sections a YuE song sings, starting from the first: 1 to 100, default 2. The song's length follows this and the lyrics, and it can never be more than the number of sections you wrote.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 1 to 100, in steps of 1
- **Models:** 6 of 15: YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.segments`

## Advanced

### Guidance (CFG) and Guidance scale

How strongly the sound follows your prompt (classifier-free guidance). For MOSS SoundEffect v2 it shows as **Guidance (CFG)**: leave it blank for the model default of 4, or set 1 to turn guidance off, which also disables **Negative prompt**. For YuE songs it shows as **Guidance scale**: leave it blank for the default schedule (1.5 for the first section, 1.2 after), enter 1 or less to turn guidance off, or enter a higher value to use it for every section. ACE-Step has guidance built in and hides it.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 7 of 15: MOSS SoundEffect v2, YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.guidance`

### Schedule shift

Shifts the timesteps of the model's noise schedule. Leave it blank for the model's default, which the field shows: 3 for ACE-Step v1.5 XL Turbo and 5 for MOSS SoundEffect v2. Change it only when a model's prompt guide recommends a value.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 0 or more
- **Models:** 2 of 15: ACE-Step v1.5 XL Turbo, MOSS SoundEffect v2.
- **Setting key:** `audio.schedulerShift`

### Steps

How many denoising steps the model takes, on the **Sound FX** and **Music** tabs (MOSS SoundEffect v2 defaults to 100, ACE-Step v1.5 XL Turbo to 8). More steps take longer; leave it blank for the model's default. ACE-Step's **cover** edit uses its own fixed step count. Speech models and YuE songs have no steps; for YuE, **Max tokens per section** bounds the work instead.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 1 or more, in steps of 1
- **Models:** 2 of 15: ACE-Step v1.5 XL Turbo, MOSS SoundEffect v2.
- **Setting key:** `audio.steps`

### Negative prompt

Sounds to steer away from, for MOSS SoundEffect v2. It works through guidance, so the field is disabled when **Guidance (CFG)** is 1.

- **Models:** 1 of 15: MOSS SoundEffect v2.
- **Setting key:** `audio.negativePrompt`

### Max tokens per section

The most audio tokens YuE may generate for each section in its first stage: 1 to 16382, default 3000. It caps how long each section can run, so lower it to keep sections short.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 1 to 16382, in steps of 100
- **Models:** 6 of 15: YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.maxNewTokensPerSegment`

### Repetition penalty

How strongly YuE's first stage avoids repeating the same tokens: values above 1 discourage repeats, and 1 leaves sampling unchanged. The range is 0.05 to 10 and the default is 1.1.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 0.05 to 10
- **Models:** 6 of 15: YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.repetitionPenalty`

### Guidance (CFG) switch for YuE songs

Turns classifier-free guidance on or off for a YuE song. It is on by default and then uses **Guidance scale** or the default schedule. Turning it off sends a guidance of 0, which the model reads as no guidance, and disables **Guidance scale**.

- **Default:** inherits the audio.guidance / provider schedule
- **Models:** 6 of 15: YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.guidanceEnabled`

### Output limiter

How YuE keeps the finished vocal and instrumental tracks from clipping. **Clamp — hard-clip peaks** (the default) cuts off any sample above the limit; **Rescale — normalize the whole stem** turns each whole track down so its loudest peak just fits.

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Choices:** `clamp`, `rescale`
- **Models:** 6 of 15: YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.outputLimiter`

### Seed

The starting value for the model's randomness. Leave it empty for a random seed each run; enter the seed of a take you liked, with the same model and settings, to make it again.

- **Models:** 13 of 15, all except Chatterbox Voice Encoder, YuE2 (Experimental).
- **Setting key:** `audio.seed`

## Model-specific editors

### Reference start (s)

For a YuE ICL model (the checkpoints that learn from a reference song), where the part of the reference recording to learn from begins, in seconds. It sits in the **Reference** band; leave it empty to start at 0.

- **Default:** chosen by the model runtime (reference window; absent start 0, absent end uses provider window/clip end)
- **Models:** 3 of 15: YuE Chinese ICL, YuE English ICL, YuE Japanese / Korean ICL.
- **Setting key:** `audio.iclStartSecs`

### Reference end (s)

For a YuE ICL model, where the part of the reference recording to learn from ends, in seconds; it must be later than **Reference start (s)**. Leave it empty for 30 seconds: the model's default window ends there, not at the end of the clip.

- **Default:** chosen by the model runtime (reference window; absent start 0, absent end uses provider window/clip end)
- **Models:** 3 of 15: YuE Chinese ICL, YuE English ICL, YuE Japanese / Korean ICL.
- **Setting key:** `audio.iclEndSecs`

### Song Lab job kind

Which kind of job a **Song Lab** action starts; it is set by your choices, not by a field of its own. On the **Compose** tab, **Plan source** and the **Plan only (stop after the score)** checkbox decide it, and the single action button relabels to match: with the box clear it reads **Generate song** and makes a song, with the box ticked it reads **Plan the score** and stops after the score plan, and with **Plan source** set to **Restore a saved plan** it reads **Render from the saved plan** and renders from that plan. The **Cover** tab starts a cover of a recording, rendering a score version on **Scores** regenerates a whole recording from it, **Decode again** decodes an earlier run's saved output with another decoder, and **Transcribe the recording** turns a recording into a score you can review.

- **Default:** required (no default)
- **Choices:** `create`, `plan`, `fromPlan`, `cover`, `renderVersion`, `decode`, `transcribe`
- **Models:** 1 of 15: YuE2 (Experimental).
- **Setting key:** `yue2.kind`
