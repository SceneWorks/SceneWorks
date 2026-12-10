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

This reference lists the settings Audio Studio draws from each model's option schema. Which of them you see depends on the selected model; each section names the models that offer it. For the page itself, see [Audio Studio](help:audio-studio).

## Main settings

### Model

- **Default:** Kokoro 82M (`kokoro_82m`)
- **Models:** 13 of 15, all except Chatterbox Voice Encoder, YuE2 (Experimental).
- **Setting key:** `audio.model`

### Voice

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 1 of 15: Kokoro 82M.
- **Setting key:** `audio.voice`

### Duration

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 5 of 15: ACE-Step v1.5 XL Turbo, Kokoro 82M, MOSS SoundEffect v2, MOSS-TTS-Realtime (Streaming), MOSS-TTSD v0.5 (Multi-Speaker).
- **Setting key:** `audio.targetDurationSecs`

## Music and edit

### Language

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 11 of 15, all except Chatterbox Clone-TTS, Chatterbox Voice Encoder, OpenVoice V2, YuE2 (Experimental).
- **Setting key:** `audio.language`

### BPM

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 1 or more, in steps of 1
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.bpm`

### Key

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.musicalKey`

### Lyrics

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.lyrics`

### Region start (s)

- **Default:** chosen by the model runtime (source clip / edit mode default)
- **Range:** 0 or more, in steps of 0.1
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.editRegionStartSecs`

### Region end (s)

- **Default:** chosen by the model runtime (source clip / edit mode default)
- **Range:** 0 or more, in steps of 0.1
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.editRegionEndSecs`

### Edit strength

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 0 to 1, in steps of 0.05
- **Models:** 1 of 15: ACE-Step v1.5 XL Turbo.
- **Setting key:** `audio.editStrength`

### Sections

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 1 to 100, in steps of 1
- **Models:** 6 of 15: YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.segments`

## Advanced

### Guidance (CFG) (audio.guidance)

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Models:** 7 of 15: MOSS SoundEffect v2, YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.guidance`

### Schedule shift

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 0 or more
- **Models:** 2 of 15: ACE-Step v1.5 XL Turbo, MOSS SoundEffect v2.
- **Setting key:** `audio.schedulerShift`

### Steps

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 1 or more, in steps of 1
- **Models:** 2 of 15: ACE-Step v1.5 XL Turbo, MOSS SoundEffect v2.
- **Setting key:** `audio.steps`

### Negative prompt

- **Models:** 1 of 15: MOSS SoundEffect v2.
- **Setting key:** `audio.negativePrompt`

### Max tokens per section

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 1 to 16382, in steps of 100
- **Models:** 6 of 15: YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.maxNewTokensPerSegment`

### Repetition penalty

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Range:** 0.05 to 10
- **Models:** 6 of 15: YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.repetitionPenalty`

### Guidance (CFG) (audio.guidanceEnabled)

- **Default:** inherits the audio.guidance / provider schedule
- **Models:** 6 of 15: YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.guidanceEnabled`

### Output limiter

- **Default:** chosen by the model runtime (selected audio provider default; omission remains absent)
- **Choices:** `clamp`, `rescale`
- **Models:** 6 of 15: YuE Chinese CoT, YuE Chinese ICL, YuE English CoT, YuE English ICL, YuE Japanese / Korean CoT, YuE Japanese / Korean ICL.
- **Setting key:** `audio.outputLimiter`

### Seed

- **Models:** 13 of 15, all except Chatterbox Voice Encoder, YuE2 (Experimental).
- **Setting key:** `audio.seed`

## Model-specific editors

### Icl start secs

- **Default:** chosen by the model runtime (reference window; absent start 0, absent end uses provider window/clip end)
- **Models:** 3 of 15: YuE Chinese ICL, YuE English ICL, YuE Japanese / Korean ICL.
- **Setting key:** `audio.iclStartSecs`

### Icl end secs

- **Default:** chosen by the model runtime (reference window; absent start 0, absent end uses provider window/clip end)
- **Models:** 3 of 15: YuE Chinese ICL, YuE English ICL, YuE Japanese / Korean ICL.
- **Setting key:** `audio.iclEndSecs`

### Kind

- **Default:** required (no default)
- **Choices:** `create`, `plan`, `fromPlan`, `cover`, `renderVersion`, `decode`, `transcribe`
- **Models:** 1 of 15: YuE2 (Experimental).
- **Setting key:** `yue2.kind`
