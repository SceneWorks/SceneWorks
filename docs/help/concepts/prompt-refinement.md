---
id: prompt-refinement
title: Prompt guides and refinement
kind: concept
summary: Prompt guides explain how each model likes to be prompted; refinement tools rewrite your prompt with a language model.
keywords: [prompt guide, prompt, refine, refine my prompt, rewrite, Qwen rewriter, expand prompt, Anubis, prompt tips, enhance prompt, suggested rewrite]
related: [prompt-guides, image-studio, video-studio, audio-studio, styles, glossary]
appliesTo: []
order: 190
---

Every model was trained on a different kind of text, so the same words work better with some
models than others. SceneWorks helps in two ways: prompt guides tell you how to write for a model,
and refinement tools rewrite what you wrote.

## Prompt guides

A prompt guide is a short page about one model: what it understands, the order to put things in,
and example prompts. In the Advanced Image, Video and Audio studios, **Prompt guide** beside the
mode tabs opens the guide for the selected model, or a general guide for image, video or audio
when the model has none of its own. Guides ship with the app and open offline.

[Prompt Guides](help:prompt-guides) lists every guide, so you can read one before you pick a
model.

In the Simple UI, **Prompt guide** opens four general tips instead ("Lead with the subject", "Be
concrete", "Name the look", "Describe what you want") with an example.

## Refine my prompt

Refine rewrites a short or rough prompt into a fuller one using a local language model, the
**Prompt Refiner (Anubis-8B)**. The selected model's prompt guide goes along with your prompt, so
the rewrite follows that model's style.

- In the Advanced Image, Video and Audio studios, choose the **Refine** tool, then **Refine my
  prompt**. The result appears as a **Suggested rewrite**: choose **Apply** to use it or **Keep
  original**. Your prompt does not change until you apply.
- In the Simple Image and Video screens, the **Refine** tile ("AI-rewrite your prompt") replaces
  the prompt straight away, with no review step.

The refiner is a 16 GB download that SceneWorks does not install for you. The first time you
refine without it, the studio says "The prompt refinement model (16.1 GB) isn't installed yet."
with **Download refinement model**. Refining runs as a job that jumps to the front of the queue.
The rewrite differs each time, so refine again if you do not like the result.

## Model-specific rewriters

Some models have a rewriter of their own, offered in Image Studio only when it is installed:

- **Qwen rewrite** (Simple: **Qwen rewriter**) for Qwen Image 2.1. It proposes an edited prompt you
  can change before applying, and may suggest an aspect ratio (**Use this aspect ratio**).
- **Expand** (Simple: **Expand prompt**) for MiniMax-H3-Image. It expands the prompt and may
  propose a size (**Use this size**).

**Enhance prompt** in some models' settings is different again: the model's own prompt enhancer
rewrites the prompt just before it generates, and you do not see the rewrite first. It is explained in the
[Image Studio model settings](help:image-model-settings#enhance-prompt).
