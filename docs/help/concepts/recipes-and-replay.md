---
id: recipes-and-replay
title: Recipes and replay
kind: concept
summary: Every generated asset keeps a recipe of the settings that made it; use it to make variations, rerun with the same seed, or replay a job exactly.
keywords: [recipe, replay, use this recipe, keep seed, seed, re-generate, exact replay, duplicate, reproduce, settings, variation]
related: [assets-and-trash, workflow-sharing, jobs-and-queue, assets, queue, image-studio, video-studio, glossary]
appliesTo: []
order: 150
---

When SceneWorks saves a generated image, clip or sound, it also saves a recipe: a record of what
made it. The recipe holds the mode, the model, the prompt and negative prompt, the seed, the size,
the LoRAs and their weights, the style, any reference images, and the other settings the studio
used. Recipes are kept with the assets in the workspace.

## Why recipes matter

A result you like is a starting point. With its recipe you can make more like it, change one
thing and try again, or come back months later and pick up where you left off, without
remembering what you typed.

## Ways to reuse a recipe

From the preview of an asset, opened in a studio or on the [Assets](app:Library) page:

- **Use this recipe** loads the settings into the studio that made the asset (Image Studio for
  images, Video Studio for clips, Vector Studio for vector drawings), so you can change them and
  generate. The **Seed** is left blank, so you get a close variation rather than a copy.
- **Keep seed**, ticked before **Use this recipe**, also restores the seed ("Reuse the exact seed
  for a byte-for-byte rerun").
- **Re-Generate** (images only) queues one more variation with a new seed, without leaving the
  preview.

From a job card on the [Queue](app:Queue) page:

- **Duplicate** queues the same job again.
- **Exact replay** (completed image jobs) repeats the job on the same device with the same runtime
  and settings, to reproduce the result as closely as possible. It refuses, and says why, when
  that is no longer possible, for example "The inference runtime changed since this run." or "The
  original worker is unavailable." Use **Duplicate** then.

## What a recipe cannot guarantee

The same seed and settings give the same result only on the same model version, quant tier and
software. After an update, or on another machine, expect a close match rather than an identical
one; only **Exact replay** checks these things.

If the recipe's model is no longer installed, Image Studio keeps it selected so you can see what
it was, and Video Studio marks the model tab **Recipe model not installed** and asks you to pick
another. If the recipe's quant tier is missing, the studio says the tier is unavailable and offers
to use the current settings instead.

## Recipes inside files

SceneWorks can also write the recipe into the image or video file itself, so it travels with the
file when you share it. Dropping such a PNG onto SceneWorks opens its recipe. See
[Workflow embedding and sharing](help:workflow-sharing).
