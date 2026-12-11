---
id: refmods
title: RefMods
kind: concept
summary: A RefMod is a reusable reference for MiniMax-H3 renders, made in seconds from your images or clips without a training run.
keywords: [RefMod, RefMods, MiniMax-H3, reference, latent, reuse, look, subject, import, training studio]
related: [refmods-guide, loras, training-runs, models, video-studio, image-studio, training-studio, glossary]
appliesTo: []
order: 90
---

A RefMod saves a set of reference images or clips in a compact form that the MiniMax-H3 models
can use again and again. You make it once from your stills, videos or a data set, and then attach
it to later renders to carry a subject or a look into them. Unlike a [LoRA](help:loras), a RefMod
needs no training run: it takes seconds to minutes to make, and the file is usually under 2 MB.

RefMods work only with the MiniMax-H3 family: MiniMax-H3 and its reference version in Video
Studio, and MiniMax-H3-Image in Image Studio. They have their own library and never appear in
the LoRA picker.

## Where you meet RefMods

- **Make one** in [Training Studio](app:Train) with **RefMod**: **One RefMod** builds a single
  RefMod, and **Batch from datasets** builds one per data set.
- **Keep and import them** on the **RefMods** tab of [Models](app:Models), where **Import
  RefMods** adds RefMod files from your computer, a folder, Hugging Face or a URL.
- **Use them** on the **RefMods** settings tab of Video Studio (up to 8 per render) or Image Studio
  (up to 16 on MiniMax-H3-Image). The tab appears only for models that accept RefMods. Choose
  **Add RefMod** to attach one, then set how strongly it applies.

A RefMod is saved for all workspaces by default, or for one workspace, in which case the picker
marks it **This project**.

## Read more

The [RefMods guide](help:refmods-guide) explains every creation setting, the extraction methods
and their tradeoffs, batch creation, import and export, and each control on the RefMods tabs.
