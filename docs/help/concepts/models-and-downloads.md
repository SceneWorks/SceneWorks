---
id: models-and-downloads
title: Models and downloads
kind: concept
summary: A model is the set of weights a studio runs on your machine; learn where models come from, how downloads work and what a studio does when a model is missing.
keywords: [model, models, download, install, weights, checkpoint, catalog, hugging face, token, gated, linked library, import, utility model, not installed, cache]
related: [models, quant-tiers, license-acknowledgment, memory-admission, jobs-and-queue, loras, setup-wizard]
appliesTo: []
order: 40
---

A model is the trained network that turns your prompt into a picture, a clip or a sound. Its
weights are large files, often many gigabytes, and SceneWorks runs them on your own machine, so a
studio can only use a model that is installed here. Supporting jobs, such as detecting poses,
captioning images or upscaling, use their own smaller **utility models**.

Models are shared by every workspace: you download a model once and every workspace can use it.

## The catalog

SceneWorks ships a catalog of models it knows how to run. The [Models](app:Models) page lists it
by kind on the **Image Models**, **Video Models**, **Audio Models**, **Vector Models** and
**Utility Models** tabs, with separate tabs for [LoRAs](help:loras) and
[RefMods](help:refmods). Models that cannot run on this computer are marked **not on Mac** or
**not on this platform**.

Each tab opens with a **Recommended** band of the models SceneWorks suggests, above the rest of
the list. Each catalog entry shows whether it is **installed**, **missing** or **incomplete** (a
download that stopped part way).

## Downloading

**Download** on a model card queues a download job. Downloads run in the background, so you can
keep working; follow them on the card, in the setup wizard or in the [Queue](help:queue). A
download that stopped can be continued with **Resume Download**.

- Many models come in several [quant tiers](help:quant-tiers): versions of different size and
  fidelity. On the Models page you pick which tiers to download. A one-click **Download** from a
  studio, the Simple **Model Manager** or the setup wizard downloads the model's standard tier.
- Some models need you to accept their license first, and some (gated models) also need a
  Hugging Face access token. Add the token under **Service credentials** on the **Settings** tab
  of [Settings](help:settings); it takes effect after the inference worker restarts. See
  [License acknowledgment](help:license-acknowledgment).
- **Update** appears when a newer version of a model is available. The installed version keeps
  working until you update.
- **Fix** repairs an installation that is missing files.

Downloaded weights are stored in the model library, a Hugging Face cache folder on this machine.
**Model library (Hugging Face cache)** on the **Settings** tab shows where it is, and **Change…**
moves it after a restart.

## Bringing your own models

- **Use existing model library** links a folder of models you already have, so SceneWorks uses
  them where they are instead of downloading copies. If that folder goes missing, for example on
  an unplugged drive, the model is marked **needs relink**; nothing is lost.
- **Add to SceneWorks** imports a single checkpoint file.

See [Models](help:models) for these steps.

## Deleting

**Delete** on a model card removes the model and the files SceneWorks downloaded for it. The
confirmation lists any presets that still use the model. Files in a linked library are never
deleted. Deleting a single tier cannot be undone either; download it again if you need it.

## When a studio has no model

- In the Advanced UI, a studio with no usable model shows a card such as **Image Studio needs an
  image model**, with **Download** next to each recommended model and **Browse all models** to
  open the Models page. The studio opens as soon as a download finishes.
- A tool that needs an extra model says so, for example "*Feature* needs a model that isn't
  installed yet.", with **Download** and **Open the Model Manager**.
- In the Simple UI, the **Model** field reads "No image model installed" (or video, or audio).
  Download one in **Model Manager**.

## Memory

A model that is too big for your machine may install but fail when it runs. The Models page warns
with **may exceed memory** on a tier whose estimated peak is above your machine's memory. See
[Memory admission and memory target](help:memory-admission).
