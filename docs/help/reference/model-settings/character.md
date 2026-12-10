---
id: character-model-settings
title: Character test settings
kind: reference
summary: What each character test setting does, its range and default, and which models offer it.
keywords: [character test, test character, look, count, resolution]
related: [characters]
appliesTo: []
order: 130
---

This reference explains the settings of a character test, the job the **Test** tab in [Characters](help:characters#test) queues to make sample images of a character. The tab shows **Prompt**, **Look**, **Model**, **Count** and **Resolution**; **Resolution** sets the width and height below. The test runs as an ordinary image job: your prompt is sent as written, and the character's reference images are not used to condition the result.

## Prompt

Describes the test images to make, such as framing, setting and lighting; it is required and can be up to 4000 characters. It starts with a neutral reference-portrait prompt. Your text is sent as written; the test adds nothing from the character's description.

- **Default:** required (no default)
- **Models:** all 51 image models.
- **Setting key:** `characterTest.prompt`

## Model

The image model that renders the test. Any installed image model can be used; the Test tab starts with the first available one. A badge marks a model with an update available.

- **Default:** Z-Image-Turbo (`z_image_turbo`)
- **Models:** all 51 image models.
- **Setting key:** `characterTest.model`

## Count

How many test images one run makes, from 1 to 8 (default 4).

- **Default:** `4`
- **Range:** 1 to 8
- **Models:** all 51 image models.
- **Setting key:** `characterTest.count`

## Width

The width of the test images in pixels (256 to 4096, default 1024). The Test tab sets it through **Resolution**, which offers 768 x 768, 1024 x 1024 (the default), 1280 x 720 and 720 x 1280.

- **Default:** `1024`
- **Range:** 256 to 4096
- **Models:** all 51 image models.
- **Setting key:** `characterTest.width`

## Height

The height of the test images in pixels (256 to 4096, default 1024). The Test tab sets it through **Resolution** together with the width.

- **Default:** `1024`
- **Range:** 256 to 4096
- **Models:** all 51 image models.
- **Setting key:** `characterTest.height`

## GPU

Which graphics card runs the test. The Test tab has no field for it: the test uses SceneWorks' shared GPU choice, the one the studios' GPU fields set, and **Auto** lets SceneWorks pick.

- **Default:** `auto`
- **Models:** all 51 image models.
- **Setting key:** `characterTest.requestedGpu`

## Look

Files the test under one of the character's saved looks, so its images are recorded with that look; **Character defaults** uses none. The look is recorded only: its description is not added to your prompt, so describe the outfit or styling in the prompt if you want it to show.

- **Models:** all 51 image models.
- **Setting key:** `characterTest.lookId`
