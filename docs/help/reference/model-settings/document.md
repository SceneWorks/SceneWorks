---
id: document-model-settings
title: Document Studio model settings
kind: reference
summary: What each Document Studio setting does, its range and default, and which models offer it.
keywords: [document settings, interleave, max images, system prompt, reference guidance]
related: [document-studio]
appliesTo: []
order: 120
---

This reference explains the settings of a Document Studio job, which the interleave models (models that write text and images together) read. Document Studio shows **Model**, **Max images**, **Reference guidance**, and, under **Advanced**, **GPU** and **System prompt**. The other settings below are part of the same job request but have no field in the studio; only a request made outside it, such as through the API, can set them. For the page itself, see [Document Studio](help:document-studio).

## Reference guidance

How closely the model sticks to the images in your storyboard frames. Higher values hold the result closer to what the frames show; lower values give your prompt more room. The slider runs from 0.5 to 2.5 and starts at 1.0; very high values tend to oversaturate rather than improve accuracy. It only takes effect when at least one frame has an image.

- **Default:** chosen by the model runtime (mode-specific image conditioning default)
- **Range:** 0.5 to 2.5, in steps of 0.1
- **Models:** all 3 Document Studio models.
- **Setting key:** `advanced.imageGuidanceScale`

## Steps

How many denoising steps the model takes to draw each image, from 1 to 100 (default 50). More steps can add detail but take longer. Document Studio does not show this field.

- **Default:** `50`
- **Range:** 1 to 100, in steps of 1
- **Models:** all 3 Document Studio models.
- **Setting key:** `advanced.numInferenceSteps`

## System prompt

The standing instruction the model reads before your brief; the default tells it how to mix text and images. It is prefilled with the default: edit it only to change that behavior, and choose **Reset to default** to undo your edits. If it is left empty, the default is used.

- **Default:** chosen by the model runtime (`INTERLEAVE_SYSTEM_MESSAGE`)
- **Models:** all 3 Document Studio models.
- **Setting key:** `advanced.systemMessage`

## Max images (advanced.maxImages)

The same image limit as **Max images**, carried inside the request's advanced settings (1 to 10, default 6). When a request sets both, this one wins. Document Studio does not show it; its **Max images** field sets the other one.

- **Default:** `6`
- **Range:** 1 to 10, in steps of 1
- **Models:** all 3 Document Studio models.
- **Setting key:** `advanced.maxImages`

## Max new tokens

The most new tokens the model may generate in one document run, from 64 to 8192 (default 2048). Document Studio does not show this field.

- **Default:** `2048`
- **Range:** 64 to 8192, in steps of 1
- **Models:** all 3 Document Studio models.
- **Setting key:** `advanced.maxNewTokens`

## Think mode

Lets the model reason step by step before answering; with the default system prompt it then generates its images inside that reasoning. It is off by default because the finished document is the deliverable, not the model's working notes. Document Studio does not show this field.

- **Default:** off
- **Models:** all 3 Document Studio models.
- **Setting key:** `advanced.thinkMode`

## Model

The model that composes your document. Only installed models that can write text and images together, such as SenseNova-U1, are listed; if none is installed, Document Studio offers to download one. A badge marks a model with an update available.

- **Default:** SenseNova-U1 8B (`sensenova_u1_8b`)
- **Models:** all 3 Document Studio models.
- **Setting key:** `interleave.model`

## Max images

The most images the model may generate for the document, from 1 to 10 (default 6). It is a ceiling, not a target: the model decides how many images the content needs, up to this number. Some quick starts change it for you; **Poster**, for example, sets it to 1.

- **Default:** `6`
- **Range:** 1 to 10
- **Models:** all 3 Document Studio models.
- **Setting key:** `interleave.maxImages`

## GPU

Which graphics card runs the job; **Auto** lets SceneWorks pick. It sits under **Advanced** and lists **Auto** plus each GPU worker SceneWorks can use. It is SceneWorks' shared GPU choice, so changing it here also changes it in the other studios.

- **Default:** `auto`
- **Models:** all 3 Document Studio models.
- **Setting key:** `interleave.requestedGpu`
