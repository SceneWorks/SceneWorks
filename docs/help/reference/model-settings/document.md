---
id: document-model-settings
title: Document Studio model settings
kind: reference
summary: What each Document Studio setting does, its range and default, and which models offer it.
keywords: [document settings, interleave, max images, size, system prompt, reference guidance]
related: [document-studio]
appliesTo: []
order: 120
---

This reference explains the settings Document Studio shows for a document job, which the interleave models (models that write text and images together) read. The studio shows **Model**, **Size**, **Max images** and **Reference guidance**, and, under **Advanced**, **GPU** and **System prompt**. For the page itself, see [Document Studio](help:document-studio).

## Reference guidance

How closely the model sticks to the images in your storyboard frames. Higher values hold the result closer to what the frames show; lower values give your prompt more room. The slider runs from 0.5 to 2.5 and starts at 1.0; very high values tend to oversaturate rather than improve accuracy. It only takes effect when at least one frame has an image.

- **Default:** chosen by the model runtime (mode-specific image conditioning default)
- **Range:** 0.5 to 2.5, in steps of 0.1
- **Models:** all 1 Document Studio models.
- **Setting key:** `advanced.imageGuidanceScale`

## System prompt

The standing instruction the model reads before your brief; the default tells it how to mix text and images. It is prefilled with the default: edit it only to change that behavior, and choose **Reset to default** to undo your edits. If it is left empty, the default is used.

- **Default:** chosen by the model runtime (`INTERLEAVE_SYSTEM_MESSAGE`)
- **Models:** all 1 Document Studio models.
- **Setting key:** `advanced.systemMessage`

## Model

The model that composes your document. Only installed models that can write text and images together, such as SenseNova-U1, are listed; if none is installed, Document Studio offers to download one. A badge marks a model with an update available.

- **Default:** SenseNova-U1 8B Infographic V3 (`sensenova_u1_8b_infographic_v3`)
- **Models:** all 1 Document Studio models.
- **Setting key:** `interleave.model`

## Max images

The most images the model may generate for the document, from 1 to 10 (default 6). It is a ceiling, not a target: the model decides how many images the content needs, up to this number. Some quick starts change it for you; **Poster**, for example, sets it to 1.

- **Default:** `6`
- **Range:** 1 to 10
- **Models:** all 1 Document Studio models.
- **Setting key:** `interleave.maxImages`

## Width (Size)

**Size** sets the width and height of the document's images together, from the image sizes the interleave model supports: 1536 × 1536 (square), 2048 × 1152 (the default) and 1152 × 2048, 1888 × 1248 and 1248 × 1888, or 1760 × 1312 and 1312 × 1760. This is its width, 2048 pixels by default.

- **Default:** `2048`
- **Models:** all 1 Document Studio models.
- **Setting key:** `interleave.width`

## Height (Size)

The height of the size chosen under **Size**, 1152 pixels by default. **Width (Size)** above lists the sizes.

- **Default:** `1152`
- **Models:** all 1 Document Studio models.
- **Setting key:** `interleave.height`

## GPU

Which graphics card runs the job; **Auto** lets SceneWorks pick. It sits under **Advanced** and lists **Auto** plus each GPU worker SceneWorks can use. It is SceneWorks' shared GPU choice, so changing it here also changes it in the other studios.

- **Default:** `auto`
- **Models:** all 1 Document Studio models.
- **Setting key:** `interleave.requestedGpu`
