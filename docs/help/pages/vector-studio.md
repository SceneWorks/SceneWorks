---
id: vector-studio
title: Vector Studio
kind: page
summary: Turn a raster image, or a prompt, into a scalable SVG file.
keywords: [vector, SVG, convert, StarVector, trace, logo, illustration, detail, export, create from prompt, raster model]
related: [image-studio, assets, models, queue]
appliesTo:
  - advanced:VectorStudio
  - advanced:VectorStudio/mode=convert_image#convert-image
  - advanced:VectorStudio/mode=create_from_prompt#create-from-prompt
order: 80
---

Vector Studio makes SVG graphics. Use it to convert an existing bitmap image into an SVG, or,
where the models allow it, to create an SVG from a text prompt. Each job produces an SVG plus a
PNG preview. The SVG source is never displayed in the app; you export the file instead.

SVG files stay sharp at any size, which suits logos, icons, flat illustrations and graphics
for print. Photos with fine texture convert less well: the model simplifies them into shapes.

## Main workflow

1. Pick a workflow tab: **Convert Image** or **Create from Prompt**.
2. Pick the source image, or write the prompt.
3. Choose a **Detail** level.
4. Choose **Convert to SVG** or **Create SVG**.
5. When the job finishes, choose **Export SVG** to download the file, or **View in Assets**.

## Workflow tabs

The tabs under **Vector workflow** choose what you start from:

- **Convert Image** converts an image you already have.
- **Create from Prompt** creates an SVG from a text prompt. It appears only when a raster
  image model and a vector model are both installed and ready.

The help icon in the top bar opens the section for the tab you are on.

## Convert Image

On **Convert Image**, the form works as follows.

- **Vector model** appears when more than one conversion model is installed. Pick which to
  use.
- **Project raster image** picks the source image from the workspace, or lets you import one.
- **Optional guidance** appears for models that accept text guidance. A short phrase such as
  "Preserve bold silhouettes" steers the result.
- **Detail** sets how much the model may produce. See [Detail](#detail).
- **Convert to SVG** starts the job. It is available once you pick an image.

### StarVector is unavailable

If no conversion model is ready, the page shows **StarVector is unavailable** in place of the
form, with a [download offer](help:models-and-downloads#when-a-studio-has-no-model) for each supported model and **Browse all models**. Download one,
or open [Models](help:models), then return when the download finishes; the form appears
without a reload. If StarVector is installed but still waiting for its final release check on
this machine, the message says so and conversion becomes available on its own.

## Create from Prompt

**Create from Prompt** is a two-stage workflow, not direct text-to-SVG. A raster model first
creates a hidden image from your prompt, then a vector model converts that image to SVG. A note
at the top of the form names both models and their versions.

- **Prompt** describes what to draw. Simple, flat subjects convert best.
- **Negative prompt** lists what to avoid in the raster stage.
- **Raster model** and **Vector model** choose the two models.
- **Detail** works as on **Convert Image**.
- **Create SVG** starts the job.

## Detail

**Detail** sets how large the SVG may get and how long the model may run:

- **Draft** is fastest and makes the smallest file.
- **Standard** is a middle setting.
- **Detailed** (the default) allows the largest SVG and the longest run, up to five minutes.

The line **Selected vector budget** below states the limits for the choice, as a token count and
a time. A model with lower limits of its own caps every level. When you open a recorded [recipe](help:recipes-and-replay),
**Recorded recipe** also appears and keeps the recipe's original limits.

## Results

While a job runs, a progress card appears and you can [cancel it](help:jobs-and-queue#cancel-retry-and-duplicate), or follow it in the
[Queue](help:queue). When it finishes, the result panel shows **Saved** and the file's name,
with a preview.

- **View in Assets** opens the SVG in [Assets](help:assets).
- **Export SVG** downloads the file.

If the result cannot be found, the panel reads **SVG result unavailable**, which means the asset
may have been [removed from the workspace](help:assets-and-trash#the-trashcan). If a job cannot be created, the page shows **Unable to
create SVG job** with the reason.

## Reusing a recipe

When you open a recorded vector [recipe](help:recipes-and-replay#ways-to-reuse-a-recipe), the page loads its recorded inputs: the mode, the
source or prompt, the models and the detail limits. If those models or limits are not available
any more, the page warns that the recipe cannot run and offers **Use available models and
Standard detail**.
