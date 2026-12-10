---
id: vector-studio
title: Vector Studio
kind: page
summary: Turn a raster image, or a prompt, into a scalable SVG file.
keywords: [vector, SVG, convert, StarVector, trace, logo, illustration, detail, export]
related: [image-studio, assets, models, queue]
appliesTo:
  - advanced:VectorStudio
order: 80
---

Vector Studio makes SVG graphics. Use it to convert an existing bitmap image into an SVG, or,
where the models allow it, to create an SVG from a text prompt. Each job produces an SVG plus a
PNG preview. The SVG source is never displayed in the app; you export the file instead.

## Workflow tabs

The tabs under **Vector workflow** choose what you start from:

- **Convert Image** converts an image you already have.
- **Create from Prompt** creates an SVG from a text prompt. It appears only when a raster
  image model and a vector model are both installed and ready.

## Convert Image

On **Convert Image**, the form works as follows.

- **Vector model** appears when more than one conversion model is installed. Pick which to
  use.
- **Project raster image** picks the source image from the workspace, or lets you import one.
- **Optional guidance** appears for models that accept text guidance. A short phrase such as
  "Preserve bold silhouettes" steers the result.
- **Detail** sets how much the model may produce: **Draft**, **Standard** or **Detailed**.
  **Draft** is fastest; **Detailed** allows the largest SVG and the longest run. When you open
  a recorded recipe, **Recorded recipe** also appears and keeps its original limits. The line
  **Selected vector budget** below states the limits for the choice.
- **Convert to SVG** starts the job.

If no conversion model is installed, the page shows **StarVector is unavailable** with a
download offer. Choose it, or open [Models](help:models), then return when the download
finishes.

## Create from Prompt

**Create from Prompt** is a two-stage workflow, not direct text-to-SVG. A raster model first
creates a hidden image from your prompt, then a vector model converts that image to SVG. A note
at the top of the form names both models.

- **Prompt** describes what to draw.
- **Negative prompt** lists what to avoid in the raster stage.
- **Raster model** and **Vector model** choose the two models.
- **Detail** works as on **Convert Image**.
- **Create SVG** starts the job.

## Results

While a job runs, a progress card appears and you can cancel it, or follow it in the
[Queue](help:queue). When it finishes, the result panel shows **Saved** and the file's name,
with a preview. Choose **View in Assets** to find it in [Assets](help:assets), or **Export
SVG** to download the file. If the result cannot be found, the panel reads **SVG result
unavailable**, which means the asset was removed from the workspace.

## Reusing a recipe

When you open a recorded vector recipe, the page loads its recorded inputs. If those models or limits are not available any more, the page
warns that the recipe cannot run and offers **Use available models and Standard detail**.
