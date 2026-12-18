---
id: prompt-batches
title: Prompt batches
kind: concept
summary: A prompt batch runs a list of prompts, with variables and choices, as one queued set of images in Image Studio.
keywords: [prompt batch, batch, prompts, variables, list of prompts, run batch, import json, export json, saved batches, dataset batch, combinations]
related: [image-studio, data-sets, datasets-and-captions, jobs-and-queue, workspaces, glossary]
appliesTo: []
order: 170
---

A prompt batch is a list of prompts that Image Studio runs in one go, each with the current model
and settings. Use one to try a subject in many settings, render a shot list, or compare wording
side by side, without typing and generating each prompt by hand.

Batches are in the Advanced Image Studio only. Turn them on with **Batch** beside the mode tabs
("Run a list of prompts as one batch with the current settings").

## Writing a batch

Type one prompt per line under **Prompts — one per line**. A batch can also vary parts of a
prompt:

- `{{name}}` is a variable. **Variables** shows a box for its values, and each value makes a
  version.
- `{{red|blue|green}}` is an inline choice; each option makes a version.
- `{{color:red|blue}}` is a linked choice. Choices with the same label change together, so they
  must have the same number of options.
- `[1024x768]` or `[16:9]` at the start of a line sets the size for that prompt: exactly, or
  that aspect ratio at the size chosen in **Megapixels**.
- A line of `---` switches to prompts that span several lines, separated by `---`.

Every combination becomes its own image. **First prompt preview** shows the first prompt as it
will be sent, and the total reads as "*N* images" with the prompts × variations behind it.

**Tags for generated images** adds tags to every image the batch makes, which makes them easy to
find in [Assets](help:assets).

## Running a batch

The generate button reads **Run batch · N**. Above 100 images SceneWorks asks you to confirm
("That's a large batch."). Each prompt becomes its own job in the
[queue](help:jobs-and-queue), queued in order and fed in as earlier ones finish, so you can cancel
part way through. A model that can render several prompts at once may group them.

In **Edit** mode, **Batch** instead edits every image of a data set with one prompt: pick the
**Dataset** and choose **Generate · N**.

## Saving and sharing batches

Give the batch a **Batch name** and choose **Save**; **Update** saves changes to a loaded batch,
and **+ New batch** starts over. A batch is saved either **Global**, the default, for every
workspace, or for **This project**. **Saved batches** lists them; × removes one without asking.

**Export .json** writes the batch to a file and **Import .json** reads one back, for example from
another user. An imported batch opens unsaved.

A saved batch holds only prompts, variables and tags, not the model or settings.

## Batches from a data set

On the [Data Sets](app:LibraryDataSets) page, **Create prompt batch from dataset…** in **Tools**
has a vision model describe each image (description, pose, style, camera, composition, lighting
and environment) and saves the descriptions as a global prompt batch. Use it to re-create a set of
pictures with another model. See [Data sets and captions](help:datasets-and-captions).
