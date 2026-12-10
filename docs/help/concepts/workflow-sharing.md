---
id: workflow-sharing
title: Workflow embedding and sharing
kind: concept
summary: SceneWorks can embed the recipe of a generation inside the PNG or MP4 file, so anyone who drops the file onto SceneWorks can see and reuse how it was made.
keywords: [workflow, embed, embedding, share, sharing, recipe in file, PNG, MP4, metadata, privacy, drop, drag and drop, Civitai, include the recipe, save a copy without the workflow]
related: [recipes-and-replay, settings, assets, assets-and-trash, loras, glossary]
appliesTo: []
order: 160
---

A generated file can carry its own [recipe](help:recipes-and-replay). When embedding is on,
SceneWorks writes the prompt, the settings, the model and the LoRAs into each PNG image and MP4
clip it generates. Share the file and the recipe goes with it: another SceneWorks user can drop
it onto the app to see how it was made and run it again, and image galleries such as Civitai can
read the prompt and settings.

## Turning it on or off

The switch is **Include the recipe in generated images**, under **Sharing** on the **Settings** tab
of Advanced [Settings](help:settings) and on the Simple **Settings** screen. It is on unless you
turn it off, applies to all workspaces, and takes effect from the next generation. Despite its
label, it covers both PNG images and MP4 videos.

The first time you generate, SceneWorks holds the generation and asks **Include the recipe in
generated images?**

- **Ok, got it** turns embedding on and continues.
- **No thanks!** turns it off and continues.
- **Go to settings** cancels that generation and opens the setting.

Turning embedding off does not change files already saved. To share an existing PNG without its
recipe, use **Save a copy without the workflow…** in the asset's preview or right-click menu; it
writes a copy and leaves the asset alone. This works for PNG images only.

## What travels in the file

Settings lists the details under the switch. In short, the file carries:

- your prompt and negative prompt exactly as written, including any style and prompt-batch text;
- the seed of that image;
- the model, style and LoRA names, LoRA weights and download sources, and fingerprints of the
  model and LoRA files;
- the size, sampler, steps, guidance and other settings; for video, the length, frame rate and
  motion;
- pose, hand and face coordinates from a Pose Library selection;
- what kinds of input images it used, and how many.

It does not carry your user or machine name, timestamps, the input images themselves, or the ids
of your workspace, jobs and assets.

Think about the prompt before sharing: it travels word for word.

## Opening a shared file

Drag a PNG with an embedded recipe onto SceneWorks, outside any drop area. A panel opens, titled
**Workflow found**, showing the **Mode**, **Model**, **Resolution**, **Seed** and **Prompt**, and
a report of what this install has:

- Each model, LoRA, RefMod, style and input image is marked **Ready**, **Not downloaded**,
  **Missing**, **You supply it** or **Not restored**.
- Under **What this needs from you**, **Download** fetches a missing model or LoRA, **Model to use
  instead** lets you choose a substitute (the result will differ), and **Choose an image…** fills
  in input images, which a shared file never contains.

Then choose **Use this workflow** to load it into the studio, with the file's seed. **Import the
image too** also adds the file to the current workspace's assets; dropping alone adds nothing.

An imported image that carries a recipe shows **Use this recipe** in its preview, which opens the
same panel.

Dropping an MP4 does not open its recipe: on drop, SceneWorks reads PNG files and
`.sceneworks-workflow.json` workflow files only.
