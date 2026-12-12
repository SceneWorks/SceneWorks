---
id: workspaces
title: Workspaces
kind: concept
summary: A workspace holds the assets, characters, data sets and timelines for one body of work; learn what it contains and how to switch.
keywords: [workspace, project, switch, new workspace, scope, per-workspace, global, organize]
related: [first-workspace, getting-started, assets-and-trash, characters-and-likeness, how-presets-work, datasets-and-captions, glossary]
appliesTo: []
order: 10
---

A workspace is the container SceneWorks uses to keep one body of work together. You might have
one workspace per film, per client or per experiment. At any moment exactly one workspace is
open, and the studios read from and save into it.

Some screens and older labels in the app say "project" for the same thing, for example the
**Project** filter in the Queue, the **This project** scope choices and the second step of the
desktop setup wizard. They mean a workspace.

## What a workspace holds

When you open a workspace, SceneWorks loads these things for it:

- **Assets**: the images, videos and audio you generate or import, and its trash. See
  [Assets and the trash](help:assets-and-trash).
- **Characters**: the people and subjects you keep consistent across shots. See
  [Characters and likeness](help:characters-and-likeness).
- **Saved voices** for Audio Studio's Voice Clone.
- **Workspace LoRAs**, imported or trained with the **Project** scope. See [LoRAs](help:loras).
- **Workspace presets**, saved for **This project**. See [Presets](help:how-presets-work).
- **Workspace prompt batches**, saved for **This project**. See
  [Prompt batches](help:prompt-batches).
- **Training data sets** and the training runs made from them. See
  [Data sets and captions](help:datasets-and-captions) and [Training runs](help:training-runs).
- **Recipes**: the record of how each asset was made. See
  [Recipes and replay](help:recipes-and-replay).
- **Person tracks** saved for replacing people in video.
- **Timelines** from the Video Editor.

Switching to another workspace replaces all of these with that workspace's own.

## What is shared across workspaces

The following do not change when you switch workspaces:

- **Models** you have downloaded, and **global LoRAs**. A model installed once is available
  everywhere. See [Models and downloads](help:models-and-downloads).
- **Settings**, including the theme, the Simple or Advanced default, the default quality and
  saved credentials. See [Settings](help:settings).
- **Global presets** and **global prompt batches**, saved for **All projects** or **Global**.
- **Styles**, the **Pose Library** and the **Key Point Library**. See [Styles](help:styles) and
  [Poses and key points](help:poses-and-key-points).
- **License acceptances**. See [License acknowledgment](help:license-acknowledgment).
- The **Queue**, [Generation Stats](help:generation-stats) and [Logs](help:logs). The Queue
  lists jobs from every workspace, and its **Project** filter narrows the view to one. See
  [Jobs, the queue and workers](help:jobs-and-queue).
- **Dataset Catalogs**, which are indexed independently of any workspace.

When you save something that can go either way, such as a preset, a LoRA import or a prompt
batch, SceneWorks asks for the scope. Choose the workspace scope for things that only make sense
in this body of work, and the global scope for things you want everywhere.

## Switching workspaces

The workspace picker sits at the top of the sidebar in both the Simple and Advanced UI. It shows
the name of the current workspace and a count such as "3 workspaces". Choose it to open a list
of your workspaces, then choose one to open it. The current workspace is highlighted. If you
have no workspace yet, the list says "No workspaces yet — create the first one above."

When the sidebar is collapsed to icons, choosing the picker expands the sidebar first.

If the page you are on holds unsaved work, for example a data set you are editing, SceneWorks
asks before it switches so you do not lose it. Jobs keep running when you switch: a job belongs
to the workspace it was started in, and its results land there.

## Creating a workspace

Choose the picker, then **New workspace**. Type a name in **Workspace name**, then choose
**Create**; the button reads **Creating…** while it works. SceneWorks opens the new workspace in
Image Studio. The very first workspace is created on a dedicated screen; see
[Create your first workspace](help:first-workspace).

## Moving a data set

A training data set belongs to one workspace. To use it in another, open its options on the
[Data Sets](app:LibraryDataSets) page and choose **Move to workspace…**. Its images, captions and
analysis move with it. See [Data sets and captions](help:datasets-and-captions).
