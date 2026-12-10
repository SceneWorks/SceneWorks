---
id: workspaces
title: Workspaces
kind: concept
summary: A workspace holds the assets, characters, data sets and timelines for one body of work; learn what it contains and how to switch.
keywords: [workspace, project, switch, new workspace, scope, per-workspace, organize]
related: [first-workspace, getting-started, assets, characters, presets, data-sets, glossary]
appliesTo: []
---

A workspace is the container SceneWorks uses to keep one body of work together. You might have
one workspace per film, per client or per experiment. At any moment exactly one workspace is
open, and the studios read from and save into it.

Some screens and older labels in the app say "project" for the same thing, for example the
**Project** filter in the Queue and the second step of the desktop setup wizard. They mean a
workspace.

## What a workspace holds

When you open a workspace, SceneWorks loads these things for it:

- **Assets**: the images, videos and audio you generate or import. See [Assets](help:assets).
- **Characters**: the people and subjects you keep consistent across shots. See
  [Characters](help:characters).
- **Saved voices** for Audio Studio.
- **LoRAs** available to the workspace.
- **Presets** saved as workspace presets. See [Presets](help:presets).
- **Prompt batches**, which are lists of prompts to run together.
- **Training data sets**. See [Data sets](help:data-sets).
- **Person tracks** saved for replacing people in video.
- **Timelines** from the Video Editor.

Switching to another workspace replaces all of these with that workspace's own.

## What is shared across workspaces

The following do not change when you switch workspaces:

- **Models** you have downloaded. A model installed once is available everywhere. See
  [Models](help:models).
- **Settings**, including the theme, the Simple or Advanced default and saved credentials. See
  [Settings](help:settings).
- **Global presets**. A preset can be saved for one workspace or as a global preset that follows
  you everywhere.
- The **Queue**, [Generation Stats](help:generation-stats) and [Logs](help:logs). The Queue
  can list jobs from every workspace, and its **Project** filter narrows the view to one.
- **Dataset Catalogs**, which are indexed independently of any workspace.

## Switching workspaces

The workspace picker sits at the top of the sidebar in both the Simple and Advanced UI. It shows
the name of the current workspace and a count such as "3 workspaces". Choose it to open a list
of your workspaces, then choose one to open it. The current workspace is highlighted. If you
have no workspace yet, the list says "No workspaces yet — create the first one above."

When the sidebar is collapsed to icons, choosing the picker expands the sidebar first.

If the page you are on holds unsaved work, for example a data set you are editing, SceneWorks
asks before it switches so you do not lose it.

## Creating a workspace

Choose the picker, then **New workspace**. Type a name in **Workspace name**, then choose
**Create**; the button reads **Creating…** while it works. SceneWorks opens the new workspace in
Image Studio. The very first workspace is created on a dedicated screen; see
[Create your first workspace](help:first-workspace).

## Moving a data set

A training data set belongs to one workspace. To use it in another, open its options in the Data
Sets page and choose **Move to workspace…**. See [Data sets](help:data-sets).
