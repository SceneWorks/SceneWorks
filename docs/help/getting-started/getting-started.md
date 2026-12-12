---
id: getting-started
title: Getting started
kind: task
summary: Follow a first session from setup to your first image, video and audio, and find where the results go.
keywords: [getting started, first run, tutorial, first image, first video, first audio, setup, begin, overview]
related: [setup-wizard, first-workspace, simple-and-advanced-ui, first-image, first-video, first-audio, workspaces, models-and-downloads, assets-and-trash, jobs-and-queue]
appliesTo: []
order: 0
---

This topic walks through a first session with SceneWorks. Each step names the topic that
explains it in full.

## 1. Set up

What you see first depends on how you run SceneWorks.

- In the desktop app, the first launch opens the [Setup wizard](help:setup-wizard). It offers
  starter models to download and then asks you to name your first workspace.
- In other setups, or if you have no workspace yet, SceneWorks shows
  [Create your first workspace](help:first-workspace). Name a workspace to continue.

A [workspace](help:workspaces) is where SceneWorks keeps your images, videos, characters and
timelines. You can create more later from the workspace picker at the top of the sidebar.

## 2. Choose Simple or Advanced

SceneWorks has two interfaces for the same features. The Simple UI shows one focused screen per
task, and the Advanced UI shows every control. Use the **Simple** and **Advanced** switch at the
bottom of the sidebar to change, or set a default in [Settings](help:settings). On a phone you
always get the Simple UI. See [Simple and Advanced UI](help:simple-and-advanced-ui).

New install? SceneWorks opens in the Advanced UI. The walkthroughs below give the steps for both.

## 3. Download a model

A studio needs at least one installed model before it can generate. If you used the setup
wizard, the models you ticked are already downloading in the background.

- In the Advanced UI, a studio with no usable model shows a card such as **Image Studio needs an
  image model**, with a **Download** button for each recommended model and **Browse all models**
  for the full list on [Models](app:Models).
- In the Simple UI, the studio's **Model** field reads, for example, **No image model
  installed**. Open **Model Manager** in the sidebar and choose **Download** on a model.

Downloads run as jobs, so you can watch them in the [Queue](help:queue). A big model can take a
while. Some models ask you to accept their license first, and some need a Hugging Face access
token saved in Settings. See [Models and downloads](help:models-and-downloads) and
[License acknowledgment](help:license-acknowledgment).

## 4. Make your first image, video and audio

Each walkthrough names the buttons and fields in both interfaces:

- [Your first image](help:first-image): describe a picture and generate variations.
- [Your first video](help:first-video): render a clip from a description, or animate a still.
- [Your first audio](help:first-audio): speech, sound effects or music from text.

## 5. Find your results

Everything you generate is saved as an [asset](help:assets-and-trash) in the current workspace.
Open **Assets** to browse, preview and reuse your results; see [Assets](help:assets). To watch a
job that is still running, or find out why one is waiting, open the Queue; see
[Jobs, the queue and workers](help:jobs-and-queue).

A generated image or video keeps a record of the settings that made it, called its recipe. Open
it in the preview and choose **Use this recipe** to load those settings back into the studio.
See [Recipes and replay](help:recipes-and-replay).

## 6. The first time you generate

The first time you start a generation, SceneWorks asks **Include the recipe in generated
images?** Choose **Ok, got it** to embed the prompt and settings in the files it saves, or **No
thanks!** to leave them out. Your generation then continues. You can change this later in
Settings. See [Workflow embedding and sharing](help:workflow-sharing).

## Next steps

- Read the concepts, starting with [Quant tiers](help:quant-tiers), [LoRAs](help:loras) and
  [Characters and likeness](help:characters-and-likeness).
- Read the [Glossary](help:glossary) for short definitions of the terms SceneWorks uses.
- Open [Help](help:help) at any time from the question-mark button in the top bar to read about
  the page you are on.
