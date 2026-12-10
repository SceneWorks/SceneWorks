---
id: glossary
title: Glossary
kind: reference
summary: Short definitions of the terms SceneWorks uses, with a link to the topic where each is used.
keywords: [glossary, terms, definitions, quant tier, LoRA, RefMod, preset, asset, job, worker]
related: [getting-started, workspaces, simple-and-advanced-ui]
appliesTo: []
order: 10
---

Terms are listed alphabetically. Each entry links to the topic that uses it most.

## Advanced UI

The full SceneWorks workspace, with every studio, library and tool. Compare **Simple UI**. See
[Simple and Advanced UI](help:simple-and-advanced-ui).

## Asset

Any image, video or audio file in a workspace, whether you generated it or imported it. Assets
are listed on the **Assets** page. See [Assets](help:assets).

## Character

A saved person or subject with reference images, kept so the same face can be used across many
generations. Characters are made and managed in **Characters**. See
[Characters](help:characters).

## Data set

A collection of images and captions used to train a LoRA. Data sets are built on the **Data
Sets** page and belong to one workspace. See [Data sets](help:data-sets).

## Job

One unit of work SceneWorks queues for a worker: a generation, a model download, a training run
and so on. Each job has a status such as queued, running, completed or failed. See
[Queue](help:queue).

## LoRA

A small add-on file that changes how a model renders, for example to reproduce a character or a
style. You add LoRAs from the **Models** page, and attach them to a generation in a studio. See
[Models](help:models) and [Training Studio](help:training-studio).

## Model

A set of downloaded weights that generates images, video or audio, or does a supporting job such
as upscaling. Models are grouped by kind on the **Models** page, where you download, update and
delete them. See [Models](help:models).

## Preset

A saved bundle of a model, prompt scaffold, default settings and LoRAs that you can apply to a
studio in one step. A preset belongs to one workspace, or is global and follows you everywhere.
See [Presets](help:presets).

## Prompt guide

A short guide, opened with the **Prompt guide** button in a studio, that explains how to write
prompts for the model you have selected. See [Image Studio](help:image-studio).

## Quant tier

How compressed a model's weights are when it runs. A lower tier uses less memory and runs
faster, and a higher tier is closer to the original quality. The common tiers are **Full
precision (bf16)**, **Q8 (balanced)** and **Q4 (smallest)**; some machines offer extra tiers.
You choose a tier in a studio with the **Quant tier** field, or set a default under **Default
quality** in Settings, where **Auto** picks the best tier that fits your machine. See
[Models](help:models) and [Settings](help:settings).

## Queue

The ordered list of jobs waiting for and running on workers, with their progress. See
[Queue](help:queue).

## Recipe

The record of the settings that made a generation, such as the model, prompt, seed and size.
**Use this recipe** on an asset loads those settings back into a studio. SceneWorks can also
embed the recipe inside generated PNG files; see **Include the recipe in generated images** in
[Settings](help:settings).

## RefMod

A saved reference for MiniMax-H3 renders. SceneWorks encodes your stills, videos or data sets
once into a small file and reuses it as reference on later renders, without a training run. You
build RefMods in Training Studio and choose them in Image Studio or Video Studio. See
[Training Studio](help:training-studio).

## Simple UI

The focused SceneWorks interface, with one screen per task and fewer controls. Phones always use
it. Compare **Advanced UI**. See [Simple and Advanced UI](help:simple-and-advanced-ui).

## Style

A named look, such as a type of illustration or photography, that you add to a prompt in
**Style & look** in Image Studio and Video Studio. See [Image Studio](help:image-studio).

## Worker

A background process that picks up jobs from the queue and runs them. A GPU worker runs
generation jobs on a graphics card. Worker cards on the Queue page show each GPU's memory and
load, and **Restart** under Inference worker in Settings restarts one. See [Queue](help:queue).

## Workspace

The container that holds one body of work: its assets, characters, data sets, timelines and
more. See [Workspaces](help:workspaces).
