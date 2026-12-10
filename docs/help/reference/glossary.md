---
id: glossary
title: Glossary
kind: reference
summary: Short definitions of the terms SceneWorks uses, with a link to the topic where each is used.
keywords: [glossary, terms, definitions, quant tier, LoRA, RefMod, preset, asset, job, worker, take, stem, likeness, look, recipe, trashcan]
related: [getting-started, workspaces, simple-and-advanced-ui]
appliesTo: []
order: 10
---

Terms are listed alphabetically. Each entry links to the topic that explains it.

## ABC score

A song's melody, chords and structure written as text in ABC music notation. Song Lab in Audio
Studio plans a song as an ABC score before it renders the audio, and **Score (.abc)** downloads
it. See **Score version** and [Audio Studio](help:audio-studio).

## Advanced UI

The full SceneWorks workspace, with every studio, library and tool. Compare **Simple UI**. See
[Simple and Advanced UI](help:simple-and-advanced-ui).

## Approved reference

A reference picture of a character that you have marked **Approved**. Only approved references
are used to generate the character. See [Characters and likeness](help:characters-and-likeness).

## Asset

Any image, video, audio or other media file in a workspace, whether you generated it or imported
it. Assets are listed on the **Assets** page. See [Assets and the trash](help:assets-and-trash).

## Caption

The text that describes one image or clip in a training data set. A training run learns to link
the caption's words with the picture. See [Data sets and captions](help:datasets-and-captions).

## Character

A saved person, creature or object with reference images, kept so the same subject can be used
across many generations. See [Characters and likeness](help:characters-and-likeness).

## Data set

A collection of images or clips, each with a caption, used to train a LoRA or another adapter.
Data sets are built on the **Data Sets** page and belong to one workspace. See
[Data sets and captions](help:datasets-and-captions).

## Dataset catalog

An index of a large collection of images or clips kept outside SceneWorks, which you can search
and copy into data sets. Catalogs are shared by all workspaces. See
[Dataset Catalogs](help:dataset-catalogs).

## Dataset Doctor

The check that finds problems in a data set before training, such as too few images or
duplicates, and offers fixes. See [Data sets and captions](help:datasets-and-captions).

## Default quality

The setting that chooses the quant tier for any model you have not picked a tier for. **Auto**
picks the best tier that fits this machine. See [Quant tiers](help:quant-tiers).

## Discard

Moving an asset to the workspace's Trashcan. A discarded asset can be restored. See
[Assets and the trash](help:assets-and-trash).

## Exact replay

Repeating a completed image job on the same device, runtime and settings, from the Queue page. See
[Recipes and replay](help:recipes-and-replay).

## Gated model

A model whose download needs a Hugging Face access token with access granted by its owner, as
well as your acceptance of its license. See [License acknowledgment](help:license-acknowledgment).

## General preset

A preset that works with any model: prompt text to add before or after yours, a negative prompt,
an aspect ratio and a variation count. General presets can be stacked. See
[How presets work](help:how-presets-work).

## Interleave

Generating text and images together in one piece, so the pictures sit between the paragraphs
they illustrate. Document Studio needs an interleave-capable model, such as SenseNova-U1. See
[Document Studio](help:document-studio).

## Job

One unit of work SceneWorks queues for a worker: a generation, a model download, a training run
and so on. Each job has a status such as queued, running, complete or failed. See
[Jobs, the queue and workers](help:jobs-and-queue).

## Key point

One of the five face landmarks (two eyes, nose, two mouth corners) that set the angle of a head.
Key points are kept in the **Key Point Library**. See
[Poses and key points](help:poses-and-key-points).

## License acknowledgment

Your acceptance of a model's license, given on its Models page card before SceneWorks downloads or
runs it. See [License acknowledgment](help:license-acknowledgment).

## Likeness

How closely the face in a generated image matches a character's reference face, scored from 0% to
100% with a face-recognition model and shown as **Strong**, **Moderate** or **Weak likeness**. See
[Characters and likeness](help:characters-and-likeness#likeness).

## Look

A named variant of a character, such as an outfit: a note plus a chosen set of the character's
approved references. You save looks under **Saved presets** on the character's page and pick one
in the **Look** field when generating; **Default look** uses the character without a saved look.
See
[Characters and likeness](help:characters-and-likeness).

## LoRA

A small add-on file that steers a model toward a subject, style or motion, or makes it faster. You
attach LoRAs to a generation in a studio, and get them from the **Models** page or a training run.
See [LoRAs](help:loras).

## Memory admission

The check that a job fits in this machine's memory before it renders. A job that cannot fit is
refused with a message. See [Memory admission and memory target](help:memory-admission).

## Memory target

The **Memory target** slider in Settings, a soft limit on how much memory SceneWorks uses in the
desktop app. See [Memory admission and memory target](help:memory-admission#the-memory-target).

## Model

A set of downloaded weights that generates images, video or audio, or does a supporting job such
as upscaling. Models are grouped by kind on the **Models** page. See
[Models and downloads](help:models-and-downloads).

## Pose

A stick-figure skeleton of a body's position, used to make a model draw its subject in that
position. Poses are kept in the **Pose Library**. See
[Poses and key points](help:poses-and-key-points).

## Preset

A saved generation setup: a model with its prompt wrap, default settings and LoRAs, or a general
prompt add-on. A preset belongs to one workspace, or is global. See
[How presets work](help:how-presets-work) and [Presets](help:presets).

## Prompt batch

A list of prompts, with optional variables and choices, that Image Studio runs as one set of jobs.
See [Prompt batches](help:prompt-batches).

## Prompt guide

A short guide, opened with the **Prompt guide** button in a studio, that explains how to write
prompts for the selected model. See [Prompt guides and refinement](help:prompt-refinement) and
[Prompt Guides](help:prompt-guides).

## Purge

Removing an asset from the Trashcan. SceneWorks moves the file to your computer's own Trash. See
[Assets and the trash](help:assets-and-trash).

## Quant tier

How compressed a model's weights are when it runs. A lower tier uses less memory and disk, and a
higher tier is closer to the original quality. The common tiers are **Full precision (bf16)**,
**Q8 (balanced)** and **Q4 (smallest)**; some NVIDIA cards offer extra tiers. You choose a tier in
a studio with the **Quant tier** field, or set **Default quality** in Settings. See
[Quant tiers](help:quant-tiers).

## Queue

The ordered list of jobs waiting for and running on workers, with their progress. See
[Jobs, the queue and workers](help:jobs-and-queue) and [Queue](help:queue).

## Recipe

The record of the settings that made a generation, such as the model, prompt, seed and size.
**Use this recipe** on an asset loads those settings back into a studio. SceneWorks can also embed
the recipe inside generated PNG and MP4 files. See [Recipes and replay](help:recipes-and-replay)
and [Workflow embedding and sharing](help:workflow-sharing).

## Refine

Rewriting your prompt with a local language model, with **Refine my prompt** or the Simple
**Refine** tile. See [Prompt guides and refinement](help:prompt-refinement).

## RefMod

A saved reference for MiniMax-H3 renders. SceneWorks encodes your stills, videos or data sets once
into a small file and reuses it on later renders, without a training run. See
[RefMods](help:refmods).

## Score version

One saved version of a song's ABC score in Song Lab. Planning a song makes the first version;
each edit, such as a new tempo or new chords, or an imported score makes another, and you can
render any version into audio. See [Audio Studio](help:audio-studio).

## Seed

The number that starts a generation's random noise. The same seed with the same settings and model
gives the same result; an empty **Seed** field picks a new random seed each run. See
[Recipes and replay](help:recipes-and-replay).

## Simple UI

The focused SceneWorks interface, with one screen per task and fewer controls. Phones always use
it. Compare **Advanced UI**. See [Simple and Advanced UI](help:simple-and-advanced-ui).

## Stem

One separate part of a rendered song, such as the vocals or the instrumental, saved as its own
audio file next to the full mix. A take that has stems offers a download button for each. See
[Audio Studio](help:audio-studio).

## Style

A named look from the style catalog, such as a type of illustration or photography, that
SceneWorks adds to your prompt. You choose it on the **Style & look** tab in Image Studio and Video
Studio. See [Styles](help:styles).

## Take

One audio result of an Audio Studio run. A run can make several takes; each has its own card with
play, download and discard. See [Audio Studio](help:audio-studio).

## Training run

A job that trains a LoRA, a control branch or a fine-tuned model from a data set. See
[Training runs](help:training-runs).

## Trashcan

Where discarded assets wait until you restore or purge them. Each workspace, and each character,
has its own. See [Assets and the trash](help:assets-and-trash).

## Trigger word

A word a LoRA was trained to respond to. Put it in the prompt to call up what the LoRA learned.
See [LoRAs](help:loras#trigger-words).

## Utility model

A supporting model that a tool uses, such as a pose detector, a captioner or an upscaler, rather
than a model you generate with directly. See [Models and downloads](help:models-and-downloads).

## Worker

A background process that picks up jobs from the queue and runs them. A GPU worker runs
generation jobs on a graphics card. See [Jobs, the queue and workers](help:jobs-and-queue).

## Workflow embedding

Writing a generation's recipe into the PNG or MP4 file, controlled by **Include the recipe in
generated images** in Settings. See [Workflow embedding and sharing](help:workflow-sharing).

## Workspace

The container that holds one body of work: its assets, characters, data sets, timelines and
more. Some screens call it a project. See [Workspaces](help:workspaces).
