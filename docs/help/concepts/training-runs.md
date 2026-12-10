---
id: training-runs
title: Training runs
kind: concept
summary: A training run teaches a model your subject or style from a data set and produces a LoRA, a control branch or a fine-tuned checkpoint.
keywords: [training, train, training run, LoRA training, fine-tune, checkpoint, steps, samples, resume, continue training, run history, trigger phrase, output scope]
related: [training-studio, datasets-and-captions, loras, refmods, jobs-and-queue, characters-and-likeness, training-model-settings, glossary]
appliesTo: []
order: 140
---

A training run is a long job that shows a model the images in a
[data set](help:datasets-and-captions) over and over until it learns what they have in common. You
start runs in [Training Studio](app:Train) with **New training**. A run can take from minutes to
many hours, depending on the model, the number of steps and your machine, and it occupies a GPU
worker the whole time.

## What a run produces

Depending on the **Target** you pick, a run makes one of:

- **An adapter** (a [LoRA](help:loras), or a LoKr on targets that offer it). This is the usual
  choice: small, quick to train and added on top of a model at generation time. A finished adapter
  is registered in the LoRA library automatically.
- **A control branch**, which teaches a model to follow a new kind of control image.
- **A full fine-tune**, a complete new copy of the base model. It is large and always saved to the
  global model library.

**Output scope** decides whether an adapter is available in this workspace only or in all
workspaces. If the data set belongs to a character, SceneWorks offers to attach the new LoRA to
that character when the run finishes: **Attach to** *name* or **Not now**.

## The settings that matter most

- **Dataset**: the saved data set to learn from.
- **Target**: the base model to train.
- **Preset**: starting values chosen for the target; **Reset defaults** returns to them.
- **Trigger phrase**: the word that will call up what the LoRA learned in your prompts.
- **Steps**: how long to train. More steps learn more, up to the point where the model starts
  copying your images instead of generalizing.
- **Checkpoint cadence**: how often to save progress, so a stopped run can resume.
- **Sample count**, **Sample steps** and **Sample cadence**: test images the run makes as it goes,
  so you can watch it learn. A cadence of 0 turns samples off.

The **Advanced** section holds rank, learning rate, batch size and other expert settings. Each is
explained in the [Training Studio settings](help:training-model-settings) reference.

## Following a run

The run is a job in the queue (see [Jobs, the queue and workers](help:jobs-and-queue)). Training
Studio shows the runs in progress, with their sample images grouped as "Sample #N - Step S",
newest first.

- **Resume from step** *N* continues a stopped or failed run from its last saved checkpoint.
- **Restart from step 0** starts it over.
- **Continue training** adds **Additional steps** to a completed LoRA run. It makes a new run and
  keeps the original LoRA.

**Saved training runs** lists completed runs and stopped runs that can still resume, in the current
workspace. It keeps them after you clear the Queue. **Remove** takes a run off the list but keeps
its files.

## Related tools

- **RefMod** in Training Studio makes a [RefMod](help:refmods), which needs no training run.
- **Dataset Doctor** checks a data set before you train; see
  [Data sets and captions](help:datasets-and-captions).
