---
id: training-studio
title: Training Studio
kind: page
summary: Train a LoRA or other adapter from a captioned data set, continue earlier runs, or build a RefMod reference.
keywords: [training, LoRA, train, fine-tune, preset, target, steps, rank, RefMod, continue training]
related: [data-sets, characters, models, queue, image-studio, video-studio]
appliesTo:
  - advanced:Train
order: 60
---

Training Studio turns a captioned data set into a trained adapter, such as a character or
style LoRA. It also resumes earlier runs and builds RefMods, which are saved reference
latents you reuse in Image Studio and Video Studio. Prepare your images and captions first in
[Data Sets](help:data-sets), then come here to configure and start the run.

The page needs an open workspace. Without one it shows **No workspace open** and asks you to
create or select one. If SceneWorks is locked, it shows **Pairing required** instead. Training also needs a downloaded base
model; when none is installed the page shows **Training needs a trainable base model** with a
download offer (see [Models](help:models)).

A row at the top chooses the action: **New training**, **Continue training** and **RefMod**.

## New training

**New training** shows the **Configure the run** panel. Its hint summarizes the flow: pick a
captioned data set from the Data Sets library, choose a target and a preset, then queue the
plan. The **Data Sets** button in the panel header jumps to the library. A ready indicator in
the header shows whether the current settings can start a run.

### Main settings

- **Dataset** picks a saved data set (**Select a saved dataset** until you choose one).
- **Target** picks what you train and on which base model. Targets that cannot run on a Mac
  are marked as such in the list.
- **Preset** picks a set of defaults for the target. If the target has none, the field shows
  **Target defaults**.
- **Quality** picks a quality preset.
- **LoRA name** names the output. For targets that produce a full model it reads **Base
  checkpoint name**, and for ControlNet targets **Control branch name**.
- **Trigger phrase** is the word or phrase you use in prompts to call up what was trained.
- **Steps** sets how long the run trains.
- **Checkpoint cadence** sets how often checkpoints are saved. **Output scope** chooses where
  the result is stored; a full base fine-tune always enters the global model library, and
  only adapters can be limited to one project.
- **Sample count**, **Sample steps** and **Sample cadence** control the preview images made
  during training. **Sample cadence** is in training steps, and 0 turns samples off. Some
  targets hide these fields.
- **Caption dropout** appears for MOSS targets. It is the fraction of training examples that
  have their caption left out, so 0.05 means 5%.

Some targets show extra notes or controls here, such as a **Memory floor** estimate, a
**Use LoRA instead** shortcut on targets that default to a full fine-tune, and the **LTX-2.5
prepared workflow** settings. When a model needs a licence, the **Base model licence** notice
asks you to acknowledge it before you can start.

### Advanced

**Advanced** is collapsed by default, and its hint says that cleared values fall back to the
preset default. It holds the finer settings, depending on the target: **Requested GPU**,
**Rank**, **Alpha**, **Batch size**, **Gradient accumulation**, **Network type**, **Base
tier**, **Optimizer**, **Learning rate** and **LR scheduler**. Some targets add loss and
masking options, and **Multi-resolution buckets**, which opens **Resolution buckets**. Square
rows train every image at each listed resolution; width × height rows, offered for MOSS
targets, train each image only in the row closest to its shape. Choose **Use width × height
buckets** (or **Use square buckets**) to switch the row format.

### Dataset Doctor

Above the buttons, a **Dataset Doctor** readout summarizes the quality of the chosen data
set. Findings are advisory, but a data set the Doctor marks as blocked (too few images or a
fatal flag) stops training. See [Data Sets](help:data-sets#dataset-doctor) for what it checks.

### Starting a run

Choose **Reset defaults** to restore the preset values, or **Start training** to queue the run.
The button reads **Queuing** while the job is sent. Configuration errors appear under
**Configuration errors**. Progress for running jobs appears under **Training in progress**,
and you can cancel from there or from the [Queue](help:queue).

When a run for a character's data set finishes, an offer headed **Training complete** asks
whether to attach the new LoRA to that character. Choose **Attach to** the character's name
or **Not now**. See [Characters](help:characters).

## Model settings

[Training Studio settings](help:training-model-settings) explains each training setting:
what it does, its range and default, and which training targets offer it.

## Continue training

**Continue training** lists **Saved training runs**: completed LoRA runs you can extend with
more steps, and runs that were canceled, interrupted or failed after saving a checkpoint, which
you can resume. Clearing the Queue does not remove them. **Refresh runs** reloads the list,
**Load more runs** pages further back, and removing a run asks you to confirm with **Remove
run**. Some stopped runs offer **Resume in New training**, which opens the run in the **New
training** form so you can choose its target and data set.

## RefMod

**RefMod** builds a MiniMax-H3 reference that you save once and reuse in Video Studio and
Image Studio. The [RefMods guide](help:refmods-guide) covers every setting. Choose **One RefMod** to build from a list of sources, or **Batch from
datasets** to make one RefMod per training data set with the same settings.

- **Sources** lists what goes into the RefMod, in order. Use **Add images or GIFs**, **Add
  videos**, **Add dataset** or **Add folder** (a folder of the workspace under assets/ or
  training/datasets/). Reorder or remove rows with the buttons on each.
- **Details** holds **Name**, **Concept**, **Description** and **Tags**.
- The settings tabs are **Preset**, **Method & size**, **Video frames**, **Mask** and
  **Loading**. **Preset** saves and reuses settings (**Save as new preset**, **Update
  preset**, **Rename preset**, **Delete preset**, **Reset to identity preset**). **Method &
  size** sets **Method**, **Short edge (px)**, **Token budget**, **Repetition**, and, for
  some methods, **Fit** and canvas size.
- **Plan** shows the expected token count before you commit. **Save to** chooses **Global
  library (every project)** or **This project only**.

Choose **Create RefMod** (or **Create** and the count in batch mode). When it is ready, **Use
in Video Studio** and **Use in Image Studio** open it there, and **Saved RefMods are on the
Models page** leads to the library of saved ones.
