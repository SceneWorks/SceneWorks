---
id: training-studio
title: Training Studio
kind: page
summary: Train a LoRA or other adapter from a captioned data set, continue earlier runs, or build a RefMod reference.
keywords: [training, LoRA, train, fine-tune, preset, target, steps, rank, RefMod, continue training, resume, Dataset Doctor, ControlNet, Iris]
related: [data-sets, training-model-settings, refmods-guide, characters, models, queue, image-studio, video-studio]
appliesTo:
  - advanced:Train
  - advanced:Train/gate=setup#before-you-start
  - advanced:Train/action=new#new-training
  - advanced:Train/action=continue#continue-training
  - advanced:Train/action=refmod#refmod
  - advanced:Train/refmod=single#one-refmod
  - advanced:Train/refmod=batch#batch-from-datasets
order: 60
---

Training Studio turns a [captioned data set](help:datasets-and-captions) into a trained adapter, such as a character or
style [LoRA](help:loras). It also resumes [earlier runs](help:training-runs) and builds [RefMods](help:refmods), which are saved reference
latents you reuse in Image Studio and Video Studio. Prepare your images and captions first in
[Data Sets](help:data-sets), then come here to configure and start the run.

The usual workflow:

1. Build and caption a data set in [Data Sets](app:LibraryDataSets) and save it.
2. Open Training Studio. **New training** is selected.
3. Pick the **Dataset**, the **Target** (what you train, on which base model) and a **Preset**.
4. Name the result in **LoRA name** and set a **Trigger phrase** you will type in prompts.
5. Check the [Dataset Doctor](#dataset-doctor) readout and fix anything that blocks training.
6. Choose **Start training**. Watch the run under [Training in progress](#training-in-progress)
   or on the [Queue](help:queue).

## Before you start

The page shows a message instead of its controls in these cases:

- **Pairing required** appears while SceneWorks is locked. Unlock it to load your data sets.
- **No workspace open** appears when no workspace is selected. Training data sets and runs
  belong to a workspace; see [Workspaces](help:workspaces).
- **Training needs a trainable base model** appears when none of the base models the training
  targets use is [downloaded](help:models-and-downloads). Choose **Download** beside a model to install it, **Browse all
  models** to open [Models](app:Models), and follow the download on the card that appears. The
  page opens once a base model is installed. While the model list is still loading, the page
  shows **Initializing models…** instead. **Continue training** and **RefMod** stay available
  without a base model, so you can still see your saved runs and build RefMods. The help icon
  opens this section while the message covers the page.

## Choose an action

A row at the top of the page chooses what you do:

- **New training** configures and starts a new run. See [New training](#new-training).
- **Continue training** lists saved runs you can extend or resume. See
  [Continue training](#continue-training).
- **RefMod** builds a MiniMax-H3 reference instead of training. See [RefMod](#refmod).

The help icon in the top bar opens the section for the action you have selected.

## New training

**New training** shows the **Configure the run** panel. Its hint summarizes the flow: pick a
captioned data set from the Data Sets library, choose a target and a preset, then queue the
plan.

### Configure the run

- **Data Sets** (in the panel header) opens the [Data Sets](app:LibraryDataSets) page, where you
  build and caption data sets.
- The pill beside it reads **Ready** when the run can start, or **Needs input** when a value is
  missing or wrong. The reason appears under [Configuration errors](#configuration-errors).
- **Training target registry unavailable** appears when SceneWorks could not load the list of
  training targets. A warning above it gives the reason.

### Main settings

These fields form the plan of [the run](help:training-runs#the-settings-that-matter-most). The
[Training Studio settings](help:training-model-settings) reference lists each one's default,
range and the targets that offer it.

- **Dataset** picks a saved data set (**Select a saved dataset** until you choose one). Only
  saved data sets are listed; save a new one in Data Sets first.
  ([reference](help:training-model-settings#dataset))
- **Target** picks what you train and on which base model, such as a Z-Image-Turbo LoRA or an
  SDXL LoRA. The target decides which other settings appear. A target this machine cannot run
  is greyed out and marked **not on Mac (Cuda only)** or **Apple Silicon only**.
  ([reference](help:training-model-settings#target))
- **Preset** picks a tested set of defaults for the target, such as a character or style
  recipe. If the target has no presets, the field shows **Target defaults**.
  ([reference](help:training-model-settings#preset))
- **Quality** picks a quality tier of the preset. Choosing a tier swaps in the matching preset,
  so it changes several values at once. When the preset has only one tier, the field is read-only.
  ([reference](help:training-model-settings#quality))
- **LoRA name** names the output, which is how it appears in the LoRA library. It reads **Base
  checkpoint name** when the run produces a full model, and **Control branch name** for a
  ControlNet target. ([reference](help:training-model-settings#lora-name))
- **Trigger phrase** is the [word or phrase you put in prompts](help:loras#trigger-words) to call up what was trained.
  Use something unusual, such as `miraStyle`, so it does not clash with ordinary words. Iris
  depth and restoration targets have no trigger phrase.
  ([reference](help:training-model-settings#trigger-phrase))
- **Steps** sets how long the run trains. More steps learn more, but too many can overfit a
  small data set. ([reference](help:training-model-settings#steps))
- **Checkpoint cadence** sets how many steps pass between saved checkpoints. A checkpoint lets
  you resume a run that stopped. ([reference](help:training-model-settings#checkpoint-cadence))
- **Output scope** chooses whether the result is available in every workspace or only this
  one. A full base fine-tune always enters the global model library, so for those the field
  only explains that. ([reference](help:training-model-settings#output-scope))
- **Sample count** sets how many preview images each sample round makes.
  ([reference](help:training-model-settings#sample-count))
- **Sample steps** sets the denoising steps of each preview image. For the MOSS Image SFT
  target the hint explains that 8 steps use its fast acceleration LoRA, and 30 or 50 suit an
  ordinary check. ([reference](help:training-model-settings#sample-steps))
- **Sample cadence** sets how often, in training steps, preview images are made. 0 turns
  samples off, even when sample prompts are set.
  ([reference](help:training-model-settings#sample-cadence))
- **Caption dropout** appears for MOSS targets. It is the fraction of training examples that
  have their caption left out, so 0.05 means 5%. Training some steps without a caption helps the
  model follow prompts of any length. ([reference](help:training-model-settings#moss-caption-dropout))

Iris depth and restoration targets hide the sample fields, because those targets make no
preview images.

### Target notes and required models

Depending on the target, notes and extra controls appear under the main settings:

- **Memory floor** estimates the memory the run needs on this machine. A machine below the
  floor is [refused before the model loads](help:memory-admission#if-a-job-is-refused). On a Mac the floor must fit after the memory macOS
  and the app keep for themselves.
- **Use LoRA instead** appears for Iris restoration, whose default is a full fine-tune. It
  switches the run to a lighter LoRA and shows that option's memory floor.
- **Iris depth training** and **Iris restoration training** sections hold **Start from** and
  the task's own options. **Check dataset** checks every item of the data set before you train
  and lists the items that would be refused or skipped. **Iris depth options** (or **Iris
  restoration options**) holds the finer settings and **Resume a previous run**. Depth maps,
  valid masks and degraded inputs are attached in Data Sets, on the
  [Training extras](help:data-sets#training-extras) tab.
- **LTX-2.5 prepared workflow** appears for LTX-2.5 video targets. **Workflow** picks the
  training recipe and fills in the **Video** and **Audio** condition fields below it.
  **Validation recipe** holds the validation video's **Width**, **Height**, **Frames**, **FPS**
  and **Steps**, its guidance (**Video CFG scale**, **Audio CFG scale**, **Video STG scale**,
  **Audio STG scale**, **Guidance rescale**, **Video modality guidance**, **Audio modality
  guidance**), **STG block** (the transformer block, 0 to 47, that spatiotemporal guidance
  perturbs) and **Generate validation audio**
  ([reference](help:training-model-settings#validation-recipe)). The condition fields (each condition's probability, **Tensor
  key**, **Temporal boundary**, **Spatial region (y1,x1,y2,x2)**, **Spatial scale factor** and
  **Temporal scale factor**) can be edited, but the trainer refuses any value other than the one
  the workflow filled in. Leave them as **Workflow** sets them.
  ([reference](help:training-model-settings#workflow))
- **Base model licence** appears when [the base model's licence](help:license-acknowledgment) also covers what you train from
  it. Read it with **Review license**, then tick **Accept …; adapters inherit it.** Start stays
  disabled until you accept.
- **ControlNet training** explains that a control target renders a condition, such as a pose,
  from each image of the data set and trains a control branch instead of a LoRA.
- A notice such as "Pose ControlNet training needs a model that isn't installed yet" appears
  when the run needs a [helper model you have not downloaded](help:models-and-downloads#when-a-studio-has-no-model): the pose detector for pose ControlNet
  training, the de-distill training adapter, or the SAM3 person segmenter for subject masks.
  Choose **Download** in the notice, or open Models. Start stays disabled until the model is
  installed.

### Advanced

**Advanced** is collapsed by default. Its hint, **cleared values → preset default**, means an
empty field uses the preset's value. Which fields appear depends on the target. Each has a
section in the [Training Studio settings](help:training-model-settings) reference:

- **Requested GPU** picks the GPU on a machine with several (**Auto** lets the scheduler
  choose). ([reference](help:training-model-settings#requested-gpu))
- **Rank** and **Alpha** set the adapter's size and strength.
  ([Rank](help:training-model-settings#rank), [Alpha](help:training-model-settings#alpha))
- **Seed** (MOSS targets) fixes the random seed; the **Randomize seed** button picks a new one.
  ([reference](help:training-model-settings#seed))
- **Batch size** is the number of images per step.
  ([reference](help:training-model-settings#batch-size))
- **Gradient accumulation** adds the gradients of this many steps together before the weights
  change once, so the run trains as if the batch were **Batch size** × this value without the
  memory of a larger batch. Its tooltip calls these "optimizer steps"; the steps it counts are
  training steps, and **Steps** still counts steps, not updates.
  ([reference](help:training-model-settings#gradient-accumulation))
- **Network type** picks LoRA, LoKr or a full base fine-tune where the target offers them.
  **LoKr factor** and **MOSS target modules** appear for the network types that use them.
  ([Network type](help:training-model-settings#network-type),
  [LoKr factor](help:training-model-settings#lokr-factor),
  [MOSS target modules](help:training-model-settings#moss-target-modules))
- **Base tier** picks the [precision](help:quant-tiers) of the frozen base model during training.
  ([reference](help:training-model-settings#base-tier))
- **Optimizer**, **Learning rate**, **Weight decay**, **LR scheduler** and **LR warmup steps**
  control how the weights change. The `adamw8bit` choice is accepted, but SceneWorks' own
  trainers run it as ordinary full-precision AdamW.
  ([Optimizer](help:training-model-settings#optimizer),
  [Learning rate](help:training-model-settings#learning-rate),
  [Weight decay](help:training-model-settings#weight-decay),
  [LR scheduler](help:training-model-settings#lr-scheduler),
  [LR warmup steps](help:training-model-settings#lr-warmup-steps))
- **Timestep type**, **Timestep bias** and **Loss type** shape which noise levels a step trains
  on and how the error is measured.
  ([Timestep type](help:training-model-settings#timestep-type),
  [Timestep bias](help:training-model-settings#timestep-bias),
  [Loss type](help:training-model-settings#loss-type))
- **De-distill adapter** picks the version of the adapter some distilled base models need
  during training. ([reference](help:training-model-settings#de-distill-adapter))
- **Resolution** is the training size. ([reference](help:training-model-settings#resolution))
- **Precision** is the number format used while training; a full fine-tune may fix it.
  ([reference](help:training-model-settings#precision))
- **Guidance scale** and **Sample prompts** control the preview images. Leave **Sample prompts**
  empty to use prompts built from the trigger phrase; write one prompt per line otherwise.
  ([Guidance scale](help:training-model-settings#guidance-scale),
  [Sample prompts](help:training-model-settings#sample-prompts))
- **Source options (JSON)** appears for FLUX.3 targets and takes that trainer's extra options.
  ([reference](help:training-model-settings#source-options-json))
- **Iris training options** and **Curriculum, alignment and ranks** appear for the Iris 3B
  target. **Official stage preset** applies a published training stage. An Iris checkbox that
  you have not touched sends nothing, so the trainer's own default applies even while the box
  shows unticked. ([reference](help:training-model-settings))

### Training techniques

The check boxes below the Advanced fields turn on optional techniques. Each is off by default
unless the preset turns it on, and only the ones the target supports appear:

- **Cache VAE latents** and **Cache text embeddings** (MOSS targets) keep encoded images and
  captions in memory instead of encoding them again each epoch.
  ([VAE latents](help:training-model-settings#cache-vae-latents),
  [text embeddings](help:training-model-settings#cache-text-embeddings))
- **Gradient checkpointing** saves memory at the cost of speed. When the target or this machine
  cannot use it, a note says so instead.
  ([reference](help:training-model-settings#gradient-checkpointing))
- **Weight noise** and **Gradient noise** add small random noise during training to reduce
  overfitting on a small data set. **Weight noise sigma** sets how strong the noise added to the
  weights after each update is, relative to each weight tensor's size (0.0125 is suggested).
  **Gradient noise eta** sets the starting strength of the noise added to each gradient (0.01
  is suggested), and **Gradient noise gamma** how fast it fades over the run (larger fades
  faster; 0.55 is the default).
  ([Weight noise sigma](help:training-model-settings#weight-noise-sigma),
  [Gradient noise eta](help:training-model-settings#gradient-noise-eta),
  [Gradient noise gamma](help:training-model-settings#gradient-noise-gamma))
- **Multi-resolution buckets** opens [Resolution buckets](#resolution-buckets).
  ([reference](help:training-model-settings#multi-resolution-buckets))
- **Depth anchoring**, **Body proportion loss**, **Body shape loss**, **Surface normals loss**,
  **Identity loss**, **Face landmark loss**, **VAE anchor loss** and **E-LatentLPIPS loss** add
  an extra check of each prediction against the training image, such as its depth or face.
  Turning one on shows its weight, its noise window (**window min**, **window max**) and **every
  N steps**. Most need extra models installed. Some add their own fields:
  - **Depth model** (Depth anchoring) picks the Depth Anything V2 model that judges depth.
    ([reference](help:training-model-settings#depth-model))
  - **Include head proportions** (Body proportion loss) also compares nose-to-shoulders height
    and ear-to-ear width. ([reference](help:training-model-settings#include-head-proportions))
  - **Body shape cosine gate** (Body shape loss) counts the loss only once the predicted body
    shape is already this similar to the reference.
    ([reference](help:training-model-settings#body-shape-cosine-gate))
  - **Normals on the subject only** (Surface normals loss) averages the loss over each image's
    subject mask; missing masks are made with SAM3 when training starts.
    ([reference](help:training-model-settings#normals-on-the-subject-only))
  - **Identity gate (min similarity)** (Identity loss) skips steps whose predicted face is not
    yet this similar to the reference, so shapes that are not faces are never pushed.
    **Identity reference** chooses what each face is pulled toward: **Average of all images**
    (steadier) or **Each image's own face**.
    ([gate](help:training-model-settings#identity-gate-min-similarity),
    [reference](help:training-model-settings#identity-reference))

  ([Depth anchoring](help:training-model-settings#depth-anchoring-weight),
  [Body proportion](help:training-model-settings#body-proportion-weight),
  [Body shape](help:training-model-settings#body-shape-weight),
  [Surface normals](help:training-model-settings#surface-normals-weight),
  [Identity](help:training-model-settings#identity-loss-weight),
  [Face landmark](help:training-model-settings#face-landmark-loss-weight),
  [VAE anchor](help:training-model-settings#vae-anchor-weight),
  [E-LatentLPIPS](help:training-model-settings#e-latentlpips-weight))
- **Subject-masked loss** weights the person in each image more than the background, using a
  subject mask per image. **Background weight** and **Subject weight** set the two weights. A
  line shows how many images have a mask; images without one get a mask made with SAM3 when
  training starts, or choose **Generate subject masks** to make them now.
  ([reference](help:training-model-settings#subject-masked-loss))

### Resolution buckets

**Multi-resolution buckets** replaces the single **Resolution** with a list of rows, each with
its own **Repeats** count per epoch. Square rows train every image at each listed resolution;
width × height rows, offered for MOSS targets, train each image only in the row closest to its
shape. Choose **Use width × height buckets** (or **Use square buckets**) to switch the row
format. **Add bucket** adds a row and **Remove** deletes one.

### Dataset Doctor

Above the buttons, a **Dataset Doctor** readout summarizes the [quality of the chosen data
set](help:datasets-and-captions#checking-a-data-set): a headline (**Ready to train**, **Trainable — a few things to check** or **Not ready to
train**), meters for technical quality and, once analyzed, variety, caption match and aesthetic
score, and a one-line summary. One-step fixes appear when they apply, with the count of
images they change: **Remove** *N* **duplicates (keeps the sharpest)**, **Upscale** *N*
**low-res images**, **Smart-crop** *N* **images**, **Strip metadata from** *N* **images**, and
the analysis buttons **Analyze photos** and **Check faces** (person data sets). Findings are advisory, but a data set the Doctor marks **Not ready to train** (too
few images or a fatal problem) stops training. Review each finding in Data Sets; see
[Dataset Doctor](help:data-sets#dataset-doctor).

### Configuration errors

**Configuration errors** lists values that stop the run, such as a field outside its range, a
blocked data set or a licence that is not accepted. The fields it names are outlined. Fix them
and **Start training** becomes available.

### Reset defaults and Start training

- **Reset defaults** restores the preset's values in every field.
- **Start training** queues the run. It reads **Queuing** while the job is sent.

### Training in progress

Running [jobs](help:jobs-and-queue) appear under **Training in progress**, each with its progress, stage, elapsed
time and preview images as they are made. Choose **Cancel** to stop a run, or manage it from
the [Queue](help:queue). Select a preview image to view it full size.

### Training complete

When a run for a character's data set finishes, an offer headed **Training complete** asks
whether to [attach the new LoRA to that character](help:characters-and-likeness#what-a-character-holds). Choose **Attach to** the character's name
or **Not now**. The LoRA is already in your library either way; attaching links it to the
character, and the character's **Test** tab uses it. To use it in a studio, add it in that
studio's LoRA picker. See [Characters](help:characters).

## Model settings

[Training Studio settings](help:training-model-settings) explains each training setting:
what it does, its range and default, and which training targets offer it.

## Continue training

**Continue training** lists [**Saved training runs**](help:training-runs#following-a-run): completed LoRA runs you can extend with
more steps, and runs that were canceled, interrupted or failed after saving a checkpoint, which
you can resume. [Clearing the Queue](help:jobs-and-queue#clearing-the-list) does not remove them. When the workspace has none, the list
says **No completed or recoverable stopped LoRA runs in this workspace yet.**

Each run card offers the actions that apply to it:

- **Continue training** (completed LoRA runs) opens **Additional steps**. The line under it
  shows the old and new total. **Start continued run** queues a new linked run; the original
  LoRA is kept, and the learning-rate schedule uses the new total. **Cancel** closes the form.
- **Resume from step** *N* continues a stopped run from its last checkpoint.
- **Restart from step 0** runs the run again from the beginning.
- **Resume in New training** (stopped Iris runs) opens the run in [New training](#new-training)
  with its target and data set selected, so you can review the settings before resuming. If
  the run's target is gone, the card says so instead.
- **Remove** permanently takes the run off this list and the Queue after you confirm with
  **Remove run** (or keep it with **Keep run**). It can no longer be continued or resumed from
  here, but a completed run's LoRA stays in your library.

**Refresh runs** reloads the list, and **Load more runs** shows older runs.

## RefMod

**RefMod** builds a MiniMax-H3 [RefMod](help:refmods): a saved reference latent you make once and reuse in
Video Studio and Image Studio. It is a separate job, not a training run. The
[RefMods guide](help:refmods-guide) covers every setting in depth, and each **Guide** link on
the panel opens it at the matching section.

The **Create a RefMod** panel has two modes, chosen at its top right.

### One RefMod

**One RefMod** builds a single RefMod from a list of sources.

- **Sources** lists what goes into the RefMod, in order. Use **Add images or GIFs**, **Add
  videos**, **Add dataset** (then **Choose images** to use only some of its images; **Select
  all**, **Clear**, search by name and **Use** *N* **images**) or **Add folder** (a folder of the
  workspace under assets/ or training/datasets/, added with **Add this folder**). Reorder rows
  with **Move earlier** and **Move later**, and remove one with **Remove**. Each row shows what
  the engine plans to take from it. See
  [Sources and their order](help:refmods-guide#sources-and-their-order).

### Batch from datasets

**Batch from datasets** makes one RefMod per training data set, all with the same settings.
Tick the data sets under **Training datasets**, rename each RefMod in its name field, and use
**Choose images** to limit which images a data set contributes. When the workspace has no data
sets, the list says **This project has no training datasets yet.** See
[Batch creation and recovery](help:refmods-guide#batch-creation-and-recovery).

### Details

**Details** holds **Name** (single mode only), **Concept**, **Description** and **Tags**. The
concept and description build the prompt hint Video Studio offers; tags are added after the
automatic ones. See [Concept, description and tags](help:refmods-guide#concept-description-and-tags).

### RefMod settings

The settings tabs under the panel shape how the RefMod is made. A dot on a tab means its values
differ from the selected preset. The (i) beside each field explains it, and its **Learn more**
link opens the matching guide section.

#### Preset

**Creation preset** applies a full recipe. Built-in presets are read-only. Type a **Preset
name**, then **Save as new preset**, or for your own presets **Update preset**, **Rename
preset** and **Delete preset**. **Reset to identity preset** returns to the default recipe.
See [Presets](help:refmods-guide#presets).

#### Method & size

**Method** is **Encode (full-resolution latent)**, **Pooled (training, no refinement)** or
**Refined (training + refinement)**. **Short edge (px)**, **Token budget** and
**Repetition** set the size and length of the reference. Pooled and refined RefMods add **Pool
height**, **Pool width**, **Refinement steps** and **Refinement learning rate**; encode RefMods
add **Canvas** (with **Canvas width** and **Canvas height** for a fixed size) and **Fit**. See
[Method: encode, pooled or refined](help:refmods-guide#method-encode-pooled-or-refined).

#### Video frames

**Latent frames per video**, **Frame snap** and **Near-duplicate threshold** control how video
sources are sampled. See [Video frames](help:refmods-guide#video-frames).

#### Mask

**Mask** chooses **No mask**, **One mask for every source** (pick it with **Select mask**),
**One mask per source (in order)** (pick them with **Select masks**; single mode only), or
**Each dataset item's subject mask**. **Background retention (masked)** sets
how much of the masked-out area survives. See [Subject masks](help:refmods-guide#subject-masks).

#### Loading

**Folder max items**, **Max frames per video**, **Max edge (px)** and **GIFs** cap what is read
from folders, videos and GIFs. See [Loading caps](help:refmods-guide#loading-caps).

### Plan

**Plan** shows the expected token count and any warnings before you commit, or what is still
missing (**Add sources to preview the RefMod.**). In batch mode it reports how many data sets
are planned. See [The preview](help:refmods-guide#the-preview).

A note under the plan names the model that supplies the VAE encoder. If none is installed, it
says which download creating the RefMod starts; **Open Models** opens [Models](app:Models).
See [Which model you need](help:refmods-guide#which-model-you-need).

### Create RefMod

**Save to** chooses **Global library (every project)** or **This project only**. Choose
**Create RefMod** (or **Create** *N* **RefMods** in batch mode); a RefMod needs a name first.
When it is ready, **Use in Video Studio** and **Use in Image Studio** open it there, and **Saved
RefMods are on the Models page** opens the library of saved ones.

Running and finished RefMod jobs appear under **RefMod creation**, with **Cancel** and **Retry**.
A batch job lists each RefMod it made, with buttons to use it.
