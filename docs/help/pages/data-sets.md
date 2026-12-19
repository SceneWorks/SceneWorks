---
id: data-sets
title: Data Sets
kind: page
summary: Build, caption and check the image or clip collections you train on, then send them to Training Studio.
keywords: [data set, dataset, captions, caption, training images, doctor, duplicates, holdout, Parquet, subject masks, training extras, prompt batch, edit pairs]
related: [training-studio, characters, assets, dataset-catalogs, models]
appliesTo:
  - advanced:LibraryDataSets
  - advanced:LibraryDataSets/gate=setup#before-you-start
  - advanced:LibraryDataSets/add=file#file
  - advanced:LibraryDataSets/add=library#asset-library
  - advanced:LibraryDataSets/add=character#character
  - advanced:LibraryDataSets/add=dataset#dataset
  - advanced:LibraryDataSets/dialog=add#add-images-dialog
  - advanced:LibraryDataSets/dialog=parquet#import-parquet-dataset
  - advanced:LibraryDataSets/dialog=caption#captioner
  - advanced:LibraryDataSets/dialog=prompt-batch#create-prompt-batch-from-dataset
  - advanced:LibraryDataSets/dialog=rename-files#rename-files-in-order
  - advanced:LibraryDataSets/dialog=move#move-to-workspace
  - advanced:LibraryDataSets/dialog=references#edit-pairs
  - advanced:LibraryDataSets/doctor=findings#dataset-doctor
  - advanced:LibraryDataSets/filter=missing#caption-filters
  - advanced:LibraryDataSets/filter=flagged#caption-filters
  - advanced:LibraryDataSets/filter=duplicates#caption-filters
  - advanced:LibraryDataSets/tab=grid#images--captions
  - advanced:LibraryDataSets/tab=extras#training-extras
order: 110
---

Data Sets is where you assemble a [training collection](help:datasets-and-captions): the images (or video clips) and a
caption for each one. Use it before you open [Training Studio](help:training-studio), which
trains from the data set you save here. It also fits other jobs that need a captioned
collection, such as turning images into a [prompt batch](help:prompt-batches#batches-from-a-data-set).

The usual workflow:

1. Choose **New dataset** in the selector and type a name.
2. Use **Add images** to bring in images from your library, from files or from a character.
3. Use **Caption** to write a caption for every image, then read and correct them.
4. Choose **Create dataset** to save it. The [Dataset Doctor](#dataset-doctor) then checks the
   images and lists anything to fix.
5. Open [Training Studio](app:Train) and pick the data set there.

Video data sets are built from kept clips in [Dataset Catalogs](help:dataset-catalogs); this
page shows their clips and captions but does not add clips.

## Before you start

The help icon opens this section while one of these messages covers the page.

- **Pairing required** appears while SceneWorks is locked. Unlock it to load your data sets.
- **No workspace open** appears when no workspace is selected. Data sets belong to a workspace;
  see [Workspaces](help:workspaces).
- **Training needs a trainable base model** appears when none of the training targets' base
  models is downloaded, because data sets exist to be trained on. Download one from the list,
  or choose **Browse all models**. See [Before you start](help:training-studio#before-you-start)
  in Training Studio.
- **No training datasets yet** appears when the workspace has no data sets. Open the dataset
  selector and pick **New dataset** to start one.

## Choosing and naming a data set

The breadcrumb starts at **Data sets**, followed by the **Select dataset** selector. Pick an
existing data set (each shows its item count), or choose **New dataset** to start one. Type the
name in **Name this dataset…**; for a saved data set, the pencil button (**Rename dataset**)
focuses the name field. The line under the name shows whether it is an **Image dataset** or a
**Video dataset**, how many images or clips it holds, its version, and a **Training Studio**
link. A chip shows the [character](help:characters-and-likeness) the data set belongs to, when it has one. Adding images from
the [Character](#character) tab links the data set to that character.

### Save dataset

A status label shows **Draft** for a new data set, **Unsaved changes** while you have edits
(with a **Discard** button that reverts them to the last save), and **Saved** otherwise. Choose
**Create dataset** (new) or **Save dataset** to write it to disk. Caption edits, added and
removed images, holdout choices and edit pairs all count as unsaved changes until you save.
**Dataset errors** under the button lists images that can no longer be used, for example
because they were [trashed](help:assets-and-trash#the-trashcan).

### Dataset options

**Dataset options** (the three-dot menu) holds:

- **Rename**, which focuses the name field.
- **Move to workspace…**, which opens [Move to workspace](#move-to-workspace). Save or discard
  changes first.
- **Refresh from disk**, which reloads the list of data sets.
- **Delete dataset…**, which permanently deletes the data set with all its images and captions
  after you confirm.

### Move to workspace

The **Move to workspace** dialog [moves the data set](help:workspaces#moving-a-data-set), with its images, captions and analysis
data, to the workspace you pick in **Destination workspace**. Its character link is cleared,
because characters belong to a workspace. Choose **Move dataset**, or **Cancel**.

## Add images

**Add images** brings images into an image data set:

- **From the library…** opens the [Add images dialog](#add-images-dialog) on
  [Asset Library](#asset-library).
- **From files (images + .txt/.json captions)…** opens it on [File](#file).
- **Import Parquet shards…** opens [Import Parquet dataset](#import-parquet-dataset). It needs a
  name and an empty data set; its tooltip says which is missing.

## Add images dialog

The **Add images to dataset** dialog has four tabs. On the [File](#file) tab, files are added
to the data set as soon as they upload. On the other tabs nothing is added until you confirm:
the footer counts your selection, and **Add** adds it. **Done** closes the dialog.

### File

Drag image files onto the drop area, or choose files. A .txt or .json file with the same name
as an image is read in as its caption. The images upload and join the data set at once, with no
confirm step; **Cancel import** stops a long upload. Images the data set cannot take stay
selected on the [Asset Library](#asset-library) tab.

### Asset Library

Shows the images in your workspace library that are not in the data set yet. Select the ones
you want. Character Studio test images and Pose or Key Point library images are not listed here.

### Character

Pick a **Character** to list its images, including its Character Studio outputs. Adding from
this tab links the data set to the character, which tells the Dataset Doctor what kind of set
it is and lets Training Studio offer to attach the trained [LoRA](help:loras) to the character.

### Dataset

Pick another **Dataset** of the workspace and select images from it to copy into this one.

### Import Parquet dataset

**Import Parquet dataset** reads LAION-style rows of image URLs and captions from local Parquet
files, downloads the images and adds them to the empty data set. The Parquet files stay where
they are.

- **Parquet file or folder** is the path on the machine running SceneWorks; **Browse** picks it
  in the desktop app.
- **URL column** and **Caption column** name the columns to read. **Extra caption columns**
  keeps more columns as named captions, which Iris training can choose from.
- **Caption category preset (heuristic)** fills **Include any caption term** and **Exclude any
  caption term**. These filters search the caption text before download; they are fast but do
  not look at the image.
- **Images to import**, **Minimum edge** and **Concurrent fetches** set how many images to get,
  the smallest acceptable size, and how many downloads run at once.

Choose **Start import**. Imports can be resumed; failed or undersized URLs are skipped, so you
may get fewer images than asked for. Large imports can take hours and much disk space.

## Caption

**Caption** has two commands:

- **Caption all images…** [captions the data set](help:datasets-and-captions#captions).
- **Re-caption mismatched images…** captions only the images that the Dataset Doctor found do
  not match their caption. It is unavailable until some are flagged.

Both open the [Captioner](#captioner). You can also edit a caption directly on each image's
card, or re-caption one image with its **Re-caption** button.

### Captioner

The **Captioner** dialog writes captions with a vision model.

- **Method**: **Joy Caption**; **SenseNova-Loop-9B**, offered when the catalog has a [tier](help:quant-tiers) of
  it for this machine (a tier that is not installed shows **not installed** and a download
  offer); or **Metadata fallback**. Despite its name, **Metadata fallback** does not read image
  metadata: it hides the options below, and the job it queues runs Joy Caption with the settings
  last chosen for it.
- **Mode**: **Full description**; **Subject only (clothing, expression, pose)**, which
  describes only what changes between images and leaves out the background and fixed identity
  traits; or **Trigger words only**, which makes each caption exactly its trigger words and runs
  no model.
- **Trigger words** (comma-separated) are added to every image that has none of its own.
- **Tier** (SenseNova-Loop-9B) or **Model** (Joy Caption) picks the model; **GPU** picks the GPU.
  A tier this platform cannot run shows **Unavailable**, with the note "This tier is unavailable
  on this platform.", and the run stays disabled.
- **Type**, **Length**, **Character name** and **Caption prompt** shape the full description.
  **Character name** replaces the person in captions when **Use character name** is ticked.
- **Temperature**, **Top P** and **Max tokens** control how the model writes. Lower temperature
  gives plainer, more repeatable captions.
- SceneWorks automatically selects the caption model's memory strategy based on available device memory.
- **Re-caption images that already have a caption** also replaces existing captions. Without
  it, only images with no caption are captioned.
- The check boxes at the bottom (**Use character name**, **Avoid fixed traits**, **Include
  lighting**, **Include camera angle**, **Keep it PG** and so on) add instructions to the
  caption prompt.

On a Mac, if the default Joy Caption model is [not installed](help:models-and-downloads#when-a-studio-has-no-model), the dialog says so and offers
**Download captioning model**; the run stays disabled until it is installed. The notice does not
appear when **Model** names a custom model path. The run button reads **Caption missing**,
**Re-caption all**, **Re-caption mismatched** or **Re-caption image**, depending on what you
started from. **Cancel** and **Close** close the dialog without captioning.

## Subject masks

**Subject masks** segments the person in every image with SAM3 to make a mask for each one.
Some training techniques, such as subject-masked loss, use these masks. It is available once
the data set is saved and has images. When masks exist, the count line shows how many images
are masked, and **Show masks** draws them over the thumbnails (**Hide masks** removes them).

## Tools

**Tools** holds data-set-wide actions:

- **Create prompt batch from dataset…** opens
  [Create Prompt Batch from Dataset](#create-prompt-batch-from-dataset). Save the data set
  first.
- **Rename files in order…** opens [Rename files in order](#rename-files-in-order).
- **Edit pairs** turns on [Edit pairs](#edit-pairs), for targets that train from reference
  images.
- For video data sets, **Download MP4 and TXT** exports the clips and their captions.

### Create Prompt Batch from Dataset

This dialog describes each image with a vision model and saves the results as a [prompt batch](help:prompt-batches)
you can run in [Image Studio](help:image-studio).

- **Describing model** and **Tier** pick the model. If it is not installed, a notice offers the
  download. **Review mode** (**Fast** or **Thorough review**) trades speed for an extra visual
  check.
- **Fit to** rewrites each description into one prompt that fits the chosen image model's
  prompt limit; **Off — save the seven fields** keeps them separate.
- **Saved prompt**, **Save changes**, **Delete**, **Save as** and **Save as new prompt** manage
  your describing prompts. **Describing prompt** is the instruction itself; **Reset to default**
  restores it.
- **Describe images** starts the job, **Describe remaining** continues one that stopped, and
  **Describe all again** repeats it. Each row shows the image, its seven fields (**Description**,
  **Pose**, **Style**, **Camera**, **Composition**, **Lighting**, **Environment**) and **Re-run**.
  With **Fit to** on, **Condense for** *model* writes the short prompts and **Condense again**
  repeats one. Photos are read upright and fully transparent borders are ignored, so each prompt's
  aspect ratio matches the visible picture. Solid black or white borders count as part of it.
- Name the result in **Prompt batch name**, then **Save prompt batch**; **Open in Image Studio**
  opens it. **Export .json** downloads the rows.

### Rename files in order

Saves the data set, then renames every file in grid order as prefix_0001, prefix_0002 and so on.
Enter a **Name prefix** (it starts as the data set's name; an empty prefix also uses the name)
and choose **Apply ordered names**. The prefix is lowercased, and characters other than
letters, digits, `-` and `_` become `_`.

### Edit pairs

**Edit pairs** is offered when an installed training target learns instruction edits from
reference images. Each card then shows a **References** rail: choose
**+ Reference** to pick the "before" images, reorder them with the arrows and remove one with
the cross. The card's caption becomes the **Edit instruction**. The menu item stays on while any
image has references.

## Caption filters

Tiles above the grid show counts and filter it: **All**, **Missing caption**, **Flagged** (an
unresolved Dataset Doctor finding; image data sets only), and **Duplicate names**. Choose a tile
to show only those items; the count line then says how many are shown. If no item matches the
tile, the grid says so. An image data set also shows a **Holdout** tile while Iris 3B can be
picked as a training target in Training Studio; it counts the images marked as
[holdout](#holdout-images). Beside the tiles a line reads **Ready for downstream steps** once the
data set has images and none of them is trashed or rejected.

## Dataset Doctor

The **Dataset Doctor** line [checks saved image data sets](help:datasets-and-captions#checking-a-data-set). It reports how many images are
ready, how many findings are **blocking** and how many are **to review**, or **No findings**.
Each thumbnail carries a badge: **Looks good**, **Needs attention**, **Likely to hurt training**
or **Not assessed yet** (for images added since the last save).

Choose **Review findings** to open the full readout:

- The headline: **Ready to train**, **Trainable — a few things to check** or **Not ready to
  train**. A data set that is not ready cannot be used for training.
- Meters for technical pass rate and, after analysis, variety, caption match and (for style
  sets) aesthetic score, with a summary and recommendations.
- One-step fixes, shown with counts when they apply: **Remove** *N* **duplicates (keeps the
  sharpest)**, **Upscale** *N* **low-res images**, **Smart-crop** *N* **images**, **Strip
  metadata from** *N* **images**, **Re-caption** *N* **mismatched images**, and the analysis
  runs **Analyze photos** (variety, caption match, aesthetics) and **Check faces** (person sets).
- **Near-duplicate groups** show photos that look alike. **Remove** *N* **extras (keeps the
  sharpest)** removes exact copies and near-identical photos (matched by a perceptual hash);
  photos that only look similar are kept for variety. Tick photos and choose **Delete selected**
  to remove others.
  Library originals are kept.
- **Metric distributions (advanced)** shows how sharpness and clipping spread across the set.

Open an image in the viewer to see its findings. **Dismiss finding** drops one you accept, and
**Undo** restores it. Findings are advice, except for a set that is not ready to train.

## Images & captions

The results area has two tabs: **Images & captions** (**Clips & captions** for a video data
set) and [Training extras](#training-extras). A count shows how many items the data set holds
and how many are captioned.

Each card shows the image, its name, where its caption came from (**Manual**, **Imported** or
**Auto**), and the caption to edit. The icons on a card re-caption it (**Re-caption**) or
remove it (**Remove from dataset**). Select the image to open the large viewer, which shows the
caption, the Doctor's findings, **Re-caption** and **Remove from dataset**, and
**Holdout (validation only)** when [holdout](#holdout-images) is offered. Edits in the viewer join the data set's unsaved changes.

When the grid is empty it says **No images yet**; use **Add images**. Items whose file has gone
missing are listed as **Asset is no longer available**, each with **Remove**.

## Training extras

The **Training extras** tab attaches extra per-image files and flags that some trainers read.
Turn on the extras you need under **Show**: **Holdout · Iris** (see
[Holdout images](#holdout-images)), **Subject mask**, **Depth map · Iris depth**,
**Valid mask · Iris depth**, **Degraded input · Iris restoration** and **LTX prepared bundle**.
Video data sets offer only the LTX prepared bundle. A column stays on while any item has that extra. Until you
turn one on, the table says **Turn on an extra above to attach it.** An empty data set shows
**No images yet.**

- **Attach by filename** (**Depth maps…**, **Valid masks…**, **Degraded inputs…**) attaches a
  whole folder of files at once, matching each file to an image by name: photo.npy,
  photo_depth.png and photo_mask.png match photo.png. For depth maps, set **Depth scale (e.g.
  0.001 for mm PNG)**, **Min valid depth** and **Max valid depth** in the dialog, then **Choose
  files…**.
- Each cell attaches or replaces one file for one image, and its cross removes it. A subject
  mask cell shows **Generated**, **Uploaded** or **No subject in mask**.
- The **Coverage** row shows how many images have each extra.

Extras need a saved data set. A training run receives only the extras its training target
reads and leaves the others out, so extras added for one target never stop another target from
training on the data set.

### Holdout images

A holdout image is kept out of Iris 3B generation training: the run never trains on it and
measures its loss on it instead, when
[Validate every (optimizer steps)](help:training-model-settings#validate-every-optimizer-steps)
is above 0. Holdout is offered on image data sets while Iris 3B can be picked as a training
target in Training Studio, whichever target you pick later; a data set does not record a target.
In **Training extras**, turn on **Holdout · Iris** under **Show** (it shows by itself once any
image is held out) and tick **Holdout** in an image's row, or tick **Holdout (validation only)**
in the large viewer. Clear the tick to train on the image again. Marks are unsaved changes until you save the data set. Other targets
ignore the mark. An Iris 3B run is refused when every image is held out, or when validation is on and
no image is held out.
