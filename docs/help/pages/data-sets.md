---
id: data-sets
title: Data Sets
kind: page
summary: Build, caption and check the image or clip collections you train on, then send them to Training Studio.
keywords: [data set, dataset, captions, caption, training images, doctor, duplicates, holdout, Parquet, subject masks]
related: [training-studio, characters, assets, dataset-catalogs, models]
appliesTo:
  - advanced:LibraryDataSets
order: 110
---

Data Sets is where you assemble a training collection: the images (or video clips) and a
caption for each one. Use it before you open [Training Studio](help:training-studio), which
trains from the data set you save here. It also fits other jobs that need a captioned
collection, such as turning images into a prompt batch.

The page needs an open workspace. Without one it shows **No workspace open**. When the
workspace has no data sets, it prompts you to open the dataset selector and pick **New
dataset**.

## Choosing and naming a data set

The breadcrumb starts at **Data sets**, followed by the **Select dataset** selector. Pick an
existing data set, or choose **New dataset** to start one. Type the data set's name in
**Name this dataset…**; for an existing data set, **Rename dataset** is available in its
menu. The line under the name shows whether it is an **Image dataset** or **Video dataset**,
how many images or clips it holds, its version, and a **Training Studio** link. A chip shows
the character the data set belongs to, when it has one.

A status label shows **Draft** for a new data set, **Unsaved changes** while you have edits
(with a **Discard** button that reverts them), and **Saved** otherwise. Choose **Create
dataset** (new) or **Save dataset** to write it to disk.

**Dataset options** (the three-dot menu) holds:

- **Rename**, which focuses the name field.
- **Move to workspace…**, which moves the data set to another workspace. Save or discard
  changes first.
- **Refresh from disk**, which reloads the list.
- **Delete dataset…**, which permanently deletes the data set with all its images and captions.

## Add images

**Add images** brings images into the data set. The add dialog has four tabs: **File**,
**Asset Library**, **Character** and **Dataset**. The menu also offers:

- **From the library…** opens the dialog on **Asset Library**, for images already in your
  workspace.
- **From files (images + .txt/.json captions)…** opens it on **File**. Matching .txt or .json
  files are read in as captions.
- **Import Parquet shards…** imports URL and caption rows from local Parquet shards. It needs a
  name and an empty data set.

Nothing is added until you confirm in the dialog.

## Caption

**Caption** has two commands:

- **Caption all images…** captions every image.
- **Re-caption mismatched images…** captions only the images that the Dataset Doctor flagged
  as not matching their caption. It is unavailable until some are flagged.

Both open a captioner dialog. Choose a **Method**: **Joy Caption**, the loop captioner when it
is installed, or **Metadata fallback**, which writes captions from the image's metadata. If
the captioning model is not installed, the dialog offers **Download captioning model**.
Depending on the method, the dialog shows **Mode**, **Trigger words** (added to every image
that has none of its own), a choice to re-caption images that already have a caption, and
advanced fields such as **Model**, **Type**, **Length**, **Character name**, **Caption
prompt**, **Temperature**, **Top P**, **Max tokens** and **Low VRAM**. You can also edit a
caption directly on each image's card, or re-caption a single image with its **Re-caption**
button.

## Subject masks

**Subject masks** segments the person in every image to produce a mask for each one. Some
training targets use these masks. It is available for saved image data sets.

## Tools

**Tools** holds data-set-wide actions:

- **Create prompt batch from dataset…** describes each image with a vision model and saves the
  results as a prompt batch for Image Studio. Save the data set first.
- **Rename files in order…** saves the data set, then renames every file in grid order as
  prefix_0001, prefix_0002 and so on. Enter a **Name prefix** (empty uses the data set's name)
  and choose **Apply ordered names**.
- **Edit pairs** switches to edit-pair mode for targets that take reference images.
- For video data sets, **Download MP4 and TXT** exports the clips and their captions.

## Images and captions

The results area has two tabs. For image data sets they are **Images & captions** and
**Training extras**; for video data sets, **Clips & captions** and **Training extras**. A
count shows how many items the data set holds and how many are captioned, and, when masks
exist, how many are masked.

**Images & captions** shows each image with its caption. Above it, tiles filter the grid:
**All**, **Missing caption**, **Flagged**, **Duplicate names** and, for targets that use
them, **Holdout**. Choose a tile to show only those items. Items whose file has gone missing
are listed as **Asset is no longer available**, each with **Remove**.

## Dataset Doctor

The **Dataset Doctor** line checks image data sets and reports how many images are ready, how
many findings **block** training and how many are **to review**. Choose **Review findings** to
open the full readout: meters for technical pass rate, variety, caption match and (for style
sets) aesthetic score, a list of flagged images, groups of near-duplicates, and
recommendations. Depending on what it finds, it offers one-step fixes such as **Remove**
duplicates (keeping the sharpest), **Upscale** low-resolution images, **Smart-crop**, **Strip
metadata**, **Re-caption** mismatched images, **Analyze photos** and **Check faces**. Under
**Metric distributions (advanced)** you can see how each measure is spread across the set.
Findings are advice except for a blocked set, which cannot be used for training.

## Training extras

The **Training extras** tab attaches extra per-image files that some training targets use.
Turn on the extras you need under **Show**: **Holdout**, **Subject mask**, **Depth map**,
**Valid mask**, **Degraded input** and **LTX prepared bundle**. **Attach by filename** matches
files to images by name, for example photo.npy, photo_depth.png and photo_mask.png match
photo.png. A **Coverage** row shows how many images have each extra. Extras need a saved data
set.
