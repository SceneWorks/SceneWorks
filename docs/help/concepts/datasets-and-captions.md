---
id: datasets-and-captions
title: Data sets and captions
kind: concept
summary: A data set is the set of captioned images or clips a training run learns from; captions tell the model what each picture shows.
keywords: [data set, dataset, caption, captions, captioner, Joy Caption, trigger words, Dataset Doctor, training data, dataset catalog, parquet, subject mask, holdout]
related: [data-sets, dataset-catalogs, training-studio, training-runs, loras, characters-and-likeness, prompt-batches, glossary]
appliesTo: []
order: 130
---

To teach a model something new, such as a face, a product or a style, you show it examples. A
data set is that collection of examples: images (or video clips), each paired with a caption that
describes it in words. A [training run](help:training-runs) reads the data set and produces a
[LoRA](help:loras) or another adapter.

Data sets belong to one workspace and are built on the [Data Sets](app:LibraryDataSets) page.
That page needs a model that can be trained, so until one is installed it shows **Training needs
a trainable base model** with download offers.

## Building a data set

- **Add images** adds pictures **From the library…** (your assets), **From files (images +
  .txt/.json captions)…**, where a caption file with the same name as an image becomes its
  caption, or by **Import Parquet shards…**. The add dialog also takes images from a character or
  another data set.
- A character's **Assets** tab can **Create dataset from** its images.
- Video data sets are built from clips kept in [Dataset Catalogs](app:DatasetCatalogs).
- **Save dataset** keeps your changes; the editor shows **Unsaved changes** until you do.

## Captions

A caption is the text the model learns to link with the picture. Good captions describe what
changes from picture to picture (pose, clothing, background, light) and leave out what should
always be there, which the trigger word stands for.

**Caption all images…** runs a captioning model over the data set as a job. It captions only the
images that have no caption yet, unless you tick the option to re-caption the rest. Choices
include:

- **Method**: **Joy Caption**, or **SenseNova-Loop-9B** when that model is installed. (A third
  choice, **Metadata fallback**, currently runs Joy Caption as well.)
- **Mode**: **Full description**, **Subject only (clothing, expression, pose)**, or **Trigger
  words only**, which runs no captioner and just writes the trigger words.
- **Trigger words**: up to 16 words added to each image's caption, such as a made-up name for
  the subject. The same word then calls the subject up in prompts once the LoRA is trained.

You can edit any caption by hand in the **Images & captions** list. The filters find images with a
**Missing caption**, **Flagged** images and **Duplicate names**.

## Checking a data set

**Dataset Doctor** looks for problems before you train: too few images, duplicates, images
that are too small, captions that do not match the picture, and more. It sums up as **Ready to train**,
**Trainable — a few things to check** or **Not ready to train**, and offers fixes such as removing
duplicates or re-captioning mismatched images. A data set with fewer than 4 images, or with an
image that cannot be read, cannot be trained; fewer than the recommended number (for example 15
for a person) is only a warning.

**Subject masks** marks the subject in each image so training can focus on it, and **Training
extras** attaches extra files some training targets use, such as holdout images, depth maps or
masks.

## Dataset Catalogs

A dataset catalog is different: it indexes a large collection of images or clips that stays where
it is, in a folder or in Parquet files, so you can search and filter it. Catalogs are shared by all
workspaces and never change their source files. **Create training dataset** copies the images you
choose from a catalog into a new data set in a workspace. See
[Dataset Catalogs](help:dataset-catalogs).

## Other uses

- **Create prompt batch from dataset…** in **Tools** describes each image with a vision model and
  saves the descriptions as a [prompt batch](help:prompt-batches).
- **Move to workspace…** moves a data set, with its captions, to another workspace.
