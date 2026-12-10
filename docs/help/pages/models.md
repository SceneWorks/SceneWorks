---
id: models
title: Models
kind: page
summary: Download, update, import and delete the checkpoints, LoRAs and other model files that SceneWorks runs on your computer.
keywords: [models, download, quant tier, lora, checkpoint, import, update, delete, linked library, license]
related: [image-studio, video-studio, audio-studio, presets, settings, queue, licenses]
appliesTo:
  - advanced:Models
  - simple:models#simple-ui
order: 160
---

Studios can only use models that are installed on your computer. **Models** is where you
install them, keep them up to date, bring in your own, and delete the ones you no longer
need. Downloads run as jobs, so you can follow them in the [Queue](help:queue) and keep
working while they finish.

## Type tabs

The tabs across the top choose what the page lists. Each tab shows how many entries it holds.

- **Image Models**, **Video Models**, **Audio Models**, **Vector Models** and **Utility
  Models** list the models of that kind. Utility models are the helpers the studios call on,
  such as detectors and preprocessors.
- **LoRAs** lists add-on adapters, and is where you import your own.
- **RefMods** lists reference modifiers and is where you import them. **Create one in
  Training Studio** opens the place to make your own.

**Search models** filters every tab at once. While a search is active a **Search Results**
tab appears and groups the matches by type, followed by matching LoRAs and RefMods.
**Filter by family** limits the page to one model family, or **All families**. A LoRA can be
used with the models in its family, so this is a quick way to see what fits a model you
already own.

On a model tab, **Recommended** shows curated first picks for that type above the rest of
the list.

## Model cards

Each model has a card with its name, family, a short description, and what it can do, shown
as chips. A status badge says whether the model is **installed**, **missing**,
**incomplete** or **Needs relink** or **Needs rescan** (see
[Linked libraries](#linked-libraries)). More badges can appear, such as **update available**
or **not on this platform**. The bottom of the card shows the download size, the main action
button and **Delete**.

If a model's license requires it, the card shows a notice with the license terms and a check
box to accept them. **Download** stays disabled until you accept. Models that need an access
token also offer **Add token in Settings**; see [Settings](help:settings). Licenses stay
readable on the card after you install, and the [Licenses](help:licenses) page lists them
all.

### Download and quant tiers

The main button reads **Download** with the size, **Resume Download** if a download stopped,
or **Ready** when nothing more is needed. While a job runs, the card shows its progress, and
you can cancel it there.

Many models come in more than one **quant tier**: different precision levels of the same
model, trading disk space, memory and quality. Those cards show **Quant tiers** with one row
per tier, for example **Full precision (bf16)**, **Q8 (balanced)** and **Q4 (smallest)**.
Each row shows its size and whether it is installed. SceneWorks marks the tier it suggests
for your machine with **Suggested**, and warns when a tier's estimated memory is above what
your computer has. Tick one or more tiers and choose the button at the bottom, which reads
**Select a tier to download**, **Download** and the tier name, or **Download n tiers**.
Install several tiers to compare them. See [Quant tiers](help:glossary) in the glossary for
what the names mean.

### Update, Fix and Convert

- **Update** appears when a newer version of the files exists. The installed version keeps
  working until the update finishes.
- **Fix** appears when files are missing or damaged, and downloads what is needed. A single
  tier that is part-downloaded has its own **Fix** button in its row.
- **Convert** appears on some models that must be converted for your hardware after the
  download. It reads **Retry Conversion** after a failure, **Convert again** when the
  converted files are damaged, and **Converted** when done.

### Delete

**Delete** removes the model from your computer after you confirm. The confirmation says what
will happen, and which presets use the model. Models that cannot be removed show
**Protected**. On a card with tiers, each installed tier has its own **Delete**, so you can
reclaim the space of a tier you do not use.

### Local copy

On a card that offers it, the **Local copy** area lists copies of the model kept in the fast
local cache. **Keep locally** stops SceneWorks from removing a copy automatically, and
**Allow automatic removal** undoes it. **Remove local copy** deletes only that copy; the
model stays installed.

## Add a model

On **Image Models** and **Video Models**, **Add a model** opens the checkpoint import panel
(**Hide options** closes it). Choose how SceneWorks should hold the checkpoint:

- **Use existing model library** points SceneWorks at a folder you already keep checkpoints
  in. Nothing is copied or moved.
- **Add to SceneWorks** brings a checkpoint in and stores a copy that SceneWorks owns.

### Use existing model library

Enter a **Library folder** or choose it with **Choose folder**, optionally give it a
**Name**, and choose **Add library**. The libraries you added are listed. For each one you
can **Rescan library**, **Rename** or **Remove library**; removing it forgets the library in
SceneWorks and never touches your files. A scan lists the checkpoints it found and what
each can do. Choose **Use this checkpoint** to add one, or **Validate and use** for a file
that SceneWorks has only read the header of. SceneWorks then reads the whole file to check
it. Some families ask you to declare the compatible base model first.

### Add to SceneWorks

Choose where the checkpoint comes from: **Upload**, **Local copy**, **URL**, **Hugging
Face** or **Civitai**. Fill in the field that source asks for: a file (**Model File**), a
**Source path**, a **Source URL**, a repository in the form owner/name, or a **Civitai URL**.
Set **Type** to **Image** or **Video**, optionally pick a family, and choose **Queue
Import**. If the import fails, **Try again** sends it again, and a problem with the file is
explained in plain words. An import in progress is listed under **Imports in progress**
whether or not the panel is open.

## Linked libraries

A model that comes from a linked library stays in your own folder. If that folder moves, its
drive is not attached, or the file changes, the card says what is wrong and offers one
button to fix it: **Needs relink** with **Relink library**, or **Needs rescan** with
**Rescan checkpoint**. Nothing was lost, so use the button rather than downloading the model
again. Deleting a linked model removes it from SceneWorks only; the confirmation says so.

## LoRAs

On the **LoRAs** tab, **Built-In LoRAs** are the ones that ship with SceneWorks and **User
LoRAs** are the ones you added, grouped by model family. Each row has a **Download** or
**Update** button when it needs one, **Edit** to change its details (**Choose family** when
the family is unknown), **Promote to global** to make a project LoRA available in every
workspace, and **Delete**.

### Import LoRA

**Import LoRA** adds your own LoRA. Choose a source with **URL** or **Upload**, then set:

- **Scope**, **Global** or **Project**. **Project** needs an open workspace.
- **Family**, or **Auto-detect**.
- **Base model**, which appears for some families and is required for LTX adapters.
- **LoRA File** with **Choose** for an upload, or **Source URL** for a download. A Wan A14B
  LoRA also asks for a second file, **Low-noise expert (Wan A14B MoE)**.
- **Name**, optional.
- **Trigger keywords**, the words that activate the LoRA, and **Notes**, for how to use it.

Choose **Queue Import** to start. Progress appears under **LoRA imports in progress**.

## RefMods

The **RefMods** tab has an **Import RefMods** area that adds MiniMax-H3 RefMods from files,
a folder, Hugging Face or a URL. **Saved RefMods** lists the ones you have.

## Simple UI

In the Simple UI, this page is called **Model Manager** in the sidebar. It is a shorter
list for getting models onto your computer without the detail of the Advanced page.

- The **Add a model** panel at the top works as described above.
- The tabs are **Image**, **Video**, **Utility** and **LoRAs**. Audio and vector models are
  listed under **Utility**.
- Each row shows the model name, its download size, and how much memory it needs, with a
  **Download** button. The button reads **Downloading…** while a job runs. If a model's
  license has not been accepted yet, Simple shows a message and opens the Advanced **Models**
  page so you can accept it.
- A row for a model you already have shows **Manage**, which opens the Advanced **Models**
  page where you choose tiers, convert, repair and delete.
- A line at the bottom states how much memory your computer reports.

Simple has no search, family filter, quant tier picker or LoRA import. Use the Advanced UI
for those.
