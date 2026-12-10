---
id: characters
title: Characters
kind: page
summary: Build a character from reference images, looks and LoRAs, then generate angle sets, poses and test images that keep its appearance.
keywords: [character, reference, identity, angle set, pose, look, LoRA, likeness, archive]
related: [image-studio, data-sets, training-studio, pose-library, models, assets]
appliesTo:
  - advanced:Characters
order: 40
---

Characters keeps a reusable identity for a person, creature or object. You approve reference
images for it, save looks, attach LoRAs, and generate new images that keep its appearance. Use
it when you want the same subject to appear across many images, or when you are collecting
images to train a character LoRA.

## Choosing a character

At the top of the page, the selector (**Select a character**) lists the characters in the
current workspace. Each entry shows its type and how many references it has. Choose
**New character** to create one; it starts as "New character" and you rename it on the
**Character** tab. If the workspace has no characters, the page shows a prompt to use
**New character**.

The page has five tabs: **Character**, **Assets**, **Angles**, **Poses** and **Test**. Each
tab keeps its state when you switch away and back.

## Character

The **Character** tab holds the character's identity.

- **Name**, **Type** (**Person**, **Creature** or **Object**) and **Notes** describe the
  character. Choose **Save** to keep your changes.
- **Archive** hides the character from the active list and from every picker. You can bring it
  back from the archived list at the bottom of the page.
- **Image** and **Video** send the character to Image Studio or Video Studio, using the
  approved reference and the look you picked on the **Test** tab.

The note **Reference identity** explains the workflow: approve a reference image, then use
**Generate variations** (or **Image**) to create new images that keep the character's
appearance.

### Approved set

The **Approved set** section lists the character's reference images. To add some, choose
**Add image or frame** under **Reference assets**, pick one or more assets, then choose
**Add**. Each reference card has:

- **Approve** (shown as **Approved** once set). Only approved references are used by the
  Angles, Poses and Test tabs and by looks.
- **Generate variations**, which opens Image Studio with that reference.
- **Remove**.

### Saved presets

**Saved presets** stores looks. A look is a named set of approved references with a note. Type
a **Look name** and optional **Notes**, then choose **Save Look**. On each saved look,
**Select** makes it the look used by **Image**, **Video** and the **Test** tab, **Refresh**
updates its timestamp, and **Delete** removes it.

### Character adapters

**Character adapters** links LoRAs to the character. Pick one and choose **Attach**. Each
linked LoRA has **Name**, **Families**, **Triggers** and **Weight** fields; choose **Save** to
keep edits and **Detach** to unlink it. See [Models](help:models) for installing LoRAs.

## Assets

The **Assets** tab is the character's own image library, headed **Generated for** the
character's name. Switch between **Media** and **Trashcan**. **Import** brings workspace
assets or local files into the character so they can be used as references. Use **Search
character assets** to filter by name, prompt or tags, and **Select all** to select the visible
items; a selection bar then offers batch actions.

Each asset has **Discard** (moves it to the Trashcan). In the Trashcan, **Restore** brings it
back and **Purge** deletes it for good. **Compare likeness** scores an asset's face against an
approved reference: choose the reference under **Compare to reference**, then **Compare**.
Images with no clear frontal face show N/A rather than a low score.

### Training datasets

The **Training datasets** section lists datasets built for this character, with their image
count and status. **Open** opens a dataset in [Data Sets](help:data-sets). Choose **Create
dataset from** your character's images to seed a new dataset, which you can then caption and
train in [Training Studio](help:training-studio).

## Angles

**Angles** generates a consistent set of views of the character (front, three-quarter,
profiles, up, down and diagonals) from one reference, in a single job. It is a good starting
set for a character LoRA.

This tab needs an angle-capable model such as InstantID (RealVisXL). If none is installed, the
tab shows **Angle Set needs an angle-capable model** with a download offer. Choose a reference
thumbnail or **Upload reference**, adjust the prompt and options, and choose **Generate angle
set**; the button names the number of views. When the model offers **Identity structure**
under Advanced, lowering it sharpens off-axis views at a small cost in identity. If more than
one model is installed, **Backbone** picks which one to use.

## Poses

**Poses** generates the character in poses chosen from the pose library. It needs a
pose-capable model; without one, the tab shows **Pose Library needs a pose-capable model**
with a download offer. Pick one or more poses, pick a reference, and choose **Generate
poses** (the button shows the number selected). **Pose lock strength** controls how closely
the result follows the skeleton. The prompt should describe appearance, because the pose sets
the stance. See [Pose Library](help:pose-library) for creating poses.

## Test

**Test** makes sample images to check how well the character holds up. Enter a **Prompt**,
choose a **Look** (**Character defaults** uses none), a **Model**, a **Count** and a
**Resolution**, then choose **Test Character**. The note **Preset-only test** states that the
outputs use the prompt and the LoRAs attached under **Character adapters**, and record this
character in their metadata, but image-reference conditioning is not active in this test.

**Show this character's images** reveals the results, with **Images** and **Trashcan** views.
**Approve as Reference** on a result adds it to the approved set.

## Model settings

[Characters model settings](help:character-model-settings) explains each setting of the
**Test** tab and of angle set and pose generation: what it does, its range and default, and
which models offer it.

## Archived characters

At the bottom of the page, **Show archived characters** lists archived characters (and
**Hide archived characters** closes the list). **Restore** returns a character to the active
list. Archiving is reversible.
