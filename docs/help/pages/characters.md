---
id: characters
title: Characters
kind: page
summary: Build a character from reference images, looks and LoRAs, then generate angle sets, poses and test images that keep its appearance.
keywords: [character, reference, identity, angle set, pose, look, LoRA, likeness, archive]
related: [image-studio, data-sets, training-studio, pose-library, models, assets, prompt-builder]
appliesTo:
  - advanced:Characters
  - advanced:Characters/tab=character#character
  - advanced:Characters/tab=assets#assets
  - advanced:Characters/tab=angles#angles
  - advanced:Characters/tab=poses#poses
  - advanced:Characters/tab=test#test
  - advanced:Characters/archived=open#archived-characters
  - advanced:Characters/likeness=open#compare-likeness
order: 40
---

Characters keeps a [reusable identity](help:characters-and-likeness) for a person, creature or object. You approve reference
images for it, save looks, attach LoRAs, and generate new images that keep its appearance. Use
it when you want the same subject to appear across many images, or when you are collecting
images to train a character [LoRA](help:loras).

The main workflow:

1. Choose **New character**, then name it on the **Character** tab.
2. Add reference images and approve the best ones under [Approved set](#approved-set).
3. Generate more views on [Angles](#angles) and [Poses](#poses), and check them with
   [Compare likeness](#compare-likeness).
4. Approve good results as references, or build a training dataset from them under
   [Training datasets](#training-datasets).
5. Use the character in Image Studio or Video Studio with the **Image** and **Video** buttons.

## Choosing a character

At the top of the page, the selector (**Select a character**) lists the characters in the
current workspace. Each entry shows its type and how many references it has. Choose
**New character** to create one; it starts as "New character" and you rename it on the
**Character** tab. If the workspace has no characters, the page shows a prompt to use
**New character**.

The page has five tabs: **Character**, **Assets**, **Angles**, **Poses** and **Test**. Each
tab keeps its state when you switch away and back, and the page remembers your tab for each
workspace.

## Character

The **Character** tab holds the character's identity.

- **Name**, **Type** (**Person**, **Creature** or **Object**) and **Notes** describe the
  character. Choose **Save** to keep your changes.
- **Archive** hides the character from the active list and from every picker. You can bring it
  back from the archived list at the bottom of the page.
- **Image** opens [Image Studio](help:image-studio) with the character, its first approved
  reference and the look picked on the **Test** tab. **Video** opens
  [Video Studio](help:video-studio) with the character and that look.

The note **Reference identity** explains the workflow: approve a reference image, then use
**Generate variations** (or **Image**) to create new images that keep the character's
appearance. Image Studio does not load the character's LoRAs for these images; the **Test**
tab does.

### Approved set

The **Approved set** section lists the character's reference images. To add some, choose
**Add image or frame** under **Reference assets**, pick one or more assets, then choose
**Add**. With no references the section reads **No references**. Each reference card has:

- **Approve** (shown as **Approved** once set). Only approved references are used by the
  Angles, Poses and Test tabs and by looks.
- **Generate variations**, on an approved reference, which opens Image Studio with that
  reference.
- **Remove**.

### Saved presets

**Saved presets** stores [looks](help:characters-and-likeness#what-a-character-holds). A look is a named set of approved references with a note, for
example one outfit or hairstyle. Type a **Look name** and optional **Notes**, tick the approved
references the look should use, then choose **Save Look**. Each saved look shows how many
approved references it holds. On each saved look, **Select** makes it the look used by
**Image**, **Video** and the **Test** tab, **Refresh** updates its timestamp, and **Delete**
removes it.

### Character adapters

**Character adapters** links [LoRAs](help:loras) to the character. Choose **Attach imported LoRA**, pick a
LoRA you imported into the library, and choose **Attach**. SceneWorks copies the file into the
workspace, shown as **Project copy**, so the character keeps working if the library copy is
removed. Each linked LoRA has **Name**, **Families** (the model families it works with),
**Triggers** (words to add to the prompt) and **Weight** fields, and a **Compatibility** line;
choose **Save** to keep edits and **Detach** to unlink it. The **Test** tab loads these LoRAs.
When a newer version of a LoRA is available, the picker and the linked LoRA show an **Update**
badge and a notice; choose **Update LoRA** to download it, or keep using the installed version.
See [Models](help:models) for importing LoRAs.

## Assets

The **Assets** tab is the character's own image library, headed **Generated for** the
character's name. Angle sets, pose generations, character tests and any image or video made with
the character collect here automatically. Switch between **Media** and **Trashcan**.

- **Import** opens **Import to** the character: pick workspace **Images** or **Videos**, or use
  **Upload** to drop files from your computer, then choose **Import**. Imported items can then
  be added as references.
- **Search character assets** filters by name, prompt or tags. Tick an asset's checkbox, or
  **Select all**, and a selection bar offers batch actions, such as moving items to the main
  library.
- Choose an asset to preview it. **Discard** moves it to the [Trashcan](help:assets-and-trash#the-trashcan). In the Trashcan,
  **Restore** brings it back, **Purge** deletes it for good, and **Empty Trash** purges them all.

### Compare likeness

**Compare likeness**, on an image, [scores how closely its face matches](help:characters-and-likeness#likeness) an approved reference.
Choose the reference under **Compare to reference**, then **Compare**; **Close** hides the
panel. The score is a frontal-identity confidence: a percentage with a band label. Images with no
clear frontal face show "No frontal face to score" rather than a low score, so judge profiles and
back views by eye. The button appears only once the character has an approved reference.

### Training datasets

The **Training datasets** section lists [datasets](help:datasets-and-captions) built for this character, with their image
count and status. **Open** opens a dataset in [Data Sets](help:data-sets). Choose **Create
dataset from** your character's images to seed a new dataset, which you can then caption and
train in [Training Studio](help:training-studio). Until then the section reads **No datasets yet
for this character**.

## Angles

**Angles** generates a consistent set of views of the character (front, three-quarter,
profiles, up, down and diagonals) from one reference, in a single job. It is a good starting
set for a character LoRA.

This tab needs an angle-capable model such as InstantID (RealVisXL). If none is installed, the
tab shows **Angle Set needs an angle-capable model** with a download offer.

1. If more than one model is installed, **Backbone** picks which one to use. **Source
   precision** picks the [weight tier](help:quant-tiers). When the model has an update, an **Update** badge and a
   notice appear; choose **Update model** to download it, or keep generating with the installed
   version.
2. Choose an approved reference thumbnail, or **Upload reference** to add and approve a new
   one. With none, the tab reads "No approved reference yet".
3. Adjust the **Prompt**. It starts from the character's notes.
4. With InstantID, **Angle set** picks which [set of views](help:poses-and-key-points#the-key-point-library) to render; the default names its
   angle count. Optionally add **Style LoRAs (optional)**.
5. Choose **Generate angle set**; the button names the number of views.

The results and their [likeness badges](help:characters-and-likeness#likeness) appear under the button, and land on the
[Assets](#assets) tab. [Advanced options](#advanced-options) tune the generation. When the model
offers **Identity structure**, lowering it sharpens off-axis views at a small cost in identity.

## Poses

**Poses** generates the character in poses chosen from the [pose library](help:poses-and-key-points#using-poses-in-generation). It needs a
pose-capable model; without one, the tab shows **Pose Library needs a pose-capable model**
with a download offer. Pick one or more poses, pick a reference, and choose **Generate
poses** (the button shows the number selected). The prompt should describe appearance, because
the pose sets the stance. See [Pose Library](help:pose-library) for creating poses.

InstantID holds the pose strictly with an OpenPose ControlNet and restores the face to anchor
identity; other pose-capable models follow the pose on a best-effort basis. The tab shares
**Backbone**, **Source precision**, the reference thumbnails, **Upload reference** and the
**Prompt** with [Angles](#angles), and adds:

- **ControlNet overlay**, for models whose pose control uses a trained overlay, picks which
  overlay holds the pose. Leave the built-in overlay selected unless you trained your own.
- **Restore face**: on sharpens identity; off keeps the raw render, with fewer blend artifacts.
- **Pose lock strength**, for models that offer it: how closely the result follows the
  skeleton. Lower allows more variation.
- **Style LoRAs (optional)**.

### Advanced options

**Advanced**, on **Angles** and **Poses**, holds the generation settings. Its hint "cleared
values → model default" means an empty field uses the model's default. Fields appear when the
model offers them: **Reference strength**, **Variation**, **Identity structure**, **Guidance**,
**Steps**, **Sampler**, **Scheduler**, **Schedule shift**, **Seed**, **Negative prompt** and the
**PiD** decoder (noncommercial; **4K · max detail** or **2K · faster**). Each is explained in
[Characters model settings](help:character-model-settings#angle-set-and-pose-generation).

## Test

**Test** makes sample images to check how well the character holds up. Enter a **Prompt**,
choose a **Look** (**Character defaults** uses none), a **Model**, a **Count** and a
**Resolution**, then choose **Test Character**. See
[Characters model settings](help:character-model-settings#test-tab) for each field. When the
chosen model has an update, **Model** shows an **Update** badge and a notice with **Update
model**. **Style LoRAs (optional)** on **Angles** and **Poses** marks LoRAs that have an update
the same way. The note
**Preset-only test** states that the outputs use the prompt and the LoRAs attached under
**Character adapters**, and record this character in their metadata, but image-reference
conditioning is not active in this test.

**Show this character's images** reveals the character's images, with **Images** and
**Trashcan** views and **Empty Trash**. **Approve as Reference** on a result adds it to the
approved set.

### Prompt Builder

**Prompt Builder**, under the prompt on **Test**, **Angles** and **Poses**, opens the
[Prompt Builder](help:prompt-builder) for that tab's model, and the result goes into that tab's
prompt. A [Batch Roulette](help:prompt-builder#batch-roulette) list runs with the tab's current
settings and shows a **Batch Roulette** progress line on the tab.

## Model settings

[Characters model settings](help:character-model-settings) explains each setting of the
**Test** tab and of angle set and pose generation: what it does, its range and default, and
which models offer it.

## Archived characters

At the bottom of the page, **Show archived characters** lists archived characters (and
**Hide archived characters** closes the list). **Restore** returns a character to the active
list. [Archiving](help:characters-and-likeness#archiving) is reversible. The list reads **No archived characters.** when there are none.
