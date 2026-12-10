---
id: prompt-builder
title: Prompt Builder
kind: page
summary: Build a prompt by picking picture tiles step by step, then send it to Image, Video or Character Studio.
keywords: [prompt builder, build a prompt, tiles, subject, pose, clothing, roulette, random prompt, batch roulette, saved build, subject variant]
related: [image-studio, video-studio, characters, prompt-batches, presets]
appliesTo:
  - advanced:PromptBuilder
  - simple:promptBuilder#simple-ui
order: 25
---

The Prompt Builder writes a prompt for you from picture tiles. You pick a subject, a pose,
clothing, a style, a setting and the camera and light, one step at a time, and the builder joins
your picks into a prompt in the form the target model expects. **Replace prompt** or **Append
to prompt** then sends it to the studio you opened it from. The builder covers the whole window;
the studio stays open underneath, and no other setting in it changes.

## Opening the builder

- **Prompt Builder** under the prompt box opens it for that studio and its selected model:
  in [Image Studio](help:image-studio#prompt-builder), [Video Studio](help:video-studio#prompt-builder),
  and on the **Test**, **Angles** and **Poses** tabs of [Characters](help:characters#prompt-builder).
  Video models that need no prompt do not show it.
- **Prompt Builder** in the sidebar opens it from any page. It first asks where the prompt goes;
  see [Studio and Model](#studio-and-model).

The header names the studio and model the prompt is for, after **For**.
Reopening the builder for the same studio brings back the build you left there.

### Studio and Model

The sidebar entry opens a dialog with two choices. **Studio** picks **Image Studio**, **Video
Studio** or **Character Studio**. Character Studio writes into a character's **Test** tab, so it
is off until you have a character (**Create a character first.**). **Model** lists the models
that studio offers in the mode you last used, and starts on the model you last had selected
there. **Open Prompt Builder** opens the builder; when you send the prompt back, SceneWorks opens
that studio with the model and the prompt applied.

## Steps and tiles

The steps are tabs across the top: **Subject**, **Pose**, **Clothing**, **Style**,
**Environment** and **Camera and light**. A dot on a tab marks a step that already holds text.
Each step is divided into categories such as **Age**, **Hair**, **Outfit** or **Shot size**.
A category says **Pick one** or **Pick any**. Choose a tile to pick it and choose it again to
drop it; a check mark shows the picks.

When two picks do not belong together (the catalog excludes the pair), a warning under the
toolbar names them and both tiles are marked. The warning does not stop you from sending the
prompt.

### Subject variant

**Subject variant** switches the tiles between **Man**, **Woman** and **Person**, and words the
picks for that subject. A variant that does not offer a category says so (**Not offered for
Woman.**). Switching keeps the picks the new variant offers; a notice lists any it removed, and
**Dismiss notice** closes it.

### Search all steps

**Search all steps** finds tiles in every step at once and shows them grouped by step. Picks made
from the results count the same as picks made in a step. Esc clears the search; choose a step tab
to go back to browsing.

## Prompt

The **Prompt** panel on the right holds one text box per step, filled from your picks, and counts
how many steps are filled. Type in a box to write that step yourself: it is marked **Edited**,
and the text is yours from then on. Picking a tile in that step adds its words to your text, and
dropping the tile removes them. **Clear** empties a step, **Clear all** empties the whole build,
and **Copy** copies the prompt.

### Returned prompt

**Returned prompt** shows exactly what the builder sends. For a model trained on tags it reads
**Tags for a tag-trained model**; for a model that takes a structured prompt it writes directive
lines (**Directive lines for a structured-prompt model**). Some tiles carry negative phrases;
they show as **Negative prompt**. The character count is checked against the model's prompt
limit, and a warning says when the prompt is longer than the model accepts. It still sends, but
the model cuts off the end.

## Replace prompt and Append to prompt

**Replace prompt** swaps the studio's prompt for the built one. **Append to prompt** adds it after
the prompt already there, after a comma (or on a new line for directive lines). In both cases the
negative phrases are added to the studio's negative prompt, when it has one, without repeating a
phrase that is already there. The builder then closes.

## Roulette

**Roulette** fills the build with random picks. **Previous roll** and **Next roll** move through
the rolls you made, and the line between them reads **Roll 2 of 5** or **Your picks**. Moving
between rolls never loses picks you made by hand since the last roll. A roll never adds a pair of
picks the catalog excludes; a category left with no option that fits stays empty, and the roll's
status line names it.

### Roll, Pinned and Off

Each category has three buttons that decide what **Roulette** does with it:

- **Roll** lets a roll change it.
- **Pinned** keeps its picks as they are.
- **Off** leaves it empty.

A step you typed into is kept as typed, whatever its categories are set to.

### Pins

A picked tile has a pin button: a pinned pick stays in every roll while the rest of its category
rolls. Each step in the **Prompt** panel has a pin that sets all of its categories to **Pinned**,
and **Pin subject variant** keeps **Man**, **Woman** or **Person**. Unpinning a step you typed
into asks first, because the roll would then replace your text.

## Batch Roulette

**Batch Roulette** opens a panel that rolls a whole list of prompts from the current build, so one
click can queue many different images or clips.

1. Set **Prompts** (1 to 100) and choose **Roll batch**.
2. Review the list. **Reroll** replaces one prompt and **Remove** drops it; **Clear list** starts
   over. A warning marks prompts that repeat an earlier one or run past the model's limit.
3. Choose **Generate** (it shows the count). The builder closes and the studio runs the list.

In Image Studio the list is saved as a [prompt batch](help:prompt-batches) named **Batch Roulette**
with the date, and it replaces the studio's batch list; if that list has unsaved changes,
SceneWorks asks first. Image Studio's **Edit** mode cannot run one. Video Studio, Character Studio
and Simple Image Studio run the list without saving a batch. While it runs, the studio shows a
**Batch Roulette** progress line with **Stop**, **Cancel remaining** or **Clear**, and the run goes
on if you leave the studio. **Generate** stays off, with a note saying why, while that studio is
still queueing a batch or has no project open.

## Save build and Load build

**Save build** keeps the current build under a **Name**: its picks, step text, subject variant,
pins and **Roll**, **Pinned** and **Off** settings. **Load build** lists your saved builds; **Load**
replaces the current build, after asking if you have unsent picks. A note says when part of a
saved build could not be restored. Saved builds are one list shared by every studio and
workspace; rename or delete them on the [Presets](help:presets#saved-builds) page.

## Exit

**Exit** or Esc closes the builder and keeps you in the studio. If you have picks or edits you
have not sent or saved, SceneWorks asks **Discard this prompt build?** first. Moving to another
page from the sidebar asks the same question.

## Simple UI

In the Simple UI the **Prompt Builder** button sits beside **Prompt guide** in Image and Video,
and **Prompt Builder** in the sidebar asks for **Image Studio** or **Video Studio** and a model.
The builder itself is the same as in the Advanced UI.
