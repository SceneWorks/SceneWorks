---
id: video-studio
title: Video Studio
kind: page
summary: Make video clips from a prompt, still images or existing clips, and swap or animate people.
keywords: [video, text to video, image to video, extend, bridge, replace person, animate character, upscale video, clip]
related: [models, presets, characters, queue, assets, video-editor, image-studio]
appliesTo:
  - advanced:Video
  - simple:video#simple-ui
order: 20
---

Video Studio creates video clips. Use it to turn a prompt or a picture into a clip, to build on
clips you already have, or to put a different person into a clip. Finished clips are saved to
your [Assets](help:assets), and you can assemble them into a longer piece in the
[Video Editor](help:video-editor).

The page has a mode picker and prompt box on the left, a row of settings tabs under the prompt,
and a results area on the right.

## Modes

The mode picker has two levels. A switch of three groups sits at the top, and the modes of the
chosen group appear as tabs underneath. Which input controls you see depends on the mode. A
mode is disabled when no installed model supports it; the tooltip says so. Install a model in
[Models](help:models) to enable it.

### Create

- **Text → Video** makes a clip from the prompt alone.
- **Image → Video** animates a picture. Choose it, then pick a **First frame**. Some models
  need no prompt at all and say so in the prompt box.
- **First → Last** takes a **First frame** and a **Last frame** and fills in the motion between
  them.
- **Reference → Video** guides the clip with **Reference images** you select, in order. Only
  some models offer it.

### From video

These modes start from clips in your library. Pick each clip with the **Select clip** button
under **Inputs**.

- **Extend** continues a **Source clip** (the label reads **Clip to continue** for models that
  carry on from the clip's last frames and soundtrack). **Motion context frames** sets how many
  frames of the source carry motion into the new part.
- **Bridge** joins a **Left clip** to a **Right clip** with new footage in between.
- **Video → Video** edits a **Source clip** guided by the prompt.
- **Reference + Video** takes a **Source clip** and **Reference images** to guide the edit.
- **Multi-Clip → Video** works from several **Source clips** at once. Use **Edit clips** to
  change the list.
- **Clip + Ref Video** takes a **Source clip**, a **Reference video** and **Reference images**.

Some models also accept **Reference clips** and **Reference audio** in these modes.

Most of these modes run on a few models only. A mode tab stays disabled until a model that
supports it is installed.

### People

- **Replace person** swaps a person in a clip for a character you saved. See
  [Replace person](#replace-person) below.
- **Animate character** gives a **Reference character** image the motion of a **Driving
  video**. Models that allow it accept up to six ordered reference characters, with **Edit
  characters** to change the list.

## Writing the prompt

Describe the motion in the prompt box: what moves, where the camera goes, how it feels.
**Prompt guide** opens the writing tips for the selected model, and **Saved presets** opens the
[Presets](help:presets) page. **Refine** under the prompt rewrites what you typed for clarity
and detail; it opens a card where you review the rewrite and choose to apply it or keep your
original. **Motion** picks a camera move, such as **Slow push-in** or **Pan left**. SceneWorks
saves it with the clip's settings, but the current video engines do not read it, so describe
the camera move in the prompt as well.

Choose the render button to start. It reads **Render clip** in most modes and **Replace
person** in Replace person mode. It shows **Queueing…** while it submits, and the run goes to the
[Queue](help:queue).

## Settings tabs

A tab strip under the prompt groups the settings. Each tab shows a one-line summary of its
current values. A marked tab means something needs your attention, such as a model update.

### Model & output

- **Model** lists the installed models that support the current mode.
- **Resolution** and **Duration** set the clip size and length, and **Frames** sets the frame
  rate (values such as 24 fps). Some models also offer a quantization or precision choice, and
  a **Quant tier** picker when the model has more than one tier; tiers you have not downloaded
  are listed but cannot be picked.
- **Text encoder model** and **Enhance prompt before generation** appear for models that
  support them.

### Character & LoRAs

Pick a saved character and look, and add LoRAs. When a character is chosen, the panel notes
that the character and look are saved with the recipe. Each LoRA has a weight, and an import
panel adds new ones.

### RefMods

Appears when the selected model supports RefMods. It chooses the RefMods that condition the
clip and shows how they combine with your reference images. The
[RefMods guide](help:refmods-guide) explains every control.

### Style & look

Pick a style from the catalog, stack presets, and add camera, film, look or lighting choices
when the model supports them. A preview shows the **Prompt sent** after styles are applied.

### Sampling

Seed, steps, guidance and other denoising controls, plus options that belong to one model
family, such as an LTX pipeline choice or a **Lightning** fast mode. Controls shown depend on
the selected model; with no changes the model defaults apply.

## Model settings

[Video Studio model settings](help:video-model-settings) explains each setting in these tabs:
what it does, its range and default, and which models offer it.

## Replace person

**Replace person** works in three steps, all in the **Inputs** area.

1. Pick the **Source clip**, then choose **Analyze Source**. SceneWorks detects people on a
   representative frame; choose the person to replace.
2. Give the track a **Track name** and choose **Save Track**. Saved tracks appear in the
   **Person track** list. You can scrub the tracked frames and correct a box if tracking
   drifted.
3. Choose a **Replacement mode**: **Face Only**, **Full Person, Keep Outfit** or **Full Person,
   Replace Outfit**. Pick the replacement character in **Character & LoRAs**, then choose
   **Replace person**.

Detection and tracking run on a GPU worker. Some models re-render the whole person and so show
no **Replacement mode** choice.

## Results

The results area has a switch with two views: **Latest batch** and **Upscale video**.

### Latest batch

**Latest batch** shows a progress card for each run, with the clip appearing when it finishes
and a cancel control while it runs. Choose a clip to preview it. Older clips from the project
appear under **Recent Assets**. With nothing yet, it reads **No fresh clip batch**. On models
that support it, a finished clip has a **Continue clip** button that extends it with its last
frames and soundtrack.

After a Replace person run, a comparison view appears. **Side by Side** shows the **Original**
next to the **Replacement**. **A/B** shows one at a time; switch between **A** (original) and
**B** (replacement).

### Upscale video

**Upscale video** enlarges an existing clip. Pick the **Source clip**, choose a **Scale**
factor, set **Softness**, and choose **Upscale clip**. The panel shows the expected output size.
Upscaling runs on Mac with MLX and uses SeedVR2.

## Simple UI

The Simple version of Video Studio is one scrolling screen for the two most common cases.

- The top switch has **Text → Video** and **Image → Video**. The other modes and the settings
  tabs are not available in Simple.
- Enter your text in **Prompt**; **Refine** rewrites it. In Image → Video you attach a
  **Reference image** (the start frame), and models that support it also show **Last frame**.
  Image → Video shows a reminder to attach a start frame until you do.
- The settings bar holds the model picker, a **Size & aspect** sheet and a row of duration
  choices in seconds. **Add LoRA** adds LoRAs from the same row of settings.
- The **Style & Presets** strip picks a style.
- **Generate video** starts the run and reads **Rendering…** while it works. Progress and a
  cancel control show beneath it, and the finished clip appears under **Result** (or **Results**).

Replace person, extend, bridge, the other clip modes, **Upscale video** and the settings tabs
are in the Advanced UI. See [Simple and Advanced UI](help:simple-and-advanced-ui) for how to
switch.
