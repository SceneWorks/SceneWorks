---
id: video-studio
title: Video Studio
kind: page
summary: Make video clips from a prompt, still images or existing clips, and swap or animate people.
keywords: [video, text to video, image to video, first last frame, reference to video, extend, bridge, video to video, multi-clip, replace person, animate character, upscale video, clip, render clip, motion, refine, settings tabs, sampling, continue clip]
related: [video-model-settings, models, presets, characters, refmods-guide, prompt-guides, queue, assets, video-editor, image-studio, prompt-builder]
appliesTo:
  - advanced:Video
  - advanced:Video/dialog=guide#prompt-guide
  - advanced:Video/panel=refine#refine
  - advanced:Video/results=linked#linked-takes
  - advanced:Video/results=continuous#continuous-video
  - advanced:Video/results=upscale#upscale-video
  - advanced:Video/tab=model#model--output
  - advanced:Video/tab=loras#character--loras
  - advanced:Video/tab=refmods#refmods
  - advanced:Video/tab=style#style--look
  - advanced:Video/tab=sampling#sampling
  - advanced:Video/comparison=side_by_side#side-by-side-and-ab
  - advanced:Video/comparison=ab#side-by-side-and-ab
  - advanced:Video/mode=text_to_video#text--video
  - advanced:Video/mode=image_to_video#image--video
  - advanced:Video/mode=first_last_frame#first--last
  - advanced:Video/mode=reference_to_video#reference--video
  - advanced:Video/mode=extend_clip#extend
  - advanced:Video/mode=video_bridge#bridge
  - advanced:Video/mode=video_to_video#video--video
  - advanced:Video/mode=reference_video_to_video#reference--video-mode
  - advanced:Video/mode=multi_video_to_video#multi-clip--video
  - advanced:Video/mode=ads2v#clip--ref-video
  - advanced:Video/mode=replace_person#replace-person
  - advanced:Video/mode=animate_character#animate-character
  - simple:video#simple-ui
  - simple:video/sheet=model#simple-model-picker
  - simple:video/sheet=size#size--aspect
  - simple:video/sheet=lora#simple-loras
  - simple:video/sheet=guide#simple-prompt-guide
  - simple:video/panel=refine#rewrite-prompt
  - simple:video/mode=text_to_video#simple-text--video
  - simple:video/mode=image_to_video#simple-image--video
order: 20
---

Video Studio creates video clips. Use it to turn a prompt or a picture into a clip, to build on
clips you already have, or to put a different person into a clip. Finished clips are saved to
your [Assets](help:assets), and you can assemble them into a longer piece in the
[Video Editor](help:video-editor).

The page has two columns. On the left are the mode picker, the prompt box, the inputs for the
chosen mode and a row of settings tabs. On the right is the results area. The help icon opens
the section for what you are working on, such as the open **Refine** card, the **Linked takes**
or **Upscale video** view, the open settings tab, the Replace person comparison, or the current mode.

## Make a clip

1. Pick a mode group (**Create**, **From video** or **People**), then a mode tab under it. The
   mode decides what the clip starts from.
2. Describe the motion in the prompt box: what moves, where the camera goes, how it feels.
3. Fill the **Inputs** the mode asks for, such as a first frame or a source clip.
4. Open **Model & output** to choose the model, size and length. The other tabs are optional.
5. Choose **Render clip** (or press the shortcut shown on the button). The run goes to the
   [Queue](help:queue), and its progress appears under **Latest batch** on the right.

Your prompt, mode, inputs and settings stay as you left them when you leave the page and come
back. **Use this recipe** in a clip's preview
[restores the settings that made it](help:recipes-and-replay#ways-to-reuse-a-recipe).

## Mode picker

The switch at the top has three groups: **Create**, **From video** and **People**. Choosing a
group shows its modes as tabs underneath and moves you to the first mode in it that an installed
model supports.

A mode tab is disabled when no installed model on this machine supports it. Its tooltip says
"No installed model supports this mode on macOS." (or names the platform). A group is disabled
when every mode in it is. Install a model that supports the mode in [Models](help:models) to
enable it. When you switch modes, the **Model** list shows only the models that support the new
mode, and the studio moves to the first of them if the current model does not.

All modes except **Text → Video** show an **Inputs** area under the prompt. Each picker opens
your workspace's [assets](help:assets-and-trash): **Select image**, **Select images**, **Select clip**, **Select clips** or
**Select audio** choose assets, and **Edit references**, **Edit clips**, **Edit audio**, **Edit
characters** or **Change character** change what you already picked. The pickers can also import
a file from your computer.

## Create

The **Create** group makes a new clip from a prompt or from still images.

### Text → Video

Makes a clip from the prompt alone. There are no inputs; describe the subject, the action and
the camera in the prompt.

### Image → Video

Animates a still picture. Under **Inputs**, choose the **First frame** with **Select image**.

- **Fit** decides what happens when the picture's shape differs from the clip size. **Crop**
  fills the frame and trims the edges; **Pad** keeps the whole picture and adds neutral bars.
- Some models can work from a **Last frame** only. They show a **Last frame** picker too, and you
  can give either frame or both.
- A few models animate the picture without any prompt. The prompt box then says "No prompt
  needed" and **Refine** is hidden.

### First → Last

Takes a **First frame** and a **Last frame** and fills in the motion between them. Both are
required. **Fit** works as in Image → Video.

### Reference → Video

Guides a new clip with **Reference images** that you pick in order, for example a character and
a location. Only some models offer this mode.

- Models that accept them also show **Reference clips** (motion and pacing from short clips) and
  **Reference audio** (**Select audio**, then **Edit audio** to change the list). The empty picker
  says how many each model takes.
- On the MiniMax-H3 reference model, the **First frame** and **Last frame** keyframes are optional
  and can be combined with references.

## From video

The **From video** group starts from clips already in your workspace. Most of these modes run on
a few models only; a tab stays disabled until a model that supports it is installed.

### Extend

Continues a **Source clip** with new footage after its last frame.

- On MiniMax-H3 models the picker reads **Clip to continue**. The new part is guided by the end
  of the source clip and its soundtrack. **Motion context** sets how many frames of the source
  guide the motion. **Trim the overlap from the result (video
  and audio)** removes those guide frames from the result so it follows the source without a
  repeat. An optional **Last frame** sets where the continuation ends, and the reference model
  also takes **Reference images**. Use [Linked takes](#linked-takes) to carry saved video and audio
  latents into the next render.
- LTX-2.3 ordinary Extend guides the new shot with decoded frames and uses a compatible
  IC-LoRA. If the source take has saved continuity, **Use linked continuation** carries
  its native state directly. You can add separate **Decoded clip guides** with a compatible
  IC-LoRA. Candle requires one opening frame plus groups of eight for these guides, such
  as 65 frames. MLX can pad guides internally.
- **Clip strength** under [Sampling](#sampling) sets how closely the new part follows
  a decoded guide on supported models.

### Bridge

Joins a **Left clip** to a **Right clip** with new footage in between. **Left clip strength** and
**Right clip strength** under [Sampling](#sampling) set how tightly each end holds to its clip.

### Video → Video

Edits a **Source clip** guided by the prompt, keeping its timing and movement.

### Reference + Video mode

The **Reference + Video** tab edits a **Source clip** guided by both the prompt and
**Reference images**, for example to change a costume to match a picture.

### Multi-Clip → Video

Works from several **Source clips** at once. Pick two or more with **Select clips**, and use
**Edit clips** to change the list.

### Clip + Ref Video

Takes a **Source clip** to edit, a **Reference video** whose motion or style guides it, and
**Reference images**.

## People

The **People** group puts a [saved character](help:characters-and-likeness) into a clip or animates a character picture.

### Replace person

Swaps a person in a clip for a character you saved in [Characters](help:characters). The render
button reads **Replace person** in this mode. Detection and tracking run on a GPU worker; when no
worker can do a step, a **Not ready** notice says which one (detection, tracking or
replacement).

1. Choose the **Source clip**.
2. Choose **Analyze Source** (see below), then the person to replace.
3. Name the track and choose **Save Track**.
4. Check the track under **Review & correct track**.
5. Pick the replacement character under [Character & LoRAs](#character--loras) and choose the
   **Replacement mode**.
6. Choose **Replace person**. When the clip is ready, compare it with the original under
   [Side by Side and A/B](#side-by-side-and-ab).

#### Analyze Source

**Analyze Source** detects the people on a representative frame of the source clip. The frame
appears with a box around each person and its confidence; choose the box of the person to
replace. Until then the area reads "Analyze a source clip to extract a selection frame."

#### Save Track

Type a **Track name** and choose **Save Track** to follow the chosen person through the whole
clip. Saved tracks for this clip appear in the **Person track** list, so you can reuse a track
for several renders. The note under the list says how good the track is and whether
per-frame masks exist.

#### Review & correct track

Use **Review & correct track** when tracking drifted.

- The previous and next frame buttons and the scrubber move through the tracked frames.
- **X**, **Y**, **W** and **H** move and resize the box on the current frame (0 to 1 of the
  frame).
- **Reject this frame** marks a poor frame; the replacement borrows the nearest good frame.
- **Reset frame** undoes your change to the current frame, and **Save corrections** stores all
  changes with the track.

#### Replacement mode

- **Face Only** replaces the face and keeps the rest of the person.
- **Full Person, Keep Outfit** replaces the whole person but keeps the clothes.
- **Full Person, Replace Outfit** replaces the person and the clothes.

SCAIL-2 re-renders the whole tracked person from the character, so it shows a note instead of
this choice. When more than one installed model can replace people, a **Replacement engine**
list picks one.

### Animate character

Gives a still **Reference character** the motion of a **Driving video**: the person in the
picture performs the moves of the person in the clip. Pick the character with **Select image**
and replace it with **Change character**. Models that allow it accept up to six
**Reference characters (ordered, up to 6)**, with **Edit characters** to change the list; with
more than six, a warning asks you to remove one before rendering.

## Prompt box

### Prompt

Describe the motion: what moves, where the camera goes, how it feels. Each model has its own
style of prompt; **Prompt guide** shows [tips](help:prompt-refinement#prompt-guides) for the selected model. When a
[style](help:styles#how-a-style-changes-the-prompt) is set under
[Style & look](#style--look), it is added to your prompt when the clip is sent.

Any reason the render cannot start appears as a row of chips under the box, for example a missing
input or an incompatible [LoRA](help:loras#which-models-accept-a-lora).

### Refine

**Refine** opens a card under the prompt that rewrites what you typed for clarity and detail.

- **Prompt options (optional)** lists details the rewrite should leave out, such as clothing or
  identifying characteristics.
- **Refinement model** picks the model that rewrites, when more than one is installed.
- **Refine my prompt** runs it. The result appears as **Suggested rewrite**; choose **Apply** to
  use it or **Keep original**.
- If the refinement model is missing, **Download refinement model** queues its download.

The card keeps its state while closed, so a rewrite in progress is not lost. See
[Prompt guides](help:prompt-guides) for how prompt refinement uses each model's guide.

### Render clip

**Render clip** (**Replace person** in that mode) sends the clip to the [Queue](help:queue). It
reads **Queueing…** while it submits and stays disabled until the mode's inputs are filled.

When you restore a [recipe](help:recipes-and-replay#what-a-recipe-cannot-guarantee) whose model
[tier](help:quant-tiers) is no longer available, a button such as **Start new
generation with** the current model appears under the prompt. It starts a fresh clip with your
current choice instead of replaying the old one.

### Prompt guide

**Prompt guide** opens the writing tips for the selected model. See
[Prompt guides](help:prompt-guides) for the full list.

### Saved presets

**Saved presets** opens the [Presets](help:presets) page, where you manage the [presets](help:how-presets-work) that
[Style & look](#style--look) applies.

### Prompt Builder

**Prompt Builder**, first in the row under the prompt box, opens the
[Prompt Builder](help:prompt-builder) for the selected model. Models that need no prompt do not
show it. A [Batch Roulette](help:prompt-builder#batch-roulette) list from the builder renders one
clip per prompt, with a **Batch Roulette** progress line under the prompt box.

## Settings tabs

The tab strip under the inputs groups the settings: **Model & output**, **Character & LoRAs**,
**RefMods**, **Style & look** and **Sampling**. Each tab shows a one-line summary of its current
values. Choose a tab to open it; choose it again to close it. A plain dot on a tab means you
changed something from its default; a warning dot means something needs attention, such as a
model update or an incompatible LoRA.

Most controls in these tabs come from the selected model, so the list changes with the model.
[Video Studio model settings](help:video-model-settings) explains each of them and lists the
models that offer it.

### Model & output

What loads and what comes out.

- **Model** lists the installed models that support the current mode. A badge marks a model with
  an update, and the notice under it offers the update. The model's required attribution appears
  under the list.
- **Resolution** sets the clip size. See [Resolution](help:video-model-settings#resolution).
- **Duration** sets the clip length. The list holds only the lengths the model can render; some
  models count in frames, so the labels show both. The (i) explains the model's limits.
- **Frames** sets the frame rate, when the model offers more than one. See
  [Frames](help:video-model-settings#frames).
- **Source precision** shows the fixed precision of a model that has only one.
- **Quant tier** picks [which tier runs](help:quant-tiers#quant-tier), when the model has more than one; higher precision uses
  [more memory](help:memory-admission). Tiers you have not downloaded are listed but cannot be picked. See [Quant tier](help:video-model-settings#quant-tier).
- **GPU** picks which GPU runs the clip on a machine with several; **Auto** lets SceneWorks
  choose.
- **Text encoder model** and **Enhance prompt before generation** appear on models that can
  rewrite the prompt with a text encoder before encoding it. See
  [Enhance prompt](help:video-model-settings#enhance-prompt) and
  [Text encoder model](help:video-model-settings#text-encoder-model).
- **Flash attention** and **Lossy attention** are speed and memory options for some
  backends. See [Flash attention](help:video-model-settings#flash-attention) and
  [Lossy attention](help:video-model-settings#lossy-attention).

### Character & LoRAs

- **Character** and **Look** pick a
  [saved character](help:characters-and-likeness#using-a-character) from [Characters](help:characters) and one of
  its looks. A **Character reference** note confirms that both are saved with the
  [recipe](help:recipes-and-replay). In
  Replace person mode this is the replacement character.
- **LoRAs** lists the [LoRAs that work with the selected model](help:loras#which-models-accept-a-lora). Choose **Add LoRA** to add one,
  and set its **Weight** to control how strongly it applies. The **×** on a LoRA removes it. A
  warning dot on the tab means a selected LoRA does not fit the current model.
- **Import LoRA** adds a LoRA from a **URL** or an **Upload**, with its **Scope** (this project or
  global), **Family**, **Name**, **Trigger keywords** and **Notes**. **Queue import** starts it;
  see [Models](help:models) for LoRAs in general.

### RefMods

Appears when the selected model takes [RefMods](help:refmods). It picks the saved RefMods that condition the clip
and shows how they combine with your reference images and keyframes. The
[RefMods guide](help:refmods-guide) explains every control.

### Style & look

- **Style** picks a look from the [style catalog](help:styles#the-catalog); **None** clears it. It is hidden for models that
  take no text prompt or use tag-style prompts.
- **Camera**, **Film**, **Looks** and **Lighting** add camera, film stock, look and lighting
  directions, on models that support them. **Looks** takes several at once.
- **Style preset** applies one of the model's [presets](help:how-presets-work#two-kinds-of-preset), or **None**.
- **Save as preset** saves the current setup as a preset: type a name, then choose **This
  project** or **Global**. It works in Text → Video, Image → Video, First → Last and Reference →
  Video.
- **General** stacks general presets on top.
- When a style or look changes your prompt, **Style-composed prompt sent** (or
  **Appearance-composed prompt sent**) shows the prompt that will be sent, with **Negative prompt
  sent** when there is one. With general presets stacked, **Stacked** lists them in order and
  **Prompt sent** shows the result.

### Sampling

Leave these empty to use the model's defaults ("Cleared values → model default").

- **Seed** repeats a result when set; empty means random.
- **Steps**, **Guidance**, **Sampler**, **Scheduler** and **Schedule shift** control the
  denoising. Some models run a fixed number of steps; the field then says so. LTX-2.3 and
  LTX-2.3 10Eros have guidance built in, so they hide **Guidance**.
- **Clip strength** (Extend, and Video → Video on Krea Realtime), and **Left clip strength** and
  **Right clip strength** (Bridge), set how closely the new footage follows its clips. MiniMax-H3
  models do not show them.
- **Quality** (**Draft**, **Balanced**, **Final**) is a step-count preset for Stable Video
  Diffusion only. A **Steps** value overrides it.
- **Negative prompt** lists what to avoid, on models that support one. LTX-2.3 and LTX-2.3
  10Eros do not, so they hide it.

See [Video Studio model settings](help:video-model-settings#sampling) for each control and the
models that offer it.

#### For this model

A group of controls that belong to one model family. It appears only when one applies.

- **Lightning (fast 4-step)** (Wan 2.2) renders in four steps without guidance: much faster, with a
  small quality cost.
- **Turbo (step-distilled)** (MiniMax-H3) picks an installed turbo adapter that renders in 4 to 8
  steps instead of the full schedule, or **Off**. It is on by default when an adapter is
  installed. A turbo render is a different sample, not the same one faster; turn it off for the
  reference schedule. Without an adapter the list is disabled; install one from the LoRA library
  in [Models](help:models).
- **Veda sparse attention** (MiniMax-H3) speeds up attention by skipping parts of it.
- **Transformer**, **VAE decoder**, **Choose duration from the prompt**, **Auto duration minimum
  (seconds)**, **Auto duration maximum (seconds)** and **Temporal upsampling** (LTX-2.5). Choosing
  a **Duration** under Model & output turns duration from the prompt off.

## Model settings

[Video Studio model settings](help:video-model-settings) explains each setting in these tabs:
what it does, its range and default, and which models offer it.

## Results

The switch at the top of the results area opens **Latest batch** and **Upscale video**.
It also opens **Linked takes** when the project has a saved take and **Continuous video**
when there are saved attempts or a continuous draft.
Beside it, a summary shows the length, size and frame rate the next clip will have.

### Latest batch

Each run you start here shows a progress card while it renders, with a [cancel control](help:jobs-and-queue#cancel-retry-and-duplicate) and a link
to the queue. The clip appears in the card when it finishes; choose it to preview it. Older clips
of the workspace appear under **Recent Assets**, with the usual [asset actions](help:assets-and-trash). With nothing yet,
the view reads **No fresh clip batch**.

### Continue clip

A finished MiniMax-H3 clip has a **Continue clip** button. It switches to
[Extend](#extend) on the same model with that clip as **Clip to continue**, and sets the closest
supported resolution so the clip is not cropped.

### Side by Side and A/B

After a [Replace person](#replace-person) render, a comparison of the latest replacement appears
under the batch.

- **Side by Side** shows the **Original** next to the **Replacement**.
- **A/B** shows one at a time; switch between **A** (original) and **B** (replacement) to spot
  differences in the same place.

### Linked takes

Enable **Save continuity for linked clips** before rendering a new MiniMax-H3 or
LTX-2.3 clip. Studio saves the scene reference and recent motion with the take in the project. Choose **Continue
linked clip** from the result, or select the take in **Extend** and enable **Use linked
continuation**. Studio uses the source take’s model, tier and exact resolution. LTX-2.3
also keeps the source frame rate and uses the source take’s installed LoRAs at their saved
weights. Check **Character & LoRAs** to see or restore the required adapters. For LTX-2.3,
a saved scene or end anchor must use the same LoRAs in the same order and at the same
weights. Choose ordinary Extend if the saved state or required model is unavailable.

- **Motion overlap** sets the shared span. **Regenerate overlap** redraws the end of that
  span. **Audio hold** sets the amount of source audio to keep independently. Set it to
  zero for a silent source.
- On MiniMax-H3, **Gentle** applies a front scene anchor halfway through sampling. Use it to preserve
  appearance while allowing changes in motion or framing. **Strong** also applies a trailing
  anchor and can hold the original framing when the prompt asks for a turn.
- Use **Scene reference** to inherit the scene, replace it with a compatible saved take, or
  reset appearance while retaining motion. MiniMax-H3’s **Advanced continuity** includes
  anchor start steps, context noise and attention. In LTX-2.3, **Light** guides the first new
  part of the clip with the saved scene. Use **Scene strength** to set the amount, or choose
  **Reset scene and keep motion** to start a new appearance. LTX-2.3 preserves video in
  groups of eight frames plus the opening frame.
- An **End anchor take** uses a saved opening from another take. Keep **Save opening for
  future end anchors** enabled when you want to use the new take this way. LTX-2.3
  **Mute generated audio** is under **Model & output** for saved takes and continuous
  video, and for ordinary clips on MLX.

In **Linked takes**, choose a **Final take** to review the exact path leading to it. Use
**Review from here** to visit an earlier take and see the takes that follow it. **Continue
from this take** starts another branch. **Regenerate take as a branch** opens its saved
recipe with the same parent. Original takes and their descendants stay available.

The path preview shows the picture trims, retained audio and final duration. Set **Audio
feather** to blend sound at joins, then choose **Export this path**. When the job finishes,
use **Download sequence** to save the assembled movie.

### Continuous video

Enable **Continuous video** under **Model & output** on a supported MiniMax-H3 or LTX-2.3
generation model. Set the exact number of frames for the output. Studio shows its duration
at the selected frame rate, the audio sample count and the number of native windows.
Use **Window length** and **Window overlap** to plan how much each window renders and
shares with the next one. LTX-2.3 offers 24, 25 or 30 fps and renders audio at 48 kHz.
MiniMax-H3 uses 24 fps and 32 kHz audio. For continuous LTX-2.3, decoded guides must fit
both a window and the total duration. A guide needs an opening frame plus groups of eight
frames, such as 65 frames.

The main prompt directs the entire video. Under **Window direction**, choose a window number
to give it its own prompt or seed. **Handoff and blending** sets when windows start sharing
predictions and how much their predictions blend. MiniMax-H3 lets you choose whether to
preserve the opening scene. LTX-2.3 guides both stages with the opening scene and shows
the Stage 2 handoff derived from your Stage 1 choice. An empty master seed uses the main
seed or 1. Windows with empty seeds derive their seeds from that master seed.

Use **Render through** to finish the video, review a selected window, or pause after a
blended step. A window review shows the local result before blending. The **Continuous video**
results tab shows progress and saved attempts even after you clear the Queue. To change a
window, select it, edit its prompt
or seed, then choose **Review selected window** or **Resume final render**. Compatible checkpoints
remain available after cancellation or restart. Input changes can require rebuilding dependent
windows and blended steps. Finished movies stay in Assets when you render a new take.

When you choose **Use this recipe**, **Keep seed** preserves the master seed and per-window
seeds. Turn it off to vary the render while keeping the recorded window prompts.

### Upscale video

**Upscale video** enlarges a clip you already have, using SeedVR2. It runs on a Mac with MLX; on
other machines the panel says it is not available.

1. Pick the **Source clip**.
2. Choose a **Scale** of **2×** or **4×**. **Output ≈** shows the resulting size.
3. Set **Softness**: it blurs the source slightly before upscaling, which helps noisy or
   compressed clips. Leave it at 0 for the sharpest result. See
   [Softness](help:video-model-settings#softness).
4. Choose **Upscale clip**. The job goes to the [Queue](help:queue), and the enlarged clip is saved
   as a new asset.

## Video Studio needs a video model

Video Studio needs at least one
[installed video model](help:models-and-downloads#when-a-studio-has-no-model). Without one, the page shows **Video
Studio needs a video model** and offers recommended models: choose **Download** on one, or
**Browse all models** to open [Models](help:models). While the catalog is still loading, the
page shows **Initializing models…** instead. The studio opens by itself when a download finishes.

Each model supports some modes only, and some modes (such as Replace person and the From video
modes) need specific models. In the Simple UI the model picker reads **No video model installed**
until one is installed.

## Simple UI

The Simple version of Video Studio is one scrolling screen for the two most common cases. Replace
person, the From video modes, **Upscale video** and the settings tabs are in the Advanced UI;
see [Simple and Advanced UI](help:simple-and-advanced-ui) for how to switch.

- The top switch has **Text → Video** and **Image → Video**.
- **Prompt** holds your description. **Refine** opens the [rewrite panel](help:prompt-refinement#refine-my-prompt), **Prompt guide**
  opens writing tips, and **Prompt Builder** opens the [Prompt Builder](help:prompt-builder).
- The settings bar holds the model picker, **Size & aspect**, a row of durations in seconds, and
  the [LoRAs](help:loras). A note under the durations explains a model's limits when it has some.
- The **Style** strip picks a [style](help:styles) from the catalog, or **None**.
- **Generate video** starts the run and reads **Rendering…** while it works. Progress and a
  cancel control show beneath it, and the finished clip appears under the results.

The pickers open as sheets over the screen. Each sheet has a **?** button that opens the help
for that sheet.

### Simple model picker

The model field opens a sheet of the installed models that support the current mode; it reads
**No video model installed** until there is one. Under it, the screen shows the model's required
attribution, the model's own description (often its limits and typical render time), and
**Source precision** for a model that ships at one fixed precision.

### Size & aspect

**Size & aspect** opens a sheet of the clip sizes the selected model can render, each labelled
with its aspect and its size in pixels. Larger sizes take longer and use [more memory](help:memory-admission).

### Simple LoRAs

**Add LoRA** opens a sheet that lists the LoRAs that work with the selected model, and can import
a new one. Each added LoRA shows a weight to set how strongly it applies and a control to remove
it. Some models show a note about which LoRAs they pair with.

### Simple prompt guide

**Prompt guide** opens a sheet of short tips for writing a prompt that lands, with an example.
The [Prompt guides](help:prompt-guides) topic has the per-model guides of the Advanced UI.

### Simple Text → Video

Makes a clip from the prompt alone, so the screen shows no **Reference image** tile. Switch to
Image → Video to animate a picture.

### Simple Image → Video

Animates a picture. Tap the **Reference image** tile to attach a start frame from the workspace's
recent images; tap it again to remove it. Until you attach one, the screen reminds you that a
start frame is needed. Models that can work from either end also show a **Last frame** tile; give
a first frame, a last frame or both.

### Rewrite prompt

The Simple **Refine** panel has one button, **Rewrite prompt**, which expands your text into a
detailed motion description and replaces the prompt. There is no review step; edit the result as
you like. If the refinement model is missing, **Download refinement model** queues it.
