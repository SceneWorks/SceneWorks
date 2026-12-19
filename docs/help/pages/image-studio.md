---
id: image-studio
title: Image Studio
kind: page
summary: Generate still images from a prompt, edit an existing image, or make new images of a character.
keywords: [image, text to image, generate, edit image, character, batch, sampling, upscale, LoRA, style, prompt tools, structure, pose, image reference, dataset batch]
related: [models, presets, characters, queue, assets, glossary, image-editor, refmods-guide, prompt-guides, prompt-builder]
appliesTo:
  - advanced:Image
  - advanced:Image/dialog=guide#prompt-guide
  - advanced:Image/tool=imageReference#image-reference
  - advanced:Image/tool=structure#structure-control
  - advanced:Image/tool=describe#prompt-from-image
  - advanced:Image/tool=refine#refine-my-prompt
  - advanced:Image/tool=qwenRewrite#qwen-rewriter
  - advanced:Image/tool=h3Expand#expand-prompt
  - advanced:Image/batch=prompts#prompt-list
  - advanced:Image/batch=dataset#dataset-batch
  - advanced:Image/tab=model#model--output
  - advanced:Image/tab=loras#loras
  - advanced:Image/tab=refmods#refmods
  - advanced:Image/tab=style#style--look
  - advanced:Image/tab=sampling#sampling
  - advanced:Image/tab=finish#upscale--finish
  - advanced:Image/mode=text_to_image#text
  - advanced:Image/mode=edit_image#edit
  - advanced:Image/mode=character_image#with-character
  - simple:image#simple-ui
  - simple:image/sheet=model#simple-settings-bar
  - simple:image/sheet=size#simple-settings-bar
  - simple:image/sheet=lora#simple-settings-bar
  - simple:image/sheet=guide#simple-prompt-helpers
  - simple:image/tool=refine#simple-prompt-helpers
  - simple:image/tool=qwenRewrite#simple-prompt-helpers
  - simple:image/tool=h3Expand#simple-prompt-helpers
  - simple:image/mode=text_to_image#simple-text-tab
  - simple:image/mode=edit_image#simple-edit-tab
order: 10
---

Image Studio turns a prompt into still images. Use it to create a new picture from words, to
change an image you already have, or to make new pictures of a character you saved. Finished
images are saved to your [Assets](help:assets) and appear in the results area beside the
controls.

The page has a compose panel on the left and a results area on the right. The compose panel
holds, from top to bottom: the mode switch, the prompt box with its prompt tools, an **Inputs**
area for modes that need pictures, and a row of settings tabs.

The help icon in the top bar opens the part of this topic you are working in: an open prompt
tool first, then **Batch**, then the open settings tab, then the mode. Close the settings tab
(choose it again) to get help for the mode instead.

## Main workflow

1. Pick a mode: **Text**, **Edit** or **With character**.
2. Pick the inputs the mode needs, such as the image to edit or the character.
3. Write the prompt. Use the prompt tools if you want help writing it.
4. Open **Model & output** to choose the model, the size and the number of images.
5. Optionally add [LoRAs](help:loras), a [style](help:styles), or sampling and finishing changes in the other tabs.
6. Choose **Generate**. The images appear under **Latest batch** as they finish.

Your settings stay on the page when you leave it and come back, so you can make small changes
and generate again.

## Getting an image model

Image Studio needs at least one
[installed image model](help:models-and-downloads#when-a-studio-has-no-model). Without one, the page shows **Image
Studio needs an image model** with a list of recommended models and a **Download** button for
each. A download shows its progress in place; when it finishes, the studio opens without a
reload. **Browse all models** opens [Models](help:models) for the full catalog. While the app is
still checking what is installed, the page reads **Initializing models…** instead.

When no installed model supports the mode you picked, the **Model** list says **No installed
model supports** followed by the mode, with a **Browse models** button. A model that a
[recipe](help:recipes-and-replay#what-a-recipe-cannot-guarantee) or an earlier session saved but that is no longer installed shows as **Unavailable model** until
you pick another. On a Mac, a mode that no Mac model can run is greyed out in the mode switch,
and a note under the prompt says why.

## Modes

The mode switch at the top of the prompt panel picks what the studio does. Each mode shows its
own input controls in the **Inputs** area above the settings tabs.

If no installed model supports a mode, install one in [Models](help:models).

### Text

**Text** generates an image from your prompt alone. It needs no inputs, except for FLUX 3
models, which show a layout editor where you can place reference images in the frame. Text
mode is the only mode that offers **Image reference**, **Structure** and **Prompt from image**.

### Edit

**Edit** changes an image you choose. Describe the change in the prompt ("make it night",
"replace the sky with storm clouds"). The prompt box placeholder reads **Describe the edit to
apply to each image…**.

- **Source image** picks the image to edit with **Select image**. Models that combine two
  images show **Image 1** and **Image 2 (optional)** instead; image 1 is required.
- **Reference images** replaces the source picker for models that take several pictures. Choose
  **Select images**, then **Edit references** to change the set. Each image gets a numbered
  card showing its place in the order the model reads them; use the arrows on the card to
  reorder it and the **×** to remove it. For MiniMax-H3-Image each card can also insert its
  token, such as `<Picture 1>`, into the prompt to refer to it.
- **Fit** decides what happens when the source shape differs from the output size: **Crop**
  fills the frame and trims the edges, **Pad** fits the whole image with neutral bars, and
  **Outpaint** fits the whole image and generates the rest (only for models that can inpaint).
- **Quick edits:** offers ready-made instructions (**Restore photo**, **Detail zoom**, **Fix
  colors**, **Character sheet**, **Deblur**). Choosing one replaces the prompt.
- Some models need an extra edit LoRA before they can edit. When it is installed the studio
  says it is applied automatically and shows an **Identity strength** slider (higher keeps the
  edit closer to the source identity). When it is missing, the studio says so and offers a
  **Download** button; you cannot edit with that model until it is installed.

MOSS edit models replace these inputs with their own reference picker and edit settings; see
[MOSS references](help:image-model-settings#moss-references).

### With character

**With character** generates new images of a [character](help:characters-and-likeness) you saved in
[Characters](help:characters).

- **Character** and **Look** pick the character and, if it has several, the look. A message
  **Select a character** appears until you pick one.
- **Reference identity** lists the character's approved reference images. Choose the one to
  copy the identity from. If the character has no approved reference, the studio shows **No
  approved reference**; approve one in Characters, or generate from the prompt only.
- Depending on the model you also see **Reference strength** (how strongly the reference
  shapes the result) or **Identity strength** (how close the face stays to the reference),
  **Identity structure** (locks face geometry), **Variation** (higher follows the prompt more,
  lower stays closer to the reference) and **View angle** (default **Match reference**; pick
  an angle to turn the head while keeping the identity).
- **Pose library** appears for models that can follow poses. Pick one or more
  [poses](help:poses-and-key-points#using-poses-in-generation) to make one image per pose; this overrides **Variations**. Its **Restore face** option sharpens the
  identity after generation; leave it off to keep the raw render. See
  [Poses](help:image-model-settings#poses) and [faceRestore](help:image-model-settings#facerestore).
- FLUX 3 models show **Edit reference images**, which switches to an ordered list of reference
  pictures like the one in **Edit** mode.

A note under the references explains how the selected model uses them. Raise **Variations** and
leave **Seed** blank to explore different takes of the same character.

## Writing the prompt

Type into the prompt box. Free-text models show a placeholder suggesting what to describe:
subject, lighting, mood and lens. Press the shortcut shown on **Generate** (Cmd+Enter or
Ctrl+Enter) to generate from the keyboard.

Under the prompt box, a row of buttons holds the [prompt tools](#prompt-tools). In Text and
With character modes a **Try:** row offers example prompts; choosing one replaces the prompt.
Beside the mode switch you also find **Batch**, **Prompt guide** and **Saved presets**.

Notes can appear under the prompt box. For models trained on tag-style prompts (Anima and
Illustrious, for example) a hint suggests the tags and quality words the model expects, with a
**Prompt guide →** link. If the prompt is longer than the model can read, a note says the end
will be cut.

### Prompt guide

**Prompt guide** opens the [writing tips](help:prompt-refinement#prompt-guides) for the model you selected: what the model responds to,
example prompts and common mistakes. See [Prompt guides](help:prompt-guides) for the full list.

### Saved presets

**Saved presets** opens the [Presets](help:presets) page, where you manage the [presets](help:how-presets-work) you
saved with **Save as preset** in [Style & look](#style--look).

### Prompt Builder

**Prompt Builder**, first in the row under the prompt box, opens the
[Prompt Builder](help:prompt-builder) for the selected model: pick picture tiles step by step,
then **Replace prompt** or **Append to prompt** sends the result here. Its
[Batch Roulette](help:prompt-builder#batch-roulette) fills **Batch** with a list of rolled
prompts and runs it, in Text and With character modes.

### Structured prompt builder

Models that take a structured prompt (Ideogram, for example) replace the single text box with a
builder. You can write a short idea and let the studio expand it into a full caption, or fill
the caption fields yourself; the builder can also write a caption from a reference picture.
These models offer only **Image reference** and **Structure** as prompt tools.

## Prompt tools

The prompt tools sit in the footer of the prompt box. Choosing one opens a card with its
controls under the prompt; choose it again, or use the close button on the card, to dismiss
it. Only one card is open at a time. Which tools appear depends on the model and the mode.

### Image reference

**Image reference** (Text mode, models that support image-to-image) starts the render from a
picture you choose instead of from noise. Pick it with **Select reference image**; **Change
reference** swaps it. Once a picture is set, **Reference strength** decides how close the result
stays to it: higher keeps more of the picture, lower lets the prompt take over.

Any strength above 0 starts partway through the denoising, so the progress counts only the
remaining steps. While a reference is set, the tool button shows **On**, and a summary under the
prompt reads **Image reference: On** with **Remove image reference** and **Reference settings**.

### Structure control

**Structure** locks the layout of the result to a reference (Text mode, models that support it).
Its card is titled **Structure control**. Pick a **Control type**:

- **Pose** follows body poses. Pick poses from the
  [pose library](help:poses-and-key-points#the-pose-library); each selected pose makes one
  image and overrides **Variations**. Some models first ask for a **ControlNet overlay**. See
  [Pose Library](help:pose-library) to create your own poses.
- **Canny** follows the edges of a picture, and **Depth** follows its depth. Pick the picture in
  **Edge/canny source** or **Depth source**. By default the worker works out the edge or depth
  map from your picture; tick **Use this image as the control map directly (skip
  preprocessing)** if your picture already is one.

**Control strength** sets how strictly the result follows the control; see
[Control strength](help:image-model-settings#control-strength).

### Prompt from image

**Prompt from image** (Text mode) describes a reference picture as an editable prompt. Pick an
image and choose **✨ Describe image**; the text lands in the prompt box for you to edit. A mood
board option combines several pictures into one description. The picture is only used to write
the prompt; it is not sent to generation. If the image captioner is not installed, the card
offers to download it.

### Refine my prompt

**Refine** opens **Refine my prompt**, which [rewrites what you typed](help:prompt-refinement#refine-my-prompt) with more detail, using
the prompt guide for the selected model. You review the rewrite and apply it or keep your
original. If the refiner model is not installed, the card offers to download it.

### Qwen rewriter

**Qwen rewrite** appears for Qwen-Image 2.1 when its official rewriter is installed. It writes
a long descriptive prompt and may suggest an aspect ratio. Apply the rewrite, keep the original,
and accept or ignore the size suggestion separately.

### Expand prompt

**Expand** appears for MiniMax-H3-Image when its prompt expander is installed. It writes a long
caption and proposes a size, which you accept or ignore. In **Batch** mode, the card instead
explains that every prompt in the [batch](help:prompt-batches) is expanded when you run it, with an option to use the
proposed sizes.

## Settings tabs

The tab strip at the bottom of the compose panel has one tab per group of settings. Each tab
shows a one-line summary of its current values; choose a tab to open its panel, and choose it
again to close it. A dot on a tab means you changed something there; a warning dot means it
needs attention (for example a model update or a [RefMod](help:refmods) problem).

Most fields in these tabs appear only for the models that support them.
[Image Studio model settings](help:image-model-settings) explains each one, with its range,
default and the models that offer it.

### Model & output

Pick the model, the image size, and how many images to make. The summary shows the model, the
aspect ratio, the count and the quant tier.

- **Model** lists the installed image models that support the current mode. A badge and a
  notice appear when an update is available for the model. Some models show a licence
  attribution under the list.
- **Aspect** and **Megapixels** set the size: choose the aspect ratio first, then step the
  megapixels up or down. The read-out underneath shows the exact pixel size and the model's
  maximum. A model with one supported size shows **Size** and **Fixed by this model** instead.
  In a dataset batch the size is chosen per image, so these are hidden.
- **Variations** sets how many images one run makes.
- **Source precision** names the precision of the model files on disk.
- **Quant tier** chooses which [installed precision](help:quant-tiers#quant-tier) of the model to use. Higher precision uses
  [more memory](help:memory-admission), and tiers you have not downloaded are disabled. A tier the app picked for this
  machine is marked **Suggested**; choose **Keep** to make it your own pick. See
  [Models](help:models) for how to install tiers.
- **GPU** picks which GPU runs the job when you have more than one; **Auto** lets SceneWorks
  choose.
- **Acceleration** (MOSS models) switches to the faster 8-step or 4-step mode, which needs its
  own components; **Download acceleration components** installs them.
- **Text encoder model**, **Flash attention**, **Lossy attention** and **Enhance prompt** appear
  only for models that support them. **Enhance prompt** asks the model's own prompt enhancer to
  rewrite the prompt before generating; it is separate from **Refine** and is off by default.

Each field is explained under [Model & output](help:image-model-settings#model--output) in the
model settings reference, for example [Resolution](help:image-model-settings#resolution) and
[Quant tier](help:image-model-settings#quant-tier).

### LoRAs

Add LoRAs to steer the model toward a subject or style. The summary shows how many are
selected. See [LoRAs](help:loras) for what a LoRA is.

- **Add LoRA** opens the list of installed LoRAs that fit the selected model, with a count of
  how many are available. Choose one to add it.
- Each added LoRA shows its trigger keywords, a **Weight** slider (how strongly it applies) and
  a remove button (**×**).
- **Import LoRA**, inside the picker, adds a new LoRA from a **Source URL** or an uploaded
  **LoRA File**. Set the **Scope** (**Global** or this project), the **Family** (or leave
  **Auto-detect**), an optional **Name**, **Trigger keywords** and **Notes**, then **Queue
  import**. The LoRA becomes selectable when the import finishes in the [Queue](help:queue).

### RefMods

This tab appears only when the selected model can use RefMods (MiniMax-H3-Image). A RefMod is a
saved reference built from your images or clips that you can reuse across generations.

- **Add RefMod** opens a searchable list of your saved RefMods. **Up to** a number shows when
  you reach the model's limit.
- Each added RefMod has a **Strength** slider (1 uses it as saved; 0 keeps it selected but adds
  nothing, which is useful for A/B comparisons), options for how it is applied, and a remove
  button.
- The line under the list counts how many reference slots the draft uses, split between your
  reference images and your RefMods.
- **Relink…** fixes a RefMod whose file has moved, and **Use its current file** updates a
  [recipe](help:recipes-and-replay) that pinned an older version.

The [RefMods guide](help:refmods-guide#using-refmods-in-image-studio) explains every option.

### Style & look

Shape the look of the result without rewriting your prompt.

- **Style** picks an entry from the [style catalog](help:styles#the-catalog). The style is added to the prompt for you;
  **None** clears it. When a style is active, a preview shows the exact prompt that will be
  sent.
- **Camera**, **Film**, **Looks** and **Lighting** appear for models that support them. Each
  opens a searchable list of prompt recipes; **Looks** lets you combine several.
- **Style preset** picks one of the [presets](help:how-presets-work#two-kinds-of-preset) that fit this model, or **None**. A line under it
  says what the preset adds to the prompt and whether any LoRA it needs is missing.
- **General** stacks general presets on top. A preview shows the order and the prompt they
  produce.
- **Save as preset** stores the current prompt, mode, model, size, variations, sampling
  settings, upscale and finish settings, and LoRAs with their weights as a preset. It leaves the
  seed out, so the preset makes new images each time. Type a name in **Name this setup…**, open
  **Save as preset**, then choose **This project** or **All projects**.

### Sampling

Fine control over how the image is denoised. The tab summary shows **Model defaults** until
you change the steps, guidance or seed. Leave a field blank to use the model's own default,
shown as its placeholder.

- **Seed** repeats a result; leave it blank (placeholder **Random**) for a new image each time.
- **Steps**, **Guidance**, **Sampler**, **Scheduler** and **Schedule shift** control the
  denoising.
- **Width override** and **Height override** set an exact pixel size instead of the size from
  **Model & output**.
- Some models add guidance and prompt options such as **Guidance method**, **Guidance
  interval**, **Long prompts**, **Text style**, **Low-res start**, **Chained denoise passes**,
  **Negative prompt** and **Normalized Attention Guidance**.

A **For this model** group holds controls that only one family of models has: the MOSS
controls, the MiniMax-H3-Image sampler, **Perturbed-Attention Guidance** and **Multi-phase
denoise**.

Each field is explained under [Sampling](help:image-model-settings#sampling) in the model
settings reference, for example [Guidance](help:image-model-settings#guidance) and
[Guidance method](help:image-model-settings#guidance-method).

### Upscale & finish

Post-processing for the finished image. The tab summary reads **Off** until you turn
something on.

- **Upscale** enlarges each result after it is generated. Pick the **Engine** and the
  **Scale**. SeedVR2 adds a detail slider (higher restores more texture). The Iris restoration
  engine plans its own output size and shows **Model**, **Scale** and input sizing options
  instead; see [Iris restoration settings](help:image-model-settings#iris-restoration-settings)
  and the rest of [Upscale & finish](help:image-model-settings#upscale--finish) in the model
  settings reference.
- **Hires.fix** re-renders at a larger size for more detail, with its own **Hires Steps**,
  **Denoising Strength**, **Upscale by** and **Hires CFG Scale**. The line under **Upscale by**
  shows the output size. **Hires.fix** works only in Text mode, and not with an image
  reference, structure control, multi-phase denoise, the PiD decoder or fast samplers; its
  tooltip says why when it is unavailable.
- **PiD decoder** (Non-Commercial) decodes straight to a 2K or 4K **Output** for models that
  offer it.
- **Decoder** (marked **Experimental**) switches to an alternative image decoder for models that
  offer one.
- **Transparent background (RGBA)** keeps an alpha channel for models that can produce one.
  These models have no transparency mode of their own, so the prompt must ask for it. With the
  toggle on, a button
  under the toggle, **Add “The background is transparent. This is an RGBA image with
  transparency.”**, adds that sentence to the prompt. It disappears once the prompt says it.

**PiD decoder** is greyed out while **Upscale** or **Hires.fix** is on, and **Upscale** and
**Hires.fix** are greyed out while **PiD decoder** is on. Turning on **Hires.fix** turns
**Upscale** off; **Upscale** cannot stay on while **Hires.fix** is on.

## Model settings

[Image Studio model settings](help:image-model-settings) explains each setting in these tabs:
what it does, its range and default, and which models offer it.

## Generate

Choose **Generate** to [queue](help:jobs-and-queue) the run. The shortcut is shown on the button. While the model
loads the button reads **Preparing model…**. The job appears in the [Queue](help:queue), and
progress shows in the results area. Validation problems are listed above the settings; fix them
before **Generate** becomes available.

The list of problems is headed **Generate errors** and sits right under the prompt box. If a
[recipe](help:recipes-and-replay#what-a-recipe-cannot-guarantee) asks for a
[quant tier](help:quant-tiers#quant-tier) you have not installed, a note offers **use current settings**.

## Batch

**Batch** switches the prompt box into [batch mode](help:prompt-batches) so one click queues many images. Choose
**Batch** again to go back to a single prompt. What a batch does depends on the mode.

### Prompt list

In Text and With character modes, a batch runs a list of prompts with the current settings.

- **Prompts — one per line** holds the prompts. Use `{{name}}` to make a value box under
  **Variables**, `{{red|blue|green}}` for inline choices, and linked groups such as
  `{{p:he|she}}` for options that must change together. Start a line with `[WxH]` for an exact
  size or `[16:9]` for that aspect ratio at the size chosen in **Megapixels**. Use `---` to write a
  prompt over several lines.
- **Tags for generated images** adds tags to every image in the batch.
- **First prompt preview** shows the first prompt as it will be sent, and the total shows how
  many images the batch makes (prompts × variations × variable values).
- **Save this batch** stores the batch: type a **Batch name**, pick **Global** or **This
  project**, and choose **Save**. **Saved batches** lists your batches; choose one to load it, or
  its **×** to delete it.
  A loaded batch shows **Editing saved batch**, and **Save** becomes **Update**; **+ New batch**
  starts a new one.
- **Export .json** and **Import .json** move a batch between machines.

The run button reads **Run batch** followed by the image count. A large batch asks you to
confirm with **Queue** followed by the count. While it runs, the progress line counts done and
failed images, with **Stop**, **Cancel remaining** or **Clear**.

### Dataset batch

In Edit mode, **Batch** edits every image in an [image data set](help:datasets-and-captions) with the same prompt.

- Pick the **Dataset** from **Select a dataset**; **Refresh datasets** reloads the list. If you
  have none, create an image data set in [Data Sets](help:data-sets).
- Each image keeps its own shape: the studio picks the largest supported size within 10% of the
  image's aspect ratio, or the closest one.
- **Tags for generated images** tags every result.

The run button reads **Generate** followed by the image count.

## Results

The results area on the right shows what you made.

### Latest batch

**Latest batch** shows a progress card for each run you started here, with thumbnails as images
finish and a cancel control while it runs. Choose a thumbnail to open the preview, or the queue
link on the card to follow it in the [Queue](help:queue). When nothing has been made yet the
area reads **No fresh image batch**.

### Recent Assets

Earlier images from the project appear in a grid, under **Recent Assets** when a run is also
shown. Each card can be previewed, rated or [deleted](help:assets-and-trash#the-trashcan), the same as in [Assets](help:assets).

## Simple UI

The Simple version of Image Studio is one scrolling screen with fewer controls. It runs the same
models and makes the same images; it hides the controls most people never change.

### Simple Text tab

**Text** makes an image from your prompt. The **Reference** tile under the prompt can attach a
picture for models that use one; a model that cannot use a reference says so on the tile.

### Simple Edit tab

**Edit** changes a picture. Pick it with the **Source image** tile (required); until you do, the
screen reads **Pick the image you want to edit to start a run.** A **Quick edits:** row under
the prompt offers ready-made instructions. If the model needs an edit LoRA that is not
installed, a notice offers **Download it**.

MOSS edit models replace the **Source image** tile with **Ordered MOSS references**: pick each
picture with **Select image** (**Image 1** is the one to edit), **Add reference image** for more,
and **Remove image** or **Repeat image** on each; the list under them sets the order. The MOSS
edit controls follow.

### Simple prompt helpers

Enter your text in **Prompt**. **Prompt guide**, beside the label, opens a sheet of four
general tips for writing a prompt (lead with the subject, be concrete, name the look, describe
what you want) and an example to try. **Prompt Builder**, beside it, opens the
[Prompt Builder](help:prompt-builder); a [Batch Roulette](help:prompt-builder#batch-roulette) run
from it shows its progress under **Generate**. It is the same for every model; the model's own prompt
guide is in the Advanced UI. Tiles under the prompt open prompt helpers: **Refine** ([AI-rewrite your prompt](help:prompt-refinement#refine-my-prompt)), and, for models that have them,
**Qwen rewriter** and **Expand prompt**. Each shows its rewrite for you to apply or ignore.

### Simple settings bar

- The model picker lists the models that support the tab; its description and **Source
  precision** show under it.
- **Size & aspect** opens a sheet of sizes to choose from.
- **Variations** is a chip row for the number of images.
- **Transparent background (RGBA)** appears for models that support it, with a button that asks
  for transparency in the prompt.
- **LoRAs** has an **Add LoRA** button, which opens a sheet of compatible LoRAs where you can
  also import one. Each added LoRA has a **Weight** control and buttons to add its
  [keywords](help:loras#trigger-words) to the prompt.

### Simple advanced fold

The **Advanced** fold appears when the selected model has extra controls of its own: **Steps**,
**Seed**, **Guidance**, **Negative prompt**, **Custom size**, and ordered **References** for
models that take several pictures. MOSS edit models add
[Training shift](help:image-model-settings#training-shift),
[Schedule shift](help:image-model-settings#schedule-shift) and
[Context limit](help:image-model-settings#context-limit) (the maximum sequence length).

### Simple style strip

The **Style** strip picks a [style](help:styles), or **None** for no style.

### Simple generate and results

**Generate** reads **Generate** followed by the number of images, then **Generating…** while
running. Progress and a cancel control appear right under the button, and **Results** appear
below.

The Simple screen does not have **With character** mode, the settings tabs, **Batch**, the full
prompt-tool set or the **Upscale & finish** panel. Open Image Studio in the Advanced UI for
those. See [Simple and Advanced UI](help:simple-and-advanced-ui) for how to switch.
