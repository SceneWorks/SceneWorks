---
id: image-studio
title: Image Studio
kind: page
summary: Generate still images from a prompt, edit an existing image, or make new images of a character.
keywords: [image, text to image, generate, edit image, character, batch, sampling, upscale, LoRA, style]
related: [models, presets, characters, queue, assets, glossary]
appliesTo:
  - advanced:Image
  - simple:image#simple-ui
order: 10
---

Image Studio turns a prompt into still images. Use it to create a new picture from words, to
change an image you already have, or to make new pictures of a character you saved. Finished
images are saved to your [Assets](help:assets) and appear in the results area beside the
controls.

The page has a prompt box with a mode switch at the top, a row of settings tabs along the
bottom of the prompt panel, and a results area for the images.

## Modes

The mode switch at the top of the prompt panel picks what the studio does. Each mode shows its
own input controls above the prompt.

- **Text** generates an image from your prompt alone.
- **Edit** changes an image you choose. The input area asks for a source image; the label reads
  **Source image**, or **Image 1** and **Image 2 (optional)** for models that combine two
  images. A model that takes several reference images shows **Reference images** with a
  **Select images** button instead. Some models need an extra edit LoRA before they can edit;
  when it is missing, the studio says so and offers a **Download** button.
- **With character** generates new images of a character you saved in
  [Characters](help:characters). Pick a character (and a look, if it has several) in the input
  area. **Reference identity** lists the character's approved reference images; choose which
  one to copy the identity from. If the character has no approved reference, the studio tells you
  to approve one in Character Studio, and a generation uses the prompt only. Depending on the
  model you also see controls such as **View angle** (default **Match reference**) and strength
  sliders for identity and variation.

If no installed model supports a mode, install one in [Models](help:models).

## Writing the prompt

Type into the prompt box. Below it, a row of buttons holds the prompt tools, and a **Try:**
row offers example prompts you can choose to fill the box (Text and With character modes).
Beside the mode switch you also find **Batch**, **Prompt guide** and **Saved presets**.

**Prompt guide** opens the writing tips for the model you selected. **Saved presets** opens the
[Presets](help:presets) page.

## Prompt tools

The prompt tools sit under the prompt box. Choosing one opens a card with its controls; choose
it again, or use the close button on the card, to dismiss it. Which tools appear depends on the
model.

- **Image reference** starts a generation from a picture you select and shows a **Reference
  strength** slider. While a reference is set, the tool shows **On** and a summary with
  **Remove image reference** and **Reference settings** appears under the prompt.
- **Structure** uses a picture's pose, edges or depth to guide the layout (models that support
  strict control).
- **Prompt from image** describes a reference image, or a mood board, as an editable prompt.
- **Refine** rewrites what you typed for clarity and detail. It opens as **Refine my prompt**.
- **Qwen rewrite** appears for Qwen-Image 2.1. It writes a long descriptive prompt and may
  suggest an aspect ratio you can accept or ignore.
- **Expand** appears for MiniMax-H3-Image. It writes a long caption and a proposed size.

Models that take a structured prompt (Ideogram, for example) replace the single text box with a
structured prompt builder and offer only **Image reference** and **Structure**.

## Settings tabs

The tab strip under the prompt has one tab per group of settings. Each tab shows a one-line
summary of its current values; choose a tab to open its panel. A marked tab means you changed
something there.

### Model & output

Pick the **Model**, the image size, and how many images to make. A badge on the tab marks a
model with an update available.

- **Model** lists the installed image models that support the current mode.
- The size control shows **Size**, **Aspect** and a megapixel stepper, or a fixed size when
  the model has one (**Fixed by this model**). Choose the aspect ratio first, then adjust the
  size.
- **Variations** sets how many images one run makes.
- **Quant tier** chooses which installed precision of the model to use. Higher precision uses
  more memory, and tiers you have not downloaded are disabled. See
  [Models](help:models) for how to install them.
- **Text encoder model**, **Flash attention**, **Lossy attention** and **Enhance prompt** appear
  only for models that support them. **Enhance prompt** asks the model's own prompt enhancer
  to rewrite the prompt before generating; it is separate from **Refine** and is off by
  default.

### LoRAs

Add LoRAs to steer the model toward a subject or style. Each added LoRA has a **Weight**
slider and a remove button. **Add LoRA** opens the list of LoRAs that fit the selected model,
and the panel can import a new one. The tab summary shows how many are selected.

### RefMods

This tab appears only when the selected model supports RefMods. A RefMod conditions the
generation on reference material in a reusable way. The panel lets you choose RefMods and see
how they combine with any reference images.

### Style & look

Shape the look of the result without rewriting your prompt.

- **Style** picks an entry from the style catalog. The style is added to the prompt for you;
  **None** clears it. The panel previews the exact prompt that will be sent.
- **Style preset** picks one of the model's presets, and **General** stacks general presets on
  top. A preview shows what the stack adds.
- Camera, film, look and lighting pickers appear for models that support them.
- **Save as preset** stores the current prompt fragments and LoRAs as a preset, for **This
  project** or **All projects**.

### Sampling

Fine control over how the image is denoised. The tab summary shows **Model defaults** until
you change something. Common fields:

- **Seed** repeats a result; leave it blank (placeholder **Random**) for a new image each time.
- **Steps**, **Guidance**, **Sampler**, **Scheduler** and **Schedule shift**.
- **Negative prompt** for models that accept one.
- **Width override** and **Height override** set an exact size.

A **For this model** group holds controls only that model has, such as guidance method, long
prompt handling and prompt-attention options.

### Upscale & finish

Post-processing for the finished image. The tab summary reads **Off** until you turn
something on.

- **Upscale** enlarges the result by a **Scale** factor using the chosen **Engine**. Some
  engines add a detail slider.
- **Hires.fix** re-renders at a larger size, with its own steps, denoising strength, upscale
  factor and CFG.
- **Decoder** (marked **Experimental**) and **PiD decoder** switch the image decoder for models
  that offer an alternative.
- **Transparent background (RGBA)** keeps an alpha channel for models that can produce one.

## Model settings

[Image Studio model settings](help:image-model-settings) explains each setting in these tabs:
what it does, its range and default, and which models offer it.

## Generate

Choose **Generate** to queue the run. The shortcut is shown on the button. While the model
loads the button reads **Preparing model…**. The job appears in the [Queue](help:queue), and
progress shows in the results area. Validation problems are listed above the settings; fix them
before **Generate** becomes available.

## Batch

**Batch** switches the prompt box into batch mode so one click queues many images.

- In Text and With character modes, enter **Prompts — one per line**. Use `{{name}}` style
  variables and `{{red|blue}}` choices to expand one line into several prompts; start a line
  with `[WxH]` or `[16:9]` to set its size. Set **Tags for generated images** to tag the
  results. You can save a batch (**Save this batch**) and reload it from **Saved batches**.
- In Edit mode, batch edits every image in a dataset with one prompt. Choose a **Dataset**
  from **Select a dataset**; each image keeps its own aspect ratio.

The run button reads **Run batch** followed by the image count, or **Generate** followed by the
count for a dataset batch. A large batch asks you to confirm with **Queue** and a count.

## Results

The results area on the right shows the **Latest batch**: a progress card for each run, with thumbnails as images finish and a cancel control while a run is going. Choose
a thumbnail to open the preview. Earlier images from the project appear under **Recent
Assets**. When nothing has been made yet the area reads **No fresh image batch**.

## Simple UI

The Simple version of Image Studio is one scrolling screen with fewer controls.

- The top switch has only **Text** and **Edit**. There is no **With character** mode.
- Enter your text in **Prompt**. **Prompt guide** sits beside the label. In Edit mode, built-in
  edit recipes appear under the prompt.
- Tile buttons under the prompt open prompt helpers: **Refine** (AI-rewrite your prompt),
  and, for models that have them, **Qwen rewriter** and **Expand prompt**.
- Under the tiles, the **Source image** tile (Edit) or **Reference** tile (Text) picks an
  image. A model that cannot use a reference says so.
- The settings bar holds the model picker, a **Size & aspect** sheet, a **Variations** chip row,
  and, for models that support it, **Transparent background (RGBA)**. **LoRAs** has an **Add
  LoRA** button with a **Weight** control for each LoRA.
- The **Advanced** fold appears when the selected model has extra controls of its own.
- The **Style & Presets** strip picks a style.
- **Generate** reads **Generate** followed by the number of images, then **Generating…** while
  running. Progress and a cancel control appear right under the button, and **Results** appear below.

The Simple screen does not have the settings tabs, **Batch**, the full prompt-tool set or
the **Upscale & finish** panel. Open Image Studio in the Advanced UI for those. See
[Simple and Advanced UI](help:simple-and-advanced-ui) for how to switch.
