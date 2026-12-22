---
id: image-editor
title: Image Editor
kind: page
summary: Edit an image in layers with crop, upscale, color grade, cutout and AI editing tools, then save the result to your workspace.
keywords: [image editor, layers, crop, upscale, color grade, cutout, inpaint, AI edit, boxes, depth map, de-AI, DLSS 5, transform, detail, mask, SAM3, blend mode, keyboard shortcuts]
related: [image-studio, assets, models, queue, vector-studio]
appliesTo:
  - advanced:ImageEditor
  - advanced:ImageEditor/dialog=shortcuts#keyboard-shortcuts
  - advanced:ImageEditor/tool=move#move
  - advanced:ImageEditor/tool=transform#transform
  - advanced:ImageEditor/tool=crop#crop
  - advanced:ImageEditor/tool=upscale#upscale
  - advanced:ImageEditor/tool=detail#detail
  - advanced:ImageEditor/tool=color#color-grade
  - advanced:ImageEditor/tool=dlss5#dlss-5
  - advanced:ImageEditor/tool=deai#de-ai
  - advanced:ImageEditor/tool=cutout#cutout
  - advanced:ImageEditor/tool=edit#ai-edit
  - advanced:ImageEditor/tool=boxes#boxes
  - advanced:ImageEditor/tool=depth#depth-map
order: 70
---

Image Editor is a layer-based canvas for finishing and changing images you already have. Use
it to crop, resize, grade color, remove a background, upscale, add texture, or edit parts of
an image with a prompt. It is the place to go when you want to change a picture rather than
generate a new one from scratch (for that, see [Image Studio](help:image-studio)).

The editor has a top bar, a **Tools** rail on the left, the canvas in the middle, the
**Properties** inspector with the controls of the selected tool, and the **Layers** panel. A
status bar at the bottom shows the tool, the zoom, the image size and the layer count. The help
icon in the top bar opens the section for the tool you have selected, or for **Keyboard
shortcuts** while that list is open.

## Main workflow

1. Open an image with **Open**, or drag one onto the canvas.
2. Pick a tool in the **Tools** rail and set its controls in **Properties**.
3. Apply the tool. Each change can be undone.
4. Choose **Save** to store the result as a new image in your workspace, or **Download** to
   save a PNG to your computer.

The AI tools (**Upscale**, **Detail**, **AI Edit**, **Boxes**, **Depth map** and **DLSS 5**) run
as [jobs on a worker](help:jobs-and-queue). While one runs, a card over the canvas shows its progress with a **Cancel**
button, and the other tools wait. Running jobs also show in the [Queue](help:queue).

## Opening an image

When no image is open, the canvas reads **Open an image to start editing**. You can drag an
image onto the canvas, or choose **Open** in the top bar to pick one in the **Open image**
dialog: choose from the [workspace library](help:assets-and-trash), or drag in a file from your computer. Opening
another image asks first if you have unsaved edits.

Very large images are scaled down on the canvas so they stay responsive. A note on the canvas
says so, and says what size a download will have.

### New layout

**New layout** (or **start a blank layout** on the empty canvas) starts a blank canvas for the
[Boxes](#boxes) tool. In the **New blank layout** dialog choose an **Aspect** and a **Size (long
side)**; the line under them shows the exact size. **Create** opens the canvas with Boxes
selected.

## Top bar

- The image name and its size and format show on the left.
- **Source** previews the asset you opened.
- **Analyze for AI** checks the image for signs that it was AI-generated. Its dialog shows an
  **AI evidence score** and diagnostic views (**Analyzed image**, **High-pass residual**, **FFT
  spectrum**, **Error Level Analysis**, **Regional evidence**). For an image saved from the
  editor, it also checks the linked original. **Try again** reruns a failed check.
- The keyboard button (**⌨**) opens [Keyboard shortcuts](#keyboard-shortcuts).
- The undo and redo buttons step through your edit history.
- **Panel layout** buttons arrange the panels: **Stacked panels**, **Inspector right**,
  **Inspector left** and **Dock bottom**. The editor remembers your choice.
- The theme button switches between light and dark.

## Saving and downloading

**Unsaved** appears in the top bar while you have edits that are not saved, and **Saved ✓**
appears after a save.

- **Save** writes a [new image](help:assets-and-trash#where-assets-come-from) to your workspace library. Your original is left untouched.
  **Save** is available only when there are unsaved edits.
- **Download** saves a PNG to your computer. The note next to it says whether the
  [recipe that produced the image is carried in the file](help:workflow-sharing#what-travels-in-the-file); edits such as a crop drop it.
- **Close** closes the image. If you have unsaved edits or a running job, it asks you to
  confirm first.

## Layers

The **Layers** panel lists the layers in the image, top layer first, with a count. Choose the
title to collapse or expand the list. Most tools act on the active layer; choose a layer to make
it active.

- **Add layer** (**+**) adds a blank layer.
- The eye button hides or shows a layer.
- Choose a layer's name to rename it.
- The active layer also shows an opacity slider and number, a blend mode list (**Normal**,
  **Multiply**, **Screen**, **Overlay** and others), and buttons to **Move up**, **Move down**,
  **Duplicate** and **Delete** it. You cannot delete the last layer.

**DLSS 5** and **De-AI** add their result as a new layer above the source.

## Properties

The **Properties** inspector shows the selected tool's name, a one-line description, and its
controls. In the **Stacked panels** layout each tool is a row you can expand; choose the open
tool's row again to collapse it.

## Tools

The **Tools** rail lists the tools. Choosing one opens its controls in **Properties**, and a hint
on the canvas says what to do next. A tool is greyed out when it cannot run: **Upscale** on a
Mac that cannot run it, **Detail** with no detail model installed, or any AI tool while another
AI job runs.

### Move

**Move** pans and inspects the canvas: drag to pan and scroll to zoom. Its panel shows the
**Document** size (**Dimensions**) and **Layers** count, and **Quick actions**: **Fit to view**
and **Actual size (100%)**.

### Transform

**Transform** moves, scales and rotates the active layer. Set **Position** (**X** and **Y**),
**Scale** and **Rotation**, or **Flip horizontal** and **Flip vertical**. You can also drag the
handles on the canvas. **Reset transform** undoes the change and **Done** returns to Move.

### Crop

**Crop** trims the image to a size or ratio.

- **Aspect ratio** offers **Freeform**, **1:1**, **3:4**, **5:7**, **8:10** and **16:9**. **⟲
  Swap orientation** turns a ratio from portrait to landscape.
- **Width** and **Height** set an exact crop size; you can also drag the crop handles.
- **Straighten** rotates the image inside the crop by up to 15 degrees. Inset the crop so the
  corners stay filled.
- **Apply crop** crops; **Cancel** leaves the image as it was.

### Upscale

**Upscale** increases resolution with AI. Choose an **Engine**: Real-ESRGAN (fast and faithful,
a good default), SeedVR2 (restores detail in degraded sources) or Iris restore (restoration at any
scale). Which engines appear depends on what is installed.

- **Scale factor** picks the enlargement, and **Output size** shows the result size.
- SeedVR2 adds **Detail recovery**: higher restores more texture, 0 stays faithful to the
  original.
- Iris shows a **Restoration** section instead, where you pick the model, the scale and how the
  input is sized; it plans the output size before it runs.

The button reads **Upscale image**, or **Restore image** for Iris. **Cancel** returns to Move.

### Detail

**Detail** refines texture with a tile ControlNet. Choose a **Backbone** model, then set
**Detail amount** (higher invents more fine texture) and **Structure lock** (higher keeps the
composition closer to the source). Choose **Enhance detail** to run it.

Detail needs the SDXL tile ControlNet. **Required model** says whether it is installed, and
offers a download button when it is not. If no detail-capable backbone is installed, the
**Detail** tool is greyed out; install one in [Models](help:models).

### Color grade

**Color grade** adjusts tone and color, with a live preview. Pick one of three views:

- **Adjust** has **Brightness**, **Contrast**, **Saturation** and **Temperature** sliders.
  Double-click a slider to reset it.
- **Levels** sets **Black point**, **Gamma** and **White point** for a **Channel** (**Master
  (RGB)**, **Red**, **Green** or **Blue**), over a histogram.
- **Curves** shapes the **Tone curve** for a channel. Drag points to reshape it; double-click to
  add a point.

**Reset** clears the current view and **Apply grade** commits the grade to the layer.

### DLSS 5

**DLSS 5** adds neural lighting and detail. It is experimental, needs the SceneWorks desktop app
for Windows with an RTX 50-series card and the DLSS program folder set in
[Settings](help:settings#device), and is not offered on a Mac. It works on everything visible and
adds the result as a new layer.

- **Style** picks **Default**, **Natural** or **Cinematic**.
- **Strength** sets how much of the change to keep (above 100% exaggerates it), **Structure**
  the fine shape and texture detail, and **Tone** the local light and contrast.
- **Adjust skin separately** adds a **Skin detail** slider.

**Apply DLSS 5** runs it. The panel says why it cannot run, for example when the image is
smaller than 256 pixels on a side. To try other settings on the same picture, hide or undo the
last result first.

### De-AI

**De-AI** adds natural texture, grain and color to take the synthetic look off an image. It
previews on the canvas and adds the result as a new layer.

- **Sharpening** and **Grain** (or **Sensor noise**) set the texture.
- **Color preset** picks a film-style grade (**Natural Film**, **Faded**, **Warm Portrait**,
  **Cool Muted**, **Black & White**), with a **Preset strength** slider.
- **Camera effects** adds **Lens distortion**, **Chromatic aberration** and **Moiré**, and a
  **Noise type**: **Tonal grain** or **Bayer sensor noise**.
- **Fine-tune** sets the **High pass radius** and the shadow, midtone and highlight noise. These
  values scale with the image size; **View at 100%** shows the real effect.

**Reset** restores the defaults and **Apply** adds the layer. Apply it at the final size,
because upscaling or AI edits can soften fine texture.

### Cutout

**Cutout** removes a background and leaves transparency. There are two ways to select.

- **Color key**: click a background pixel on the canvas. The **Sample** read-out shows where you
  clicked and a checkerboard previews the result. **Connected** removes only the matching area
  touching that pixel; **Global** removes every matching pixel on the layer. **Tolerance** sets
  how close a color must be to match, and **Softness** feathers the edge.
- **SAM3 object selection**: choose **Smart select** and drag a box around an object. SAM3
  selects it for you. If SAM3 is supported but not installed, **Install SAM3** downloads it.

Once something is selected, **Refine selection** lets you paint with the **Refine brush**
(**Brush size**, **Add to selection** or **Erase from selection**) and tidy the edge with
**Refine radius** and **Feather**, **Grow**, **Shrink** and **Invert**. Choose **Keep selected**
or **Remove selected**, then **Apply cutout**. **Sample another color** starts the color key
over, and **Cancel** leaves the tool.

### AI Edit

**AI Edit** changes the image with a prompt, or repaints just one region (inpaint).

- **Model** picks an installed edit model. If none is installed, the panel reads **No
  edit-capable models installed**.
- **Instruction** describes the change. The quick-edit buttons under it fill in a ready-made
  instruction.
- **Transparent background (RGBA)** appears for models that can keep transparency, so a cut-out
  stays a cut-out. These models have no transparency mode, so the instruction must ask for it:
  **Add “The background is transparent. This is an RGBA image with transparency.”** adds that
  sentence to the instruction.
- If the model needs an edit LoRA, the panel says it is applied automatically and shows
  **Identity strength**, or offers to download it.
- **LoRAs** lets you add [LoRAs](help:loras) to steer the edit, each with a **Weight**.
- **Output** sets the **Aspect** (**Match canvas** keeps the current shape). For another aspect,
  **Fill new area** chooses **Crop**, **Pad** or **Outpaint**.
- **Mask** (models that can inpaint) confines the edit to a region. Turn it **On**, then paint
  with **Brush** (with **Brush size** and **Eraser**) or use **Smart select** to box an object.
  **Refine selection** has **Radius**, **Feather**, **Grow**, **Shrink**, **Invert** and
  **Clear**.
- **Reference images** (models that take several pictures) adds pictures with **+**. The
  working image is always Image 1; the arrows change the order the others are read in.
- **Seed** (blank is random) and **Guidance** (blank uses the model default).
- MOSS edit models, including imported fine-tunes, add the edit settings Image Studio has:
  [Acceleration](help:image-model-settings#acceleration), steps, shifts and reference options, and
  under **Sampling and guidance (optional)** the sampler, scheduler, skip layers, skip-layer
  guidance, PAG and NAG. An acceleration whose files are missing offers **Download acceleration
  components**.

The button reads **Generate edit**, or **Inpaint region** when a mask is active. The result
replaces the canvas image, and you can undo it.

### Boxes

**Boxes** edits or composes by region.

- **Box color** picks the color for the next box; the last swatch picks a custom color. Drag on
  the canvas to draw a box.
- **Regions** lists the boxes; a **!** marks a box that still needs details. **Delete** removes
  the selected box and **Clear all** removes them all.
- **Region details** describes the selected box: **Object** or **Text**, a **Description**,
  **Literal text** for text boxes, and up to five **Element colors**. A note says whether the
  box is complete enough for Ideogram's layout mode.
- **Generate** picks the edit model and the prompt. **Auto-prompt** writes the prompt from your
  boxes; then choose **Generate**.

### Depth map

**Depth map** estimates relative depth with Iris-3B and saves it as a new [library asset](help:assets-and-trash): the
raw depth data plus a colorized preview. The image itself does not change. The depth comes from
the saved library image, so save your edits first.

- **Model** appears when you have trained depth models besides the release model.
- **Processing resolution**: **Capped** (faster, bounded memory, with a **Max side (px)**) or
  **Native** (the source resolution; large photos need much more memory).
- **Estimate depth** runs it, and **Cancel depth estimation** stops it.
- **Open depth map** previews the result. **Depth maps of this image** lists earlier maps; **Use
  these settings** copies the settings one was made with.

## Keyboard shortcuts

Press **?** (or use the keyboard button) to open **Keyboard shortcuts**; press it again or
**Esc** to close the list. Shortcuts do not work while you type in a field.

- Tools: **M** Move, **T** Transform, **C** Crop, **U** Upscale, **D** Detail, **G** Color
  grade, **E** AI edit and **B** Boxes.
- View: **+** and **−** zoom, **0** fits to view, **1** shows actual size (100%).
- Edit: Cmd+Z or Ctrl+Z undoes; Shift+Cmd+Z, Shift+Ctrl+Z or Ctrl+Y redoes. **Delete** removes
  the selected box, and **Esc** cancels the current gesture or selection.

## Zoom

The bar at the bottom of the canvas has **−** (zoom out), the zoom percentage, **+** (zoom in),
**Fit** (fit to view) and **100%** (actual size).

AI tools need their [models installed](help:models-and-downloads#when-a-studio-has-no-model). Where a model is missing, the panel says so and usually
offers a download; see [Models](help:models).
