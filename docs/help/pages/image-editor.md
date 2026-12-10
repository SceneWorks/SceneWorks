---
id: image-editor
title: Image Editor
kind: page
summary: Edit an image in layers with crop, upscale, color grade, cutout and AI editing tools, then save the result to your workspace.
keywords: [image editor, layers, crop, upscale, color grade, cutout, inpaint, AI edit, boxes, depth map, de-AI]
related: [image-studio, assets, models, queue, vector-studio]
appliesTo:
  - advanced:ImageEditor
order: 70
---

Image Editor is a layer-based canvas for finishing and changing images you already have. Use
it to crop, resize, grade color, remove a background, upscale, add texture, or edit parts of
an image with a prompt. It is the place to go when you want to change a picture rather than
generate a new one from scratch (for that, see [Image Studio](help:image-studio)).

## Opening an image

When no image is open, the canvas reads **Open an image to start editing**. You can drag an
image onto the canvas, or choose **Open** in the top bar to pick one from the workspace in the
**Open image** dialog. **New layout** starts a blank canvas for box layout: choose an **Aspect**
and a **Size (long side)** in the **New blank layout** dialog.

The top bar also holds:

- **Source**, which previews the asset you opened.
- **Analyze for AI**, which appears when the image can be analyzed.
- The undo and redo buttons, and the keyboard shortcuts button (see below).
- A set of panel layout buttons: **Stacked panels**, **Inspector right**, **Inspector left**
  and **Dock bottom**. The editor remembers your choice.
- A theme toggle.

## Saving and downloading

**Unsaved** appears next to the image name while you have edits that are not saved, and **Saved
✓** appears after a save.

- **Save** writes a new image to your workspace library. Your original is left untouched.
- **Download** saves a PNG to your computer. A small note next to it says whether the recipe
  that produced the image is carried in the file.
- **Close** closes the image and discards unsaved edits, after asking you to confirm.

## Layers

The **Layers** panel lists the layers in the image, with a count. The **+** button adds a
blank layer. Each layer has controls to hide or show it, rename it, move it up or down,
duplicate it and delete it. Most tools act on the active layer. **DLSS 5** adds its result as a new layer.

## Tools

The **Tools** rail lists the tools. Choosing one opens its controls in the inspector panel.

- **Move** pans and inspects the canvas. Its panel shows the **Document** size and layer
  count, and **Quick actions** such as **Fit to view**.
- **Transform** moves, scales and rotates a layer. Set **Position**, **Scale & rotation**,
  **Flip horizontal** or **Flip vertical**, or drag the handles on the canvas. **Reset
  transform** undoes the change and **Done** accepts it.
- **Crop** trims to a size or ratio. Choose an **Aspect ratio**, set **Width** and **Height**,
  use **Straighten** to rotate within the crop, then choose **Apply crop**.
- **Upscale** increases resolution. Choose an **Engine** and a **Scale factor**; the panel
  shows the **Output size**. The restoration engine adds **Detail recovery**. The button reads
  **Upscale image** (or **Restore image** for the restoration engine). Which engines appear
  depends on what is installed.
- **Detail** refines texture with a tile ControlNet. Choose a **Backbone**, then set **Detail
  amount** (higher invents more fine texture) and **Structure lock** (higher keeps the
  composition closer to the source). Choose **Enhance detail** to run it. If no detail-capable
  model is installed, the panel says so and lists the required model.
- **Color grade** adjusts tone, levels and curves. Pick a **Channel** (**Master (RGB)**,
  **Red**, **Green** or **Blue**), set **Black point**, **Gamma** and **White point**, and
  shape the **Tone curve** by dragging points (double-click to add one). **Reset** clears the
  grade and **Apply grade** commits it.
- **DLSS 5** adds neural lighting and detail. It is experimental. It works on everything
  visible and adds the result as a new layer. Choose a **Style**, and optionally **Adjust skin
  separately**.
- **De-AI** adds natural texture, grain and color to take the synthetic look off an image.
  Choose a **Color preset**, set the **Camera effects**, and fine-tune with **Fine-tune**.
  Apply it at the final size, because upscaling or AI edits can soften fine texture.
- **Cutout** removes a color-keyed background. Click a background pixel to sample the color,
  then set **Connected** or **Global** selection, **Tolerance** and **Softness**. With SAM3
  installed you can instead draw a box around an object and refine the selection with
  **Feather**, **Grow**, **Shrink** and **Invert**. Choose **Keep selected** or **Remove
  selected**, then **Apply cutout**.
- **AI Edit** makes prompt-driven edits and inpaints. Pick a **Model**, describe the change in
  **Instruction**, and optionally add reference images (the working image is always Image 1).
  Set **Aspect**, **Seed** and **Guidance** as needed, and tick **Transparent background
  (RGBA)** to keep an alpha channel. Turn on **Mask** to confine the edit to a region you
  paint with **Brush** and **Eraser**, or select with SAM3. The button reads **Generate edit**,
  or **Inpaint region** when a mask is active.
- **Boxes** edits by region layout. Pick a **Box color**, drag on the canvas to draw a colored
  region, and describe what belongs there under **Region details** (**Object**, **Text**,
  **Description**, **Literal text**). Enter a prompt (or use **Auto-prompt**) and choose
  **Generate**. **Delete** removes the selected box and **Clear all** removes them all.
- **Depth map** estimates relative depth with Iris-3B. When it finishes you can **Open depth
  map**, and earlier maps for the image are listed under **Depth maps of this image**.

AI tools need their models installed. Where a model is missing, the panel says so and offers
a download; see [Models](help:models). Running jobs show in the [Queue](help:queue).

## Keyboard shortcuts

Press **?** (or use the keyboard shortcuts button) to open **Keyboard shortcuts**. Tools:
**M** Move, **T** Transform, **C** Crop, **U** Upscale, **D** Detail, **G** Color grade, **E**
AI edit and **B** Boxes. View: **+** and **−** zoom, **0** fits to view, **1** shows actual
size. Edit: undo and redo with the platform modifier key (Cmd or Ctrl) plus **Z**, **Delete**
removes the selected box, and **Esc** cancels or deselects.

## Zoom

The controls at the bottom of the canvas zoom out, zoom in, **Fit to view** and show actual
size.
