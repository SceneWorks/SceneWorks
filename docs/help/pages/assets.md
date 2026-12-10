---
id: assets
title: Assets
kind: page
summary: Browse, search, tag, preview, move and discard the images, clips and audio your studios and imports produce.
keywords: [assets, library, trashcan, trash, tags, search, preview, batch, discard, import]
related: [workspaces, image-studio, video-studio, characters, data-sets]
appliesTo:
  - advanced:Library
  - simple:assets#simple-ui
order: 100
---

**Assets** is the library of everything you have made or imported in the current workspace:
generated images, clips, audio, vectors, depth maps and uploads. Use it to find a result,
rate or tag it, send it on to another studio, or clear out what you no longer want. The
page shows one workspace at a time; the **Project** chip at the top names it.

## Assets and Trashcan

The **Assets** / **Trashcan** switch chooses which collection the grid shows. **Assets**
holds everything that is not discarded. **Trashcan** holds discarded assets, which stay
recoverable until you purge them.

In the **Trashcan**, **Empty Trash (n)** appears next to the switch. It permanently deletes
every discarded asset that matches your current type, tag and search filters, so narrow the
filters first if you only want to purge some of them. While it runs the button shows
**Emptying Trash** with a count.

Studio outputs and your uploads appear here. Character Studio images, pose and key point
images, and training dataset images are kept out of this list; open them from their own
pages.

## Import, search and filters

The toolbar above the grid narrows what you see.

- **Import** adds an image, video or audio file from your computer to the workspace.
  The button reads **Importing...** while the upload runs.
- **Search assets** matches against the asset name, its prompt and its tags. When a search
  is active, **Select all (n)** appears and selects every asset the search found.
- **Asset type** limits the grid to **All media**, **Images**, **Vectors**, **Depth maps**,
  **Tensor artifacts**, **Videos**, **Audio**, **Uploads** or **Renders**.
- **Asset tag** limits the grid to one tag, or **All tags**. The list holds every tag used
  in the workspace.
- **Rejected** shows assets you marked with **Reject**. They are hidden otherwise.

Below the toolbar, the summary chips show the **Project**, the total number of **Assets**,
the number of **Images** and the number of **Clips** (generated videos plus uploaded
footage).

An upscaled image and the original it came from share one tile. Open the preview to switch
between the two.

## The grid and the detail panel

Each tile shows a thumbnail, the asset name and its tags. Audio tiles show a waveform with a
play button and the clip length. Click a tile to select it and show it in the detail panel
on the right. Double-click a tile, or click the picture in the detail panel, to open the
full preview.

Tick the checkbox on a tile to add it to a multi-selection; see
[Batch actions](#batch-actions).

The detail panel shows the selected asset with these controls:

- **Add asset tag** with **Add**, and **Remove** beside each existing tag.
- **Rating**, one to five stars.
- **Character** with **Move to Character**, which files an image or video under a character
  so it appears in that character's assets. It appears only when you have at least one
  character that is not archived, and it reads **Already added** when the asset is already
  there.
- **Favorite** / **Unfavorite**, **Reject** / **Restore**, and **Discard**. In the
  **Trashcan** the buttons are **Restore**, which moves the asset back to **Assets**, and
  **Purge**, which deletes it permanently.
- **Send to Image** and **Send to Video** (images only) open the asset in that studio as a
  starting image. **Send to Editor** opens it in the Video Editor.
- **Estimate depth** (images only) opens the depth map batch operation for this one image.
  It appears when depth estimation can run on this computer.
- **Download raw depth (.npy)**, **Download exact tensor (.npy)** and **Download portable
  workflow (.json)** appear for depth maps and tensor assets that have those files.

Under the buttons you see the model, duration, whether the clip has audio, and the
generation set the asset belongs to. For an image, **Ask about this image** lets you type a
question and choose a **Response length** of **Short (256)**, **Medium (512)** or
**Long (1024)**, then choose **Ask**. Answers are kept under the question. This panel
appears when a model that can answer questions about images is installed.

## Preview

The full preview shows the asset large over a row of actions.

- Use **Previous asset** and **Next asset** to step through the assets in
  the grid view you opened it from, with your filters still applied.
- For images, **Zoom in**, **Zoom out** and **Fit to view** control the picture. **Full
  screen** fills the display; press **Esc** to leave it.
- **Original** and **Upscaled** switch between the two versions when an image has an
  upscale. **Compare original** shows an edited image beside the image it was edited from;
  choose **Exit compare** to return.
- Right-click the picture for **Save As…**, **Analyze for AI**, **Full screen**,
  **Compare with original**, the zoom commands, and an **Edit in** submenu with **Image
  Editor** and **Image Studio**. In the desktop app the menu also has **Reveal in
  Finder/Explorer**.

The action row under the picture holds:

- **Save As…** saves a copy of the version on screen. For a PNG that carries its recipe, a
  second button saves a copy with the recipe removed, which is the one to use before you
  share a file.
- **Analyze for AI** checks whether an image looks AI-generated and opens a dialog with the
  detector's findings and diagnostic views.
- **Use this recipe** opens the studio that made the asset with the same settings filled in.
  It starts from a new random seed, so the result is a close variation. Tick **Keep seed**
  first to reuse the exact seed and reproduce the original. An imported image that carries
  its own recipe shows the same button.
- **Re-Generate** (images only) adds a new variation to the queue straight away, with a fresh
  seed, without leaving the preview.
- **Edit** opens an image in the Image Editor.
- **Favorite**, **Reject**, **Discard**, and in the **Trashcan** **Restore** and **Purge**,
  work as in the detail panel.

## Batch actions

Tick the checkboxes on tiles to build a selection. A bar appears above the grid with the
count, for example **3 selected**, and these buttons:

- **Batch…** opens a window that runs one operation on every selected image: **Upscale**,
  **Detail enhance**, **AI edit** or **Depth map**. The window shows progress for each image
  and a **Done** button when all are finished. It is available when the selection includes
  at least one image.
- **Add tags** shows **Tags to add**. Type tags separated by commas and choose **Apply
  tags**. Existing tags are kept.
- **Discard** moves the selection to the **Trashcan**. If the selection contains upscaled
  images whose originals are still in your library, SceneWorks asks whether to discard the
  originals too: **Only the upscaled**, **Discard both**, or **Cancel**. The button is not
  shown in the **Trashcan**.
- **Move** sends the selection to a destination chosen in **Move target**: **Assets
  Library**, a character, or a training dataset. Moving to a character or to **Assets
  Library** moves the files. Adding to a dataset copies the images, which also stay in
  your library, and only images can be added.
- **Clear** empties the selection.

When some assets fail to move or tag, a message names how many failed and they stay
selected so you can retry.

## Simple UI

In the Simple UI, **Assets** is a grid for finding and reusing results. Choose **Assets** in
the sidebar.

- **Search assets** filters by name, prompt and tags.
- The type pills are **All**, **Images**, **Clips** and **Audio**. **Clips** includes
  uploaded footage.
- Tiles are thumbnails. A star marks favorites. Choose a tile to open the preview; on an
  audio tile, the play button opens the preview already playing.

The Simple grid hides discarded and rejected assets. It has no **Import**, tag filter,
**Trashcan**, multi-select or batch bar. Use the Advanced UI for those.

The Simple preview shows the asset large, with **Previous asset** and **Next asset** buttons
(or the left and right arrow keys, or a swipe on a touch screen) to step through the grid.
Its buttons are:

- **Use as reference** sends the image to the Simple image studio as a reference. It is not
  shown for audio.
- **Send to Video Editor** appears for audio in the same place on a phone, and at the right
  of the player on larger screens.
- **Favorite** / **Favorited** toggles the star.
- **Download** saves the file.
- **Delete** moves the asset to the **Trashcan**. Simple mode cannot purge; open the
  Advanced UI and its **Trashcan** to restore or permanently delete.
- **Analyze for AI** appears for images when image analysis is available.
- **Original** and **Upscaled** switch versions when the image has an upscale.
