---
id: assets
title: Assets
kind: page
summary: Browse, search, tag, preview, move and discard the images, clips and audio your studios and imports produce.
keywords: [assets, library, trashcan, trash, tags, search, preview, batch, discard, import, rating, favorite, reject, upscale, depth map]
related: [workspaces, image-studio, video-studio, characters, data-sets]
appliesTo:
  - advanced:Library
  - advanced:Library/dialog=batch#batch-operations
  - advanced:Library/selection=batch#batch-actions
  - advanced:Library/collection=assets#assets-and-trashcan
  - advanced:Library/collection=trashcan#trashcan
  - simple:assets#simple-ui
order: 100
---

**Assets** is the library of [everything you have made or imported](help:assets-and-trash#where-assets-come-from) in the current [workspace](help:workspaces):
generated images, clips, audio, vectors, depth maps and uploads. Use it to find a result,
rate or tag it, send it on to another studio, or clear out what you no longer want. The
page shows one workspace at a time; the **Project** chip at the top names it.

A typical session:

1. Narrow the grid with **Search assets**, **Asset type** or **Asset tag**.
2. Click a tile to see it in the detail panel, and double-click to open the full
   [preview](#preview).
3. Tag, rate, favorite or reject it, or send it to a studio.
4. To work on many at once, tick their checkboxes and use the [batch bar](#batch-actions).
5. Discard what you do not want. It waits in the [Trashcan](#trashcan) until you purge it.

## Assets and Trashcan

The **Assets** / **Trashcan** switch chooses which collection the grid shows. **Assets**
holds everything that is not discarded. **Trashcan** holds [discarded assets](help:assets-and-trash#the-trashcan), which stay
recoverable until you purge them.

Studio outputs and your uploads appear here. Character Studio images, pose and key point
images, and training dataset images are kept out of this list; open them from
[Characters](help:characters), [Pose Library](help:pose-library),
[Key Point Library](help:key-point-library) and [Data Sets](help:data-sets).

### Trashcan

In the **Trashcan**, each asset's buttons are **Restore**, which moves it back to **Assets**,
and **Purge**, which removes it from SceneWorks.

**Empty Trash (n)** appears next to the switch. It purges every discarded asset that matches
your current type, tag and search filters, so narrow the filters first if you only want to
purge some of them. SceneWorks asks **Empty trash?** before it removes anything. While it
runs, the button shows **Emptying Trash** with a count.

Purging removes an asset from SceneWorks for good, but its files go to your computer's trash
(the macOS Trash or the Windows Recycle Bin), not straight to deletion, so you can still get a
file back from there. If the files cannot be moved to the trash, SceneWorks says **Move to
trash failed** and asks before it deletes them permanently.

## Import, search and filters

The toolbar above the grid narrows what you see.

- **Import** adds an [image, video or audio file](help:assets-and-trash#where-assets-come-from) from your computer to the workspace. The
  button reads **Importing...** while the upload runs.
- **Search assets** matches the asset name, its prompt and its tags. When a search is active,
  **Select all (n)** appears and selects every asset the search found, ready for a
  [batch action](#batch-actions).
- **Asset type** limits the grid to **All media**, **Images**, **Vectors**, **Depth maps**,
  **Tensor artifacts**, **Videos**, **Audio**, **Uploads** or **Renders**.
- **Asset tag** limits the grid to one tag, or **All tags**. The list holds every tag used in
  the workspace.
- **Rejected** shows assets you marked with **Reject**. They are hidden otherwise, so rejecting
  is a quick way to get a weak result out of sight without deleting it.

Below the toolbar, the summary chips show the **Project**, the total number of **Assets**, the
number of **Images** and the number of **Clips** (generated videos plus uploaded footage).

While the workspace loads, the page says **Loading assets…**. If loading fails, it says
**Couldn't load assets** with the reason. When nothing matches your filters, the grid says
**No assets in this view**.

An upscaled image and the original it came from share one tile. Open the preview to switch
between the two.

## The grid and the detail panel

Each tile shows a thumbnail, the asset name and its tags. Audio tiles show a waveform with a
play button and the clip length; only one clip plays at a time. Click a tile to select it and
show it in the detail panel on the right. Double-click a tile, or click the picture in the
detail panel, to open the full [preview](#preview).

Tick the checkbox on a tile (**Select** and the asset name) to add it to a multi-selection;
see [Batch actions](#batch-actions).

The detail panel shows the selected asset, its prompt (or **No prompt**) and these controls:

- **Add asset tag** with **Add** adds a tag; it suggests tags already in use. **Remove** beside
  a tag takes it off. An asset with none says **No tags**.
- **Rating** sets one to five stars.
- **Character** with **Move to Character** files an image or video under a [character](help:characters-and-likeness), so it
  appears in that character's assets. It appears only when you have at least one character
  that is not archived, and it reads **Already added** when the asset is already there.
- **Favorite** / **Unfavorite** marks an asset you want to find again.
- **Reject** / **Restore** hides a weak result from the grid (see **Rejected** above) without
  deleting it.
- **Discard** moves the asset to the [Trashcan](#trashcan).
- **Send to Image** and **Send to Video** (images only) open the asset in that studio as a
  starting image. **Send to Editor** opens an image or clip in the
  [Video Editor](help:video-editor).
- **Estimate depth** (images only) opens the [Depth map](#batch-operations) operation for this
  one image. It appears when depth estimation can run on this computer.
- **Download raw depth (.npy)**, **Download exact tensor (.npy)** and **Download portable
  workflow (.json)** appear for depth maps and tensor assets that have those files.

An audio asset shows a player in place of the picture.

Under the buttons you see the **Model** (with any attribution its license requires), the
**Duration**, whether a clip has **Audio**, the **Generation set** the asset belongs to, and,
for a depth map, how it was made.

### Ask about this image

For an image, **Ask about this image** lets you type a question, such as what a person is
wearing, and choose a **Response length** of **Short (256)**, **Medium (512)** or
**Long (1024)**. Choose **Ask**; it reads **Asking…** while the job runs. Answers are kept under
the question. This panel appears when a model that can answer questions about images is
installed; see [Models](help:models).

## Preview

The full preview shows the asset large over a row of actions.

- **Previous asset** and **Next asset** step through the assets in the grid you opened it from,
  with your filters still applied.
- For images, **Zoom in**, **Zoom out** and **Fit to view** control the picture. **Full
  screen** fills the display; press **Esc** to leave it.
- **Original** and **Upscaled** switch between the two versions when an image has an upscale.
  **Compare original** shows an edited image beside the image it was edited from. Zooming or
  dragging either image moves both, so you see the same place in each. Choose **Exit compare**
  to return.
- Right-click the picture for **Save As…**, **Analyze for AI**, **Full screen**,
  **Compare with original**, **Zoom In**, **Zoom Out**, **Fit to View**, and an **Edit in**
  submenu with **Image Editor** and **Image Studio**. In the desktop app the menu also has
  **Reveal in Finder/Explorer**.

The action row under the picture holds:

- **Save As…** saves a copy of the version on screen.
- **Save a copy without the workflow…** appears for a PNG that [carries its recipe](help:workflow-sharing). It saves a
  copy with the recipe removed, which is the one to use before you share a file. The asset
  itself keeps its recipe.
- **Analyze for AI** checks whether an image looks AI-generated and opens a dialog with the
  detector's findings and diagnostic views.
- **Use this recipe** opens the studio that made the asset with the [same settings](help:recipes-and-replay#ways-to-reuse-a-recipe) filled in.
  It starts from a new random seed, so the result is a close variation. Tick **Keep seed**
  first to reuse the exact seed and reproduce the original. An imported image that carries its
  own recipe shows the same button.
- **Re-Generate** (images only) adds a new variation to the queue straight away, with a fresh
  seed, without leaving the preview.
- **Edit** opens an image in the [Image Editor](help:image-editor).
- **Favorite**, **Reject**, **Discard**, and in the **Trashcan** **Restore** and **Purge**, work
  as in the detail panel.

## Batch actions

Tick the checkboxes on tiles to build a selection. A bar appears above the grid with the
count, for example **3 selected** (and how many are images, when not all are), and these
buttons:

- **Batch…** opens [Batch operations](#batch-operations) for the selected images. It is
  available when the selection includes at least one image.
- **Add tags** shows **Tags to add**. Type tags separated by commas and choose **Apply tags**,
  or **Cancel**. Existing tags are kept.
- **Discard** moves the selection to the **Trashcan**. If the selection contains upscaled
  images whose originals are still in your library, SceneWorks asks
  **Discard source image too?**: **Only the upscaled**, **Discard both**, or **Cancel**. The
  button is not shown in the **Trashcan**.
- **Move** shows **Move target**, a list of your characters and your training [datasets](help:datasets-and-captions). Choose
  one, then **Move n to assets** to file the selection under that character, or
  **Add n images to dataset** to copy the images into that dataset. Images added to a dataset
  also stay in your library, and only images can be added. **Cancel** closes the list.
- **Clear** empties the selection.

When some assets fail to move or tag, a message names how many failed and they stay selected
so you can retry. **Dismiss** closes the message.

### Batch operations

**Batch…** opens a window titled **Batch** with the number of images. Choose one
**Operation**, set it up, and choose **Run on n images**. SceneWorks queues one [job](help:jobs-and-queue) per image.

- **Upscale** enlarges each image. Choose an **Engine**, then a **Factor** (2× or 4×, for
  example), and **Softness** where the engine has it. A restoration engine shows its own
  controls instead: **Model**, **Scale** (preset buttons or any value), input sizing and colour
  correction, explained in
  [Iris restoration settings](help:image-model-settings#iris-restoration-settings). It checks
  that every image can be restored before **Run** is allowed.
- **Detail enhance** adds fine detail. Choose a **Model**, then **Strength** (how much it may
  change) and **ControlNet** (how closely it keeps the original structure).
- **AI edit** applies one written edit to every image. Choose a **Model**, describe the edit in
  **Prompt**, and optionally fix the **Seed (optional)**. Each image is edited at its own size.
- **Depth map** makes a depth map for each image, linked to its source; the images themselves
  are not changed. Choose the **Model** if you have more than one, and the
  **Processing resolution**: **Capped (faster, bounded memory)** with **Max side (px)**, or
  **Native (source resolution — large photos need much more memory)**.

If an operation cannot run, the window says why, for example that no compatible model is
installed. Install one from [Models](help:models). While the jobs run, the window lists each
image with its status and a count of how many are done. **Done** closes it when all are
finished; **Close** hides it while they keep running in the [Queue](help:queue).

## Simple UI

In the Simple UI, **Assets** is a grid for finding and reusing results. Choose **Assets** in the
sidebar.

- **Search assets** filters by name, prompt and tags.
- The **Asset type** pills are **All**, **Images**, **Clips** and **Audio**. **Clips** includes
  uploaded footage.
- Tiles are thumbnails. A star marks favorites. Choose a tile to open the preview; on an audio
  tile, the play button opens the preview already playing.

When the workspace has nothing yet, the grid says so and suggests generating something in a
studio. When your search or pill hides everything, it says **Nothing matches that filter yet.**

The Simple grid hides [discarded and rejected assets](help:assets-and-trash). It has no **Import**, tag filter,
**Trashcan**, multi-select or batch bar. Use the Advanced UI for those.

The Simple preview shows the asset large, with **Previous asset** and **Next asset** buttons (or
the left and right arrow keys, or a swipe on a touch screen) to step through the grid, and
**Close preview**. Its buttons are:

- **Use as reference** adds the image to the Simple image studio as a reference and switches
  to it. It is not shown for audio.
- **Send to Video Editor** appears for audio, in the button row on a phone and beside the player
  on larger screens. Despite its name, it switches to the Advanced UI and opens
  [Video Studio](help:video-studio) with the clip selected.
- **Favorite** / **Favorited** toggles the star.
- **Download** saves the file.
- **Delete** moves the asset to the **Trashcan**. Simple mode cannot purge; open the Advanced UI
  and its [Trashcan](#trashcan) to restore or purge.
- **Analyze for AI** appears for images when image analysis is available.
- **Original** and **Upscaled** switch versions when the image has an upscale.
