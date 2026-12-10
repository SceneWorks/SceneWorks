---
id: assets-and-trash
title: Assets and the trash
kind: concept
summary: Every image, clip and sound you make or import is an asset in the current workspace; discarded assets wait in the Trashcan until you restore or purge them.
keywords: [asset, assets, trash, trashcan, discard, restore, purge, empty trash, delete, reject, favorite, rating, tags, import]
related: [assets, workspaces, recipes-and-replay, jobs-and-queue, glossary]
appliesTo: []
order: 20
---

An asset is one media file that SceneWorks keeps in a workspace, together with what it knows
about the file: its name, size and length, its tags, your rating, and for generated files the
[recipe](help:recipes-and-replay) that made it. Images, videos, audio, vector drawings, depth maps
and documents are all assets. Assets belong to the workspace they were made in; another workspace
does not see them.

## Where assets come from

- **Generation.** Each finished image, clip or take from a studio becomes an asset.
- **Import.** **Import** on the [Assets](app:Library) page adds image, video and audio files up to
  2 GiB each. SceneWorks converts AVIF, HEIC, TIFF, BMP and GIF images to PNG and audio to WAV,
  and keeps the original file alongside. SVG files go to [Vector Studio](help:vector-studio)
  instead.
- **Editors.** Saving from the [Image Editor](help:image-editor) adds a new asset and remembers
  which asset it came from.

An upscaled image and its original are kept as a pair and shown as one tile.

## Organizing assets

- **Favorite** marks an asset you want to find again.
- **Rating** gives it 0 to 5 stars.
- **Tags** are short words you add yourself, for example a shot name. **Add tags** in the batch
  bar adds tags to every selected asset and keeps the tags they already have.
- **Reject** hides an asset from the Assets page without deleting it. Tick **Rejected** in the
  filters to see rejected assets again. The Simple UI always hides them.

## The Trashcan

Deleting is a two-step process, so that one click never loses work.

1. **Discard** moves an asset to the workspace's **Trashcan**. It disappears from the studios and
   from **Assets**, and SceneWorks asks for no confirmation. In the Simple UI the same action is
   called **Delete**, and its message says "Moved to trash".
2. In the Trashcan, **Restore** brings the asset back, and **Purge** removes it from SceneWorks.
   **Empty Trash** purges every item the current filters show, after you confirm.

### What purge does with the file

Purge and **Empty Trash** move the files to your computer's own Trash or Recycle Bin, so you can
still recover them there until you empty it. The confirmation for **Empty Trash** says "This
cannot be undone", which is true inside SceneWorks: a purged asset does not come back to the
workspace on its own. If the operating system refuses the move, SceneWorks asks whether to
**Delete permanently** instead; that cannot be recovered.

SceneWorks never empties the Trashcan by itself.

The Simple UI has no Trashcan view. Use the Advanced [Assets](help:assets) page to restore or
purge what you deleted in the Simple UI.

## Where you meet assets

- The [Assets](help:assets) page in the Advanced UI, and the **Assets** screen in the Simple UI.
- The results area of each studio, with **Favorite**, **Reject** and **Discard** on each card.
- Asset pickers, such as **Select image** for an edit source or a first frame.
- A character's **Assets** tab, which lists the assets made for that character and has its own
  Trashcan. See [Characters and likeness](help:characters-and-likeness).

Clearing a job from the Queue does not touch the assets it made. See
[Jobs, the queue and workers](help:jobs-and-queue).
