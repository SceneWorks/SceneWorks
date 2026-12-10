---
id: pose-library
title: Pose Library
kind: page
summary: Keep a library of whole-body pose skeletons and create new ones by detecting poses in your photos.
keywords: [pose, skeleton, openpose, dwpose, pose library, detect, category, tags]
related: [key-point-library, models, image-studio, assets]
appliesTo:
  - advanced:Poses
order: 130
---

The **Pose Library** stores whole-body pose skeletons that you can use as structure guides
when you generate images. You build the library by detecting the poses in photos. The
library is shared across all your workspaces.

The page has two tabs, **Poses** and **Create**. **Create** is turned off, with an
explanation in its tooltip, on a computer that cannot run pose detection from photos.

## Poses

The **Poses** tab shows your saved poses as a grid, grouped by category with the number of
poses in each group.

- **Pose category** filters the grid to one category, or **All categories**. Poses saved
  without a category are listed as **uncategorized**.
- The **Poses** / **Trashcan** switch chooses between saved poses and discarded ones. In the
  **Trashcan**, **Empty Trash (n)** permanently deletes every discarded pose in the current
  category filter.

Click a pose to select it and show it in the detail panel on the right. Double-click a pose,
or click its picture in the detail panel, to open the full preview. In the preview, **Previous
asset** and **Next asset** step through the poses in view.

The detail panel works like the one on [Assets](help:assets): you can add and remove tags in
**Add asset tag**, set a **Rating**, **Favorite**, **Reject** and **Discard** a pose, and
in the **Trashcan** **Restore** or **Purge** it. When the library is empty, the grid says
**No saved poses yet** and points you to the **Create** tab.

## Create

The **Create** tab turns photos into poses. It needs an open workspace, and it needs the
DWPose detector model. If that model is not installed, the tab shows **Creating poses from
photos needs the DWPose detector** with buttons to download it or open [Models](help:models).
The detector finds each person and 133 whole-body keypoints. It is a one-time install, and
other features share it.

### Add images and generate

1. Choose **Add images** and pick photos in the dialog that opens. Its tabs are **File**
   (upload from your computer), **Asset Library**, **Character** and **Dataset**.
2. The photos you chose appear as cards. Choose **Remove** on a card to drop it.
3. Choose **Generate poses (n)**, where n is the number of photos. The button reads
   **Detecting…** while the detector runs.

### Review candidates

When detection finishes, each detected person appears as a candidate: a picture of the
skeleton with the source image name and the way the person faces. A candidate that looks like
a pose you already have shows **Possible duplicate of** and the name of the existing pose.

For each candidate you can set:

- **Category**, with suggestions from your existing categories.
- **Tags**, separated by commas.
- **Keep** or **Discard**. A candidate you keep is highlighted; a discarded one will not be
  saved.

The heading reads **Review n candidates** with the number you are keeping. Choose
**Save n poses** to add the kept candidates to the library and return to **Poses**. Choose
**Discard all** to throw the whole batch away. While you have unsaved candidates, an
**Unsaved** badge shows, and SceneWorks asks before you leave the page.
