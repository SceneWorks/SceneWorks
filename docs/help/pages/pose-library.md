---
id: pose-library
title: Pose Library
kind: page
summary: Keep a library of whole-body pose skeletons and create new ones by detecting poses in your photos.
keywords: [pose, skeleton, openpose, dwpose, pose library, detect, category, tags, trashcan, candidates]
related: [key-point-library, models, image-studio, assets]
appliesTo:
  - advanced:Poses
  - advanced:Poses/collection=trashcan#trashcan
  - advanced:Poses/tab=poses#poses
  - advanced:Poses/tab=create#create
order: 130
---

The **Pose Library** stores whole-body [pose skeletons](help:poses-and-key-points) that you can use as structure guides
when you generate images. You build the library by detecting the poses in photos. The library
is [shared across all your workspaces](help:workspaces#what-is-shared-across-workspaces). Image Studio's **Poses** setting picks from it in
**With character** mode; see [Poses](help:image-model-settings#poses). Built-in poses are not
listed here; they appear in the studios' pose pickers.

The page has two tabs, **Poses** and **Create**. **Create** is turned off on a computer that
cannot run pose detection from photos; hover it for the reason.

To add poses:

1. Open **Create** and choose **Add images** to pick one or more photos of people.
2. Choose **Generate poses** and wait for detection to finish.
3. Give the poses you want a category and tags, mark the rest **Discard**, and choose
   **Save n poses**.
4. Find them on the **Poses** tab, grouped by category.

## Poses

The **Poses** tab shows your saved poses as a grid, grouped by category with the number of
poses in each group.

- **Pose category** filters the grid to one category, or **All categories**. Poses saved
  without a category are listed as **uncategorized**.
- The **Poses** / **Trashcan** switch chooses between saved poses and discarded ones.

Click a pose to select it and show it in the detail panel on the right. Double-click a pose,
or click its picture in the detail panel, to open the full preview. In the preview,
**Previous asset** and **Next asset** step through the poses in view, and the preview buttons
work as on [Assets](help:assets#preview).

The detail panel works like the one on [Assets](help:assets#the-grid-and-the-detail-panel):

- **Add asset tag** with **Add**, and **Remove** beside each tag.
- **Rating**, one to five stars.
- **Favorite** / **Unfavorite**, **Reject** / **Restore**, and **Discard**.

While the library loads, the grid says **Loading poses…**. If it cannot load, a warning says
**Pose library unavailable** with the reason. When the library is empty, the grid says
**No saved poses yet** and points you to the **Create** tab.

### Trashcan

**Trashcan** lists discarded poses. A pose there has **Restore**, which returns it to
**Poses**, and **Purge**, which removes it from the library and [moves its files to your
computer's trash](help:assets-and-trash#what-purge-does-with-the-file). **Empty Trash (n)** purges every discarded pose in the current **Pose
category** filter after you confirm. An empty
Trashcan says **Trashcan is empty.**

## Create

The **Create** tab turns photos into poses. It needs an open workspace; without one it says
**Open a workspace to create poses from photos.**

It also needs the DWPose detector model. If that model is not installed, the tab shows
**Creating poses from photos needs the DWPose detector** in place of its controls.
**Download** installs it on the spot, and **Browse all models** opens
[Models](help:models#utility-models). The detector finds each person and 133 whole-body
keypoints. It is a one-time install, and other features share it. See
[When a page needs a model](help:models#when-a-page-needs-a-model).

### Add images and generate

1. Choose **Add images**. In the **Add photos** dialog, pick photos from one of its tabs:
   **File** (drop or choose files from your computer), **Asset Library**, **Character** (choose
   the character first) or **Dataset**. Choose **Add** to take the selected images, and
   **Done** or **Close** to close the dialog. Uploaded files are used only for detection and are
   not added to your workspace.
2. The photos you chose appear as cards. Choose **Remove** on a card to drop it.
3. Choose **Generate poses (n)**, where n is the number of photos. The button reads
   **Detecting…** while the detector runs.

Until you add a photo, the tab says **Add one or more photos, then generate whole-body pose
skeletons.** If no people are found, it says so.

### Review candidates

When detection finishes, each detected person appears as a candidate: a picture of the
skeleton with the source image name and the way the person faces. A candidate that looks like
a pose you already have, or like an earlier candidate in the same batch, shows
**Possible duplicate of** and the name of the match. It starts unkept, so you do not save the
same pose twice.

For each candidate you can set:

- **Category**, with suggestions from your existing categories. Categories group the grid on
  the **Poses** tab.
- **Tags**, separated by commas.
- **Keep** or **Discard**. A kept candidate is highlighted; a discarded one will not be saved.

The heading reads **Review n candidates — k kept**. Choose **Save k poses** to add the kept
candidates to the library and return to **Poses**. Choose **Discard all** to throw the whole
batch away; SceneWorks asks **Discard detected poses?** first. While you have unsaved
candidates, an **Unsaved** badge shows, and SceneWorks asks before you leave the page.
