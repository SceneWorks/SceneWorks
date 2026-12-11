---
id: key-point-library
title: Key Point Library
kind: page
summary: Manage the face-angle presets and ordered collections that Character Studio uses to generate a set of views of a character.
keywords: [key points, keypoints, face landmarks, angle, preset, collection, character angles, capture, angle set, default collection]
related: [characters, pose-library, assets]
appliesTo:
  - advanced:Keypoints
  - advanced:Keypoints/tab=library#library
  - advanced:Keypoints/tab=capture#capture
  - advanced:Keypoints/tab=collections#collections
order: 140
---

A **key point preset** is the [five-point framing of a face](help:poses-and-key-points#the-key-point-library): the position of the eyes, nose and
mouth corners at one head angle. Character Studio uses these presets to place a character's
face at a series of angles when it generates an angle set. The **Key Point Library** holds the
built-in angles, lets you capture your own from a photo, and lets you group presets into
ordered collections. The library is [shared across all your workspaces](help:workspaces#what-is-shared-across-workspaces).

The page has three tabs: **Library**, **Capture** and **Collections**. You need none of them to
get started: the built-in angles and the built-in default collection work with no setup. Use
the page when you want an angle the built-ins do not cover, or a different set or order of
views:

1. On **Capture**, make a preset from a photo of a face at the angle you want.
2. On **Collections**, build a collection from the presets in the order you want the views.
3. Choose **Set default** on it. Character Studio's **Generate angle set** now uses it, unless
   you pick another collection in its **Angle set** field; see [Characters](help:characters).

## Library

The **Library** tab lists every preset as a card with a picture of the landmarks over its
source image.

- **Built-in angles** are the presets that ship with SceneWorks. They carry a **Built-in** badge
  and cannot be deleted.
- **Your captures** are the presets you saved from photos. They carry a **Custom** badge and a
  **Delete** button. SceneWorks asks **Delete keypoint preset?** first, because collections
  that use the preset may also be affected; **Keep preset** cancels. Until you capture one, the
  section says **No captured presets yet**.

While presets load, the tab says **Loading presets…**. If they cannot load, a warning says
**Key Point Library unavailable** with the reason.

## Capture

**Capture** makes a new preset from a face photo.

1. Choose **Choose image**. In the dialog titled **Choose a face image**, pick a photo from the
   **File**, **Asset Library**, **Character** or **Dataset** tab and choose **Use image**. Use a
   clear, front-facing image with a large face. The button then reads
   **Choose another image**.
2. SceneWorks detects the face and shows **Detecting face landmarks…** while it works. If it
   finds no usable face, it asks for a clearer photo.
3. The detected landmarks appear over the image. If detection was uncertain, a
   **Low detection confidence** warning asks you to check the overlay before saving.
4. Type a **Preset name**, which starts as the file name, and choose **Save preset**. The
   preset then appears under **Your captures** in the **Library** tab.

**Discard** throws the capture away after you confirm (**Discard captured landmarks?**;
**Keep editing** cancels). While a capture is unsaved, an **Unsaved** badge shows and
SceneWorks asks before you leave the page.

## Collections

A collection is an ordered list of presets. Character Studio's **Generate angle set** runs the
**default** collection, unless you choose another one in its **Angle set** field. The order here
is the order of the generated views. The built-in default collection works with no setup.

The list at the top shows each collection with its number of angles. The default one carries a
**Default** badge.

- **Set default** makes a collection the one **Generate angle set** runs when you pick no other.
- **Edit** loads a collection you made into the builder below.
- **Delete** removes a collection you made, after you confirm (**Delete keypoint collection?**;
  **Keep collection** cancels).

The built-in default collection cannot be edited or deleted.

### New collection

The builder is headed **New collection**, or **Edit collection** when you are changing one.

1. Type a **Name**.
2. Under **Add presets**, choose presets to add them. Choose a selected preset again to remove
   it.
3. The chosen presets appear as an ordered list. Use the up and down arrows (**Move up** and
   **Move down**) to change the order, and **Remove** to take one out.
4. Choose **Create collection**, or **Save changes** when editing.

A collection needs a name and at least one preset before you can save it. **Cancel** clears the
builder after you confirm. While the builder holds unsaved work, an **Unsaved** badge shows and
SceneWorks asks before you leave the page.
