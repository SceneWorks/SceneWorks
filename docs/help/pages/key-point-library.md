---
id: key-point-library
title: Key Point Library
kind: page
summary: Manage the face-angle presets and ordered collections that Character Studio uses to generate a set of views of a character.
keywords: [key points, keypoints, face landmarks, angle, preset, collection, character angles, capture]
related: [characters, pose-library, assets]
appliesTo:
  - advanced:Keypoints
order: 140
---

A **key point preset** is the five-point framing of a face: the position of the eyes, nose
and mouth corners at one head angle. Character Studio uses these presets to place a
character's face at a series of angles when it generates an angle set. The **Key Point
Library** holds the built-in angles, lets you capture your own from a photo, and lets you
group presets into ordered collections. The library is shared across all your workspaces.

The page has three tabs: **Library**, **Capture** and **Collections**.

## Library

The **Library** tab lists every preset as a card with a picture of the landmarks over its
source image.

- **Built-in angles** are the presets that ship with SceneWorks. They carry a **Built-in**
  badge and cannot be deleted.
- **Your captures** are the presets you saved from photos. They carry a **Custom** badge and
  have a **Delete** button. SceneWorks asks to confirm, because collections that use the
  preset may also be affected. Until you capture one, the section says **No captured presets
  yet**.

## Capture

**Capture** makes a new preset from a face photo.

1. Choose **Choose image**. In the dialog titled **Choose a face image**, pick a photo
   from your assets, a character, or a file upload. Use a clear, front-facing image with a
   large face. The button then reads **Choose another image**.
2. SceneWorks detects the face and shows **Detecting face landmarks…** while it works. If it
   finds no usable face, it asks for a clearer photo.
3. The detected landmarks appear over the image. If detection was uncertain, a warning about
   low detection confidence asks you to check the overlay before saving.
4. Type a **Preset name**, which starts as the file name, and choose **Save preset**. The
   preset then appears under **Your captures** in the **Library** tab. Choose **Discard** to
   throw the capture away.

While a capture is unsaved, an **Unsaved** badge shows and SceneWorks asks before you leave
the page.

## Collections

A collection is an ordered list of presets. Character Studio's **Generate angle set** runs
the **default** collection, so the order here is the order of the generated views. The
built-in default collection works with no setup.

The list at the top shows each collection with the number of angles. The default one carries
a **Default** badge. For any other collection you can choose **Set default**. For a
collection you made, **Edit** loads it into the builder below and **Delete** removes it after
confirmation. The built-in default cannot be edited or deleted.

The builder is headed **New collection**, or **Edit collection** when you are changing one.

1. Type a **Name**.
2. Under **Add presets**, choose presets to add them. Choose a selected preset again to
   remove it.
3. The chosen presets appear as an ordered list. Use the up and down arrows (**Move up** and
   **Move down**) to change the order, and **Remove** to take one out.
4. Choose **Create collection**, or **Save changes** when editing. **Cancel** clears the
   builder after you confirm.

A collection needs a name and at least one preset before you can save it.
