---
id: characters-and-likeness
title: Characters and likeness
kind: concept
summary: A character keeps a person, creature or object consistent across generations; likeness scores how closely a generated face matches the character's reference.
keywords: [character, characters, likeness, face, identity, reference, approved reference, look, angle set, pose set, compare likeness, ArcFace, consistent, archive]
related: [characters, loras, datasets-and-captions, training-runs, poses-and-key-points, image-studio, video-studio, glossary]
appliesTo: []
order: 120
---

A character is a saved subject (a person, a creature or an object) that you want to look the same
in many images and clips. It collects the reference pictures that show what the subject looks
like, and the settings that help models reproduce it. Characters belong to one workspace and are
made and managed on the [Characters](app:Characters) page. The Simple UI has no characters.

## What a character holds

- **Name**, **Type** (person, creature or object) and **Notes**. The notes become the starting
  prompt when you generate with the character.
- **References**: pictures of the subject. You **Approve** the good ones; only approved references
  are used to generate. The **Approved set** section lists them.
- **Looks**, saved under **Saved presets**: a name, a note and a chosen set of approved
  references, for example an outfit. A look is not a [preset](help:how-presets-work).
- **Character adapters**: [LoRAs](help:loras) linked to the character, with a weight and trigger
  words. A LoRA trained from the character's data set can be attached when training finishes.
- **Assets** made for the character, and the **Training datasets** built from them.

## Using a character

- **Image Studio, With character mode.** Pick the **Character** and a **Look**, and the
  **Reference identity** picture (one of the approved references). The model then keeps that face
  or subject. Sliders such as **Reference strength** or **Identity strength** set how strongly,
  depending on the model.
- **Video Studio.** The **Character & LoRAs** tab records the character and look with the recipe.
  **Replace person** in the **People** group needs a character to put into the clip.
- **Characters page.** **Angles** generates the subject from several viewpoints, **Poses** puts it
  in poses from the [Pose Library](help:poses-and-key-points), and **Test** makes quick test
  images with the character's adapters.
- **Image** and **Video** on the character's page open those studios with the character chosen.

Character adapters are used only by the character's **Test** tab. Image Studio and Video Studio do
not add them for you: attach the LoRA yourself in the studio's LoRA picker.

## Likeness

Likeness measures how closely a face in a generated image matches the character's reference
face. SceneWorks finds the largest face in each picture, turns both faces into a face-recognition
fingerprint (the ArcFace antelopev2 model) and compares them. The result is a score from 0% to
100%:

| Badge | Score |
|---|---|
| **Strong likeness** | 80% and above |
| **Moderate likeness** | 55% to 80% |
| **Weak likeness** | below 55% |
| **No frontal face** | No face could be found clearly enough to score. |

The score measures whether the face reads as the same person from the front. It says nothing
about image quality, and a turned or hidden face scores low even when the result is right.

SceneWorks scores angle sets, pose sets and With character images that used a reference, and
shows the badge on their job cards and asset cards. Test-tab images are not scored. To score any
other image, open it on the character's **Assets** tab and choose **Compare likeness**, then
**Compare to reference**; it runs as a short GPU job.

The face-recognition model behind likeness is licensed for non-commercial use only.

## Archiving

**Archive** hides a character from every picker without deleting anything. **Show archived
characters** lists archived characters, with **Restore** on each. The app has no way to delete a
character permanently.
