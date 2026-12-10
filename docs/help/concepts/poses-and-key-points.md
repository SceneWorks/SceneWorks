---
id: poses-and-key-points
title: Poses and key points
kind: concept
summary: Poses are stick-figure skeletons that fix a body's position in a generation; key points are five face landmarks that fix the angle of a head.
keywords: [pose, poses, pose library, skeleton, openpose, DWPose, structure control, key point, keypoints, face landmarks, angle set, controlnet, canny, depth]
related: [pose-library, key-point-library, characters-and-likeness, image-studio, glossary]
appliesTo: []
order: 180
---

Describing a body position in words is hard, and models often ignore it. A pose shows the model
instead: a skeleton of points for the head, shoulders, elbows, hands, hips, knees and feet. A
model that supports pose control draws its subject in that position. Key points do the same for
the face alone: five points (the two eyes, the nose and the two corners of the mouth) that set
which way a head is turned.

Poses and key points are shared by every workspace.

## The Pose Library

The [Pose Library](app:Poses) holds the built-in poses that ship with SceneWorks, plus your own.
On its **Create** tab you add photos and SceneWorks detects the people in them and offers their
poses to save. Creating poses needs an open workspace and the DWPose detector model, which the page
offers to download. See [Pose Library](help:pose-library).

## Using poses in generation

- **Image Studio, Text mode**: the **Structure** tool ("Lock pose, edges, or depth to a
  reference") opens a panel with **Pose**, **Canny** and **Depth** tabs. On **Pose**, pick poses
  from the library. SceneWorks makes one image per selected pose, which overrides **Variations**.
  **Canny** (edges) and **Depth** take a picture instead, with **Select image**. Structure appears
  only for models that support control, such as Z-Image, Qwen Image, FLUX.1 [dev], FLUX.2 [dev],
  SDXL and Krea 2 Turbo; some of them support pose only.
- **Image Studio, With character mode**: on models that can take a pose with a character
  reference, a **Pose library** section lets you pick poses for the character.
- **Characters**: the **Poses** tab generates the character in poses from the library.

You can pick up to 64 poses for one job.

When you share a file with an embedded recipe, the pose coordinates you used go with it. See
[Workflow embedding and sharing](help:workflow-sharing).

## The Key Point Library

The [Key Point Library](app:Keypoints) holds face-angle presets: eleven built-in angles, and your
own captured from photos on its **Capture** tab. **Collections** groups presets into an angle set.
See [Key Point Library](help:key-point-library).

Key points are used by a character's **Angles** tab, which generates the character from several
viewpoints. For models that use face structure, such as InstantID and PuLID-FLUX, an **Angle set**
choice picks which collection of angles to render.
