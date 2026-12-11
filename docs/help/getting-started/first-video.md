---
id: first-video
title: Your first video
kind: task
summary: Render your first clip step by step, from a description or from a still image, in the Advanced Video Studio or the Simple Video screen.
keywords: [first video, generate video, text to video, image to video, animate, clip, tutorial, render clip, how to]
related: [getting-started, video-studio, first-image, first-audio, models-and-downloads, jobs-and-queue]
appliesTo: []
order: 50
---

This walkthrough renders a short clip. You can describe the clip from scratch (**Text → Video**)
or start from a still image and have it animated (**Image → Video**). You need a workspace and an
installed video model; see [Getting started](help:getting-started) if you have neither.

Video takes much longer than an image. A clip of a few seconds can take minutes, depending on
the model, the size and your machine, so start small.

## In the Advanced UI

1. Choose **Video** in the sidebar. The page is titled **Video Studio**.
2. If no video model is installed, the page shows **Video Studio needs a video model**. Choose
   **Download** next to a recommended model, or **Browse all models**. Video models are large;
   follow the download in the [Queue](help:queue).
3. Pick a mode. **Create** is selected, with **Text → Video** as the default mode. To animate a
   still, choose **Image → Video** instead. A mode no installed model supports is greyed out.
4. Check the model. On the **Model & output** tab, pick a model in **Model**.
5. Describe the motion in the prompt box ("Describe the motion — what moves, where the camera
   goes, how it feels…"). Say what moves and how the camera behaves. **Motion** offers camera
   moves such as slow push-in, pan or handheld. Some image-to-video models take no prompt; the
   box then says "No prompt needed".
6. For **Image → Video**, choose **Select image** under **First frame** and pick a picture from
   your assets, a file, a character or a data set. **Fit** decides whether the picture is cropped
   (**Crop**) or padded (**Pad**) to the clip's shape.
7. Keep the clip short at first. **Resolution** sets the size, **Duration** lists the lengths the
   model supports (for example "5s · 120 frames"), and **Frames** sets the frame rate. **Seed** on
   the **Sampling** tab is empty ("Random").
8. Choose **Render clip**, or press ⌘ ↵ (Ctrl ↵ on Windows and Linux) in the prompt box. The
   button reads **Queueing…** while it submits.
9. The job card under **Latest batch** shows the stage and elapsed time, with **Cancel**. When the
   clip is done it plays in the card. Choose it to open the preview, where you can **Save As…**,
   **Favorite**, **Discard** or **Use this recipe**.

Your clips are saved in the workspace's [Assets](help:assets). To make a clip longer, use
**Extend** under **From video**; see [Video Studio](help:video-studio).

## In the Simple UI

1. Choose **Video** in the sidebar.
2. If the **Model** field reads **No video model installed**, open **Model Manager**, choose the
   **Video** tab and **Download** a model.
3. Choose **Text → Video** (the default) or **Image → Video**.
4. Type a description under **Prompt** ("Describe the shot…").
5. For **Image → Video**, choose the **Reference image** tile and pick one of the workspace's
   recent images. The tile says "Required for Image → Video". Some models also offer a **Last
   frame** tile, so you can set where the clip ends.
6. Pick a model in **Model**, a size in **Resolution** and a length in **Duration**. Duration
   starts at 5 seconds, or at the model's own default when 5 seconds is not one of its lengths.
7. Choose **Generate video**. The button reads **Rendering…** and a card under it shows the
   progress, with **Cancel**.
8. The clip appears under **Result** when it is done. Open it to play it, **Download** it or
   **Delete** it.

In the Simple UI the reference picker lists the newest images in the workspace; it has no file
upload. To animate a picture from your computer, use the Advanced UI: either pick the file in
**Image → Video**, or **Import** it on the Advanced **Assets** page first.

## Next

- Add a soundtrack or speech: see [Your first audio](help:first-audio).
- Cut clips together: see [Video Editor](help:video-editor).
