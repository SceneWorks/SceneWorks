---
id: first-image
title: Your first image
kind: task
summary: Generate your first image step by step in the Advanced Image Studio or the Simple Image screen.
keywords: [first image, generate image, text to image, tutorial, prompt, variations, image studio, how to]
related: [getting-started, image-studio, first-video, first-audio, models-and-downloads, prompt-refinement, recipes-and-replay]
appliesTo: []
order: 40
---

This walkthrough makes a picture from a written description. You need a workspace and at least
one installed image model; see [Getting started](help:getting-started) if you have neither.

## In the Advanced UI

1. Choose **Image** in the sidebar. The page is titled **Image Studio**.
2. If no image model is installed, the page shows **Image Studio needs an image model**. Choose
   **Download** next to a recommended model, or **Browse all models** to pick from the full
   list. The studio opens by itself when the download finishes; you can follow it in the
   [Queue](help:queue).
3. Leave the mode on **Text**, the default. (**Edit** changes an existing image, and **With
   character** keeps a saved character's face; see [Image Studio](help:image-studio).)
4. Check the model. The settings tabs sit under the prompt, and **Model & output** is open. Pick
   a model in **Model**.
5. Describe the picture in the prompt box ("Describe your shot — subject, lighting, mood,
   lens…"). Name the subject first, then the setting, the light and the mood. The **Try:** row
   under the box offers example prompts, and **Prompt guide** explains how the selected model
   likes to be prompted.
6. Set the size and the count if you want to. **Aspect** and **Megapixels** set the size; a
   model with a fixed size shows **Size** and "Fixed by this model" instead. **Variations** sets
   how many images to make at once; its starting value comes from the model (for example 4 for
   Z-Image Turbo and SDXL, 1 for Krea 2 Turbo). **Seed** on the **Sampling** tab is empty
   ("Random"), so every run is different.
7. Choose **Generate**, or press ⌘ ↵ (Ctrl ↵ on Windows and Linux) while you are typing in the
   prompt box. The button reads **Preparing model…** while SceneWorks loads the model.
8. Watch the job under **Latest batch**. Its card shows the stage, the elapsed time and a
   **Cancel** button, and fills with thumbnails as each image finishes.
9. Choose a thumbnail to open the preview. From there you can **Save As…** a copy, mark it
   **Favorite**, **Discard** it, choose **Re-Generate** for a new variation, or choose **Use this
   recipe** to load the same settings back into the studio. **Edit** opens the image in the
   [Image Editor](help:image-editor).

Your images are saved in the workspace's [Assets](help:assets) and listed under **Recent
Assets** in the studio.

If **Generate** stays disabled, something it needs is missing: usually the prompt, or in Edit
mode the source image.

## In the Simple UI

1. Choose **Image** in the sidebar.
2. If the **Model** field reads **No image model installed**, open **Model Manager**, stay on the
   **Image** tab and choose **Download** on a model. Come back to **Image** when it has finished.
3. Leave the mode on **Text**.
4. Type a description under **Prompt** ("Describe the image you want…"). The **Prompt guide**
   button beside it gives tips, and the **Refine** tile can rewrite a short idea into a fuller
   prompt. See [Prompt guides and refinement](help:prompt-refinement).
5. Pick a model in **Model**, a size in **Resolution** (it opens **Size & aspect**) and a count
   in **Variations**. Variations starts at 1 when the model allows it, and offers only the
   counts the model supports.
6. Choose **Generate 1 image** (the label follows the count). The button reads **Generating…**
   and a card under it shows the progress, with **Cancel**.
7. The finished images appear under **Results**. Choose one to open the preview, where you can
   **Download** it, mark it **Favorite**, **Delete** it (it moves to the trash) or **Use as
   reference** for the next image.

Simple images are saved to the same workspace assets as the Advanced UI's. To reuse a recipe or
to reach settings the Simple screen leaves out, switch to the Advanced UI.

## Next

- Change an existing picture with **Edit**: see [Image Studio](help:image-studio).
- Keep a person consistent across images: see [Characters and likeness](help:characters-and-likeness).
- Make a clip from your image: see [Your first video](help:first-video).
