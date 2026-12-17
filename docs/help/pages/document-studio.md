---
id: document-studio
title: Document Studio
kind: page
summary: Compose a document in which one model writes text and generates matching images in a single pass.
keywords: [document, interleave, storyboard, guide, poster, comic, infographic, reference frames, brief]
related: [image-studio, models, assets, queue]
appliesTo:
  - advanced:Document
  - advanced:Document/advancedSection=open#advanced
order: 50
---

Document Studio produces a finished document from one brief. The model writes prose and
generates the images that go with it, interleaved, so you get something like an illustrated
guide, a poster, an ad page, an infographic or a comic strip in one job. Use it when you want
text and pictures planned together instead of generating images one at a time.

The main workflow:

1. Optionally pick a scaffold under [Start from an example](#start-from-an-example).
2. Write the brief in [What should it cover?](#what-should-it-cover).
3. Optionally add reference images under [Storyboard](#storyboard).
4. Check **Model**, **Size** and **Max images**.
5. Choose [Compose document](#compose-document). The document appears on the right as it is
   written, and is saved to your [Assets](help:assets).

The page remembers your brief and settings for each [workspace](help:workspaces).

## Models you need

The page needs a model that can interleave text and images. **SenseNova-U1 8B Infographic V3** is
the default: the page picks it whenever it is installed, and a saved brief that names a model that
is no longer installed or no longer offered falls back to it. When none is installed, it shows
**Document Studio needs an interleave-capable model** with a
[download offer](help:models-and-downloads#when-a-studio-has-no-model) that lists Infographic V3
first; once the download finishes, the page unlocks. See [Models](help:models).

## Start from an example

The row under **Start from an example** offers scaffolds: **Blank**, **Storyboard**,
**Illustrated guide**, **Poster**, **Ad / landing page**, **Infographic / chart**,
**Tutorial**, **Comic strip** and **Lookbook**. Choosing one fills the brief with a template
that has bracketed blanks for you to replace. Some also set a size or a maximum number of
images (for example, **Poster** sets a tall size and one image). A scaffold never limits what
you can ask for. **Blank** clears the template.

## What should it cover?

Write the brief in **What should it cover?**: the beats you want as images, their order, and
one consistent style. The panel **Writing a good brief** gives four tips: name each beat you
want as an image, give an order, state one style, and keep people and props named so they
recur.

The brief is required: **Compose document** stays disabled while it is empty.

Under **Starters**, the chips **Set the scene**, **Add a beat**, **Name a character**,
**Describe the mood** and **Add a caption line** insert a short phrase into the brief at the
cursor.

## Storyboard

**Storyboard** is optional. Add reference frames when you want the model to look at images
you already have. The model reads the frames for their content; it does not copy their style.
Your prompt decides what to do with them, for example "keep this character" or "illustrate my
text".

- **Add frame** adds a numbered slot. Choose a slot (**Pick or drop**) to pick an image from
  the **Reference frame** picker, or drop an image file from your computer on the slot to
  import it. Choose a filled slot to change its image.
- Each frame has a caption field (**Beat 1…**, **Beat 2…** and so on) and a remove button.
  Captions are notes for you while you plan; they are not sent to the model, so put anything
  the model must know in the brief.
- Drag frames to reorder them. The model receives the images in this order.
- **Reference guidance** sets how strongly the model leans on the frames, between **Follow
  the prompt** and **Stay close to references**. Higher holds tighter to what the frames
  show; lower gives your prompt more room. It runs from 0.5 to 2.5 and starts at 1.0. It only
  has an effect once at least one frame has an image. See
  [Reference guidance](help:document-model-settings#reference-guidance).

## Model, Size and Max images

- **Model** chooses the interleave-capable model. A badge and notice appear when an update
  for the model is available.
- **Size** sets the resolution of the generated images.
- **Max images** sets how many images the model may generate, from 1 to 10. The model makes
  one image per beat, up to this limit.

Each is explained in [Document Studio model settings](help:document-model-settings#model).

## Advanced

The **Advanced** section is collapsed by default and is headed "GPU · system prompt".

- **GPU** chooses which graphics card runs the job. It always lists **Auto**, which lets
  SceneWorks pick, followed by each GPU worker SceneWorks can use.
- **System prompt** steers how the model composes. It is prefilled with the default; edit it
  to change behavior, and choose **Reset to default** to restore it. **Reset to default**
  appears only after you change the text.

See [GPU](help:document-model-settings#gpu) and
[System prompt](help:document-model-settings#system-prompt).

## Model settings

[Document Studio model settings](help:document-model-settings) explains each setting of a
document job: what it does, its range and default, and which models offer it.

## Compose document

Choose **Compose document** to start the job. The button reads **Submitting…** while the job
is sent. Progress appears in the results area, and you can [cancel the job](help:jobs-and-queue#cancel-retry-and-duplicate) there or open the
[Queue](help:queue). The finished document shows the generated text and images in order. Until
then the area reads **Your generated document will appear here.**

If the selected model refuses a setting, a message under the button explains why and the job
is not sent. Each finished document and its images are saved to [Assets](help:assets), where
you can open the document again.
