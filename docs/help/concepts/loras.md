---
id: loras
title: LoRAs
kind: concept
summary: A LoRA is a small add-on that steers a model toward a subject, style or motion; learn where LoRAs come from, which models accept them and how weight works.
keywords: [LoRA, LoRAs, adapter, fine-tune, weight, strength, trigger word, keyword, import LoRA, family, compatible, accelerator, turbo]
related: [models-and-downloads, training-runs, characters-and-likeness, how-presets-work, models, image-studio, video-studio, glossary]
appliesTo: []
order: 80
---

A LoRA is a small file, usually tens or hundreds of megabytes, trained to nudge a large model
toward something specific: a person's face, an art style, a product, a kind of camera motion. It
does not replace the model; it is added on top of it for a generation. Some LoRAs, such as the
Turbo adapters, instead make a model faster by letting it render in fewer steps.

## Where LoRAs come from

- **Built in.** SceneWorks lists a few LoRAs it knows, such as the LTX-2.3 IC-LoRAs and the
  MiniMax-H3 Turbo adapters, under **Built-In LoRAs** on the **LoRAs** tab of
  [Models](app:Models). Choose **Download** to install one.
- **Imported.** **Import LoRA** adds one from a URL or from a file on your computer
  (.safetensors, .ckpt, .pt or .bin). SceneWorks detects which model family it belongs to; you can
  set the family yourself if detection fails. The import runs as a job, and the LoRA becomes
  selectable when the job finishes.
- **Trained.** A finished training run in Training Studio adds its LoRA automatically. See
  [Training runs](help:training-runs).

## Workspace or global

A LoRA is either **Global**, available in every workspace, or **Project**, available only in the
workspace it was added to. Imports from the Models page default to Global; imports from inside a
studio, and trained LoRAs, default to the current workspace. **Promote to global** on a workspace
LoRA makes it available everywhere.

## Which models accept a LoRA

A LoRA is trained for one model family, and only works with models of that family. The pickers
show only LoRAs that are installed and compatible with the selected model, so the list changes
when you change the model, and a selected LoRA that no longer fits is dropped. A LoRA whose family
SceneWorks could not recognize shows **unusable** on the Models page, with **Choose family** to set
it. Some models accept no LoRAs at all.

## Weight

Each attached LoRA has a **Weight** slider from −2 to 2. It starts at 1, or at the value the LoRA's
makers recommend. Higher values push harder toward the LoRA's subject or style; values well above
1 can distort the image. Negative values push away from it, which some "slider" LoRAs are built
for. The order you add LoRAs in does not matter.

## Trigger words

Many LoRAs respond to a trigger word, a word you must put in the prompt to call up what they
learned. The LoRA pickers show the trigger words and notes of each LoRA. The Advanced UI never adds
them to your prompt for you; type them in. In the Simple UI, the trigger words are buttons: choose
one to add it to the prompt. You can change a LoRA's **Trigger keywords** and **Notes** with
**Edit** on the Models page.

You can also attach a LoRA by writing `<lora:name:weight>` in an image or video prompt.
SceneWorks removes the tag from the prompt and adds the first installed, compatible LoRA whose
name or id matches. A tag that matches nothing is ignored.

## How many

You can attach up to 9 LoRAs to one generation. Built-in LoRAs do not count toward the 9, but no
job can use more than 10 in total. At the limit, the picker shows
**Limit reached**.

## Where you meet LoRAs

- Image Studio: the **LoRAs** settings tab. Video Studio: the **Character & LoRAs** tab. Both show
  **Add LoRA** with the number available, a **Search LoRAs…** box and the **Weight** of each
  attached LoRA. If nothing fits the model, the picker says "No installed compatible LoRAs."
- The Simple Image and Video screens: the **LoRAs** field and its **Add LoRA** sheet, which can
  also import one.
- [Presets](help:how-presets-work), which can carry LoRAs and their weights.
- [Characters](help:characters-and-likeness): **Character adapters** links LoRAs to a character.
  The Character **Test** tab uses them; Image Studio and Video Studio do not add a character's
  LoRAs for you, so attach them in the LoRA picker.

Deleting a LoRA asks first, and lists any presets that still use it; those presets keep a broken
reference until you update them.
