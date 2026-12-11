---
id: presets
title: Presets
kind: page
summary: Save a model, a prompt scaffold, defaults and LoRAs as a reusable setup, then apply it in a studio in one click.
keywords: [preset, presets, template, prompt prefix, defaults, loras, global, project, general preset, model preset, duplicate, archive]
related: [image-studio, video-studio, models, workspaces, prompt-builder]
appliesTo:
  - advanced:Presets
  - advanced:Presets/view=list#preset-list
  - advanced:Presets/view=editor#editor
order: 150
---

A [**preset**](help:how-presets-work) bundles a model, text to wrap around your prompt, starting settings and [LoRAs](help:loras) so
you can reuse a look without setting it up again. Use **Presets** to build and organize them.
Apply one from a card here with **Use in Studio**, or in [Image Studio](help:image-studio) or
[Video Studio](help:video-studio) on the [**Style & look**](help:styles#where-you-meet-styles) settings tab: pick a model preset
under **Style preset**, and turn general presets on or off under **General**. The **Saved
presets** button in those studios opens this page; it does not apply a preset. Presets that
stay with one [workspace](help:workspaces) have the scope **project**; presets that follow you into every
workspace have the scope **global**. SceneWorks ships no presets of its own, so the list holds
only presets you make.

To make a preset:

1. Choose **New preset**.
2. Pick the [Type](#type): a **Model preset** pinned to one model, or a **General preset** that
   works with any model.
3. Name it and choose its **Scope**.
4. For a model preset, choose the **Model** and **Workflow**.
5. Write the prompt text that wraps your own prompt, set any defaults and add LoRAs.
6. Choose **Create preset**. It appears in the list, ready for **Use in Studio**.

## Preset list

The top of the page, **Reusable generation setups**, explains presets and has **New preset**.
The **Image Studio** link in its text opens that studio. Below it are the tools for finding a
preset:

- **Search presets** matches the name, ID, model, description and prompt text.
- **Scope** is **All**, **This project** or **Global**.
- **Type** is **All types**, **General**, one workflow (**Text**, **Edit**, **Character**,
  **Text → Video**, **Image → Video**, **First–Last Frame** or **Reference → Video**), or
  **Saved builds**, which shows only the [saved builds](#saved-builds).

Under **Saved presets**, a count shows how many presets match and how many of them are global.
**Sort presets** orders them by **Recently used**, **Recently updated**, **Name** or **Scope**.
When nothing matches, the list says **No presets match these filters.**, or **No presets yet.**
if you have none, with a **New preset** button.

A message above the list confirms a duplicate or archive, or says why it failed.

### Saved builds

**Saved builds**, under the presets, lists the builds you kept with **Save build** in the
[Prompt Builder](help:prompt-builder#save-build-and-load-build). They are global, so the **This
project** scope hides them; **Search presets** matches their names, and **Sort presets** orders
them too. Each card shows the name and a summary of its picks. **Rename** (the pencil) edits the
name in place: **Save name** keeps it, **Cancel** or Esc drops it. **Delete** (the bin) asks
first, then removes the build from the Prompt Builder's **Load build** list.

### Preset cards

Each card shows the preset name, its workflow and model (or **General · any model**), and its
scope. A **General** chip marks general presets. A preview line shows your prefix and suffix
around the words **your prompt**. Chips under it summarize the defaults: size or aspect,
variations or duration and fps, quality, and the number of LoRAs.

- **Use in Studio** opens the studio for the preset's workflow with the preset applied. It is
  turned off when the preset's model is not installed; hover it to see which model, and
  install it from [Models](help:models).
- **Edit** opens the preset in the editor.
- **Duplicate** copies the preset, so you can start a variation without changing the original.
- **Archive** [removes the preset from the list](help:how-presets-work#archiving) straight away, without asking first.

## Editor

**New preset** and **Edit** open the editor. The header says **New preset** or **Edit preset**
and shows a status: **Draft** for a new preset, **Unsaved changes** while you edit, or
**Saved**. **All presets** returns to the list. **Discard** reverts your edits, **Cancel** leaves
the editor, and **Create preset** or **Save preset** stores the preset. SceneWorks asks
**Discard changes?** before it throws edits away, including when you leave the page.

At the bottom, a **Recipe** summary shows the preset as it will be saved, beside **Cancel** and
the save button. If something stops the save, such as a missing name or a value out of range,
the reasons are listed there.

### Type

**Model preset** is pinned to one model and workflow and has the full set of controls and
LoRAs. **General preset** works with any model: it holds only prompt text and a few defaults,
and layers onto whatever model and mode the studio is using. You choose the type when you
create the preset; it cannot change afterward.

### Identity

- **Name** names the preset. After you save, the pencil button (**Rename preset**) next to it
  puts the cursor in the field.
- **Scope** is **This project** or **Global**. **This project** needs an open workspace.
- **ID** is generated from the name and fixed after creation.
- **Description** is a one-line note about what kind of shot the preset makes.

### Base model and Workflow

These two sections appear for model presets. **Model** lists installed image and video models,
grouped as **Image** and **Video**. If the preset is pinned to a model that is not installed,
the field shows that model marked **not installed**, and the preset keeps it when you save. A
line under the field lists what the model can do and its download size.

**Workflow** offers the generation modes the chosen model supports, using the same names as the
**Type** filter above. If the model has none a preset can use, the section says so; pick
another model.

### Prompt template

**Prefix** and **Suffix** are text placed before and after the prompt you type in the studio,
for example a camera and lighting description before and a grade after. For a general preset
they are called **Prepend to prompt** and **Append to prompt**, and you can [stack several general
presets](help:how-presets-work#two-kinds-of-preset) in a studio to combine them. **Live preview** shows the result around **your prompt** as
you type.

### Defaults

The settings the studio starts on; you can still change them for each run. A model preset sets
**Aspect** (or **Resolution** for video), **Variations** (images), or **Duration** and **Frames**
(the frame rate, for video), and **Quality**: **Draft**, **Balanced** or **Final**. Leave a field
at **No default**, or choose the selected **Quality** again, to leave the studio's own value
alone.

A general preset sets **Aspect**, **Variations**, **Sort order** (where it sits when several
general presets are stacked) and **Negative prompt**.

### LoRAs

A model preset holds up to 10 LoRAs that are [compatible with its model](help:loras#which-models-accept-a-lora). Choose **Add LoRA**
(it shows how many are available) to pick one from the list, or **Cancel**. Set each LoRA's
**Weight** with its slider, from -2 to 2; a negative weight pushes the opposite way. Use the
remove button on a row to take a LoRA out. A LoRA that is missing or still importing, or that
does not fit the model, is marked and its weight is locked. If no compatible LoRA is installed,
**Open Models** takes you to [Models](help:models#loras) to download or import one.

### Advanced

The collapsed **Advanced** section holds **Negative prompt**, **Steps**, **Guidance**,
**Sampler**, **Scheduler**, **Schedule shift** and **Sort order**, and shows the
**Derived modes** the workflow covers. Clear a value to use the model's default.
