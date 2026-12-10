---
id: presets
title: Presets
kind: page
summary: Save a model, a prompt scaffold, defaults and LoRAs as a reusable setup, then apply it in a studio in one click.
keywords: [preset, presets, template, prompt prefix, defaults, loras, global, project, general preset]
related: [image-studio, video-studio, models, workspaces]
appliesTo:
  - advanced:Presets
order: 150
---

A **preset** bundles a model, text to wrap around your prompt, starting settings and LoRAs
so you can reuse a look without setting it up again. Use **Presets** to build and organize
them. Apply one from a card here with **Use in Studio**, or with **Saved presets** in
Image Studio. Presets that stay with one workspace have the scope **project**; presets
that follow you into every workspace have the scope **global**. SceneWorks also ships
**builtin** presets, which you can use and duplicate but not edit.

## Preset list

The top of the page, **Reusable generation setups**, has **New preset** and the tools for
finding a preset:

- **Search presets** matches the name, ID, model, description and prompt text.
- **Scope** is **All**, **This project** or **Global**.
- **Type** is **All types**, **General**, or one workflow: **Text**, **Edit**,
  **Character**, **Text → Video**, **Image → Video**, **First–Last Frame** or
  **Reference → Video**.

Under **Saved presets**, a count shows how many presets match and how many are global.
**Sort presets** orders them by **Recently used**, **Recently updated**, **Name** or
**Scope**. When nothing matches, the list says so, or **No presets yet** with a **New
preset** button if you have none.

### Preset cards

Each card shows the preset name, its workflow and model, and its scope. A preview line
shows your prefix and suffix around the words **your prompt**. Chips under it summarize the
defaults: size or aspect, variations or duration and fps, quality, and the number of LoRAs.

- **Use in Studio** opens the studio for the preset's workflow with the preset applied.
  It is turned off when the preset's model is not installed; install it from
  [Models](help:models).
- **Edit** opens the preset in the editor. It is not shown for builtin presets.
- **Duplicate** copies the preset, which is how you start from a builtin one.
- **Archive** removes the preset from the list. It is not shown for builtin presets.

## Editor

**New preset** and **Edit** open the editor. At the top, **All presets** returns to the list.
A status shows **Draft** for a new preset, **Unsaved changes** while you edit, or **Saved**.
**Discard** reverts your edits, **Cancel** leaves, and **Create preset** or **Save preset**
stores the preset. SceneWorks asks before it discards changes. A **Recipe** summary above
the buttons at the bottom shows the preset as it will be saved.

### Type

**Model preset** is pinned to one model and workflow and has the full set of controls and
LoRAs. **General preset** works with any model: it holds only prompt text and a few defaults,
and layers onto whatever model the studio is using. You choose the type when you create the
preset; it cannot change afterward.

### Identity

- **Name** names the preset. After you save, the pencil button next to it focuses the field.
- **Scope** is **This project** or **Global**. **This project** needs an open workspace.
- **ID** is generated from the name and fixed after creation.
- **Description** is a one-line note.

### Base model and Workflow

These two sections appear for model presets. **Model** lists installed image and video
models, grouped as **Image** and **Video**. If the preset is pinned to a model that is not
installed, it shows that model marked **not installed**. A line under the field lists the
modes the model supports and its download size. **Workflow** offers the modes the chosen
model supports, using the same names as the **Type** filter above. If the model has none a
preset can use, pick another model.

### Prompt template

**Prefix** and **Suffix** are text placed before and after the prompt you type in the
studio. For a general preset they are called **Prepend to prompt** and **Append to
prompt**, and you can stack several general presets in a studio. **Live preview** shows the
result around **your prompt** as you type.

### Defaults

The settings the studio starts on; you can still change them for each run. A model preset
sets **Aspect** (or **Resolution** for video), **Variations** (images) or **Duration** and
**Frames** (video), and **Quality**: **Draft**, **Balanced** or **Final**. Leave a field at
**No default** to leave the studio's own value alone.

A general preset sets **Aspect**, **Variations**, **Sort order** and **Negative prompt**.

### LoRAs

A model preset holds up to 10 LoRAs that are compatible with its model. Choose **Add LoRA**
to pick one, and set its **Weight**. Use the remove button on a row to take it out. A LoRA
that is missing or still importing is marked. If no compatible LoRA is installed, **Open
Models** takes you to [Models](help:models) to download or import one.

### Advanced

The collapsed **Advanced** section holds **Negative prompt**, **Steps**, **Guidance**,
**Sampler**, **Scheduler**, **Schedule shift** and **Sort order**. Clear a value to use the
model's default.
