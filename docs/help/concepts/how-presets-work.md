---
id: how-presets-work
title: How presets work
kind: concept
summary: A preset saves a reusable generation setup, a model with its prompt wrap, starting settings and LoRAs, or a general prompt add-on for any model.
keywords: [preset, presets, recipe preset, model preset, general preset, save as preset, style preset, prefix, suffix, defaults, stack, workspace, global]
related: [presets, styles, loras, recipes-and-replay, image-studio, video-studio, workspaces, glossary]
appliesTo: []
order: 100
---

A preset is a saved starting point for a generation. Instead of picking the same model, typing
the same framing words and setting the same options every time, you apply a preset and get them
in one step. You can still change anything afterwards.

## Two kinds of preset

- A **model preset** belongs to one model and one mode, such as Text → Video. It can hold a
  **Prefix** and **Suffix** that wrap your prompt, default settings (size, steps, quality and
  others), and LoRAs with their weights.
- A **general preset** works with any model in any mode. It holds only prompt add-ons
  (**Prepend to prompt**, **Append to prompt**), a negative prompt, an aspect ratio and a
  variation count. You can stack several general presets on top of each other and on top of a
  model preset.

When a preset is applied, SceneWorks builds the prompt it sends as: the model preset's prefix,
the general presets' prepends, your text, the general presets' appends, then the model preset's
suffix, separated by commas. A [style](help:styles), if you chose one, wraps that result last.

## Workspace or global

A preset is saved either for **This project** (the current workspace only) or for **All
projects**, where it is global. SceneWorks can also ship built-in presets, which you can duplicate
but not edit; the current release ships none.

## Applying a preset

In Image Studio and Video Studio, presets are on the **Style & look** settings tab:

- The **Style preset** chips list the model presets that match the selected model and mode.
  **None**, the default, applies none. Picking a preset fills in its settings and adds its
  installed LoRAs; picking **None** again puts back the values it replaced.
- The **General** chips list your general presets. Choose several to stack them in the order you
  click them. A preview shows the **Prompt sent**.

**Saved presets** beside the mode tabs opens the [Presets](app:Presets) page, where **Use in
Studio** applies a preset and opens the right studio. The Simple UI has no presets.

## Saving a preset from a studio

On the **Style & look** tab, type a name in the "Name this setup…" box at the end of the **Style
preset** row, choose **Save as preset**, then choose where to save it: **This project** or **All
projects**. The preset records the current prompt (it
refills the prompt box when applied), the model and mode, the selected LoRAs and their weights,
and every visible setting. It does not record the seed or the style. To write prefixes and
suffixes, edit the preset on the Presets page.

## When something is missing

- A preset whose model is not installed does not appear in the studio, and **Use in Studio** is
  disabled with "Install *model* to use this preset".
- A preset LoRA that is not installed is skipped. The studio says "Preset LoRA not installed:
  *name* — import to apply", and the generation runs without it.
- Deleting a model or LoRA warns you about the presets that use it.

## Archiving

**Archive** on the Presets page hides a preset from the lists. There is no way to restore an
archived preset in the app, so duplicate a preset first if you might want it back.

Other things in SceneWorks are also called presets but are not these: a character's **Saved
presets** are looks (see [Characters and likeness](help:characters-and-likeness)), and Training
Studio's **Preset** field holds training defaults.
