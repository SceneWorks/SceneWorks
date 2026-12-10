---
id: styles
title: Styles
kind: concept
summary: A style adds a ready-made look, such as an anime, photography or painting style, to your prompt without you rewriting it.
keywords: [style, styles, look, style catalog, anime, photography, painting, illustration, style & look, pass-through, style-composed prompt]
related: [how-presets-work, image-studio, video-studio, prompt-refinement, glossary]
appliesTo: []
order: 110
---

A style is a named look from SceneWorks' style catalog, with a long description of that look
written for image models. Choosing one adds that description to your prompt, so "a lighthouse at
dusk" can come out as a watercolor, a film photograph or a comic panel without you writing the
details of the look yourself.

## The catalog

The catalog has about 280 styles in eight groups: **Anime Style**, **Cartoon Style**, **Comics
Style**, **Drawing**, **Photography**, **Design**, **Digital Painting** and **Painting**. Each group
also has an overall style, "*Group* (overall)", for the group's look in general. Styles are the
same in every workspace, and you cannot add your own; to keep your own framing words, use a
[preset](help:how-presets-work).

## How a style changes the prompt

With no style (**None**, "Pass-through — your prompt is sent unchanged"), your prompt goes to the
model as you wrote it. With a style, SceneWorks sends your text as the description and adds the
style's description after it:

```
Description: a lighthouse at dusk
Style: <the style's description>
```

If your prompt already uses labelled lines such as `Subject:`, `Lighting:` or `Style:`, SceneWorks
keeps them, and merges your own `Style:` line after the catalog style.

The style is applied last, after any preset prefixes and suffixes. A style adds nothing to the
negative prompt.

Styles make the prompt much longer. If the result is longer than the model accepts, the preview
says "Too long" and asks you to shorten the prompt or pick a shorter style.

## Where you meet styles

- **Style & look** settings tab in Image Studio and Video Studio: the **Style** picker. Search with
  "Search all styles…", or open a group to see its styles, each with a thumbnail. Below it, the
  preview shows the **Style-composed prompt sent**.
- In Image Studio, choosing a style replaces the **Try:** suggestions with an example prompt for
  that style.
- The Simple Image and Video screens: the **Style & Presets** strip offers **None** and the eight
  groups' overall styles. Despite its name, it holds no presets.

Some models hide the style picker: models that take tag lists instead of sentences, video models
that take no prompt, and models with a structured prompt, where the style goes into the
structured description instead. SceneWorks keeps your choice and uses it again when you switch
back to a model that accepts styles.

The style you used is saved in each result's [recipe](help:recipes-and-replay), so **Use this
recipe** brings it back. Presets do not save a style.

Some models add their own look controls beside **Style**, such as **Camera**, **Film**, **Looks**
and **Lighting**. They are explained under
[Appearance](help:image-model-settings#appearance) in the Image Studio model settings.
