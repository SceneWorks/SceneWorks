---
id: license-acknowledgment
title: License acknowledgment
kind: concept
summary: Some models carry a license that binds you personally; SceneWorks asks you to read and accept it before it downloads or runs them.
keywords: [license, licence, acknowledgment, accept, gated, token, hugging face, terms, non-commercial, MiniMax-H3, Qwen Image 2.1, YuE2, FLUX, Ideogram, access]
related: [models-and-downloads, licenses, models, settings, setup-wizard, audio-studio, glossary]
appliesTo: []
order: 60
---

Every model comes with license terms from its makers. For most, the terms are permissive and
SceneWorks downloads the model without asking. Some licenses bind you directly, for example by
limiting commercial use, the places you may use the model, or what you may do with its outputs.
For those, SceneWorks asks you to read the terms and accept them before it downloads the weights.

## Two kinds of model ask for it

- **License-only models.** The weights are public, so nothing but your acceptance stands between
  you and the download. MiniMax-H3 (and its image and reference versions), Qwen Image 2.1 and the
  YuE2 song model are examples. The notice reads "License acknowledgment required. These weights
  carry a license that binds you directly — read it and accept before downloading."
- **Gated models.** The model's owner also controls access on Hugging Face. You need a Hugging
  Face access token saved in SceneWorks, and you must request access on the model's page and be
  granted it. FLUX 3 Klein and Ideogram 4 are examples. The notice reads "Gated download. Add a
  huggingface.co token, then request access on the model page and accept the license before
  downloading."

## Accepting a license

On the model's card on the [Models](app:Models) page:

1. Read the terms shown under the notice. **Review license** opens the full license, and for a
   gated model **Request access on Hugging Face** opens the model page.
2. For a gated model without a token, choose **Add token in Settings** and add one under
   **Service credentials**. Once it is saved the notice reads "Credential for huggingface.co saved
   — request access on the model page, then download."
3. Tick **I have read and accept this model's license.** The **Download** button stays disabled
   until you do.

SceneWorks saves your acceptance on this machine, for every workspace. Unticking the box withdraws
it. If the model's terms change in a later catalog, your acceptance lapses and SceneWorks asks
again.

## What happens without it

- A download of a model whose license you have not accepted is refused. The message tells you to
  open Models and accept the license on the model's card.
- MiniMax-H3-Image and its prompt expander also check the acceptance when they run, so their
  cards keep the notice after installation. If you withdraw the acceptance, generations with them
  fail with a message asking you to accept the license on the Models screen.
- A LoRA made for a gated model needs that model's license accepted.
- In the Simple **Model Manager**, **Download** on such a model says it "needs its license
  accepted first — opening Models." and opens the Advanced Models page.
- The [Setup wizard](help:setup-wizard) offers gated models with the same check box, and does not
  offer license-only models at all.

## Licenses page

The [Licenses](help:licenses) page lists the licenses of the software and model components that
ship with SceneWorks. It is for reading; you accept model licenses on the Models page.

SceneWorks shows you the terms but cannot judge whether your use complies with them; that is up
to you.
