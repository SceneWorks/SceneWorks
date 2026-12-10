---
id: quant-tiers
title: Quant tiers
kind: concept
summary: Each model can be installed at several precisions; lower ones use less memory and disk, higher ones stay closer to the original.
keywords: [quantization, precision, bf16, q8, q4, full precision, balanced, smallest, default quality, auto, fp8, nvfp4, memory, fidelity]
related: [models-and-downloads, memory-admission, models, settings, image-studio, video-studio, generation-stats, glossary]
appliesTo: []
order: 50
---

Model weights are long lists of numbers. A quant tier stores those numbers with fewer bits, which
makes the model smaller on disk and in memory, and usually faster, at some cost in fidelity. The
same model can be installed at several tiers, and each tier is a separate download.

## The tiers

| Tier | Shown as | Use it when |
|---|---|---|
| bf16 | **Full precision (bf16)** | You want the closest result to the original model and have the memory for it. |
| Q8 | **Q8 (balanced)** | The usual choice: close to full quality at roughly half the size. |
| Q4 | **Q4 (smallest)** | Memory or disk is tight, or you want speed for drafts. Fine detail can suffer. |

Some NVIDIA graphics cards offer extra tiers, such as **FP8R**, **INT8-ConvRot**, **W4A8** and
**NVFP4**. They appear only when a worker on this machine reports that it can run them, and
SceneWorks never picks one for you.

The tier is a creative choice as much as a technical one: two tiers of the same model, given the
same seed and prompt, make visibly different images.

## Downloading tiers

On the [Models](app:Models) page, a model card's **Quant tiers** panel lists each tier with its
size and state (**installed**, **not installed**, **incomplete**). The tier SceneWorks suggests
for this machine is marked **Suggested**, and a tier whose estimated peak memory is above this
machine's is marked **may exceed memory**. Pick one or more tiers and choose **Download**; pick
several to compare them. A tier can be deleted on its own.

A one-click download from a studio, the Simple **Model Manager** or the setup wizard installs the
model's standard tier only.

## Quant tier

In Image Studio and Video Studio, the **Quant tier** field on the **Model & output** tab chooses
which tier a generation uses. It appears when a model has more than one tier and at least one is installed. Tiers you
have not downloaded are listed as "— not downloaded" and cannot be picked. The same tier field is
explained in the [Image Studio model settings](help:image-model-settings#quant-tier).

When you have not picked a tier, SceneWorks chooses one in this order:

1. The tier you last picked for this model on this screen, if it is still installed. SceneWorks
   remembers that pick.
2. Otherwise, the **Default quality** setting. **Auto** picks the highest-fidelity tier that
   fits this machine's memory; the other choices are **High fidelity (bf16)**, **Balanced (Q8)**
   and **Fast (Q4)**.
3. If that tier is not installed, the nearest installed one.

A tier SceneWorks chose for you shows **Suggested · Keep**. Choose **Keep** to make it your own
pick. The difference matters when memory is short: SceneWorks may step a suggested tier down to a
smaller installed one so the job fits, but it never changes a tier you picked; that job fails
with a memory message instead. See [Memory admission and memory target](help:memory-admission).

The Simple UI has no tier field. It uses the same order: your last pick in the Advanced UI, then
**Default quality**.

## Default quality

**Default quality** sits on the **Appearance** tab of Advanced [Settings](help:settings) and on
the Simple **Settings** screen, with the choices **Auto**, **bf16**, **Q8** and **Q4**. It applies
to every model you have not picked a tier for. It starts at **Auto**. The full label of Auto says
"best that fits this Mac" on every platform; on Windows and Linux it means this machine.
