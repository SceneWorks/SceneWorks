---
id: memory-admission
title: Memory admission and memory target
kind: concept
summary: Before a job renders, SceneWorks checks that it fits in this machine's memory and refuses it with a message if it cannot; the memory target in Settings is a separate, softer limit on how much memory SceneWorks uses.
keywords: [memory, admission, out of memory, OOM, not enough memory, unified memory, VRAM, memory target, GPU memory, soft limit, refused, staged loading, may exceed memory, resident]
related: [quant-tiers, models-and-downloads, jobs-and-queue, settings, glossary]
appliesTo: []
order: 70
---

Image and video models need a lot of memory while they render: the model's weights, plus working
space that grows with the picture size, the number of images and the length of a clip. If a job
asks for more than the machine has, the computer can slow to a crawl or the job can crash. Memory
admission is the check SceneWorks makes so that a job that cannot fit is refused with an
explanation instead.

## When SceneWorks checks

- **When you submit an image job.** SceneWorks checks the request against the limits the model
  declares, such as the largest size, the number of reference images and the batch size. A request
  outside them is refused straight away with a message.
- **When a worker starts the job.** The worker estimates the job's peak memory for this model, at
  this [quant tier](help:quant-tiers) and this size, and compares it with what the machine has.
  This check happens after the model is installed, so a model can download in full and still be
  refused for a particular request.

A refused job shows **Failed** on its card, with the message from the check.

## How the check works today

**On a Mac (unified memory):**

- Loading. If the model's weights plus room for working memory do not fit in the Mac's memory,
  SceneWorks loads the model one part at a time (staged loading) instead of all at once. Only if
  even that cannot fit does it refuse, with a message such as "*Model* needs ~N GB of unified
  memory … but this machine has ~N GB. Choose a smaller quant tier, lower the output resolution,
  or run on a Mac with more memory."
- Each request. SceneWorks lists the ways it can run the request, from fastest (everything kept
  in memory) to the most memory-saving (loading parts in turn and working through the image in
  pieces). It uses the first that fits in the memory available: the Mac's total memory, minus a
  2 GiB reserve and minus memory SceneWorks is already using. It refuses only if none fits; the
  message says how much the request needs and how much is safely available, and may suggest a
  size that fits.
- For each way of running, SceneWorks uses a measured figure when it has a measurement for that
  model, tier and size, and an estimate with a safety margin otherwise.

**On an NVIDIA graphics card:** the worker compares the model's listed memory need at the chosen
tier, plus headroom, with the card's memory. If it does not fit, the message suggests a smaller
installed tier (Q8 or Q4), a lower resolution or a larger card.

**Tier step-down:** if SceneWorks chose the tier for you (the field shows **Suggested**), the
worker may switch to a smaller installed tier that fits instead of refusing. A tier you picked
yourself is never changed; that job is refused instead.

**What is not checked:** when SceneWorks has no measurement or memory figure for a model, it lets
the job run. Video jobs are checked only for some models, and LoRA training, prompt refinement and
captioning jobs are not checked. Such a job can still run out of memory and fail.

## The memory target

**Memory target** is a slider in the **GPU memory** group on the **Device** tab of
[Settings](help:settings). It appears only in the desktop app, when SceneWorks can read the GPU's
memory. It runs from 10% to **Use all available** (no target), the default. A change applies to
new jobs without a restart; the message says "GPU memory target set to N% for new jobs — no
restart needed."

What it does depends on the machine:

- **On a Mac** it sets a soft limit on the memory SceneWorks' renderer uses, shown as "~X GiB of
  Y GiB". It is not an operating-system quota. Use it to leave memory for other apps. A low target
  does not make SceneWorks choose a smaller way of running: a job that really needs more than the
  target can slow down, swap or fail. It is not part of the image admission check above, which
  uses the Mac's total memory. Native MOSS training does use it as its memory budget.
- **On an NVIDIA card** it applies only to native MOSS training, as a share of the selected GPU's
  memory. Other jobs ignore it.

On a Mac, the **Live MLX memory** panel under the slider shows **Active**, **Peak** and **Limit**,
the limit actually applied.

## Warnings before you start

These are advice only; they never block a download or a job:

- **may exceed memory** on a tier in the Models page's **Quant tiers** panel, and a note on the
  model card such as "Needs ≥ N GB unified memory; this Mac has ~N GB."
- Image sizes above about 1536 × 1536 are hidden in Image Studio on machines with less memory than
  the model needs for them.
- Video Studio notes that higher MLX video tiers may run out of memory on long or high-resolution
  clips.
- The Simple **Model Manager** shows how much memory this machine reports.

## If a job is refused

Try, in this order: a smaller quant tier, a smaller size or fewer images at once, a shorter clip,
and closing other memory-hungry apps. On a Mac, check that the memory target is not set lower than
you meant.
