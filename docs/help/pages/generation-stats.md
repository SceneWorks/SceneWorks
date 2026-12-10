---
id: generation-stats
title: Generation Stats
kind: page
summary: Compare finished generation runs by model, quant tier and settings, with timing and memory for each run.
keywords: [stats, statistics, timing, memory, quant, benchmark, performance, runs, group by, run detail, median, peak memory]
related: [queue, logs, models, glossary]
appliesTo:
  - advanced:Stats
  - advanced:Stats/detail=run#run-detail
order: 180
---

Generation Stats records the timing and memory of each run and lets you compare them. Open it
from **Stats** in the **System** section of the sidebar; the page title is **Generation
Stats**. Use it to find out which model, [quant tier](help:quant-tiers) or setting runs
fastest on your machine, or to check exactly how one run was set up.

The Simple UI has no Stats screen. To open it from the Simple UI, switch to the Advanced UI
(see [Simple and Advanced UI](help:simple-and-advanced-ui)).

## Comparing runs

1. Generate the same kind of image with the settings you want to compare, for example one
   model at two [quant tiers](help:quant-tiers#quant-tier).
2. Narrow the page with the filters, such as one **Model**.
3. Read the [charts](#charts): pick what each bar stands for with **group by**.
4. Choose a row in the [run table](#run-table) to see that run's full settings in **Run
   detail**.

## Summary figures

Four figures sit at the top. They describe the runs that match the current filters:

- **Runs** is the number of runs.
- **Median total** is the median total time of a run, measured by the worker from start to
  finish.
- **Median peak mem** is the median of each run's peak memory use, as a percentage.
- **Fastest quant** is the quant tier with the lowest median total time, or a dash when no run
  recorded a tier.

## Filters

Four drop-downs narrow the figures, the charts and the table together. Each offers only the
values that appear in your runs.

- **Job type** offers **All jobs** or one type: **Image**, **Image edit**, **Detail**, **DLSS
  5**, **VQA**, **Interleave**, **Video**, **Training**, **Caption** or **Prompt**.
- **Model** offers **All models** or a single model.
- **Quant** offers **All quants** or a single tier.
- **Status** offers **All statuses** or one [status](help:jobs-and-queue#job-statuses), such as completed or failed.

### Refresh

**Refresh** reloads the runs, so a job that finished while the page was open appears. It reads
**Loading…** while it works. If the runs cannot be loaded, a red line shows the reason.

## Charts

Two charts follow the filters. They include only image and video generations (including Image
Editor detail and DLSS 5 runs), because their timings can be compared. Each run's time is
divided by its number of images, so a batch of four compares fairly with a single image.

When none of the filtered runs is a generation, each chart says "No generation runs to chart
yet."

### Group by

**Median per-image time (s) — group by** is a stacked bar chart. Each bar splits the median time
into **load** (loading the model), **sample** (the denoising steps) and **decode** (turning the
result into an image or video). The drop-down beside the title chooses what each bar stands for:

- **quant**: one bar per quant tier.
- **model**: one bar per model.
- **scheduler** and **sampler**: one bar per scheduler or sampler.
- **guidance method**: one bar per guidance method.
- **PiD on/off**: runs with PiD against runs without it (shown as **native**).
- **cfg**: one bar per guidance scale, rounded to the nearest 0.5.

A run that did not record the chosen setting is left out of that chart. Hover over a bar to see
its figures.

### Steps vs per-image time

**Steps vs per-image time (s), by quant** plots each run as a point: steps across, seconds per
image up. Each quant tier has its own colour, so you can see how the step count affects time for
each tier.

## Run table

The table lists one row per run, newest first, 100 rows to a page. Its columns are:

- **model**, **quant** (the requested tier) and **weights** (the stored file format and how this
  machine actually ran it, for example a packed format run dense).
- **sampler**, **sched** (scheduler), **cfg** (guidance scale), **steps**, **imgs** (images)
  and **PiD**.
- **load**, **sample**, **decode** and **total**: the time of each phase and the whole run.
- **peak mem** and **gpu**: peak memory and peak GPU load, as percentages.
- **status** and **created**.

Choose a column heading to sort by it; choose it again to reverse the order. An arrow marks the
sorted column. **weights** and **PiD** cannot be sorted. Runs with no value in the sorted column
go to the bottom.

When there are more than 100 rows, **Previous** and **Next** below the table move between pages,
and the text between them shows which rows you are seeing.

An empty table says "No runs yet. Generate something and it'll show up here." Generations
record their figures when they finish, so start one in a studio and come back.

## Run detail

Choose a row to open **Run detail** beneath it. It lists:

- **Job**: the job type and id.
- **Model**, [**Quant tier (requested)**](help:quant-tiers#the-tiers) with its bit width, **Source codec (stored)** and
  **Execution (this host)**: what was asked for, what the file holds, and how this machine ran
  it.
- **Backend**, **Sampler / scheduler** (with the scheduler shift when set), **Guidance** (scale,
  method and true CFG when used), **Steps**, **Images**, **PiD**, **Size**, **Seed** and
  **LoRAs**.
- **Load / sample / decode**, **Total time** and **Per image**: the timings, and the same
  divided by the number of images.
- **Peak memory** (percentage and amount), **Peak GPU load** and **Created**.
- **Observed attention**, for runs that report it: whether the model's attention ran dense,
  sparse or a mix of both.

Close it with the **×** button (**Close detail**) or by choosing the row again. Use **Seed** and
the settings here to [repeat a run](help:recipes-and-replay) in a studio.
