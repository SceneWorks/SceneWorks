---
id: generation-stats
title: Generation Stats
kind: page
summary: Compare finished generation runs by model, quant tier and settings, with timing and memory for each run.
keywords: [stats, statistics, timing, memory, quant, benchmark, performance, runs]
related: [queue, logs, models, glossary]
appliesTo:
  - advanced:Stats
order: 180
---

Generation Stats records the timing and memory of each run and lets you compare them. Open it
from **Stats** in the **System** section of the sidebar; the page title is **Generation
Stats**. Use it to see which model, quant tier or setting runs fastest on your machine, or to
inspect exactly how one run was set up.

The Simple UI has no Stats screen. To open it from the Simple UI, switch to the Advanced UI
(see [Simple and Advanced UI](help:simple-and-advanced-ui)).

## Summary figures

Four figures sit at the top. They describe the runs that match the current filters:

- **Runs** is the number of runs.
- **Median total** is the median total time of a run.
- **Median peak mem** is the median of each run's peak memory use.
- **Fastest quant** is the [quant tier](help:glossary#quant-tier) with the lowest median time,
  or a dash when there is not enough data.

## Filters

Four drop-downs narrow the list, the figures and the charts together.

- **Job type** offers **All jobs** or one type such as Image, Image edit, Video or Training.
- **Model** offers **All models** or a single model.
- **Quant** offers **All quants** or a single tier.
- **Status** offers **All statuses** or one status such as completed or failed.

**Refresh** reloads the data. It reads **Loading…** while it works.

## Charts

Two charts follow the filters.

**Median per-image time (s)** is a stacked bar chart that splits time into load, sample and
decode. The **group by** drop-down chooses what each bar represents: quant, model, scheduler,
sampler, guidance method, PiD on/off or cfg.

**Steps vs per-image time (s), by quant** plots each run as a point, coloured by quant tier,
so you can see how step count affects time for each tier.

When there are no runs the charts say "No generation runs to chart yet."

## Run table

The table lists one row per run, newest first, 100 rows to a page. Its columns are model,
quant, weights, sampler, sched, cfg, steps, imgs, PiD, load, sample, decode, total, peak mem,
gpu, status and created. Choose a column heading to sort by it; choose it again to reverse the
order. The weights column shows the stored file format and how this machine actually ran it.
When there are more than 100 rows, **Previous** and **Next** move between pages.

## Run detail

Choose a row to open **Run detail** beneath it. It lists the job and its type, the model, the
requested quant tier, the stored source format, how this host executed the model, the backend,
sampler and scheduler, guidance, steps, image count, size, seed, LoRAs, the load, sample and
decode times, total time, time per image, peak memory and peak GPU load. Close it with the
**×** button or by choosing the row again.

An empty table says "No runs yet. Generate something and it'll show up here."
