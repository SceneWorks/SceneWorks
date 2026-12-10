---
id: queue
title: Queue
kind: page
summary: Watch running and waiting jobs, see why a job is waiting, and cancel, retry, reorder or clear jobs.
keywords: [queue, jobs, progress, cancel, retry, priority, worker, GPU, move to top, clear completed, cancel pending, duplicate]
related: [generation-stats, logs, glossary, workspaces]
appliesTo:
  - advanced:Queue
  - advanced:Queue/prioritize=selected#move-to-top
  - advanced:Queue/project=filtered#project
  - simple:queue#simple-ui
order: 170
---

The Queue lists every [job](help:jobs-and-queue) SceneWorks is running or has run recently:
image, video and audio generations, model downloads, training runs, captioning and more. Open
it from **Queue** in the **System** section of the sidebar, or from the **Queue** count in the
top bar. Use it to see how far a job has got, find out why one is waiting, and act on jobs
without going back to the studio that started them.

Jobs keep running while you work on other pages, so you can start several generations and come
here to watch them all.

## Working with the queue

1. Start a job in any studio. It appears here as **Queued**, then **Running** once a
   [worker](help:jobs-and-queue#workers) claims it.
2. Watch the progress bar and the stage on its card. A waiting job says what it is waiting for.
3. To run a waiting job sooner, tick **Select** on it and choose **Move to top**.
4. When it finishes, choose one of its previews to open the result, or use **Retry**,
   **Duplicate** or [**Exact replay**](help:recipes-and-replay#ways-to-reuse-a-recipe) to run it again.
5. Tidy up with **Clear completed**, or the **×** on a single finished card.

## Filters and bulk actions

The row at the top of the page holds the page-wide controls.

### GPU

**GPU** chooses which GPU new jobs are sent to, from every studio, not only from this page.
**Auto** lets any suitable worker take the job. A machine with several GPU workers lists each
GPU by its id, so you can keep one GPU free for something else. Jobs that are already queued keep
the GPU they asked for.

### Project

**Project** shows the jobs of one [workspace](help:workspaces), or every job with **All
projects**. **Cancel pending** and **Clear completed** act only on the jobs in the view you
chose.

When the list says **No jobs in this view**, either nothing has run yet or the **Project**
filter is hiding the jobs of other workspaces. Choose **All projects** to see them.

### Cancel pending

**Cancel pending** cancels every job in view that has not started yet: jobs that are
**Queued**, **Preparing prompt** or **Creating source image**. The count in brackets shows how
many it will cancel, and the button is disabled when none are waiting. Running jobs are not
affected; cancel those with **Cancel** on their own card, so the worker can stop cleanly.

### Clear completed

**Clear completed** removes finished jobs from the list: completed, failed, canceled and
interrupted ones. The count in brackets shows how many it will remove. It only removes the
entries from the queue; the images, videos and audio the jobs made stay in your [assets](help:assets-and-trash).

## GPU workers

Below the filters, one card per [GPU worker](help:jobs-and-queue#workers) shows its live capacity. Use the cards to see whether
a GPU is free and how much memory it has left before you start a large job.

- The card's title is the GPU name. Beside it, the status reads **Ready**, **Busy with** and the
  id of the job it is running, or **GPU unavailable**.
- **Available** is the free GPU memory.
- **Memory** is the memory in use out of the total, with a bar.
- **Load** is how busy the GPU is, as a percentage, with a bar.
- The last line names the models the worker already has loaded (**Warm**), or says **No warm
  model**. A job for a warm model starts sooner, because the model does not need to load again.

If a worker's GPU could not start, its card says **GPU unavailable** and shows the reason and
what to do about it. Such a worker cannot take any jobs until the problem is fixed and the
worker restarts; see **Inference worker** under [Settings](help:settings#maintenance).

When no GPU worker is running, the page shows **No GPU workers registered** and "Start a GPU
worker to claim generation jobs." Generations wait in the queue until a worker starts. In the
desktop app the worker starts with SceneWorks; if it does not appear, restart it from
[Settings](help:settings#maintenance) and check [Logs](help:logs) for the reason. Workers that
do not use a GPU, such as the one that downloads models, have no card.

## Job order and priority

Running jobs appear first, then waiting jobs in the [order workers will take them](help:jobs-and-queue#which-job-runs-next), then recent
history with the newest first. Waiting jobs run oldest first unless you move them. A worker can
skip a job it cannot run, but it never takes a job ahead of a higher-priority one.

The line above the list reads "Image Editor and language-model jobs move to the front
automatically." Those jobs are short and you are usually waiting on them, so they do not queue
behind long renders.

### Select

Each waiting job has a **Select** box. Tick it on every job you want to run next. A job leaves
the selection by itself when it starts or is canceled.

### Move to top

**Move to top** moves the selected jobs ahead of every other waiting job, keeping their order.
The count in brackets shows how many you selected, and the button reads **Moving…** while it
works. A job that has been moved shows a **Priority** badge.

## Job cards

Each job has a card. From top to bottom it shows:

- **Type and status.** A chip names the kind of job, such as **Generate Image**, **Generate
  Video**, **Training Run** or **Model Import**. The badge beside it shows the [status](help:jobs-and-queue#job-statuses):
  **Queued**, **Preparing prompt**, **Creating source image**, **Running**, **Complete**,
  **Canceled**, **Failed** or **Interrupted**.
- **Title.** The prompt, model or file the job is about. A long prompt is shortened; **Show full
  prompt** expands it and **Show less** collapses it again. The short code at the right is the
  job's id, which you can match against [Logs](help:logs).
- **Attribution.** When a [model's license](help:license-acknowledgment) asks for credit, a line names it.
- **Hardware.** The device, the GPU and the engine (for example **mlx** or **cuda**) running the
  job, with **Mem:** and **Load:** bars for that GPU.
- **Stage, Attempt and Elapsed.** **Stage:** names the step the job is on, such as loading the
  model or sampling. **Attempt:** counts tries out of five. **Elapsed:** is the running time.
- **Progress bar.** It moves while the job reports progress, and pulses while the job is working
  but cannot measure how far it has got.
- **Messages.** A waiting job explains itself, and a failed job shows the error from the worker.
- **Outputs.** Small previews of what the job made. Choose one to open it in the preview. While a
  generation runs, a model that supports live preview shows the image forming, starting with
  **Preview starting…**.

Some cards carry an extra line for one kind of job:

- **Prompt cache** appears on Qwen-Image 2.1 renders. It names the path the render ran:
  **cached** reused a stored copy of the prompt's processed start, **prefill** worked it out
  afresh. Choose it to open the details for each image: the cache size, the memory SceneWorks set
  aside for it, and whether the cache was dropped (**cache shed**) because the prompt and
  reference images needed more memory than was set aside.
- **Observed attention** appears on runs that report how the model's attention ran: **Dense**,
  **Sparse** or a mix, with the details the worker recorded.
- **Training seed** appears on MOSS training runs, with the seed saved in the run's plan.
- "Continues run" and a job id "from step" a number, then "Original LoRA preserved.", appears on
  a run started with **Continue training**. It names the run it extends; the earlier LoRA file is
  kept.

### Why a job is waiting

A queued job says what it is waiting for:

- **Waiting for dependency** and a job id: it needs another job's result first.
- **Waiting for model download** and a model name: the model it needs is [still downloading](help:models-and-downloads#downloading). See
  [Models](help:models).
- **Waiting:** and a GPU or "an eligible worker" **is busy**: every worker that can run it is
  busy. It starts when one is free.
- **Waiting for an available GPU worker**, **Waiting for a utility worker**, or **Waiting for
  GPU** and an id **to claim the job**: a worker is free and should take it shortly.
- **Blocked: no active worker supports** a job type: no running worker can do that kind of job.
  Restart the worker from [Settings](help:settings#maintenance) and check [Logs](help:logs) if it
  stays blocked.
- **Blocked: no active worker can run** a job type **on GPU** and an id: the job asked for a GPU
  that cannot run it. Cancel it, set **GPU** to **Auto**, and run it again.
- **Blocked: this machine's GPU is unavailable**: the GPU failed to start, and the card repeats
  the reason the worker gave.

### Card buttons

The buttons on a card depend on the job's state.

- **Cancel** stops a job that is waiting or running. It reads **Canceling…** until the worker
  confirms.
- **Retry** queues the job again with the same settings, as its next attempt. It appears on
  completed, failed, canceled and interrupted jobs. The retry is a new card in the queue, linked
  to the original; the original card stays, so you can compare them or clear it.
- **Duplicate** queues a copy of the job as a separate new job, whose attempt count starts again
  at one. For an older music job, choose a precision under **Compute precision for duplicate**
  (**Auto**, **BF16** or **FP32**) first.
- **Exact replay** appears on completed image jobs. It replays the recorded run on its original
  device and runtime, to [reproduce the same output exactly](help:recipes-and-replay#what-a-recipe-cannot-guarantee). When that is not possible the button
  is disabled and its tooltip says why; use **Duplicate** instead. While it is being sent it reads
  **Queuing replay…**.
- **Resume Download** continues a model download that stopped, keeping what was already
  downloaded. **Retry Download** starts the download again from the beginning; it appears once a
  download has already been resumed or retried.
- On a training run, **Restart from step 0** takes the place of **Retry** and trains again from
  the start. It appears on stopped and completed runs. On a run that stopped after saving a
  checkpoint, **Resume from step** and a number continues from that checkpoint.
- **Continue training** appears on a finished LoRA training run. Enter **Additional steps**
  and choose **Start continued run** to train further as a new linked run; the original LoRA is
  kept. See [Training Studio](help:training-studio#continue-training).
- The **×** at the top right of a finished card (**Clear from queue**) removes that one job from
  the list. Cancel a running job first.

**Retry**, **Duplicate**, **Resume from step**, **Restart from step 0** and the download buttons
disappear once a job has used five attempts, the count shown as **Attempt:**. Use the studio to
start it afresh.

## Simple UI

The Simple UI has its own **Queue** screen, with the subtitle "Running & recent jobs". It shows
the same live [job feed](help:jobs-and-queue) as the Advanced page. It always lists every job: the Advanced page's
**Project** filter does not apply here, so the Simple screen can show jobs that the Advanced page
is hiding.

Three tiles at the top count the jobs that are **Running**, **Queued** and **Done**. Jobs that
failed, were canceled or were interrupted are listed but not counted in a tile.

Below the tiles every job is a row:

- a coloured dot for its state;
- a title, which is the model, and a line with the job type, size, number of variations or
  duration;
- a badge: **Queued** while it waits, **Running** until the first progress arrives, then the
  percentage, and finally **Done**, **Failed**, **Canceled** or **Interrupted**;
- the waiting message while it is queued, or the reason it did not finish;
- a progress bar while it runs, full once it is done.

**Cancel** stops a job that has not finished. It reads **Canceling…** while the request is
sent, and a "Run canceled" message confirms the request. The row's badge changes to
**Canceled** once the worker has stopped the job, which can take a moment for a running job. When there are no jobs, the screen says "Nothing in the
queue. Runs you start in a studio show up here."

The Simple screen leaves out the GPU worker cards, **GPU**, **Project**, **Move to top**,
**Retry**, **Duplicate**, **Exact replay** and the clear buttons. Switch to the Advanced UI to
use those; see [Simple and Advanced UI](help:simple-and-advanced-ui).
