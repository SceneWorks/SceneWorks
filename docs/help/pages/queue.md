---
id: queue
title: Queue
kind: page
summary: Watch running and waiting jobs, see why a job is waiting, and cancel, retry, reorder or clear jobs.
keywords: [queue, jobs, progress, cancel, retry, priority, worker, GPU]
related: [generation-stats, logs, glossary]
appliesTo:
  - advanced:Queue
  - simple:queue#simple-ui
order: 170
---

The Queue lists every job SceneWorks is running or has run recently: image, video and audio
generations, model downloads, training and more. Open it from **Queue** in the **System**
section of the sidebar. Use it to see how far a job has got, find out why one is waiting, and
act on jobs without going back to the studio that started them.

## Filters and bulk actions

The row at the top of the page holds the page-wide controls.

- **GPU** chooses which GPU new work is sent to. **Auto** lets SceneWorks pick; a machine with
  several GPUs lists each one.
- **Project** limits the list to one workspace, or shows **All projects**. The bulk buttons
  below act only on the jobs in the view you chose.
- **Cancel pending** cancels every job that has not started yet. The count in brackets shows
  how many jobs it will cancel, and the button is disabled when none are waiting. Running jobs
  are not affected; cancel those on their own card.
- **Clear completed** removes finished, failed and canceled jobs from the list. The count in
  brackets shows how many it will remove.

## GPU workers

Below the filters, one card per GPU worker shows live capacity: the GPU name and whether it is
**Ready**, **Busy** or **GPU unavailable**, how much memory is **Available**, the **Memory**
used out of the total, and the **Load**. A line at the bottom of the card names the models
that worker already has loaded (**Warm**), or says **No warm model**. A worker that is busy
names the job it is running.

If a worker's GPU could not start, its card shows the reason and what to do about it. When no
GPU worker is registered, the page says **No GPU workers registered**.

## Job order and priority

Running jobs appear first, then waiting jobs in the order workers will take them, then recent
history with the newest first. Image Editor jobs and language-model jobs move to the front
automatically.

To move other waiting jobs ahead, tick **Select** on each one and choose **Move to top**. The
count in brackets shows how many you selected. A job that has been moved shows a **Priority**
badge.

## Job cards

Each job has a card with its type, a status badge, a progress bar and small previews of its
outputs. Choose a preview to open the result. Long prompts can be expanded with **Show full
prompt** and collapsed again with **Show less**.

A waiting job explains itself. The card says when it is waiting for another job to finish,
waiting for a model download, waiting because the GPU it needs is busy, or blocked because no
worker can run that kind of job.

The buttons on a card depend on the job's state:

- **Cancel** stops a job that is queued or running. It reads **Canceling…** while the worker
  acknowledges.
- **Retry** runs a failed, canceled or interrupted job again.
- **Duplicate** queues a copy of the job.
- **Exact replay** appears on completed jobs. It replays the recorded run on its original
  device and runtime; when that is not possible, the card says why.
- **Resume Download** and **Retry Download** continue or restart a model download that
  stopped.
- On a training job that stopped, **Resume from step** followed by a number continues from the
  last checkpoint, and **Restart from step 0** starts over.
- The **×** button at the top right of a finished job (**Clear from queue**) removes that one
  job from the list.

## Simple UI

The Simple UI has its own **Queue** screen, with the subtitle "Running & recent jobs". It shows
three tiles at the top: **Running**, **Queued** and **Done**, each with a count. Below them
every job is a row with a status dot, a title, a status badge and, while the job is running, a
progress bar. A row shows **Failed**, **Canceled** or **Interrupted** as its badge when the job
did not finish, with the reason beneath it.

You can **Cancel** a job that has not finished. When there are no jobs the screen says
"Nothing in the queue. Runs you start in a studio show up here."

The Simple screen reads the same live job list as the Advanced page, so the two always agree.
It leaves out the GPU worker cards, the filters, **Move to top**, **Retry**, **Duplicate** and
the clear buttons. Switch to the Advanced UI to use those; see
[Simple and Advanced UI](help:simple-and-advanced-ui).
