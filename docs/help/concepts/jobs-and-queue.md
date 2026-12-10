---
id: jobs-and-queue
title: Jobs, the queue and workers
kind: concept
summary: Every generation, download and training run is a job; jobs wait in one queue until a worker that can run them is free.
keywords: [job, jobs, queue, worker, GPU worker, status, queued, running, failed, interrupted, cancel, retry, priority, move to top, waiting]
related: [queue, memory-admission, models-and-downloads, training-runs, generation-stats, glossary]
appliesTo: []
order: 30
---

SceneWorks does its heavy work in the background. When you choose **Generate**, **Download** or
**Start training**, the page creates a job and hands it to the queue. A worker, a background
process that owns a GPU (or, for light tasks, the CPU), takes the job, runs it and saves the
result. That is why you can keep working, switch pages or start more jobs while one runs.

There is one queue for the whole app, not one per workspace. Each job remembers the workspace it
was started in and saves its results there.

## Job statuses

A job moves through these states. The job card shows the current one.

| Status | Meaning |
|---|---|
| **Queued** | Waiting for a worker. A job can also wait for a caption or a workflow step to finish first. |
| Preparing, Downloading, Loading model, Running, Saving | A worker has the job. **Preparing prompt** and **Creating source image** are steps some jobs take before they render. |
| **Complete** | Finished; the results are in the workspace. |
| **Failed** | Stopped with an error. The card shows the message, for example that the request needs more memory than the machine has. |
| **Cancelled** | You cancelled it. |
| **Interrupted** | The worker or SceneWorks stopped while the job was running. |

## Which job runs next

Workers take jobs in priority order, oldest first within a priority.

- Image Editor jobs and language-model jobs (such as **Refine my prompt**) go to the front
  automatically, because you are usually waiting on them.
- **Move to top** on the [Queue](app:Queue) page puts the waiting jobs you selected ahead of the
  rest.
- Among jobs of equal priority, a worker prefers one whose model it already has loaded, which
  saves loading the model again.

A queued job may wait for a reason other than its turn. The Queue page says why, for example
"Waiting for model download *name* to finish.", "Waiting: an eligible worker is busy." or
"Blocked: no active worker supports *job type*."

## Cancel, retry and duplicate

- **Cancel** removes a waiting job at once. For a running job it asks the worker to stop, and the
  button reads **Canceling…** until the worker agrees.
- **Retry** runs a finished, failed, cancelled or interrupted job again as a new job. A job can be
  tried at most 5 times; the card shows the attempt as "Attempt: 2/5".
- **Duplicate** queues a fresh copy of the job.
- Downloads have **Resume Download** and **Retry Download** instead, and training runs offer
  **Resume from step** *N* when they saved a checkpoint. See [Training runs](help:training-runs).
- **Exact replay** on a completed image job repeats it on the same device and runtime. See
  [Recipes and replay](help:recipes-and-replay).

## Clearing the list

**Clear completed** and the × on a card hide finished jobs (complete, failed, cancelled and
interrupted) from the list. Clearing does not delete the assets a job made, and
[Generation Stats](help:generation-stats) keeps the job's figures.

## When SceneWorks or a worker stops

- Jobs still waiting in the queue survive a restart and run when SceneWorks is back.
- A job that was running when SceneWorks stopped becomes **Interrupted**, with a message such as
  "SceneWorks stopped while this job was running." Use **Retry** to run it again.
- If a worker stops answering for about 90 seconds, its jobs become **Interrupted** with "Lost
  contact with the worker."

## Workers

The **GPU workers** cards on the Queue page show each GPU worker with its free memory, its load
and the model it has loaded ("Warm: …"), and whether it is **Ready** or busy. **Restart** next to **Inference worker** on the
**Device** tab of [Settings](help:settings) restarts the worker, to pick up a new credential or
clear a stuck job. Jobs that need no GPU, such as model downloads and imports, can run on any
worker, including utility workers that have no card.

## Where you meet jobs

- The job card under **Generate** in each studio, with **Cancel** and **View in Queue**.
- The [Queue](help:queue) page in the Advanced UI and the **Queue** screen in the Simple UI. The
  Simple Queue counts **Running**, **Queued** and **Done** jobs and offers **Cancel**.
- Download progress cards on the Models page and in the setup wizard.
