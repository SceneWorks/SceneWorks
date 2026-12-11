---
id: logs
title: Logs
kind: page
summary: Read this session's live activity log, filter it by source and level, search it and copy entries.
keywords: [logs, log, errors, debug, troubleshooting, worker, events, copy, live, paused, search logs]
related: [queue, generation-stats, settings]
appliesTo:
  - advanced:Logs
order: 190
---

The Logs page shows this session's activity as it happens: routing decisions, worker phases and
errors. Open it from **Logs** in the **System** section of the sidebar. Use it when a job fails
or stalls and you need to see what the [workers](help:jobs-and-queue#workers) reported, or when you are asked to share log
text while reporting a problem.

The Simple UI has no Logs screen. To open it from the Simple UI, switch to the Advanced UI (see
[Simple and Advanced UI](help:simple-and-advanced-ui)).

## Finding out why a job failed

1. Note the job's short id on its card in the [Queue](help:queue#job-cards).
2. Open Logs and choose **error** under the level buttons, or type the id into the search box.
3. Choose **● Live** so the list stops moving while you read.
4. Choose the row that explains the problem to expand it, then **Copy** to put it on the
   clipboard for a bug report.

## Filter the stream

The **Filter the stream** bar at the top stays in view while the list scrolls.

### Source

The **Source** buttons choose where entries come from:

- **All sources** shows everything.
- **api** is the SceneWorks server: requests, the queue and job routing.
- **worker** is the [inference worker](help:jobs-and-queue#workers) that runs jobs.
- **mlx-worker** is the Apple Silicon worker on a Mac.

### Level

The **Level** buttons choose how serious entries are: **All levels**, **info**, **warn** or
**error**. Choosing one level also loads that level's full history for the session, so an old
error is still there after many newer info entries.

### Search logs

The search box, labelled "Search log text…", narrows the list to entries whose text contains
what you type. It searches every entry the page holds for this session, not only the rows on
screen, and it does not care about upper or lower case. Clear the box to see everything again.

### Live

The **● Live** button pauses and resumes the list. While it reads **● Live**, the page checks
for new entries every couple of seconds and scrolls to the newest. Choose it to pause: it reads
**Paused**, the page stops fetching, and the list stays still so you can read. Choose it again
to resume; entries that arrived while paused are then added.

## The log list

Each row shows the time, a chip for the source, a chip for the level and the message. Warnings
and errors are coloured so they stand out.

Rows for GPU routing decisions and lock contention between workers are highlighted, because they
explain why a job went to a particular GPU or had to wait.

The page holds up to the latest 5,000 entries of the session and draws the newest 400. When more
entries match than are drawn, a line says "Showing the latest" with the two counts. Search or
filter to reach an older entry.

The list says "No log entries yet for this session." when the session has logged nothing yet.
When the session has entries but the source, level or search hide them all, it says "No entries
match these filters." instead, with a **Clear filters** button that returns to all sources, all
levels and an empty search. If the page cannot reach the logs, a
red message beginning "Couldn't load logs" shows the reason, and the page keeps retrying, waiting
longer between tries.

### Copy

Choose a row to expand it. An expanded row shows the structured detail of the event when it has
one, and a **Copy** button. **Copy** puts the entry on the clipboard: the structured detail when
there is one, otherwise the raw log line. The button briefly reads **Copied**, or "Couldn't
copy" if the clipboard was not available. Choose the row again to collapse it.
