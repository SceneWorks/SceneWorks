---
id: logs
title: Logs
kind: page
summary: Read this session's live activity log, filter it by source and level, search it and copy entries.
keywords: [logs, log, errors, debug, troubleshooting, worker, events, copy]
related: [queue, generation-stats, settings]
appliesTo:
  - advanced:Logs
order: 190
---

The Logs page shows this session's activity as it happens: routing decisions, worker phases and
errors. Open it from **Logs** in the **System** section of the sidebar. Use it when a job
fails or stalls and you need to see what the workers reported, or when you are asked to share
log text while reporting a problem.

The Simple UI has no Logs screen. To open it from the Simple UI, switch to the Advanced UI (see
[Simple and Advanced UI](help:simple-and-advanced-ui)).

## Filter the stream

The bar at the top stays in view while the list scrolls.

- **Source** buttons choose where entries come from: **All sources**, **api**, **worker** or
  **mlx-worker**.
- **Level** buttons choose how serious entries are: **All levels**, **info**, **warn** or
  **error**.
- **Search logs** holds the search box, labelled "Search log text…". It matches the message and
  the raw text of each entry.
- The **Live** button toggles between **● Live** and **Paused**. While it reads **● Live** the
  page checks for new entries every couple of seconds and scrolls to the newest. Choose it to
  pause, so you can read without the list moving, and again to resume.

## The log list

Each row shows the time, a chip for the source, a chip for the level and the message. The list
is a window onto the session's most recent entries. When more entries match than are shown, a
line says "Showing the latest" some number "of" the total.

Rows for GPU routing decisions and lock contention between workers are highlighted, because
they explain why a job went to a particular GPU or waited.

Choose a row to expand it. An expanded row shows the structured detail of the event when it
has one, and a **Copy** button that copies that entry to the clipboard. The button briefly
reads **Copied**, or "Couldn't copy" if the clipboard was not available. Choose the row again
to collapse it.

An empty list says "No log entries yet for this session." If the page cannot reach the logs, a
red message beginning "Couldn't load logs" shows the reason, and the page keeps retrying.
