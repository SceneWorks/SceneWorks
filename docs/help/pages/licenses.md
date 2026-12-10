---
id: licenses
title: Licenses
kind: page
summary: Read the license notices of the third-party programs bundled with SceneWorks and the licenses of the models it downloads.
keywords: [licenses, license, third-party, open source, notices, commercial, non-commercial, model terms, written offer]
related: [models, settings]
appliesTo:
  - advanced:Licenses
  - simple:licenses#simple-ui
order: 210
---

The Licenses page lists the third-party programs bundled with SceneWorks and the [licenses of the
AI models](help:license-acknowledgment) it downloads, and shows each one's full license text. Open it from **Licenses** in the
**System** section of the sidebar. Use it to check whether you may use a model's output
commercially, to read the terms of something SceneWorks ships with, or to find the license text
you need to include when you pass SceneWorks on.

The list is part of SceneWorks itself, so the page works offline and shows the same entries in
the desktop app and in a browser.

## Checking a model's terms

1. Find the model in the list on the left. Model entries are named after the model or its
   family, and show the license name beside them.
2. Choose it to open its details on the right.
3. Read the license text. If the model has more than one document, such as a license and a
   notice, use the buttons above the text to switch between them.

Some [licenses](help:license-acknowledgment) forbid commercial use, and some that allow it add conditions, such as a revenue
limit or required credit. When a model's license asks for credit, SceneWorks shows it on the
model's jobs in the [Queue](help:queue#job-cards).

## Bundled components

A short note at the top explains what the list covers. Below it, the list on the left, labelled
**Bundled components**, has one entry for every bundled program and every model license, with
its name, its license and, when known, its version. The entry you are reading is highlighted.
Choose an entry to see its details.

If no entries are recorded, the page says "No bundled third-party components are recorded."
That only happens in a damaged installation; reinstall SceneWorks.

## Component details

The details panel shows the entry's name and the facts SceneWorks has for it:

- **Publisher**: who makes it.
- **License**: the license's name.
- **Version**: the bundled version, for programs.
- **Homepage**: a link to the project's site, which opens in a new window.

A line below says how SceneWorks uses the component, for example which feature runs it or which
models it covers.

### License documents

The full license text appears underneath. It reads "Loading license text…" for a moment the
first time you open it. When an entry has more than one document, such as a license, a notice
file, a written offer for source code or a provenance note, buttons above the text switch
between them.

If the text cannot be loaded, the page shows the reason and a **Retry license text** button. An
entry with no text on file says "No license text on file for this component."

## Simple UI

The Simple **Licenses** screen, with the subtitle "Software & model terms", is shorter. At the
top it names **SceneWorks** and its own license, AGPL-3.0-or-later.

Under **Model licenses** it lists each [model license](help:license-acknowledgment) with its terms and a badge: **Commercial
OK** or **Non-commercial**. A **Non-commercial** badge is shown in a warning colour; do not use
output from that model for paid work. The badge is a guide, not legal advice: some **Commercial
OK** licenses still carry conditions, such as a revenue limit, so read the full text before
relying on it.

The Simple screen does not show the full license text. A note at the bottom points to
**Licenses** in the Advanced UI, where the full text of every bundled component, including the
tooling programs, is available. See [Simple and Advanced UI](help:simple-and-advanced-ui) for
how to switch.
