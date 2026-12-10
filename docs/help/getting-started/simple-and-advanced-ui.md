---
id: simple-and-advanced-ui
title: Simple and Advanced UI
kind: concept
summary: SceneWorks has two interfaces for the same features; choose Simple for focused screens or Advanced for every control.
keywords: [simple, advanced, interface, mode, switch, phone, UI, default]
related: [getting-started, settings, workspaces, glossary]
appliesTo: []
order: 30
---

SceneWorks offers two interfaces onto the same app. They share one workspace, one job list and
one set of models and assets, so you can switch at any time without losing anything.

- The **Simple UI** shows one focused screen per task: Image, Video, Audio, Assets, Model
  Manager, Queue, Settings, [Help](help:help) and Licenses. Each screen keeps to the essential controls and uses
  sheets for extras such as size and aspect or LoRAs.
- The **Advanced UI** is the full workspace. It adds the other studios and tools, such as
  Characters, Document Studio, Training Studio, the Image Editor, Vector Studio and the Video
  Editor, the libraries, and pages such as Generation Stats and Logs.

Choose Simple when you want to generate quickly with few decisions. Choose Advanced when you
need a studio the Simple UI does not have, or a setting that a Simple screen leaves out.

## Switching between them

The **Simple** and **Advanced** switch (labelled **Interface mode**) sits at the bottom of the
sidebar in both interfaces. Choosing the other side changes the interface straight away. If the
page you are leaving has unsaved work, SceneWorks asks before it switches.

When the sidebar is collapsed to icons, the switch becomes a single button: **Switch to Simple
UI** in the Advanced UI, and **Switch to Advanced UI** in the Simple UI.

Some Simple screens hand you over to the Advanced UI when you need more. For example, **Manage**
in the Simple Model Manager opens the full **Models** page in the Advanced UI.

## Which interface opens

SceneWorks decides which interface to show using three things, in this order:

1. **Phone width.** On a phone-sized screen SceneWorks always shows the Simple UI. The switch is
   disabled and reads "Phones always use the Simple UI." If you widen the window the Advanced UI
   becomes available again. Simple screens that need the Advanced UI tell you to switch on a
   larger screen.
2. **Your choice this session.** The switch overrides the default until you close SceneWorks.
3. **Your default.** The **Use Simple mode by default** setting decides what opens next time. It
   is off for a new install, so SceneWorks opens in the Advanced UI until you turn it on.

## Setting the default

Open **Settings** and find **Use Simple mode by default** on the **Appearance** tab. In the
Simple UI, the same setting is called **Use Simple UI by default** and sits under
**Generation**. It is saved with your other preferences, so it is remembered between sessions.
See [Settings](help:settings).

## First-run screens

The first-run screens, the [Setup wizard](help:setup-wizard) and
[Create your first workspace](help:first-workspace), always appear in the Advanced layout. The
Simple UI takes over once they are done, if it is your default or you switch to it.
