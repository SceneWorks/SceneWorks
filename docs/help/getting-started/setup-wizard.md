---
id: setup-wizard
title: Setup wizard
kind: page
summary: Download starter models and create your first workspace the first time you open the desktop app.
keywords: [setup, wizard, first run, starter models, download, install, first project, onboarding]
related: [getting-started, first-workspace, models, settings, queue]
appliesTo:
  - advanced:SetupWizard
order: 10
---

The setup wizard is the guided first run of the desktop app. It runs once, before you reach
any studio, and has two steps: choosing starter models and creating your first workspace. The
step indicator at the top of the card shows **Models** and **First project**; the wizard calls a
workspace a project in these screens. The wizard appears only in the desktop app. In other
setups, SceneWorks goes straight to
[Create your first workspace](help:first-workspace).

## Download starter models

The first step is titled **Download starter models**. Pick the models to download now;
the recommended ones are already ticked, and you can add more later from **Models**. Downloads
run in the background, so you can keep going while they work.

Models are grouped as **Image models**, **Video models**, **Audio models** and **Utility
models**. Each entry shows its name, a **Recommended** tag where it applies, and its download
size. A model already on this computer shows **Already installed** and cannot be ticked, and one
whose download has begun shows **Download started**. Models that cannot run on this machine are
left out.

Some models need you to accept a license, or to have a saved access token, before they can
download. These show a notice under the model with a check box to accept the license. A model
whose license you have not accepted is skipped, and the wizard tells you which one was not
downloaded and why.

Progress cards for running downloads appear below the list, and each has a **View in Queue**
button that opens the [Queue](help:queue).

Two buttons finish the step:

- **Download selected** starts the downloads for everything ticked. Its label shows how many
  models it will queue, as in **Download 3 selected**. It is disabled when nothing new is
  ticked.
- **Continue** moves to the next step. You do not have to wait for downloads to finish, and
  you can continue without downloading anything.

## Create your first project

The second step is titled **Create your first project**. Type a name in **Project name** and
choose **Finish setup**. SceneWorks creates the workspace and opens the studio. The button reads
**Setting up…** while it works. **← Back to models** returns to the first step.

If SceneWorks cannot create the workspace in your current workspace folder, the wizard says this
is almost always a permissions problem with that location. Choose **Change workspace folder…**
to pick another folder, then quit and reopen SceneWorks to finish setup.

## Run the wizard again

The wizard does not appear again once you finish it. To reopen it, for example to download more
models, go to **Settings**, open the **Device** tab and choose **Re-run** next to **Setup
wizard**. See [Settings](help:settings). You can also download models at any time from
**Models** without the wizard.
