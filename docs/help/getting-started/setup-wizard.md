---
id: setup-wizard
title: Setup wizard
kind: page
summary: Download starter models and create your first workspace the first time you open the desktop app.
keywords: [setup, wizard, first run, starter models, download, install, first project, onboarding, recommended]
related: [getting-started, first-workspace, models-and-downloads, license-acknowledgment, workspaces, models, queue]
appliesTo:
  - advanced:SetupWizard
  - advanced:SetupWizard/step=models#download-starter-models
  - advanced:SetupWizard/step=project#create-your-first-project
order: 10
---

The setup wizard is the guided first run of the desktop app. It runs once, before you reach
any studio, and has two steps: choosing starter models and creating your first workspace. The
step indicator at the top of the card shows **Models** and **First project**; the wizard calls a
workspace a project in these screens. The wizard appears only in the desktop app. In other
setups, SceneWorks goes straight to
[Create your first workspace](help:first-workspace).

The question-mark button in the top bar opens this topic at the step you are on. Each step also
has links to the topics that explain it.

## Download starter models

The first step is titled **Download starter models**. Pick the models to download now;
the recommended ones are already ticked, and you can add more later from
[Models](app:Models). Downloads run in the background, so you can keep going while they work.
[Models and downloads](help:models-and-downloads) explains what a model is and where the files
go.

### The model list

Models are grouped as **Image models**, **Video models**, **Audio models** and **Utility
models**. Each entry shows its name, a **Recommended** tag where it applies, and its download
size. A model already on this computer shows **Already installed** and cannot be ticked, and one
whose download has begun shows **Download started**. Models that cannot run on this machine are
left out, and so are audio models that no Audio Studio mode can use. If the catalog has nothing
to offer, the list reads "No downloadable models in the catalog yet."

Most recommended models start ticked. A few very large ones show the **Recommended** tag but
start unticked, so that you choose a download of that size on purpose.

The wizard downloads each model at its standard [quant tier](help:quant-tiers). To pick a
different tier, or several, use the Models page after setup.

### Models that need a license

Some models come with a license that binds you personally, and SceneWorks asks you to accept it
before it downloads them. See [License acknowledgment](help:license-acknowledgment).

- Models that need a Hugging Face access token (gated models) appear in the list with a notice
  under them. The notice says the model also needs a token with access granted on the model page,
  which you add in Settings after setup. Tick **I have read and accept this model's license.**
  to download it. If you tick the model but not the license, the wizard skips it and says
  that the model "was not downloaded — accept its license above first."
- Models whose only condition is the license, such as MiniMax-H3, Qwen Image 2.1 and YuE2, are
  not offered in the wizard at all. Download them from the Models page, where their full terms
  are shown.

### Download selected and Continue

Progress cards for running downloads appear below the list, and each has a **View in Queue**
button that opens the [Queue](help:queue).

Two buttons finish the step:

- **Download selected** starts the downloads for everything ticked. Its label shows how many
  models it will queue, as in **Download 3 selected**. It is disabled when nothing new is
  ticked. If a download cannot start, the wizard names the model under the list.
- **Continue** moves to the next step. You do not have to wait for downloads to finish, and
  you can continue without downloading anything.

## Create your first project

The second step is titled **Create your first project**. Type a name in **Project name** and
choose **Finish setup**. SceneWorks creates the workspace and opens the studio. The button reads
**Setting up…** while it works. **← Back to models** returns to the first step.
[Workspaces](help:workspaces) explains what a workspace holds, and
[Getting started](help:getting-started) walks through your first image, video and audio.

### Change workspace folder…

If SceneWorks cannot create the workspace in your current workspace folder, the wizard says this
is almost always a permissions problem with that location. Choose **Change workspace folder…**
to pick another folder, then quit and reopen SceneWorks to finish setup.

## Run the wizard again

The wizard does not appear again once you finish it. To reopen it, for example to download more
models, go to **Settings**, open the **Device** tab and choose **Re-run** next to **Setup
wizard**. See [Settings](help:settings). You can also download models at any time from
**Models** without the wizard.
