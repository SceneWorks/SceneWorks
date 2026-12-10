---
id: settings
title: Settings
kind: page
summary: Change the look of SceneWorks, set generation defaults, manage storage and credentials, and control this machine.
keywords: [settings, theme, accent, quality, credentials, storage, remote access, GPU memory, updates, data directory, model library, token, restart worker, DLSS 5]
related: [simple-and-advanced-ui, models, setup-wizard, queue]
appliesTo:
  - advanced:Settings
  - advanced:Settings/tab=appearance#appearance
  - advanced:Settings/tab=settings#settings
  - advanced:Settings/tab=device#device
  - advanced:Settings/tab=server#server
  - simple:settings#simple-ui
order: 200
---

Settings holds the choices that apply to the whole app rather than to one studio: appearance,
the default generation quality, sharing, where files are stored, saved download credentials and
the controls for this machine. Open it from **Settings** in the **System** section of the
sidebar.

The page has four tabs: **Appearance**, **Settings**, **Device** and **Server**. Several
controls appear only in the desktop app, because they change the computer SceneWorks runs on:
the **Server** tab, **Updates**, **Storage**, **GPU memory** and the setup wizard. In a web
browser, including a browser on another device using [remote access](#server), those controls
are left out.

A line under the tabs confirms changes to the default quality, credentials, storage, local
model copies, the memory target, the worker and remote access, or says why one failed. It also
says when a change needs a restart of SceneWorks to take effect. Theme, accent, Simple mode and
Sharing show no message: the switch or swatch you chose is the confirmation.

## Appearance

The **Appearance** tab holds how SceneWorks looks and the default quality for new generations.
These choices are saved with your preferences, so they follow you to the Simple UI and to the
next launch.

### Theme

**Mode** switches between **Light** and **Dark**. The sun and moon button in the top bar does
the same.

### Accent

**Accent** is a row of colour swatches: **Teal**, **Indigo**, **Cobalt**, **Violet**,
**Coral**, **Amber** and **Emerald**. The one you choose recolours chips, buttons and the mark
across the whole app. The colour dot in the top bar does the same.

### Simple mode

**Use Simple mode by default** makes SceneWorks open in the Simple UI. Phones always use the
Simple UI. On a larger screen the **Simple** and **Advanced** switch in the sidebar overrides
the default for the current session. See [Simple and Advanced UI](help:simple-and-advanced-ui).

### Default quality

Under **Generation**, **Default quality** sets the [quant tier](help:quant-tiers#default-quality) a
studio uses for a model you have not picked a tier for yet:

- **Auto** takes the highest-fidelity tier that fits this machine, separately for each model, so
  a small model runs at full precision and a large one at a tier that fits.
- **bf16** (high fidelity) is full precision: the best quality and the most memory.
- **Q8** (balanced) is close to full quality in about half the memory.
- **Q4** (fast) uses the least memory, with some loss of detail.

The full name of the chosen setting appears beneath the buttons. A tier you pick in a studio
always wins and is remembered for that model, so this only sets the starting point.

## Settings

The **Settings** tab collects the rest of the app's choices.

### Sharing

**Include the recipe in generated images** decides whether new PNG images and MP4 videos carry a
small block of JSON describing how they were made. When it is on, dropping one of those files
back into SceneWorks reloads the [recipe](help:recipes-and-replay) that made it, and image galleries such as
Civitai can show the prompt and settings beside it. The text under the switch lists exactly [what
travels in the file](help:workflow-sharing#what-travels-in-the-file) and what is left out. Your prompt is recorded as you wrote it, so leave the
switch off if your prompts contain names or details you do not want to share.

The change applies from the next generation, without a restart. Images already on disk keep
the block they were written with; use **Save a copy without the workflow** to share one of those
without it. **Go to settings** in the question SceneWorks asks before your first generation,
"Include the recipe in generated images?", opens this section.

### Updates

**Updates** appears in the desktop app. It shows the SceneWorks version and says that
SceneWorks checks for updates when it starts and every hour while it runs.

- **Check for updates** checks now. It reads **Checking…**, then says whether a new version is
  available or "You're up to date."
- **Update to** and a version number appears when an update is available. It installs the
  update, the same way as the update notice in the sidebar.

### Storage

**Storage** appears in the desktop app.

- **Data directory** is where projects, generated assets, models and LoRAs live. It shows the
  folder, or "Default location". **Change…** picks a new folder; moving it takes effect after a
  restart. **Reveal in Finder** (**Reveal in Explorer** on Windows) opens the folder.
- **Model library (Hugging Face cache)** is where [downloaded model weights](help:models-and-downloads#downloading) are kept: the
  Hugging Face cache folder that contains `hub`. It shows the folder SceneWorks is reading from
  now. If you moved your cache to another drive, use **Change…** to point SceneWorks at it.
  SceneWorks checks the folder first: once models are installed, it must hold every model this
  install recorded, so none goes missing. The change takes effect after a restart. If the
  `HF_HOME` environment variable sets the location, the row says so, it overrides this setting,
  and **Change…** is disabled. **Reveal in Finder** opens the folder; it reports an error if the
  folder does not exist yet because nothing has been downloaded.

See [Models](help:models#linked-libraries) for adding other model folders without moving the
library.

### Local model copies

**Local model copies** controls whether SceneWorks keeps its own working copy of models loaded
from an attached drive or a network model library, so they keep working when that library is
disconnected or slow. It is off by default.

- **Keep a working copy of models from external libraries** turns it on or off. Turning it off
  asks first and explains what happens to the copies already on disk: they stay until you
  remove them.
- **Use at most** a number of GiB caps the space the copies use, and **remove copies unused
  for** a number of days removes copies you have not used for that long. Lowering the cap below
  what is in use asks first and says how much can be freed.
- A **Storage** panel shows **Used** space out of the cap, the number of **Copies**, how much
  **Can be reclaimed**, how much is **Kept**, and the **Library** the copies come from.
- A warning appears when the copies are on the same disk as the model library. They then give no
  protection and only use extra space; point the model library at another drive to benefit.

The switch and the limits can be changed only in the desktop app; elsewhere the page says "These
settings are configured on the machine running SceneWorks." Changes take effect after a restart,
and until then the tab says "Saved. SceneWorks is still running under the previous setting".
You can remove a single copy, or mark one to keep, from a model's card in the Model Manager; see
[Local copy](help:models#local-copy).

### Service credentials

**Service credentials** stores access tokens for downloading models and LoRAs from sites that
need a login, such as Hugging Face (for [gated models](help:license-acknowledgment#two-kinds-of-model-ask-for-it)) or Civit.ai. The note says where they are
kept: the system Keychain on a Mac, Credential Manager on Windows, the Secret Service on Linux,
or a restricted file on the server when SceneWorks runs in Docker.

Saved credentials are listed by host, with their label, how the token is sent, and **token
saved**. A warning icon and **token missing** mean the entry exists but its token could not be
read; add it again. **Remove** deletes a credential. With none saved, the list says "No
credentials saved."

To add one, fill in **Add a token**:

1. Type the host, such as `huggingface.co`.
2. Optionally add a **Label** to recognise it later.
3. Choose how the token is sent: **Bearer header** (most sites, including Hugging Face) or
   **Query token**, which adds it to the download address as `?token=`, for sites that ask for
   that.
4. Paste the **Access token** and choose **Add**.

Tokens are write-only: SceneWorks never shows one again after saving. A new or changed token
takes effect after the next worker restart; use **Restart** under
[Maintenance](#maintenance).

## Device

The **Device** tab shows the hardware SceneWorks runs on and holds the controls that look after
it.

### This machine

**This machine** lists the **Engine** (**MLX · Apple Silicon** on a Mac, **Candle · discrete
GPU** on an NVIDIA machine) and the **GPU** with its memory, read from the running [worker](help:jobs-and-queue#workers). It
says "No worker connected" when no worker is running; restart it with **Restart** under
[Maintenance](#maintenance), and check [Logs](help:logs) if it does not come back. In the desktop app on a Mac it also shows
the **Unified memory** and the system cap on how much of it the GPU may use.

### Memory target

**GPU memory** appears in the desktop app on a Mac, and on a Windows or Linux machine whose GPU
memory can be read. **Memory target** is a slider from 10% to **Use all available**, with the
amount shown above it.

- On a Mac it is a [soft target](help:memory-admission#the-memory-target) for how much unified memory SceneWorks's MLX engine uses, not a
  hard limit from the operating system. Lower it to leave room for other apps; native MOSS
  training also uses it to refuse jobs that cannot fit. A **Live MLX memory** panel shows the
  **Active**, **Peak** and **Limit** figures while the worker runs. The note shows the command
  that raises the system cap on Macs with 96 or 128 GB.
- On Windows and Linux it limits memory only for native MOSS training, as a share of the
  selected GPU's memory. Other jobs keep their own memory policy.

Changes apply to new jobs as soon as you let go of the slider, without a restart. A job that is
already running keeps the memory it was given.

On Windows and Linux a note says SceneWorks needs current NVIDIA drivers with CUDA support. When
it says "GPU memory target unavailable", SceneWorks could not read how much memory the GPU has,
so the slider is hidden. Update or reinstall the NVIDIA driver, restart SceneWorks and open this
tab again.

### DLSS 5 (Experimental)

In the desktop app on Windows, the **DLSS 5 (Experimental)** group sets up the Image Editor's
DLSS 5 tool. SceneWorks does not include the tool; you supply your own copy.

- **video2dlssnr folder** shows the folder you chose, or "Not set".
- **Choose…** picks the folder that holds `video2dlssnr.exe`, `nvngx.dll_dlssnr.dll` and
  `nvngx_dlssnr.dll`.
- **Check** checks the folder again and reports whether it is ready. **Clear** forgets it.
- After a change, **Restart worker** applies it, because the worker reads the folder when it
  starts.

See [Image Editor](help:image-editor#tools) for using the tool.

### Maintenance

- **Inference worker** has **Restart**. It restarts the worker that runs jobs, to pick up new
  credentials or clear a stuck job. Restarting stops the job it is running; retry that job from
  the [Queue](help:queue#card-buttons) afterwards. This works from a remote browser too.
- **Setup wizard** has **Re-run**, in the desktop app. It reopens the guided setup to download
  more models or create a workspace. See [Setup wizard](help:setup-wizard).

## Server

The **Server** tab is available in the desktop app. **Remote access (LAN)** lets browsers on
other devices on your local network, such as a laptop or tablet, use this computer's
SceneWorks. Generation still runs on this computer.

1. Under **Access**, type a password of at least the stated number of characters and choose
   **Save**. SceneWorks asks "Set remote-access password?" in a system dialog; confirm it. The
   switch stays off until a password exists.
2. Check **Port**, a number between 1024 and 65535.
3. Turn on **Let other devices on this network in**. SceneWorks asks "Enable remote access?" in
   a system dialog; confirm it, then restart SceneWorks.
4. On the other device, open the address shown here. **Copy** copies it. Other addresses this
   computer can be reached at are listed under it.

The two system dialogs make sure a change to remote access came from you, not from a web page.
If you decline one, nothing changes and the line under the tabs says the confirmation was
declined.

The port is saved when you turn the switch on or off, so to change it, turn remote access off
and on again with the new port. **Clear** removes the password and turns remote access off.
Every change takes effect after a restart. The first time SceneWorks opens the port, the
system asks to allow incoming connections: choose **Allow** on a Mac, or allow it on private
networks in the Windows Security prompt.

Use remote access on trusted local networks only. The traffic is plain HTTP, so the password
and your content travel unencrypted. Never port-forward it or expose it to the internet.

If the page says it couldn't determine this computer's LAN address, there is no address to
share yet: check that this computer is connected to a network, then open Settings again.

## Simple UI

The Simple **Settings** screen, with the subtitle "Appearance, generation & device", is one
scrolling page of groups instead of tabs. It writes to the same saved settings as the Advanced
page, so a change in one shows in the other.

- **Appearance** has **Theme** (**Light** or **Dark**) and **Accent**.
- **Generation** has [**Default quality**](help:quant-tiers#default-quality) with **Auto**, **bf16**, **Q8** and **Q4**, and
  **Use Simple UI by default**. Choosing a **Default quality** shows a short message naming
  it.
- **Sharing** has **Include the recipe in generated images**, with the same explanation as the
  [Advanced page](#sharing).
- **Service credentials** takes a host and an **Access token** and saves them with **Add**,
  which reads **Saving…** while it works; a short message confirms the host. The hosts already
  saved are listed above the form.
  Tokens are always sent as a bearer header, so there is no scheme choice or label, and there is
  no **Remove**.
- **Device** shows the **Engine** and **GPU**. When it says "No worker connected", nothing can
  generate yet: quit and reopen SceneWorks, or switch to the Advanced UI to restart the worker
  from [Maintenance](#maintenance).

The Simple screen leaves out updates, storage, local model copies, removing credentials, the GPU
memory target, DLSS 5, the worker restart, the setup wizard and remote access. Switch to the
Advanced UI to change those.
