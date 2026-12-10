---
id: settings
title: Settings
kind: page
summary: Change the look of SceneWorks, set generation defaults, manage storage and credentials, and control this machine.
keywords: [settings, theme, accent, quality, credentials, storage, remote access, GPU memory, updates]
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
the default generation quality, where files are stored, saved download credentials and the
controls for this machine. Open it from **Settings** in the **System** section of the sidebar.

The page has four tabs: **Appearance**, **Settings**, **Device** and **Server**. **Server**
appears only in the desktop app. A message under the tabs confirms each change you make, and
many changes say when they need a restart.

## Appearance

**Theme** has a **Mode** switch between **Light** and **Dark**.

**Accent** is a row of colour swatches. The one you choose recolours chips, buttons and the
mark across the whole app.

**Simple mode** holds **Use Simple mode by default**. When it is on, SceneWorks opens in the
Simple UI. Phones always use the Simple UI, and on a larger screen the **Simple** and
**Advanced** switch in the sidebar overrides the default for the current session. See
[Simple and Advanced UI](help:simple-and-advanced-ui).

**Generation** holds **Default quality**: **Auto**, **bf16**, **Q8** or **Q4**. This is the
[quant tier](help:glossary#quant-tier) a studio uses for a model you have not picked a tier for
yet. **Auto** takes the highest-fidelity tier that fits this machine for each model. A tier you
pick in a studio always wins and is remembered. The full name of the chosen tier appears
beneath the buttons.

## Settings

This tab collects the rest of the app's choices.

**Sharing** has **Include the recipe in generated images**. When it is on, new PNG files carry
a small block of JSON, so dropping one back into SceneWorks reloads the recipe that made it.
Details about what the block contains appear under the switch. The change applies to the next
generation without a restart.

**Updates** appears in the desktop app. It shows the SceneWorks version and checks for updates
when SceneWorks starts and every hour while it runs. **Check for updates** checks now, and
**Update to** a version number appears when one is available.

**Storage** appears in the desktop app.

- **Data directory** is where projects, generated assets, models and LoRAs live. **Change…**
  moves it and **Reveal in Finder** (**Reveal in Explorer** on Windows) opens it. Moving it
  needs a restart.
- **Model library (Hugging Face cache)** is where downloaded model weights are kept. Use
  **Change…** to point SceneWorks at a cache you moved to another drive. If the `HF_HOME`
  environment variable sets the location, it overrides this setting and **Change…** is
  disabled. A restart is needed.

**Local model copies** controls whether SceneWorks keeps a working copy of models loaded from
an attached or network model library, so they keep working when that library is disconnected.
The switch **Keep a working copy of models from external libraries** is off by default. In the
desktop app you can also set **Use at most** a number of GiB and remove copies unused for a
number of days. A panel shows how much space the copies use, how many there are, how much can
be reclaimed and how much is kept. You can remove a single copy, or mark one to keep, from a
model's card in the Model Manager. These changes take effect after a restart.

**Service credentials** stores API tokens for model and LoRA downloads, such as Hugging Face
or Civit.ai. Under **Add a token**, enter the host, an optional label, the authentication
scheme (**Bearer header** or **Query token**) and the access token, then choose **Add**. Saved
credentials are listed with **Remove**. Tokens are write-only: SceneWorks never shows one
again, and a new token takes effect after the next worker restart.

## Device

**This machine** lists the **Engine** and **GPU** SceneWorks is using. On a Mac it also shows
the **Unified memory** and the system cap.

**GPU memory** appears on Macs and on Windows and Linux machines where the GPU's memory is
known. **Memory target** is a slider from 10% up to **Use all available**. On a Mac it is a
soft target for SceneWorks's use of unified memory, and a **Live MLX memory** panel shows
active, peak and limit figures. On Windows and Linux it limits the memory budget for native
MOSS training only. Changes apply to new jobs without a restart.

On Windows, this tab also holds the DLSS 5 setup for the image tool of that name.

**Maintenance** has **Inference worker** with a **Restart** button, used to pick up credential
changes or clear a stuck job. In the desktop app it also has **Setup wizard** with a **Re-run**
button, which reopens the guided setup to download more models or create a workspace. See
[Setup wizard](help:setup-wizard).

## Server

The **Server** tab is available in the desktop app. Under **Remote access (LAN)**, the switch
**Let other devices on this network in** lets browsers on your local network use this
computer's SceneWorks. Generation still runs on this computer.

Set a password first: the switch stays off until one exists. In **Access**, type a password of
at least the stated length and choose **Save**; **Clear** removes it and turns remote access
off. **Port** sets the port, between 1024 and 65535. When the address is known, it is shown
with a **Copy** button. The change applies after a restart.

Use remote access on trusted local networks only. The traffic is plain HTTP, so the password
and your content travel unencrypted. Never port-forward it or expose it to the internet.

## Simple UI

The Simple **Settings** screen, with the subtitle "Appearance, generation & device", is one
scrolling page of groups instead of tabs.

- **Appearance** has **Theme** (**Light** or **Dark**) and **Accent**.
- **Generation** has **Default quality** with **Auto**, **bf16**, **Q8** and **Q4**, and
  **Use Simple UI by default**.
- **Sharing** has **Include the recipe in generated images**, with the same explanation as
  Advanced.
- **Service credentials** takes a host and an access token and saves them with **Add**. Saved
  hosts are listed. Tokens are always sent as a bearer header, so there is no scheme choice or
  label.
- **Device** shows the **Engine** and **GPU**.

The Simple screen leaves out storage, updates, local model copies, the GPU memory target, the
worker restart, the setup wizard and remote access. Switch to the Advanced UI to change those.
