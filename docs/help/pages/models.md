---
id: models
title: Models
kind: page
summary: Download, update, import and delete the checkpoints, LoRAs and other model files that SceneWorks runs on your computer.
keywords: [models, download, quant tier, lora, checkpoint, import, update, delete, linked library, license, fine-tune, model library, relocate, refmod]
related: [image-studio, video-studio, audio-studio, presets, settings, queue, licenses]
appliesTo:
  - advanced:Models
  - advanced:Models/import=linked#use-existing-model-library
  - advanced:Models/import=managed#add-to-sceneworks
  - advanced:Models/tab=image#image-models
  - advanced:Models/tab=video#video-models
  - advanced:Models/tab=audio#audio-models
  - advanced:Models/tab=vector#vector-models
  - advanced:Models/tab=utility#utility-models
  - advanced:Models/tab=lora#loras
  - advanced:Models/tab=refmod#refmods
  - advanced:Models/tab=search#search-results
  - simple:models#simple-ui
  - simple:models/import=linked#use-existing-model-library
  - simple:models/import=managed#add-to-sceneworks
  - simple:models/tab=image#image-video-and-utility-tabs
  - simple:models/tab=video#image-video-and-utility-tabs
  - simple:models/tab=utility#image-video-and-utility-tabs
  - simple:models/tab=loras#loras-tab
order: 160
---

Studios can only use [models](help:models-and-downloads) that are installed on your computer. **Models** is where you
install them, keep them up to date, bring in your own, and delete the ones you no longer
need. Downloads run as [jobs](help:jobs-and-queue), so you can follow them in the [Queue](help:queue) and keep
working while they finish.

A typical first visit:

1. Open the tab for the kind of model you want, for example **Image Models**.
2. Start with a card under **Recommended**. These are curated first picks.
3. If the card shows a license notice, read it and tick the box to accept it. See
   [License acknowledgment](#license-acknowledgment).
4. Choose **Download**, or pick a [quant tier](#quant-tiers) and download that.
5. Follow the progress on the card or in the [Queue](help:queue). When the card says
   **installed**, the studios can use the model.

If the server cannot be reached, a note at the top says **Server unavailable** and lists the
install state SceneWorks saved on this device. Treat that list as a reminder only; reconnect
to see what is really installed.

## Type tabs

The tabs across the top choose what the page lists. Each tab shows how many entries it holds
in total, whatever the search and family filter.

### Image Models

Models that make and edit still images. This tab also holds the **Add a model** panel for
bringing in your own image checkpoint; see [Add a model](#add-a-model).

### Video Models

Models that make video clips. Like **Image Models**, it has the **Add a model** panel, which
is also where you add a MiniMax-H3 video fine-tune; see
[Fine-tunes and compatibility](#fine-tunes-and-compatibility).

### Audio Models

Models for speech, sound effects, music and voice cloning. Their cards show extra chips for
what the model can do: the number of voices, the languages it speaks, edit modes and
**Multi-speaker**.

### Vector Models

Models that turn images or prompts into vector graphics for [Vector Studio](help:vector-studio).

### Utility Models

Helpers that the studios call on rather than generate with directly: upscalers, person and pose
detectors such as the DWPose pose detector, depth estimators, [captioners](help:datasets-and-captions#captions), [prompt refiners](help:prompt-refinement) and
training helpers. A studio that
needs one of these tells you which; see [When a page needs a model](#when-a-page-needs-a-model).

### Recommended

On a model tab, **Recommended** shows curated getting-started picks for that type above the
rest of the list, which is headed **All image models** (or video, audio and so on). A
recommended card also carries a **★ Recommended** chip.

### Search models

**Search models** filters every tab at once. It matches a model's name, its family and the
names of what it can do, and a LoRA's name and family. When nothing on a model tab matches,
the tab says **No models match your search.**

### Search Results

While a search is active, a **⌕ Search Results** tab appears and opens. It groups the
matching models by type, then lists the matching **LoRAs** and **RefMods** in their own
groups. Clear the search to close the tab and return to the tab you came from.

### Filter by family

**Filter by family** limits the page to one model family, or **All families**. A LoRA [works
with the models of its family](help:loras#which-models-accept-a-lora), so this is a quick way to see the LoRAs that fit a model you
already have, and the models a LoRA you own can run on.

## Model cards

Each model has a card with its name, its family and first capability, a short description,
and what it can do, shown as chips. Imported models also show **Source:** with where they came
from. The bottom of the card shows the download size, the main action button and **Delete**.

### Status badges

The first badge is the install state:

- **installed**: ready to use.
- **missing**: not downloaded yet.
- **incomplete**: some files are missing or damaged, so the model will not load. A line under
  the chips lists the missing files. Use **Fix**.
- **needs relink** or **needs rescan**: the model lives in a linked library that moved or
  changed. See [Linked libraries](#linked-libraries).

Other badges can follow:

- **on external library** or **library disconnected**: the model is installed on an external
  model library, which is connected or not. A disconnected model is still installed; reconnect
  the drive to use it.
- **update available**: a newer version of the files exists. See
  [Update, Fix and Convert](#update-fix-and-convert).
- **needs family**: a model you added without a known family. Set its family before generating
  with it.
- **not on this platform** or **not on Mac**: this computer cannot run the model. Hover the badge
  for the reason.
- **partial local copy** and similar badges describe the local copies of an external model; see
  [Local copy](#local-copy).

A card for a retired model, or one that no longer runs on this platform, says so and offers
only **Delete**, so you can reclaim its disk space.

### License acknowledgment

Some models come with a [license that binds you directly](help:license-acknowledgment), for example a non-commercial or
community license. Their cards show a notice before you download:

- The notice says **License acknowledgment required** and shows the license terms.
- **Review license** opens the full license.
- Tick **I have read and accept this model's license.** Until you do, **Download** and the
  quant tier buttons stay off.

Some of these models are also gated on Hugging Face. Their notice says **Gated download**, and
you need a Hugging Face token with access to the model:

- **Add token in Settings** opens [Settings](help:settings#settings), where you store the token.
- **Request access on Hugging Face** opens the model page, where you accept the terms there too.

Your acceptance is stored per model, and SceneWorks checks it again before every download. A
model or LoRA that relies on another model's license uses that model's acceptance.

After the model is installed, the license stays readable on the card: the license name, a
**Non-commercial** tag when it applies, and **License restrictions**, which expands to the full
notice. The [Licenses](help:licenses) page lists the licenses of everything installed.

### Components and limits

**Components and limits** expands to a table of the files a model is built from, with each
part's **Source**, **Size** and **License**, and the limits the model supports, such as its
native resolution. It appears for models that declare them.

### Imported checkpoint

On a model you imported, **Imported checkpoint** expands to what SceneWorks found in the file:
**Source variant**, **Source shape**, **Declared partition** and **Compatible base** where they
apply, the **Operations** and **Backends** it can run, and a table of which components are
present. When parts are missing, **Repair steps** lists what would complete it, and some steps
are buttons that do it for you: download the missing part, re-import the file, or relink or
rescan its library.

### Download and quant tiers

The main button reads **Download** with the size, **Resume Download** if a download stopped,
**Ready** when nothing more is needed, or the job's status while it runs. While a job runs, the
card shows its progress with **Cancel**. A stopped download offers **Resume Download** to carry
on where it left off and **Retry Download** to start again from nothing. Both also appear in
the [Queue](help:queue).

A model that offers several quant tiers has no single **Download** button. Use the
[Quant tiers](#quant-tiers) panel instead.

### Quant tiers

Many models come in more than one **quant tier**: the same model stored at different
precision, trading disk space and memory against quality. Those cards show **Quant tiers**
with one row per tier:

- **Full precision (bf16)**: the largest, and the closest to the original weights.
- **Q8 (balanced)**: a middle ground between size and fidelity.
- **Q4 (smallest)**: the least disk space and memory, at the lowest fidelity.
- **LoRA training base (bf16 diffusers)**: an extra copy some models need for
  [Training Studio](help:training-studio). It is never suggested for generating.

Each row shows the tier's size and its state: **installed**, **not installed**,
**incomplete**, **not published yet** or **derived on this machine** (SceneWorks builds that
tier from another one after download). SceneWorks marks the tier it suggests for your computer
with **Suggested**, and ticks it for you. **may exceed memory** warns that the tier's [peak
memory](help:memory-admission#warnings-before-you-start) is estimated above what this computer has; it can still install, but may run out of
memory while generating. Some rows also show the memory a tier needs, and
**can fit with optimizations** when it fits only with memory-saving steps.

Tick one or more tiers, then choose the button under the list. It reads
**Select a tier to download**, **Download** and the tier name, or **Download n tiers**.
Installing two tiers lets you compare them on the same prompt.

An **incomplete** tier has its own **Fix** button, and each installed tier has its own
**Delete**, so you can reclaim the space of a tier you do not use. The other tiers stay
installed.

Studios pick a tier per model, and the **Default quality** setting in
[Settings](help:settings#appearance) picks one for models you have not set. See
[Quant tiers](help:quant-tiers#quant-tier) for how a studio picks a tier.

### Installed tiers

Some models are converted into tiers on your computer after the download instead of
downloading each tier. Their cards list **Installed tiers** with a **Delete** button for each,
to reclaim the disk space of a tier you are not using.

### Update, Fix and Convert

- **Update** appears when a newer version of the files exists. The installed version keeps
  working until the update finishes.
- **Fix** appears when files are missing or damaged, and downloads what is needed.
- **Convert** appears on models that must be converted for your hardware after the download.
  The card's **Conversion** area says whether the model still needs downloading, is ready to
  convert, or is **Converted and ready.** The button reads **Retry Conversion** after a failure,
  **Convert again** when the converted files are damaged (a warning explains, and **Details**
  shows the reason), and **Converted** when done. A **needs ≥ n GB** badge warns when the model
  needs more memory than this computer has.

### Delete

**Delete** removes the model after you confirm. What it removes depends on where the model
came from, and the confirmation says which:

- A model SceneWorks downloaded or copied in: **Delete model?** moves its files to your
  computer's trash.
- A model from a linked library: **Remove from SceneWorks?** forgets SceneWorks' record of it.
  Your file is never moved or deleted, and you can add it again by rescanning the library.
- A built-in model: its catalog entry stays; only its downloaded files go.

The confirmation also names any [presets](help:how-presets-work) that use the model; those presets keep a broken
reference until you change them. Models that cannot be removed show **Protected**. Deleting a
single tier asks **Delete tier?** and removes only that tier. A tier skips the trash: its files
are deleted permanently.

If files cannot be moved to the trash, SceneWorks asks before it deletes them permanently.

### Local copy

When **Keep a working copy of models from external libraries** is on in
[Settings](help:settings#settings), SceneWorks keeps copies of models from an external
library in its own storage, so they keep working when that library is disconnected. A card
that can have one shows a **Local copy** area:

- **Keep locally** stops SceneWorks from removing the copy to save space;
  **Allow automatic removal** undoes it.
- **Remove local copy** deletes only that copy, after you confirm. The model stays installed in
  its library.
- **Check again** appears while a copy is being made or removed, to re-read its state.

## When a page needs a model

A studio or library page that has [no installed model](help:models-and-downloads#when-a-studio-has-no-model) for its job shows a card in place of its
controls. It names what is missing, for example **No supported model installed** or
**Required model not installed**, and lists the models that would work:

- **Download** starts that model's download on the spot. The card then shows its progress,
  with **Cancel**, and the page opens by itself once the download finishes.
- **Browse all models** opens this page to choose another model.

While SceneWorks is still checking what is installed, the card says **Initializing models…**
instead.

Sometimes only one option on a page needs a model, and the rest of the page still works. Then
SceneWorks keeps the page and shows a short notice beside that option instead, for example
"Pose ControlNet training needs a model that isn't installed yet." This happens in Training
Studio job settings, Dataset Catalogs, and the places that describe images or refine a prompt
with a utility model, such as describing a data set's images. The notice lists each missing model with its download size and a **Download** button,
which turns into the download's progress. **Open the Model Manager**, when shown, opens this
page.

## Add a model

On **Image Models** and **Video Models**, and at the top of the Simple **Model Manager**, the
**Add a model** panel brings in a [checkpoint you already have](help:models-and-downloads#bringing-your-own-models). **Add a model** opens it and
**Hide options** closes it. First choose how SceneWorks should hold the checkpoint:

- **Use existing model library** points SceneWorks at a folder you already keep checkpoints
  in. Nothing is copied or moved.
- **Add to SceneWorks** brings a checkpoint in and stores a copy that SceneWorks owns.

### Use existing model library

1. Enter a **Library folder**, or choose it with **Choose folder** in the desktop app.
2. Optionally give it a **Name**, then choose **Add library**. SceneWorks scans the folder.
3. The scan lists each checkpoint with its format, size, family and what it can do. Choose
   **Use this checkpoint** to add one. For a file SceneWorks has read only the header of, choose
   **Validate and use**; SceneWorks reads the whole file to check it first.

Your linked libraries are listed with these buttons:

- **Rescan library** looks for new, changed or removed checkpoints.
- **Relink library** tells SceneWorks where the folder is now, after you moved it.
- **Rename** changes the library's name: type a **New name** and choose **Save name**, or
  **Cancel rename**.
- **Remove library** forgets the library and its checkpoint records after you confirm. The
  folder and its files are never touched.

A library can be added or relinked only from SceneWorks running on the same computer.

### Add to SceneWorks

1. Choose where the checkpoint comes from: **Upload** (a file on this device), **Local copy**
   (a file or folder already on this computer, read but not changed), **URL**,
   **Hugging Face** or **Civitai**.
2. Fill in what that source needs: **Model File** with **Choose**, a **Source path** (with
   **Choose source folder** in the desktop app), a **Source URL**, a **Hugging Face repo** in the
   form owner/name with an optional **Revision**, or a **Civitai URL** with optional
   **Model version id** and **File id**. For a URL or Civitai download, **Expected SHA-256** lets
   SceneWorks check the file it receives.
3. Set **Type** to **Image** or **Video**, and **Family** to the model family, or leave
   **Auto-detect**.
4. Optionally give it a **Name**, then choose **Queue Import**.

A [gated](help:license-acknowledgment#two-kinds-of-model-ask-for-it) Hugging Face or paid download needs a stored token. The panel says whether one is
stored and offers **Add token in Settings** when it is not.

If the import is refused, the panel explains the problem in plain words, and **Try again**
sends the same import again after you fix it.

### Fine-tunes and compatibility

Some checkpoints have the same file shape as their base model, so only you can say what they
were trained for:

- A **MiniMax-H3** video fine-tune: choose **Family** minimax-h3, then set
  **Compatible base model** and **MiniMax-H3 partition**: **fl2va — first/last frame**,
  **ref2va — reference images**, or **hybrid — base or references**. fl2va and hybrid need the
  minimax_h3 base; ref2va needs minimax_h3_ref.
- A **MOSS-Image** file: choose the MOSS-Image family, then set **MOSS-Image version** to Base
  or SFT. SFT adds sampler, scheduler and fast-step choices that Base does not have. Auto-detect
  adds a MOSS-Image file as Base.

The same choices appear beside a checkpoint found in a linked library.

### Repair an imported model

When an imported model's **Repair steps** offer to re-import it, the panel opens in repair
mode and says which model it is repairing. Choose the file again and choose
**Repair selected model**. The model keeps its ID, and the old files stay in place until the
new ones are checked. **Cancel repair** returns to a normal import.

### Imports in progress

Imports that are running appear under **Imports in progress**, with progress and **Cancel**,
whether or not the panel is open. When an import finishes and SceneWorks finds you already had
the same checkpoint, a note says so.

## Linked libraries

A model that comes from a linked library stays in your own folder. If that folder moves, its
drive is not attached, or the file changes, the card says what is wrong and offers one button
to fix it:

- **Needs relink** with **Relink library**: the folder was moved or renamed, or its drive is
  not attached. Point SceneWorks at where it is now.
- **Needs rescan** with **Rescan checkpoint**: the file was renamed, moved or replaced inside
  the library.

Nothing was lost, so use the button rather than downloading the model again.

## Model library location

Models you download are stored in the model library, a Hugging Face cache folder. In the desktop
app, **Model library (Hugging Face cache)** in [Settings](help:settings#settings) shows where it
is. **Change…** points SceneWorks at another folder, for example a cache you moved to a larger
drive, and **Reveal in Finder** (**Reveal in Explorer** on Windows) opens it. Choose the folder
that contains `hub`. If the `HF_HOME` environment variable is set, it decides the location and
**Change…** is turned off.

SceneWorks checks the folder before it switches: if models are already installed, the new
folder must hold every one of them. The change applies after a restart. The
**Model library updated** dialog then offers **Restart now**, or **Later** to keep working.
While a job is running, **Restart now** stays off and the dialog says why: restarting would
stop the job. When SceneWorks cannot restart the server itself, the dialog asks you to restart
it. Until the restart, models stored in the new folder stay unavailable. Nothing is moved,
copied or downloaded, and a generation you started from the missing-library prompt is not
queued, so submit it again after the restart.

### When a model's library is missing

If you start a job with a model whose library cannot be reached, SceneWorks stops and asks
what to do. The dialog shows the **Expected location**:

- **Connect drive and retry** tries again. SceneWorks also checks every few seconds, so
  plugging the drive back in is usually enough.
- **Choose a different library location** picks the folder where your models are now.
- **Use the library at this location** appears when a different library is at the configured
  location, for example after the drive was replaced.
- **Cancel** abandons the job you started.

If the chosen library lacks some models SceneWorks recorded, it asks
**Use this library and re-download n models?** and lists them under
**Will need re-downloading**. **Use this library** switches to it and marks those models as not
installed so you can download them again; **Back** returns. Nothing is deleted. On a shared
server, change the library on the computer that runs SceneWorks.

## LoRAs

The **LoRAs** tab lists [add-on adapters](help:loras). **Built-In LoRAs** are the ones that ship with
SceneWorks. **User LoRAs** are the ones you added, grouped by model family, with
**Other / compatible** for LoRAs that list no family. Each row shows the LoRA's scope, family and
state (**installed**, **not installed**, **unavailable** or **pending**), and its trigger keywords
and notes.

Each row can have:

- **Download** or **Update**, when the LoRA needs one.
- **Edit**, to change its **Trigger keywords** and **Notes**, then **Save** or **Cancel**.
  For a LoRA whose family SceneWorks could not work out, the button reads **Choose family**
  and the form asks you to pick one.
- **Promote to global**, on a project LoRA, makes it available in every workspace after you
  confirm. The LoRA must be installed first.
- **Delete**, after you confirm. The confirmation names presets that use it. **Protected**
  LoRAs cannot be deleted.

When you have none, the list says **No user LoRAs yet — import one above.**

### Import LoRA

**Import LoRA** adds your own LoRA. Choose a source with **URL** or **Upload**, then set:

- **Scope**: **Global** for every workspace, or **Project** for the open workspace only.
- **Family**, or **Auto-detect**. SceneWorks reports the family it detected.
- **Base model**, which appears for some families. It is required for LTX adapters, so LTX-2.3
  and LTX-2.5 adapters stay on the right base.
- **LoRA File** with **Choose** for an upload, or **Source URL** for a download. A Wan A14B LoRA
  also asks for a second file, **Low-noise expert (Wan A14B MoE)**.
- **Name**, optional.
- **Trigger keywords**, the words that activate the LoRA. Press Enter or type a comma after each.
- **Notes**, for how to use it: keyword combinations, a good weight, other tips.

Choose **Queue Import** to start. Progress appears under **LoRA imports in progress**.

## RefMods

A RefMod is a [reference modifier](help:refmods) for MiniMax-H3 image and video models; see
[Training Studio](help:training-studio) to make your own. **Create one in Training Studio** opens
it.

### Import RefMods

**Import RefMods** adds RefMods made elsewhere:

1. Choose where they come from: **Files**, **Path**, **Hugging Face** or **URL**.
2. Set **Import into** to **Global library (every project)** or **This project only**.
3. For **Files**, choose **Choose files…** and pick the .safetensors files, with their .json
   sidecars. Your originals are copied, never changed. For **Path**, type a file or folder on
   this computer and choose **Import from path**; it must be inside the RefMod data folder or a
   configured models folder. For **Hugging Face**, enter the **Repository**, **Revision** and
   **Files, one per line**. For **URL**, enter the **File URL**.
4. For a download, choose **Download and import**. Files that carry a model's weights may first
   need [that model's license accepted](help:license-acknowledgment#accepting-a-license), the same way as on a model card.

Running imports appear under **RefMod imports in progress**.

### Saved RefMods

**Saved RefMods** lists your RefMods with what each changes. Badges mark **Imported** RefMods
and **This project** ones, and warn when a file is missing.

- **Use in Video Studio** and **Use in Image Studio** open a studio with the RefMod added.
- **Relink…** appears when the RefMod's file is missing; pick the file again.
- **More** holds **Details** (the file's metadata), **Reuse recipe** (open Training Studio with
  the settings that made it), **Rename**, **Export**, **Export without provenance**,
  **Export .json sidecar** and **Delete**.

## Simple UI

In the Simple UI, this page is called **Model Manager** in the sidebar. It is a shorter list
for getting models onto your computer without the detail of the Advanced page.

The **Add a model** panel at the top is the same panel as on the Advanced page; see
[Add a model](#add-a-model).

### Image, Video and Utility tabs

The tabs are **Image**, **Video**, **Utility** and **LoRAs**. Audio and vector models are listed
under **Utility**.

- Each row shows the model name, its download size and the [memory it needs](help:memory-admission), for example
  **needs 24 GB** or **from 12 GB**. An imported model also shows how many of its parts are
  ready.
- **Download** fetches the model's [default tier](help:quant-tiers#downloading-tiers) and reads **Downloading…** while the job runs.
- If the model's [license has not been accepted](help:license-acknowledgment#what-happens-without-it), Simple says so and opens the Advanced
  **Models** page, where you can read and accept it.
- A model with license terms shows its license name, a link and the restrictions under the row.
- A row for a model you already have shows **Manage**, which opens the Advanced **Models** page
  for tiers, conversion, repair and deleting.

A line at the bottom states how much memory your computer reports.

### LoRAs tab

**LoRAs** lists the catalog's [LoRAs](help:loras) with their size and base model, with **Download** or
**Manage** like the model rows.

Simple has no search, family filter, quant tier picker, LoRA import or RefMods. Use the
Advanced UI for those.
