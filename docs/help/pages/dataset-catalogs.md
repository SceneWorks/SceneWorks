---
id: dataset-catalogs
title: Dataset Catalogs
kind: page
summary: Index and analyze large image or video collections outside any workspace, curate them, and turn the best records into training datasets.
keywords: [dataset catalog, catalog, parquet, local images, local videos, curation, analysis, shots, training dataset]
related: [data-sets, training-studio, models, workspaces]
appliesTo:
  - advanced:DatasetCatalogs
  - advanced:DatasetCatalogs/inspector=shot#video-shots
  - advanced:DatasetCatalogs/inspector=record#inspect-record
  - advanced:DatasetCatalogs/panel=curation#catalog-curation
order: 120
---

A **catalog** is an [index of a large collection](help:datasets-and-captions#dataset-catalogs) of images or video that stays where it is.
Catalogs live [outside your workspaces](help:workspaces#what-is-shared-across-workspaces), so you can build one without choosing a workspace
first. Use this page to scan or analyze a collection, filter it down to the records you
want, and then copy those records into a workspace as a training dataset. For small
datasets you caption and edit by hand, use [Data Sets](help:data-sets) instead.

The usual workflow:

1. Under **New catalog**, name the catalog, choose an empty **Catalog folder** and point
   **Source folder** at your collection, then **Create catalog**.
2. Wait for **Processing** to finish scanning (and, for Parquet catalogs, choose **Run
   analysis**).
3. Choose **Browse catalog**, filter the records, and keep or reject them.
4. Copy the records you want into a workspace as a training dataset, then caption and train it
   in [Data Sets](help:data-sets) and [Training Studio](help:training-studio).

## Create or attach a catalog

The top panel, headed **Create or attach a catalog**, has two forms. **Refresh** reloads the
list of catalogs.

**New catalog** makes a catalog:

- **Name** names the catalog.
- **Catalog folder** is the absolute path of an empty folder where SceneWorks keeps the
  catalog database and generated files. In the desktop app, the folder button next to the
  field opens a folder picker.
- **Source type** is **Parquet dataset folder**, **Local images (read-only)** or **Local
  videos (read-only)**. Local folders include their subfolders. Images support JPEG, PNG
  and WebP; videos support MP4, MOV and WebM. Source files are never changed.
- **Source folder** is the absolute path of the collection to index. It is optional for a
  Parquet catalog and required for the two local types. Choose it away from the catalog
  folder; the two may not overlap.

Choose **Create catalog** to finish.

**Existing catalog** takes a catalog folder SceneWorks already made, for example on another
drive. Enter its **Catalog folder** and choose **Attach catalog**. Nothing is moved or
copied.

## Catalogs list

The **Catalogs** list on the left shows each catalog with its path, its state, the record
count, how many are analyzed (or scanned, for local sources), and its size on disk. The
state is **Idle**, **Running**, **Paused**, **Complete**, **Needs attention**, or
**Unavailable** when the catalog folder is no longer where it was attached. Choose a
catalog to open it on the right.

While the list is empty it shows **No catalogs attached**: create or attach one above. Until
you choose a catalog, the right side shows **Select a catalog**.

## Processing

The **Processing** section shows progress for the selected catalog: counts of
**Candidates**, **Processed**, **Accepted**, **Rejected** and **Errors**, and the time of the
last update. The buttons at the top right of the catalog depend on its state:

- **Pause** stops a running job after its current batch. It reads **Pause requested** until
  the processor stops.
- **Resume** continues a paused job. It reads **Resume requested** until a processor picks
  it up.
- **Restart** retries a job that **Needs attention**.
- **Rescan source folder** runs a finished local catalog again, to pick up files you added.

If the catalog is unavailable, these buttons are disabled; detach it and attach its new
folder (see **Catalog lifecycle** below).

## Catalog curation

**Curate records** is collapsed until you choose **Browse catalog**. It then becomes
**Catalog curation**, with a count of matches and a **Close** button. Records appear as a
grid of thumbnails with **Load next page** at the end; **No records match this view.** means
the filters exclude everything. Choose a thumbnail to open [Inspect record](#inspect-record)
beside the grid. Counts above the grid show how the matching records split by each field.

### Filters for Parquet catalogs

- **Caption or generated tag** searches captions and tags.
- **Medium** (photograph, illustration or render), **People**, **Faces**, **Crop** and
  **Availability** are drop-downs. **Any** leaves a filter off.
- **Pose coverage**, **Subject size**, **Min confidence**, **Min width**, **Max width**,
  **Min height**, **Max height** and **Sample seed** are number fields. The seed makes a
  random sample repeatable.
- **Full body visible**, **Qualified single full body** and **Deduplicate content and
  perceptual matches** are check boxes.

Choose **Apply filters** to run the search. **Photo + one qualified full body** resets the
filters to the standard training-photo setup.

### Filters for local catalogs

Local image and video catalogs filter by **Review decision** (**All decisions**, **Kept**,
**Rejected**, **Undecided**) and **Availability** (**All files**, **Available**,
**Missing**, **Unreadable**). A change applies at once. Local video catalogs add **Shot
quality** (see [Video shots](#video-shots)).

Review decisions are saved in the catalog, not in your source files. Tick **Select** on
thumbnails (up to 100) and use **Keep selected**, **Reject selected** and **Clear decision
selected** to decide many at once; **Undo last bulk decision** reverts the most recent bulk
change. With a thumbnail focused, the keys K, R and U keep, reject and clear.

### Saved views

Every kind of catalog can save its filters. Type a name under **Save current view** and
choose **Save view**. Reopen it later from the **Saved views** list, which shows how many you
have saved.

### Inspect record

**Inspect record** shows the selected record and its caption; **Close** hides it.

- In a Parquet catalog it also shows the analysis data. **Include** forces the record into
  your results. To remove it, type a **Rejection reason** and choose **Exclude**. **Clear
  override** returns the record to the automatic decision.
- In a local catalog, **Keep**, **Reject** and **Clear decision** set the review decision for
  this one record.

### Video shots

In a local video catalog each record is a shot, shown with its start and end time. The
inspector adds a shot editor, the shot's quality findings and its caption:

- The player plays only the shot; tick **Browse the full source** to move through the whole
  video.
- **Start frame** and **End frame (exclusive)** set the bounds; **Use playhead for start** and
  **Use playhead for end** take the current playhead position. **Apply trim** changes this
  shot's bounds, **Split at playhead** cuts it in two, and **Add as new shot** keeps this shot
  and adds the bounds as another one. Source videos are never changed.
- **Check shot quality** measures every shot for problems such as black or frozen frames,
  letterboxing, low motion, compression blocking, overlaid text and silence. **Cancel check**
  stops it. The **Shot quality** filter shows only shots with one finding, or shots in a state
  such as **Not checked**. The inspector lists the shot's findings and **Measurements**. **Show
  similar takes** filters to shots from the same group of retakes, and **Clear similar takes
  filter** removes that filter.
- **Clip caption** holds the shot's [caption](help:datasets-and-captions#captions); **Save caption** keeps your edit. **Generate
  motion description** writes one with a vision model (**Retry motion description** after a
  failure), and **Use generated caption** copies the result into the caption.

## Create a training dataset

When you have the records you want, copy them into a workspace. SceneWorks copies the
verified image bytes and their provenance into the workspace, so the dataset no longer
depends on the catalog.

- **Parquet catalogs** use **Create training dataset from results**. Pick the **Project**
  (workspace) and **Dataset name**, set the **Result count** (1 to 500), the **Sampling
  seed** and the **Deduplication policy** (**Content + perceptual matches** or **No
  deduplication**), and choose whether to append generated captions and tags. Then choose
  **Create training dataset**.
- **Local image catalogs** use **Build a dataset from kept images**. Choose **Preview kept
  images** to list the kept images and any that will be left out (**Source missing**,
  **Source changed since review**, **Duplicate image** and so on); **Refresh preview** checks
  again. When the preview lists omissions, tick **Copy the available images and leave out the
  listed omissions**; **Create training dataset** stays disabled until you do. Pick a
  **Workspace** and a **Dataset name**, then **Create training dataset**.
- **Local video catalogs** use **Build a video training dataset**. Choose a **Target**
  (**LTX‑2.5 video LoRA (source audio required)** or **MP4 and captions (audio optional)**),
  the clip **Width**, **Height**, **Frames** and **FPS**, an optional **Clips per source** limit,
  and whether to **Trim longer clips at the end**. **Preview kept clips** lists the clips and
  any omissions; tick **Build without the listed omissions** or **Include clips without
  captions** when asked. Pick the **Video dataset workspace** and **Video dataset name**, then
  **Create video training dataset**. **Cancel preview** and **Cancel encoding** stop a running
  step. When it is done, **Download MP4 and TXT** exports the clips and captions.

If a copy is interrupted, the same section offers a retry button, **Retry dataset copy** or
**Retry video dataset build**. Retrying recovers the earlier result instead of copying twice.
**Choose another workspace** (images) or **Start a new preview** (video) starts over instead.

## Source configuration

**Source configuration** lists the source **Kind**, its **Paths** and its **Options**. It is
read-only. A catalog made without a source folder says **No source has been configured yet.**

## Analyzer configuration

This section appears for Parquet catalogs only.

- Three check boxes choose the analyzers: **Structured person, face, and pose analysis**,
  **Vision classification and tags** and **Semantic embeddings**. The last two need the first
  one turned on. If the models structured analysis needs are not installed, a notice offers
  to download them or open [Models](help:models).
- The threshold fields **Person confidence**, **Face confidence**, **Pose keypoint
  confidence**, **Prominent frame fraction**, **Frame edge margin** and **Minimum pose
  coverage** set how strict the filters are.
- **Save analyzer settings** stores them for the next run. It does not start processing.
- **Analysis GPU** takes `auto` to let the scheduler choose, `mlx`, or a worker GPU id such
  as `gpu-0`. **Run
  analysis** starts the job. It fetches images, applies the structured filters, and sends
  only the survivors to the other analyzers you enabled.
- **Recorded analyzer versions** lists the version each analyzer last recorded, or **No
  analyzers have recorded a version yet.** before the first analysis.

## Storage

**Storage** shows the size of the **Database**, **Manifest** and **Artifacts**, and the
**Total**.

## Catalog lifecycle

- **Detach** removes the catalog from SceneWorks and keeps every file. Use it before moving
  a catalog folder, then attach the new location.
- **Delete on disk** permanently deletes the catalog database, manifest and generated files
  after you confirm. Your source images are not part of the catalog and are not deleted.
