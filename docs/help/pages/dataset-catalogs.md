---
id: dataset-catalogs
title: Dataset Catalogs
kind: page
summary: Index and analyze large image or video collections outside any workspace, curate them, and turn the best records into training datasets.
keywords: [dataset catalog, catalog, parquet, local images, local videos, curation, analysis, shots, training dataset]
related: [data-sets, training-studio, models, workspaces]
appliesTo:
  - advanced:DatasetCatalogs
order: 120
---

A **catalog** is an index of a large collection of images or video that stays where it is.
Catalogs live outside your workspaces, so you can build one without choosing a workspace
first. Use this page to scan or analyze a collection, filter it down to the records you
want, and then copy those records into a workspace as a training dataset. For small
datasets you caption and edit by hand, use [Data Sets](help:data-sets) instead.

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
grid of thumbnails with **Load next page** at the end. Choose a thumbnail to open **Inspect
record** beside the grid.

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
filters to the standard training-photo setup. To keep a set of filters, type a name under
**Save current view**, choose **Save view**, and reopen it later from **Saved views**.

In **Inspect record**, **Include** forces a record into your results. To remove a record,
type a **Rejection reason** and choose **Exclude**. **Clear override** returns the record to
the automatic decision.

### Filters for local catalogs

Local image and video catalogs filter by **Review decision** (**All decisions**, **Kept**,
**Rejected**, **Undecided**) and **Availability** (**All files**, **Available**,
**Missing**, **Unreadable**). Local video catalogs add **Shot quality**.

Review decisions are saved in the catalog, not in your source files. In the inspector, the
buttons **Keep**, **Reject** and **Clear decision** set the decision for one record. Tick
**Select** on thumbnails (up to 100) and use **Keep selected**, **Reject selected** and
**Clear decision selected** to decide many at once; **Undo last bulk decision** reverts
the most recent bulk change. With a thumbnail focused, the keys K, R and U keep, reject and
clear.

### Video shots

In a local video catalog each record is a shot, shown with its start and end time. For a
shot you can edit its bounds in the inspector with **Apply trim**, **Split at playhead**
and **Add as new shot**, and caption it. **Check shot quality** measures the shots, and
the findings appear in the inspector; **Show similar takes** filters to shots from the same
group of retakes.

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
  images**, pick a workspace and a dataset name, then **Create training dataset**.
- **Local video catalogs** use **Build a video training dataset**, ending with **Create
  video training dataset**.

If a copy is interrupted, the same section offers a retry button, for example **Retry
dataset copy**.

## Source configuration

**Source configuration** lists the source **Kind**, its **Paths** and its **Options**. It is
read-only.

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
- **Analysis GPU** takes `auto` to let the scheduler choose, or a worker GPU id. **Run
  analysis** starts the job. It fetches images, applies the structured filters, and sends
  only the survivors to the other analyzers you enabled.
- **Recorded analyzer versions** lists the version each analyzer last recorded.

## Storage

**Storage** shows the size of the **Database**, **Manifest** and **Artifacts**, and the
**Total**.

## Catalog lifecycle

- **Detach** removes the catalog from SceneWorks and keeps every file. Use it before moving
  a catalog folder, then attach the new location.
- **Delete on disk** permanently deletes the catalog database, manifest and generated files
  after you confirm. Your source images are not part of the catalog and are not deleted.
