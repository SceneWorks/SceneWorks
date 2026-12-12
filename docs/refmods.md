# MiniMax-H3 RefMods

A **RefMod** is a saved MiniMax-H3 reference: SceneWorks runs your stills, videos,
GIFs, training datasets or project folders through the H3 VAE once, stores the
result as a small latent file, and reuses that file as reference conditioning on later
MiniMax-H3 renders. You build RefMods in **Training Studio → RefMod**, keep them on the
**Models** page beside your LoRAs, and select them in the **RefMods** settings tab of
**Video Studio** or **Image Studio**.

This guide covers what a RefMod is, every creation setting, how to choose between
the three extraction methods, batch creation, importing and exporting files, the
Video Studio controls, and what to do when a render is refused. The format and
algorithms follow the upstream ComfyUI node pack
[ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod), so files
move between SceneWorks and ComfyUI in both directions.

## RefMods and LoRAs

| | RefMod | LoRA |
| --- | --- | --- |
| What it stores | One H3 video-VAE latent (`[1, 24, T, H, W]`, 16 px per latent cell) plus a `refmod_meta` JSON header | Low-rank weight deltas for the DiT |
| How it is made | One VAE encode of your references (seconds to minutes, no training run) | A training run |
| How it acts | Extra reference rows the DiT attends to at every step; never denoised | Changes the model's weights |
| Size | Usually under 2 MB (32 MiB bound) | Tens to hundreds of MB |
| Catalog | Its own RefMod library | The LoRA library |
| Cost per render | Its tokens join the packed sequence (see [Tokens, capacity and refusals](#tokens-capacity-and-refusals)) | Little extra compute |

A RefMod is **latent-only**: it never goes through the Qwen3-VL vision tower and never
appears as a `<Picture>` item in the prompt. A RefMod can be a render's only reference.
You can combine RefMods with native references and LoRAs, including the H3 Turbo LoRA.
RefMods never appear in the LoRA picker, and LoRAs never appear in the RefMod picker.

### Which models accept RefMods

MiniMax-H3 video models, including imported fine-tunes, accept up to **8 RefMods per request**
(`limits.maxRefMods`). These do not count toward the 12-file native reference limit.
**MiniMax-H3-Image** (`minimax_h3_image`) accepts the same files for still images,
within its 16 reference slots: see [Using RefMods in Image
Studio](#using-refmods-in-image-studio). The rest of this section is about video.
Each video entry keeps its own checkpoint, and a request never moves to the other one.

| Entry | Checkpoint | Modes that take RefMods | Native references |
| --- | --- | --- | --- |
| **MiniMax-H3** (`minimax_h3`) | base | text to video, image to video, first/last frame, extend clip | refused — use MiniMax-H3 References, or send the identity as a RefMod |
| **MiniMax-H3 References** (`minimax_h3_ref`) | reference | reference to video (alone, beside native references, beside optional first/last keyframes, or with no reference at all), extend clip | images, clips and audio |
| **Imported FL2VA fine-tune** | imported base | text to video, image to video, first/last frame | none |
| **Imported Ref2VA fine-tune** | imported reference | reference to video with one or more contributing references | images, clips and audio |
| **Imported hybrid fine-tune** | imported base or reference, selected by mode | FL2VA and Ref2VA modes above | follows the selected mode |

On an imported Ref2VA checkpoint, a contributing RefMod can supply the visual reference by itself
or accompany an audio reference. MiniMax-H3-Image also combines RefMods with compatible LoRA and
LoKr adapters.

- **Text only.** On MiniMax-H3 References, Reference to Video with no reference, or
  with only zero-strength RefMods, is a plain text render on the reference checkpoint.
  Use it as the "without" side of a comparison.
- **Keyframes.** On MiniMax-H3, first/last-frame renders take RefMods. On MiniMax-H3
  References, first and last keyframes are optional beside references.
- **Continuation.** **Extend clip** continues a source clip on either entry. The last
  *motion anchor frames* of the clip (1, or 5, 22, 39, … — default 22) and their
  soundtrack guide the start of the new clip. **Trim overlap** (on by default) drops
  that overlap from the output, video and audio together. You can pin an end frame;
  a start frame is refused. RefMods ride along.
- **Audio pairing.** On MiniMax-H3 References, an audio reference needs a visual
  partner: an image, a clip, or a *contributing* RefMod (strength above 0, on the
  active side of its axis, with retention above 0). Audio alone, or audio beside only
  zero-strength RefMods, is refused. MiniMax-H3 (base) refuses every native
  reference, audio included.
- **LoRAs and Turbo.** LoRAs, including the MiniMax-H3 Turbo LoRAs, apply as usual
  beside RefMods.
- **Imported trained checkpoints.** A trained base-task checkpoint takes no RefMods
  and no clip continuation. A reference-task checkpoint serves Reference to Video
  only, needs at least one contributing reference (an image, a clip, or a RefMod
  above strength 0), and takes no keyframes or continuation.

Every other model refuses a request that carries RefMods. The refusal names the model
and lists the MiniMax-H3 entries that take them.

## Creating a RefMod

Open **Training Studio**, choose **RefMod**, then choose **One RefMod** or **Batch from
datasets** ([Batch creation and recovery](#batch-creation-and-recovery)). Add sources,
name the RefMod, check the **Plan**, then **Create RefMod**. The settings sit in tabs
under the form: **Preset**, **Method & size**, **Video frames**, **Mask** and
**Loading**. Each tab shows what is set, and a dot marks one that differs from the
selected preset. Creation is an ordinary
`ref_mod_create` job in the Queue. Its card shows "Extracting the RefMod: step N of
M", where the steps are the VAE encoder clips across the plan plus any refinement
steps. When it completes, the form says the RefMod is ready, with **Use in Video Studio**
and **Use in Image Studio**. It is also on the **Models** page under **RefMods**, and in
both studios' pickers.

### Which model you need

Every way of creating a RefMod (one or a batch; encode, pooled or refined; stills or
video) needs one of these models, not both:

| Installed model | What creation loads | Download if it is missing |
| --- | --- | --- |
| **MiniMax-H3** or **MiniMax-H3 References** | the encoder of the H3 video VAE | about 10.4 GB |
| **MiniMax-H3-Image** | the encoder of the H3 image VAE | about 2.3 GB |

The two encoders are the same weights, byte for byte, so the RefMod is the same
whichever model made it: the same latent, the same recorded VAE and the same file
format. You can create RefMods with only MiniMax-H3-Image installed and use them in
MiniMax-H3 later.

SceneWorks uses the video VAE when both are installed. When neither is, the form says
so, and the job downloads the video VAE before it encodes. To download the smaller
one, install MiniMax-H3-Image in the Model Manager first; its license must be accepted
there before any job can use it. The form says so when that model supplies the encoder
and its license is not accepted. A model counts as installed only when every file of its
VAE is there, so an interrupted download of one does not hide the other. A queued job,
and any retry of it, keeps the model it was queued with.

### Sources and their order

Sources are encoded in the order listed. The buttons on each row move it earlier or
later, or remove it. The row also shows what the engine plans for that source. Order matters: with several sources, encode mode fits every source onto the first
source's canvas, and training mode takes its pool grid from the first source's aspect.
The latents are then stacked along time in source order.

- **Add images or GIFs** and **Add videos** pick from the project library. A GIF is a still
  (its first frame) unless **GIFs → Every frame (a video)** is set under Loading.
- **Add dataset** opens the dataset's images. Click the ones to use, or **Select all**.
  They are used in the dataset's item order. **Choose images** on the row opens them
  again to add or remove some. With every image selected the RefMod uses the whole
  dataset, including images you add to it before the RefMod is made. With some selected
  it uses exactly those; if one is deleted from the dataset first, the RefMod is refused
  until you choose again.
- **Add folder** adds the top-level media files of a folder under `assets/` or
  `training/datasets/`. Images come first, then videos, each sorted by name. This
  matches upstream's folder loader. A file that cannot be read is skipped. The row says
  how many files are used; open it for each file's plan or reason.

A request takes up to 256 sources.

### Loading caps

The **Loading** tab bounds what is decoded:

| Setting | Default | Range | Effect |
| --- | --- | --- | --- |
| Folder max items | 32 | 1–256 | Most media files taken from one folder |
| Max frames per video | 240 | 2–4800 | Frames decoded per video, sampled evenly |
| Max edge | 1024 | 256–4096, step 64 | Longest edge after the load-time downscale of videos, folder files and GIFs read with every frame. A library or dataset GIF read as a still (first frame) is not capped here |
| GIFs | First frame | first frame / every frame | Whether a GIF is a still or a video |

An empty field is unset, and the server applies its default.

### Subject masks

A mask keeps the subject sharp and blurs the rest of the latent. White keeps and
black blurs.

- **No mask.**
- **One mask for every source.** One image applied to each source.
- **One mask per source (in order).** One image per readable source. Not offered in
  batch mode.
- **Each dataset item's subject mask.** Uses the masks drawn in the dataset editor.
  A source without one (a library asset, a folder file, or a dataset item with no
  mask) is extracted unmasked, and the preview names each one.

**Background retention** (0–1, default 0) sets how much of the unmasked area
survives. At 0 that area is fully blurred; at 1 the mask has no effect. A masked
RefMod carries an automatic `masked (bg_retention=…)` tag.

### Method: encode, pooled or refined

| Method | Recipe | What is stored |
| --- | --- | --- |
| **Encode** | `mode: encode` | The full-resolution normalized encode, unchanged |
| **Pooled** | `mode: training`, refinement steps 0 | Each source average-pooled to a small grid |
| **Refined** | `mode: training`, refinement steps > 0 | The pooled grid, then optimized (Adam) so that upsampling it matches the full encode |

See [Choosing a method](#choosing-a-method-extraction-tradeoffs) for the tradeoffs.
Switching to pooled or refined resets the canvas to **First source's size**, because a
fixed canvas applies to encode mode only.

### Short edge, canvas and fit

- **Short edge (px)** (256–2048, step 64; identity default 1024). The target short
  edge in both modes. A source's resize target only ever shrinks it to this edge, and
  sides round to multiples of 32. The 320 px floor (the VAE's minimum tile) then
  applies to that target: a target with a side under 320 px is upscaled so its short
  side reaches 320, so a short edge of 256 ends at 320. A shared canvas (below) can
  also upscale a source smaller than the canvas, because every source is fitted onto
  it.
- **Canvas** (encode mode only). **First source's size** fits every source onto the
  first source's resize target when there are several sources; a single source keeps
  its own size. **Fixed size** fits every source onto exactly *width × height* pixels
  (32–4096, multiples of 32). An example is the community guide's 1024 × 1024 stills.
- **Fit.** **Center crop** covers the canvas and crops the overflow (upstream);
  **Stretch** distorts the aspect to fill the canvas. Fit has no effect when no shared
  canvas applies (training mode, or one source with First source's size). The preview
  warns about that only for **Stretch**; Center crop, the default, is silent.

### Video frames

- **Latent frames per video** (1–16, default 16). In **encode** mode it is the number
  of *pixel* frames sampled evenly from a longer video. In **training** mode it is the
  most pooled *latent* frames kept per video. A still is always one latent frame.
- **Frame snap** trims a video's frame count before the VAE, keeping the first frames:
  - **Causal 4k+1** (upstream node default) keeps the first 4k+1 frames.
  - **None** (upstream CLI) keeps every frame; the VAE pads a partial clip.
  - **Clip 17k+5** (ComfyUI's core H3 reference node) keeps the first 17k+5 frames.
    It counts the frames left *after* sampling, and refuses a video with fewer than
    5 of them. In encode mode that count is at most *Latent frames per video*, so
    with Latent frames per video set to 2, 3 or 4 every video is refused; use 5 or
    more, or another snap.

The H3 VAE compresses time in 17-frame clips (about 5 latent frames per clip), so
many pixel frames become few latent frames. The preview shows the exact latent
frames for every source.

### Pool grid and refinement (training mode)

- **Pool height / Pool width** (2–64, even; default 16 × 16). The grid follows the
  first source's aspect, with the larger value on the long side. The preview reports
  any adjustment, for example "pooled grid 16x16 -> 16x10 to match source aspect
  1024x1536". A grid below 16 averages
  away facial detail; with concept **Identity** the preview warns and suggests encode
  mode or a grid of 32 × 32 or more.
- **Refinement steps** (0–2000; refined preset 500). Adam steps that fit the pooled
  grid to the full encode. 0 is pooled. Encode mode ignores refinement, and the
  preview warns if steps are set.
- **Refinement learning rate** (above 0, at most 1; default 0.02).

### Repetition

**Repetition** (1–10, default 1) tiles the whole stacked latent along time
(`a, b, a, b, …`) and multiplies its tokens by the same factor, before the token
budget is fitted. A repeated RefMod carries an `x{N} repeat` tag.

### Token budget and fitting

**Token budget** (0–65,536; identity default 8192; upstream default 5120) caps how
many tokens the RefMod injects. Any whole number is accepted. 0 means "no budget of
its own", and the 65,536-token bound every RefMod file is validated against still
applies.

A RefMod's tokens are `T × (H/2) × (W/2)` for a latent of T frames of H × W cells. A
1024 × 1024 still is a 64 × 64 latent, which is 1024 tokens. When the stack is over
budget:

1. **Near-duplicate removal.** Starting from frame 0, each frame is compared with the
   last frame kept. A frame whose relative mean difference is below the
   **Near-duplicate threshold** (0–1, default 0.02) is dropped. 0 keeps every frame.
2. **Even resampling.** If the stack is still over budget, frames are kept evenly
   spaced across it until it fits.

Fitting never changes H or W. If one latent frame alone exceeds the budget, that one
frame is kept and the preview warns. To get smaller frames, lower the short edge or
use a pooled grid.

### Concept, description and tags

**Concept** records what the RefMod represents, using upstream's six types:

| Concept | Upstream description |
| --- | --- |
| Generic | unspecified / mixed |
| Identity | a specific person/character — use mode="encode" for this |
| Pose / motion | a pose, dance, gesture, camera move |
| Clothing | an outfit / garment, decoupled from who's wearing it |
| Background | environment / set / location plate |
| Style | look/grade/animation style, not a concrete subject |

The concept and **Description** build the [prompt hint](#prompt-hints). **Tags**
(comma-separated, up to 32 tags of 64 characters each) are written after upstream's
automatic tags: the source tally (for example `3 img, 1 vid`), the repeat factor, and
the mask note. The description, tags and name never change the plan, so typing them
does not re-run the preview.

### Presets

**Creation preset** applies a full recipe and its load caps:

| Built-in preset | Method | Short edge | Token budget | Concept | Other |
| --- | --- | --- | --- | --- | --- |
| Identity (encode) | encode | 1024 | 8192 | identity | the community identity preset |
| Pooled (training, no refinement) | pooled | 1024 | 5120 | generic | upstream node defaults: pool 16 × 16, refinement 0 |
| Refined (training, 500 steps) | refined | 1024 | 5120 | generic | upstream node defaults: pool 16 × 16, refinement 500 at 0.02 |

Built-in presets are read-only. Enter a **Preset name** and choose **Save as new
preset** to keep the current recipe and load caps. **Update preset**, **Rename
preset** and **Delete preset** act on a saved preset. Saved presets live in
`<config>/manifests/user.refmod_presets.jsonc` and round-trip every option. **Reset
to identity preset** puts the recipe back without touching the name, description
or tags. **Reuse recipe**, in a saved RefMod's **More** menu on the **Models** page,
opens this form with the recipe and load caps it was made with.

### The preview

As you edit, SceneWorks plans the extraction from the sources' headers. Nothing is
encoded, and no model is loaded. **Plan**, beside the form, and each source's row show:

- the estimated tokens, latent frames and size, tokens per frame, and the budget that
  applies;
- each source's original size and frames, what is encoded from it (frames, center crop
  or stretch, final pixel size, the 320 px upscale) and its latent;
- excluded sources and skipped folder entries, each with its reason;
- warnings (grid adjustments, frame snap trims, budget fitting, unmasked sources);
- the tags that will be written.

**(upper bound)** marks an estimate that can only shrink, for either of two reasons:

- the stack exceeds the token budget, and the plan cannot know how many near-duplicate
  frames fitting drops until the latents exist; or
- a video's frame count was read from its container header, which the preview says
  in a note. The saved RefMod records the exact count.

**Create RefMod** stays disabled until the preview matches the current form.

## Choosing a method: extraction tradeoffs

| | Encode | Pooled | Refined |
| --- | --- | --- | --- |
| Identity fidelity | Highest: the actual encode, every cell | Lowest: averaged to a small grid | Between: the grid is optimized toward the full encode |
| Tokens per frame | High (a 1024² still is 1024 tokens) | Low (a 16 × 16 grid is 64 tokens) | Same as pooled |
| Creation time | One VAE encode | One VAE encode plus pooling | One VAE encode plus the refinement steps (500 by default) |
| Creation memory | VAE only | VAE only | VAE plus the optimizer over the full encode |
| Render cost | Highest per frame, so fewer frames fit a budget | Lowest | Lowest |
| Good for | Faces and specific characters (the identity preset) | Motion, style, background and loose concepts over many frames | The same, when pooled loses too much detail |

All three load only the encoder of the H3 VAE (see [Which model you
need](#which-model-you-need)). No DiT or text encoder is loaded, and no diffusion runs. SceneWorks has not published measured timings for these modes; the
times above follow from the work each mode does.

**Video and GIF sampling.** Encode samples *latent frames per video* pixel frames
evenly from each video. Training keeps every frame, encodes it, and pools time down
to at most *latent frames per video*. A GIF counts as a video only when **Every
frame** is chosen. Videos are first capped by **Max frames per video**, then trimmed
by the frame snap.

**Rules of thumb.** For a person, use the identity preset: encode, 1024 short edge,
8192 tokens, with varied stills; near-duplicates are dropped before frames are
resampled. For motion
or a look that spans many frames, use pooled or refined with a larger latent frames
value. If a RefMod is too expensive to render, lower the short edge or the token
budget, or switch to pooled.

## Batch creation and recovery

**Batch from datasets** makes one RefMod from each selected dataset (1–64), all with the
same details, settings tabs and library. Each RefMod is named after its dataset unless you type a name. Each dataset
can appear once; a repeated dataset is refused. A selected dataset uses every image;
**Choose images** on its row picks some of them. Per-source masks are not offered. The
plan of each dataset, or why it is refused, is on its row; remove every refused dataset
to enable **Create N RefMods**.

A batch is one `ref_mod_batch_create` job. Its card lists each item as Waiting,
Running (with progress), Created, Failed, Canceled or Interrupted, with
**Use in Video Studio** and **Use in Image Studio** on each created RefMod.

- **Per-item outcomes.** Each created RefMod is saved to the library as soon as it
  finishes. A failed item does not stop the others; an item whose extraction does not
  fit in memory is skipped with its reason while the others run. The job fails if no
  item succeeds. A worker process fault fails the whole batch even after some items
  succeeded; the RefMods it already created are kept, and a retry finishes the rest.
- **Cancel** keeps every RefMod already created. Items that had not finished read as
  Canceled.
- **Retry** replays the same batch with the same RefMod ids. An item whose earlier
  attempt succeeded is kept ("kept from an earlier attempt") when its fingerprint is
  unchanged and its file is still the one recorded. The fingerprint covers the source
  files, mask, load caps, recipe, VAE, backend and engine revision. Everything else
  is extracted again. A re-extracted file is staged beside the saved one and replaces
  it only once the library accepts it, so a failed retry leaves the earlier RefMod
  intact. The swap is refused while a render uses that RefMod.
- **Restart recovery.** If SceneWorks stops mid-batch, the unfinished items read as
  Interrupted, and a retry finishes them. Publishing a RefMod is atomic: a temporary
  file is written, flushed, validated and renamed, and only then is the catalog
  entry added. A canceled or failed item leaves no partial file. At startup,
  SceneWorks removes leftover temporary files and files that no catalog entry or job
  owns.
- **VAE reuse.** Consecutive items that need the same VAE and backend share one
  loaded VAE, so a batch normally pays the VAE load once. After an item fails, the VAE
  session is released and reopened for the next item, so a failure costs one more
  load.

A single `ref_mod_create` job can also be canceled and retried from its card or the
Queue. A retry of a finished creation or download import follows the same rule: the
saved file is replaced only once the library accepts the new one, and never while a
queued or running render uses it.

## Importing and exporting

Manage saved RefMods on the **Models** page, in the **RefMods** tab next to **LoRAs**.
The page's search and family filter cover them too. **Manage RefMods** in either studio
opens that tab. They live in their own catalog, separate from LoRAs:

- The **global library** (every project) is `<config>/manifests/user.refmods.jsonc`,
  with files under `<data>/refmods/<id>/`.
- A **project library** is `<project>/refmods/manifest.jsonc`, with files under
  `<project>/refmods/`.

**Save to** (when creating) and **Import into** (when importing) choose the
library. Both studios list the global library plus the active project's. A
project RefMod is badged **This project**, and an imported one **Imported**. API and
MCP list results carry `scope` (`global` / `project`) on every entry, and
`projectId` on project entries only.

A saved RefMod's other actions are in its **More** menu. They include **Details**, which reads the file and shows every
metadata field (name in the file, concept, description, prompt hint, mode, kind,
latent, tokens, tags, source, pool, refinement steps, format version, unknown keys,
recipe, import records and SceneWorks provenance), and **Rename** (up to 120
characters, unique within its library; exports carry the new name).

### Importing files

Use **Import RefMods** on the **Models** page's **RefMods** tab, or in the list that
**Add RefMod** opens in either studio. Choose where the files come from:

- **Files** uploads `.safetensors` files. A legacy `<stem>.json`
  sidecar is paired with the `<stem>.safetensors` in the same import; a sidecar with
  no matching file, a file over 32 MiB or a sidecar over 1 MiB is refused before
  upload.
- **Path** takes a file, or a folder whose top-level `.safetensors` files
  are imported in name order. The path must be inside the RefMod data folder or a
  configured models folder (otherwise `refmod_path_refused`). A `<stem>.json` sidecar
  next to a file is read automatically. A folder holding more than 64 `.safetensors`
  files is refused up front; import it in parts.
- **Hugging Face** takes `owner/repo`, an optional revision
  (default `main`), and the repo's RefMod files listed explicitly, one per line or
  separated by commas. Whole-repo downloads, globs and `..` are refused. Each file's
  `<stem>.json` sidecar is fetched automatically when the repo has one and it is at
  most 1 MiB; a larger sidecar is skipped.
- **URL** takes the URL of one `.safetensors` file; the
  `<stem>.json` beside it is tried too, and ignored if it is missing. Private and
  loopback hosts are refused.

One import request takes at most 64 files and 256 MiB of file data.

Downloads run as one `ref_mod_import` job; the RefMods appear when it completes.

**Licence-gated repositories.** Some repositories supply a licence-gated model's
weights; MiniMax-H3's own repository is one. When the repo or URL you enter is one of
them, the form shows that model's licence notice and a link to the licence, the same
gate the Models screen shows before a download. **Download and import** stays
disabled until you tick **I have read and accept this model's license**. Only then is
the request sent with `licenseAcknowledged: true`. If you already accepted that
licence on the Models screen, no checkbox appears. If the server refuses a source the
form did not recognise as gated (`license_acknowledgment_required`), the form names
the model and opens the same gate for that source: read the licence, tick the box and
choose **Download and import** again, or accept the licence on the Models screen. A
blocked component is refused even when acknowledged. Through the API or MCP,
`licenseAcknowledged: true` asserts that the user accepted the licence.

Files from upstream ComfyUI-MiniMaxH3Mod and community RefMods (`*_refmod.safetensors`)
import as they are. Metadata is read from the header, or from the legacy sidecar when
the header has none. The legacy mode names are understood (`full` is encode, `pooled`
is training), and the file keeps the spelling it was written with (shown as "written
as “pooled”"). Imported files are copied under fresh ids; the original is never moved
or changed. Names are unique within a library: an imported name already in the
library becomes `name (2)`, and a rename to a taken name is refused.

**RefLoRA bundles are not RefMods.** A `*_reflora.safetensors` bundle (about 150 MB:
a LoRA plus RefMod members) is refused with `reflora_bundle`. Import the bundle's
standalone `_refmod.safetensors` file instead.

Every file is validated before anything is written. A refused file is reported with
its name, a code and the reason:

| Code | Meaning |
| --- | --- |
| `oversized` | The file or its header is over the bound (32 MiB file, 1 MiB header), or an uploaded or inline (base64) sidecar is over 1 MiB |
| `not_safetensors` | Corrupt, or not a safetensors file |
| `unrelated_safetensors` | A safetensors file with no `latent` tensor, such as a LoRA or model |
| `reflora_bundle` | A RefLoRA bundle |
| `wrong_tensors` | Tensors other than the single `latent` |
| `wrong_dtype` | The latent is not F16, BF16 or F32 |
| `wrong_shape` | Not `[1, 24, T, H, W]` with even H and W, or the payload size disagrees |
| `non_finite` | NaN or infinite latent values |
| `too_many_tokens` | More than 65,536 tokens |
| `missing_metadata` | No `refmod_meta` in the header and no usable sidecar. A sidecar that is not valid JSON counts as absent |
| `bad_metadata` | A metadata field has the wrong type or value |
| `metadata_mismatch` | The declared geometry or image/video kind disagrees with the latent |
| `unsupported_kind` | A `kind` other than image or video |
| `bad_sidecar` | The sidecar's name does not match its file (or is not `<stem>.json`), or a sidecar read from a host path is over 1 MiB or cannot be read |
| `bad_file_name` | Not a `.safetensors` file |
| `bad_name` | An empty or too-long name |
| `unreadable` | The file could not be read |
| `not_found` / `download_refused` | A download source is missing or was refused |
| `invalid_refmod` | Any other defect, or several files all refused |
| `relink_mismatch` | A relink file carries a different latent (see below) |
| `refmod_path_refused` | An import path outside the RefMod data folder and the configured models folders |
| `license_acknowledgment_required` / `component_blocked` | A download from a licence-gated repository without the acknowledgment, or of a blocked component (HTTP 403) |
| `refmod_relink_installed` | Relink of a RefMod whose file is installed — there is nothing to re-attach (HTTP 409) |
| `refmod_relink_failed` | The relinked file could not be published; the earlier state is restored (HTTP 409) |

Export, Details and rendering refuse a RefMod that cannot be loaded: `refmod_not_found`
(no such RefMod in that library, HTTP 404), `refmod_missing` or `refmod_stale` (its
file is missing or changed, HTTP 409), or `refmod_invalid` (the file fails
validation, HTTP 409).

### Exporting

Each saved RefMod's **More** menu offers:

- **Export**: `<name>.safetensors` with one `latent` in its stored dtype and
  `refmod_meta` format 2 in the header, named after the library name. Upstream's
  loader reads it. SceneWorks provenance (sources, recipe, VAE, engine revision)
  rides under a namespaced `sceneworks` metadata key that other loaders ignore.
- **Export without provenance**: the same file without the `sceneworks` key.
- **Export .json sidecar**: the legacy `<name>.json` holding the `refmod_meta` JSON.

Export keeps the legacy mode spelling and any unknown metadata keys, and verifies the
latent is unchanged.

### Missing and changed files, and Relink

SceneWorks checks each saved file against the digest recorded when it was saved. A
file that matches carries no badge and can be used (the API reports `installState:
"installed"`). Otherwise the RefMod is badged:

- **Missing file**: the file was removed or moved.
- **Changed on disk**: the file's contents changed since it was saved.

A missing or changed RefMod cannot be selected, exported or rendered. Video Studio
badges a selected one with the reason. **Relink…** is offered only for a missing or
changed RefMod. It re-attaches the RefMod to a file: the exact saved file, or any file
carrying the same latent (for example the original community file, even with a
different header). A different latent is refused with `relink_mismatch`, and a
failed relink restores the earlier state. **Delete** removes the entry and its stored
copy; an imported RefMod's original source file is never touched. Delete is refused
while an unfinished job renders the RefMod or is creating or importing it.

## Using RefMods in Video Studio

Choose a **MiniMax-H3** video model and a mode that takes RefMods (see
[Which models accept RefMods](#which-models-accept-refmods)). Open the **RefMods**
settings tab, next to **Character & LoRAs**; its header says how many are selected and
what they cost. Add saved RefMods with **Add RefMod**, or use **Use in Video Studio** on a
saved RefMod, which
opens MiniMax-H3 References in Reference to Video with it selected. A launch, preset or
saved request that goes over the model's limit keeps every RefMod, and Render stays off
until you remove the number the message names. The list holds
only installed RefMods; a project RefMod is marked "This project".

Each added RefMod has its own row with its strength. The row's **Options** hold what
belongs to that RefMod: [copies](#copies), its side of an [A/B axis](#ab-axes) and its
[frame curve](#frame-curves). **Composition**, under the rows, holds what acts on all of
them: [master retention](#master-retention), the
[denoising-step curve](#denoising-step-curve), the axes and [scramble](#scramble). Both
start closed and say what is set.

A row shows the RefMod's tokens, "× 2 copies" when it is stacked, or "not packed (zero
strength, or off its axis side)".

Each request records the file digest (`artifactSha256`), the latent digest and the name of
every RefMod it used. Drafts, history and **Use this recipe** restore the RefMods, those
pins and every composition setting; a restored row says "Pinned to file …" with the first 12
characters of the digest. A saved request whose RefMod was re-created since is
refused until you choose **Use its current file**. Presets never keep pins: a preset
restores the RefMods by id, and RefMods the catalog no longer lists are left out with
a notice naming them.

### Strength

**Strength** (0–1, default 1) blends the RefMod toward a blurred copy of itself:
`s · latent + (1 − s) · blur(latent)`. At 1 the stored latent is used as it is. At
**0** the RefMod contributes no tokens at all; use this for an A/B comparison
without removing the RefMod. Unlike upstream, a fractional strength also works on
video RefMods with a flat curve.

### Master retention

**Master retention** (0–1) multiplies every RefMod's strength, and 0 removes them
all. Its presets are upstream's: Fully preserved 1.0, Partially preserved 0.7,
Attribute transfer 0.4, Weak reference 0.15. **Custom** appears when the slider is
on any other value. A request saved with a preset name keeps that name.

### Copies

**Copies** (1–10) stacks the same RefMod several times in a row, which strengthens
its pull. Each copy adds the RefMod's full token count, and every copy counts toward
the [RefMod token limit](#tokens-capacity-and-refusals).

### A/B axes

An **axis** (up to 16, value −1 to 1) blends between two RefMods or sets. Add one under
**Composition**. Then, in a RefMod's **Options**, choose the axis and side **A (negative values)** or **B (positive
values)**. A RefMod on an axis is used only on the side the value points to. Its
strength is multiplied by the size of the value, and a value of 0 uses neither side.
Renaming an axis keeps its RefMods on it. While a RefMod sits on an axis with no
name, Generate is blocked with a message naming the RefMod and the axis number —
name the axis, or set that RefMod's axis to **No axis**. (Sent as it is, the unnamed
axis would be dropped and the RefMod would render at full strength, off its axis.)
Removing an axis takes every RefMod on it off any axis, so they
render at their own strength again.

### Scramble

**Shuffle the RefMods and keep a seeded subset** reproduces upstream's scramble. The
entries are counted after zero-strength rows and rows on the inactive side of their
axis are dropped, with copies included. With at least two of them, the seed
(0–2,147,483,647) shuffles the entries and keeps between half (rounded down, at
least one) and all of them. The same seed always picks and
orders the same entries, matching upstream bit for bit. Scrambling reorders whole
entries, never the frames inside a RefMod.

### Frame curves

A video RefMod (more than one latent frame) can weight its frames with a **frame
curve**. An image RefMod ignores it, and the preview says so.

- **Flat (no curve)**: every frame at the entry's strength.
- **Envelope**: a *direction* — Constant, Concept at start, Concept at middle, Concept
  at end, or Concept at both ends — and a *shape* (linear, ease, sigmoid, tanh,
  quadratic, cubic, exponential, stair, elastic, bump, dip) scaled by a *value*
  (0–1). Frame k blends at `clamp(strength × curve(k))`. Upstream's Apply node
  defaults to Concept at end + ease; SceneWorks defaults to flat, and choosing
  **Envelope** starts from upstream's default.
- **Control points**: `x:y` pairs (x from 0 to 1 across the frames), interpolated
  linearly and held flat past the ends.
- **Per frame**: one multiplier per latent frame. The count must equal the RefMod's
  latent frames.

The editor draws each resolved curve.

### Denoising-step curve

**Re-mix every reference per denoising step** applies an envelope over denoising
progress instead of over frames. At each step, every visual condition row — native
references, keyframes and RefMods alike — is blended between its pristine and
blurred form by the curve's value at that point. Condition audio (an audio reference
or a continuation's soundtrack) is never re-mixed. The upstream node default,
Concept at end + ease, holds references fully early and releases them toward the
end. A flat curve at 1 leaves every step unchanged. A curve that is set also applies
to a request without RefMods, and its controls stay visible until you turn it off.

### Curve presets

Each envelope editor has a **Curve presets** menu. **Import PNG or JSON…** reads an
upstream graph preset (a PNG whose `graph` text chunk holds the curve, or a legacy
`.json`). **Use legacy curve** — `flat`, `fade_in`, `fade_out`, `bump`, `dip` — sets the
matching envelope. **Export PNG** writes a curve graph with the preset embedded, which upstream
reads. **Export JSON** writes the legacy file. An import sets exactly the curve the
server parsed.

### Prompt hints

The picker shows upstream's **prompt hint**: `concept: description` for each active
RefMod that has a description, joined with `; `. It is never added to the prompt
automatically. Choose **Apply hint to prompt** when you want the prompt to name what
the RefMods carry. This helps most for concepts the image alone does not convey, such
as a style or a pose, and when the prompt does not already describe them.

### Token total

Under the cards, one line shows the **reference tokens** this request packs: the total,
then "RefMods N (B blocks, copies included)", then the keyframes, guide clip and
reference media — or "counted once their size is known" until their size is known —
and "scrambled" when scrambling applies. The RefMod part counts the blocks after
axes, copies, scramble and zero strengths, copies counted in full. The engine computes the same number that admission charges.
A draft whose RefMod tokens exceed the 429,408-token limit is refused here, before
Generate.

## Using RefMods in Image Studio

Choose **MiniMax-H3-Image**, then open the **RefMods** settings tab. It is separate from
the LoRAs tab and appears for no other image model. Every installed RefMod works: encode,
pooled or refined, from stills or from video. Each one has its own **Strength**.

MiniMax-H3-Image has **16 reference slots**, shared by two things:

- each reference image takes one slot;
- each RefMod takes one slot per latent frame. A RefMod made from a still has one
  frame. A video RefMod has several, so a long one can fill every slot by itself.

Each RefMod shows its slots, and the panel shows the total with the reference tokens they
pack. Over 16, Generate is off
until you remove reference images or RefMods; the message names the RefMod that does not
fit. A RefMod at strength **0** takes no slots, and a request whose RefMods are all at 0
is the same as text to image.

**When likeness matters, use an encode RefMod.** In our tests with synthetic characters, an
encode RefMod kept the likeness as well as the reference image itself. Refined kept less,
and pooled little more than no reference at all. We have not measured human faces.

RefMods need no reference image. The output size is always the one you set, never the
RefMod's. RefMods combine with reference images and with MiniMax-H3-Image LoRAs.

If you switch to another image model, the draft keeps your RefMods but does not send
them; they return when you switch back.

**From a saved RefMod.** **Use in Image Studio**, on the Models page or in Training Studio, adds it to the Image
Studio draft at full strength and opens the RefMods tab. The rest of the draft stays as it
is, with two exceptions:

- If the selected model takes no RefMods, MiniMax-H3-Image is selected. If it is not
  installed, the RefMod still joins the draft and a message says what to download.
- If the draft's mode is one MiniMax-H3-Image does not have, the mode becomes text to image.

A RefMod already in the draft keeps its strength and settings. One that does not fit in the 16 slots is added anyway. Generate stays off, and the
message names it, until you remove something.

**Reusing an image's recipe.** **Use this recipe** on an image, from its details, the
fullscreen preview or the gallery, replaces the draft's RefMods with the image's: the same
RefMods, strengths, options, composition and pinned files. An image made without RefMods
clears them. Replay reads the saved RefMod file only, never the pictures it was made from.

Nothing replaces a RefMod that is gone or different. Generate stays off, and the message
names the RefMod, when it is **no longer saved** (remove it) or **has changed since this
image was made** (choose **Use its current file**, or remove it). Images made before
RefMod names were recorded show the id of a deleted RefMod.

### Composition on a still image

Each RefMod's **Options** and the **Composition** under them have the controls Video
Studio has: [copies](#copies),
[A/B axes](#ab-axes), [master retention](#master-retention), [scramble](#scramble),
[frame curves](#frame-curves), the [denoising-step curve](#denoising-step-curve) and
[prompt hints](#prompt-hints). They work the same way, with these differences:

- **Slots.** Each copy takes the RefMod's slots again. A RefMod that is off (strength 0,
  the inactive side of its axis, dropped by scramble, retention 0, or a frame curve that
  is zero everywhere) takes none. The slot count and tokens come from the same engine
  code as the render.
- **Frame curves** weight a video RefMod's slots, first frame to last. A RefMod with one
  latent frame has no frame curve control, and one saved in a preset is not sent. A curve
  that came with a replayed image or a shared workflow is sent: if it is zero everywhere,
  that RefMod stays off. **Remove the curve** turns it back on.
- **The denoising-step curve also changes your reference images**, not only the RefMods:
  every slot is mixed toward its blurred form by the same amount at each step. It
  works with reference images and no RefMod, and the panel lists the strength of every
  step. It never frees a slot.

In our test renders with a character RefMod, a linear step curve that fades from 1 to 0
(**Concept at end**) kept the likeness. The reverse, 0 to 1 (**Concept at start**), lost
most of it.

**Composition** shows every setting that is set, also with no RefMod selected, and says when it is
not sent. **Reset composition** clears them all.

Presets carry over between the studios. Image Studio lists a Video Studio preset that has
RefMods or a composition as "(RefMods only)", and the reverse: choosing it applies those
and leaves the size, steps, prompt and LoRAs as they are. A preset with RefMods and no
composition sets the default composition.

A saved image's or video's details list its RefMods and their composition, and mark a RefMod
that is no longer saved or has changed since.

## Sharing a workflow with RefMods

An image or video that carries its workflow records each RefMod's strength, options and
two digests, and the composition. One digest is of the RefMod file; the other is of the
latent inside it. The workflow never records the RefMod's name, its id, the file itself, a
path, or anything about the pictures it was made from.

When someone opens that workflow, SceneWorks looks in the active project and the global
library for a saved RefMod with the same file, then for one with the same latent. Export
and import rewrite the file's metadata, so on another machine it is the latent that
matches. That is enough: a render reads nothing else from the file. A match is restored
and pinned to the file saved on that machine.

To pass a RefMod on, **Export** it and send the file. Once it is imported, the workflow
finds it, also when it was renamed or exported without provenance.

Nothing is used in place of a RefMod that is not found. It is listed as missing and the
rest of the recipe loads without it. If none of the recipe's RefMods is found, its
retention, axes and scrambling are left out too, so they cannot change a RefMod you add
later. Two cases need a step from you:

- The recipe uses the same content twice and you have one copy. A render can use each
  saved RefMod once, so export yours and import it again.
- The workflow was saved by a version that recorded only the file digest. It finds the
  RefMod only on the machine that made it. Elsewhere, import the RefMod and select it
  yourself.

## Tokens, capacity and refusals

Every reference token is one more row in the H3 DiT's packed sequence, attended at
every step of all 50 blocks. Attention cost grows roughly with the square of the
total sequence length, so reference tokens are the main lever on render time and
memory:

- A RefMod's tokens are fixed at creation: `T × (H/2) × (W/2)`.
- A request's RefMod tokens are the sum over its active blocks. Copies count in full.
  Zero-strength rows, rows on the inactive axis side, and entries dropped by scramble
  count nothing.
- Native references, keyframes and the continuation guide add their own tokens.

**The RefMod token limit.** A request's expanded RefMod tokens, copies included, may
not exceed **429,408** — the condition rows of three full native reference clips.
Both the composition preview and submission refuse a larger draft: "These RefMods
expand to {total} tokens (copies included); the limit is 429408 tokens for one
MiniMax-H3 request." Lower copies, remove a RefMod, or use RefMods created with a
smaller token budget.

Before anything is queued, a render is refused when:

- its RefMod tokens exceed the 429,408-token limit (above);
- it carries more RefMods than the model takes (8 for video, 16 for MiniMax-H3-Image).
  Remove some;
- on MiniMax-H3-Image, its reference images and RefMods need more than 16 slots;
- the model takes no RefMods. Choose MiniMax-H3, MiniMax-H3 References or, for a still,
  MiniMax-H3-Image;
- a RefMod is missing, changed, or no longer in the library. Relink or remove it;
- a composition is invalid (copies out of range, an axis that is not defined, a
  per-frame curve whose length does not match). The message names the entry;
- an audio reference has no visual partner (see [Which models accept
  RefMods](#which-models-accept-refmods));
- the RefMod engine is not available in this build (`refmod_engine_unavailable`).

The plan prices the expanded reference tokens with the rest of the request. If memory
admission refuses the render, reduce what it packs:

1. set unneeded RefMods to strength 0, or lower **Copies**;
2. use fewer RefMods, or a scramble subset;
3. re-create heavy RefMods with a lower token budget or short edge, or as pooled;
4. render a shorter or smaller clip, which shrinks the target rows.

## API and MCP

The REST routes are under `/api/v1/ref-mods` (catalog, import, export, relink),
`/api/v1/ref-mod-options` and `/api/v1/ref-mod-presets` (creation options and
presets), `/api/v1/projects/:project_id/ref-mods/…` (preview, create, batch), and
`/api/v1/video/ref-mods/…` (composition preview, curve import and export). The preview
takes a draft image request too, when its `model` is `minimax_h3_image`. A video request, and an image request on `minimax_h3_image`, carries
`refModIds: [{id, strength, options?, artifactSha256?, name?, latentSha256?}]` and
`refModComposition`. The API records the last three on the job. `name` is only a label, and
`latentSha256` is what a shared workflow is matched by on another machine. The MCP tools are
described in [the MCP server guide](mcp-server.md#refmods).
