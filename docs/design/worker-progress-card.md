# `WorkerProgressCard` — Design Spec

> Epic [sc-2080](https://app.shortcut.com/trefry/epic/2080) — Worker Progress Redesign
> Drives slices sc-2083 (skeleton), sc-2084 (thumbnail variants), sc-2087 (Job Title), sc-2088–sc-2092 (migrations).
> Living document — updated as design decisions land. Last update: 2026-05-28.

## Purpose

Single shared component that renders worker/job progress everywhere in the SceneWorks UI. Replaces today's `JobProgressCard` (`apps/web/src/components/JobProgress.jsx`), `JobRow` (`apps/web/src/screens/QueueScreen.jsx`), and `TrainingLiveJobCard` (`apps/web/src/screens/TrainingStudio.jsx`).

## Component layout

The card is a vertical stack of rows. **Every consumer renders the same skeleton.** Only the thumbnails region varies by variant.

```
┌─────────────────────────────────────────────────────────────────────┐
│ [JobType chip]                                       [Status badge] │  Row 1 — Header
│ Job Title                                            Job ID (mono)  │  Row 2 — Title
│ [CPU|GPU] [NVIDIA|Apple] [cuda|mps|mlx]  [Mem ====] [Load ======]  │  Row 3 — Hardware
│ Stage              Elapsed              Attempt                     │  Row 4 — Status
│ [Progress bar ████████████░░░░░░░░░░░░░░░░░░░░░░]                  │  Row 5 — Progress
│ [Cancel] [Retry] [View in Queue] [Duplicate]                        │  Row 6 — Actions
│ [Thumbnails region — variant-specific]                              │  Row 7 — Thumbnails
└─────────────────────────────────────────────────────────────────────┘
```

### Row 1 — Header

- **Job Type chip** (left) — colored chip with one-word label per job type
- **Status badge** (right) — colored badge per status

**Job Type chip — palette**

| Job type (internal) | Chip label | Color (semantic) |
|---|---|---|
| `image_generate`, `image_edit`, `image_vqa`, `image_interleave` | `Generate Image` | `--accent-image` (cyan/blue) |
| `video_generate`, `video_extend`, `video_bridge` | `Generate Video` | `--accent-video` (purple) |
| `lora_train` | `Training Run` | `--accent-training` (orange) |
| `training_caption` | `Dataset Captioning` | `--accent-caption` (yellow) |
| `model_download`, `model_import`, `model_convert` | `Model Import` | `--accent-import` (grey) |
| `lora_import` | `LoRA Import` | `--accent-import` (grey) |
| `prompt_refine` | `Prompt Refine` | `--accent-utility` (slate) |
| `person_replace` | `Person Replace` | `--accent-image` (cyan/blue) |

**Status badge — variants**

| Status (internal) | Badge label | Color |
|---|---|---|
| `queued` | `Queued` | grey |
| `running` | `Running` | green (pulsing) |
| `completed` | `Complete` | green (solid) |
| `canceled` | `Cancelled` | grey-dim |
| `failed` | `Failed` | red |
| `interrupted` | `Interrupted` | red-dim |

Terminal statuses (`completed`, `canceled`, `failed`, `interrupted`) are non-pulsing.

### Row 2 — Title

- **Job Title** (left) — human-readable, derived per type (see [Job Title rules](#job-title-rules))
- **Job ID** (right, monospace) — copyable on click; truncated middle-ellipsis if needed
- **Queue prompt expansion** — prompt-based titles on the Queue include a `Show full prompt` control when the original prompt was shortened. Expanding affects only that card and does not change the job title stored by the server.

### Row 3 — Hardware

Three sub-clusters left-to-right:

1. **Device** — pill: `CPU` or `GPU`
2. **Vendor** — pill: `NVIDIA` / `Apple` / blank for CPU
3. **Architecture** — pill: `cuda` / `mps` / `mlx` / blank for CPU
4. **GPU Mem** — bar with `XX%` label; tooltip shows `used / total`
5. **GPU Load** — bar with `XX%` label

**Live vs static meters:**

| Job status | Mem / Load source |
|---|---|
| `queued`, `running` | **Live** values from the global worker heartbeat (subscribed at page level; see sc-2082) |
| `completed`, `canceled`, `failed`, `interrupted` | **Static** `peakGpuMemoryPct` / `peakGpuLoadPct` from the job record (worker captures peaks during the run; see sc-2086) |

For CPU-only jobs (`prompt_refine`, etc.), the hardware row hides the GPU pills + meters and shows just `CPU` + worker name.

### Row 4 — Status

Three label/value pairs:

- **Stage** — short label, e.g. `Generating`, `Encoding`, `Sampling step 14/30`
- **Elapsed** — `mm:ss` or `Xh Ym`
- **Attempt** — `1/5` (only shown when attempt > 1 or status is failed/retry-eligible)

### Row 5 — Progress bar

Single 0–100 bar.

- **Determinate** — width = `job.progress`
- **Indeterminate** — when `job.progress` is null/undefined but status is `running`, render a moving sweep animation
- **Terminal states** — bar shows final value, no animation

### Row 6 — Action buttons

Visibility matrix (button shown only when checked):

| Button | `queued` | `running` | `completed` | `canceled` | `failed` | `interrupted` |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Cancel | ✓ | ✓ | — | — | — | — |
| Retry | — | — | ✓¹ | ✓ | ✓ | ✓ |
| Duplicate | — | — | ✓ | ✓ | ✓ | ✓ |
| View in Queue | ✓² | ✓² | ✓² | ✓² | ✓² | ✓² |

¹ Retry on completed = "re-run with same payload" (alias of Duplicate behavior; keep button visible for symmetry).
² Hidden when the component is already on the Queue screen.

**Additional rules:**

- Retry/Duplicate disabled when `attempts >= maxAttempts` (today: 5)
- Cancel disabled when `job.cancelRequested === true`; label switches to `Canceling…`
- Buttons are right-aligned on wide cards, full-width stacked on narrow (≤480px)

### Row 7 — Thumbnails region (variants)

Variant chosen by the consumer via prop `thumbnailsVariant`:

| Variant | Layout | Used by |
|---|---|---|
| `image-grid` | Larger thumbnails in a responsive grid (`minmax(120px, 1fr)`); shows interim + final | Image Studio, Character Turnaround, Training Studio |
| `video-player` | Single embedded `<video>` element with poster while encoding; controls visible on completion | Video Studio |
| `small-row` | Compact horizontal scroller of 48px square thumbnails | Queue Screen, batch contexts |
| `hidden` | Region not rendered at all (no empty box) | Caption + Model/LoRA Import + Prompt Refine |

**Thumbnail sourcing:**

- Final assets: `job.result.assets` (existing).
- Interim previews while running: arrive through the same `job.result.assets` / `assetIds` channel — see [In-progress thumbnail streaming](#in-progress-thumbnail-streaming-sc-2085) for how this actually works in the pipeline.
- All thumbnails clickable → existing full-asset modal/route.

**Empty states:**

- `image-grid`, `small-row`: while job is `queued` show a placeholder skeleton row matching the expected output count if known (`payload.batchSize`); otherwise show a single shimmering tile.
- `video-player`: poster placeholder with a small overlay icon.

### In-progress thumbnail streaming (sc-2085)

Image batches stream thumbnails as the run progresses — a 4-image batch lights up as `[●, ▱, ▱, ▱] → [●, ●, ▱, ▱] → … → [●, ●, ●, ●]` over the course of the job, with skeleton cells holding the empty slots. The card never needs a separate `job.interimThumbnails[]` transport because the existing per-asset streaming flow already satisfies the spec's "heartbeat-emitted interim previews" requirement:

1. **Worker** saves each completed batch image as a sidecar **as soon as it's written** and emits an `assetWrites` fact in the next `progress()` call's `result` payload.
2. **API** (`apps/rust-api/src/jobs.rs::persist_reported_assets`) materializes those facts into real `AssetSidecar` rows, then re-injects them into `result.assets` / `result.assetIds` so the snapshot carries the resolved records.
3. **SSE** emits `job.updated` with the new snapshot. The frontend `jobs` store updates and every `WorkerProgressCard` with `thumbnailsVariant="image-grid"` re-renders, showing the new thumbnail alongside any remaining skeleton cells (skeleton count = `expectedThumbnailCount` − resolved thumbnails).
4. **Training samples** ride the same shape via `result.latestTrainingSamples`; the card's `trainingSampleAssets` helper translates each sample into an asset-shaped record so it goes through `AssetThumbnail` exactly like a batch image.

Existing test coverage:
- `apps/web/src/main.test.jsx::shows completed image batch items before the whole job finishes`
- `apps/web/src/main.test.jsx::reconstructs running image batch slots from partial asset records`
- `apps/web/src/main.test.jsx::shows active training progress with live sample previews`

**Per-denoising-step preview** (epic 16624, sc-16904/sc-16905 — the "later" this section used to defer): the engine projects the developing latent to a small RGB frame each step (gen-core `PreviewSink`, a cheap linear latent→RGB approximation, not a VAE decode), and the worker rides the latest frame on the existing per-step progress POST as `result.previewFrame` `{imageIndex, current, total, dataUrl}` — a single ~10 KB `data:image/jpeg` slot, replaced each tick and dropped when the image's final asset lands, so there is no file lifecycle. The card shims it into the sc-2085 interim seam itself (`livePreviewInterimAssets`), so every render site shows the live preview with no per-screen wiring; the interim cell's `dataUrl` updates in place under a stable key. Engines that don't emit (the candle lane today) never produce the field and the card is unchanged. Terminal jobs never show a frame even if a stale one survived in the snapshot.

**Preview-support states** (sc-16965, epic 16948): "no frame yet" and "this route cannot preview" used to render identically, so a user waiting out model load + text encode — tens of seconds on a cold cache — had no way to know whether to keep waiting. The card now reads `preview.byBackend` off the model's catalog entry, keyed by the backend of the worker that claimed the job (`previewSupport.js`), and publishes the result on the article as `data-preview-state`:

| `data-preview-state` | Meaning | Thumbnails |
| --- | --- | --- |
| `live` | a streamed frame is on a running job | the frame, in the interim cell |
| `pending` | the route previews and no frame can have arrived yet — pre-denoise, or the first denoise step | a "Preview starting…" placeholder in the same interim slot the frame will take |
| `supported` | the route previews, but we are past that window or the job is terminal | unchanged |
| `unsupported` | the route is wired and does **not** preview | unchanged — no placeholder, no explanatory chrome |
| `unknown` | the catalog has no answer for this model/backend | unchanged |

Engine-**keyed**, never one boolean: the same model id answers differently per backend during the epic 16948 rollout, and it never fully collapses (SenseNova-U1 is candle-only and MLX never wired it). The flag is served from `config/manifests/builtin.preview-support.jsonc`, generated by `npm run gen:preview-support` from the checked-in `config/engine-capabilities/capabilities.<backend>.json` dumps joined through `engines.rs`'s `MODEL_TABLE`; `previewSupportCatalog.test.js` guards it on every PR. The separate **audio** registry is dumped alongside into `config/engine-capabilities/audio/` (sc-17593) and joined by the identity — an audio engine id *is* the SceneWorks model id — so the catalog answers `false` rather than `unknown` for audio routes; the card itself is unaffected, because `PREVIEW_JOB_TYPES` gates the placeholder to image jobs. The placeholder is bounded by the pre-denoise stage set **plus the first denoise step**, so a route that advertises support but emits nothing degrades to the pre-sc-16965 appearance instead of holding a placeholder for the whole render. The extra step is not slack: `GenEvent::Preview` deliberately does not POST — the frame rides the *next* `Step`/`Decoding` update (`image_jobs/base.rs`) and the sampler emits `Progress::Step` before the preview hook — so the first `generating` POST is always frame-less, and bounding on the stage set alone blinked the cell away for exactly one step before the frame restored it.

## Job Title rules

Server-side enrichment writes `job.title` onto the job record. The component reads it directly — no per-type logic in the UI. Implemented in sc-2087.

| Type pattern | Title format | Subject source |
|---|---|---|
| `lora_train` | `Training Run - <lora name> - <model name>` | LoRA name from payload; model catalog name for `payload.plan.target.baseModel`, `payload.baseModel`, or legacy `payload.model` (falls back to the saved model ID). Derived in the UI even when a server title is present. |
| `training_caption` | `Dataset Captioning — <dataset name>` | `payload.datasetName` or dataset lookup by `payload.datasetId` |
| `image_generate`, `image_edit`, `image_vqa`, `image_interleave` | `Generate Image — <prompt>` | `payload.prompt`, truncated to 80 chars + ellipsis |
| `video_generate`, `video_extend`, `video_bridge` | `Generate Video — <prompt>` | `payload.prompt`, truncated to 80 chars |
| `person_replace` | `Person Replace — <prompt>` | `payload.prompt`, truncated to 80 chars |
| `model_download`, `model_import`, `model_convert` | `Model Import — <model name>` | `payload.modelName` or `payload.filename` |
| `lora_import` | `LoRA Import — <lora name>` | `payload.loraName` or `payload.filename` |
| `prompt_refine` | `Prompt Refine — <prompt>` | `payload.prompt`, truncated to 60 chars |

**Character Turnaround** is `image_generate` with a `payload.characterId` — title becomes `Character Turnaround — <character name>` (override applied when characterId is present).

**Fallbacks** (when the referenced entity is missing/orphaned):

- Training LoRA name missing → `Training Run - (unnamed LoRA) - <model name>`; missing model identity → `(unknown model)`
- Dataset name missing → `Dataset Captioning — (deleted dataset)`
- Prompt missing → fall back to `<JobType> — <job.id short>` (e.g. `Generate Image — a3f8e2…`)

**Prompt truncation:** find a word boundary near the limit; append `…`. Implementation in `apps/api` job enrichment middleware.

## Component API (target)

```tsx
type WorkerProgressCardProps = {
  job: Job;                                  // job record, see jobTypes
  thumbnailsVariant?: "image-grid" | "video-player" | "small-row" | "hidden";
  onCancel?: (job: Job) => void;
  onRetry?: (job: Job) => void;
  onDuplicate?: (job: Job) => void;
  onOpenQueue?: (job: Job) => void;          // omitted on the queue screen itself
  allowTitleExpansion?: boolean;             // Queue-only full-prompt disclosure
  onThumbnailClick?: (asset: Asset) => void; // opens full asset view
  className?: string;
};
```

Live GPU stats come from a global heartbeat context (sc-2082), not props.

## CSS class naming

Adopt a single `worker-progress-card` prefix; namespace every sub-element. Migrate or delete:

- `.local-job-card`, `.local-job-main`, `.local-job-actions`, `.local-job-group`, `.local-job-stack` → `worker-progress-card[...]`
- `.job-row`, `.job-main`, `.job-meta`, `.job-actions` → `worker-progress-card[...]`
- `.training-live-card`, `.training-sample-grid` → `worker-progress-card[...]` + `worker-progress-card__thumbnails--image-grid`
- `.lora-import-progress`, `.lora-import-model-progress` → `worker-progress-card[...]` + `worker-progress-card__thumbnails--hidden`

Keep `.progress-track` and `.worker-meter` as low-level primitives (used inside the card).

## States — at-a-glance

| State | Header chip | Status badge | Progress bar | Meters | Buttons | Thumbnails |
|---|---|---|---|---|---|---|
| Queued, no worker | Job type | `Queued` grey | empty | live (worker not yet assigned → blank) | Cancel, View in Queue | skeleton |
| Queued, worker assigned | Job type | `Queued` grey | empty | live | Cancel, View in Queue | skeleton |
| Running | Job type | `Running` green pulse | determinate or indeterminate | live | Cancel, View in Queue | interim + final mix |
| Completed | Job type | `Complete` green | full | static (peak) | Retry, Duplicate, View in Queue | final |
| Cancelled | Job type | `Cancelled` grey-dim | last value | static (peak) | Retry, Duplicate, View in Queue | partial |
| Failed | Job type | `Failed` red | last value | static (peak) | Retry, Duplicate, View in Queue | partial + error message |
| Interrupted | Job type | `Interrupted` red-dim | last value | static (peak) | Retry, Duplicate, View in Queue | partial |

## Responsive behavior

- ≥ 768px: rows render as drawn above
- 480–768px: Hardware row wraps so meters drop below the device/vendor/arch pills
- < 480px: Title and Job ID stack vertically; action buttons become a full-width row

## Queue priority

- Pending cards on the Queue screen have a selection checkbox and a **Move to top** bulk action.
- Priority is durable worker scheduling state, not only a visual sort; it survives API restarts.
- `prompt_refine` jobs receive priority automatically when they are enqueued.
- Only `queued` / `pending_caption` jobs can be promoted. Worker-owned work is never interrupted.

## Out of scope

- Mobile-specific gestures
- Drag-to-reorder in the queue
- Per-card customization (theming) beyond CSS variables
- New job types — this spec covers the existing enum from `apps/web/src/jobTypes.js`

## References

- Epic [sc-2080](https://app.shortcut.com/trefry/epic/2080)
- Today's components:
  - [apps/web/src/components/JobProgress.jsx](../../apps/web/src/components/JobProgress.jsx)
  - [apps/web/src/screens/QueueScreen.jsx](../../apps/web/src/screens/QueueScreen.jsx) — `JobRow`, `WorkerCard`
  - [apps/web/src/screens/TrainingStudio.jsx](../../apps/web/src/screens/TrainingStudio.jsx) — `TrainingLiveJobCard`
- Enums: [apps/web/src/jobTypes.js](../../apps/web/src/jobTypes.js)
