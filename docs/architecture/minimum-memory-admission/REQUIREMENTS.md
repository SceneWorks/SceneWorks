# Minimum-memory admission: requirements

**Status:** draft 0.1, for review. Nothing here is tracked in CodeGraph yet; items are created only after
Michael approves a reviewed draft. Review dispositions go in [REVIEW_LOG.md](REVIEW_LOG.md). The sliced plan
is in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

**Code baseline:** SceneWorks `main` at `f9dd64cb4f` (2026-12-05). This baseline already contains the
SW-F352 admission pipeline (PR #3608, merged as `1bb520942c`). The first trace of this problem was taken on
`feature/sw-f394-qwen4-image-describer`, which predates that merge; every current-state claim below was
re-checked on `main`.

## 1. What Michael asked for

Michael stated the intended design on 2026-12-06 while reviewing SW-F394 (Qwen4 image describer):

1. The memory-ladder measurements record each model's **absolute minimum memory**, and that number
   **gates admission**.
2. Admission on that number runs **from catalog data alone**, before the worker checks or fetches any
   model file.
3. **File checks run once per model** and stay valid until the model changes.

This applies to every job lane that loads a model: image (Candle and MLX), video, LoRA and full
fine-tune training, every describer (including Rewrite and FilmPlan on Qwen3.8-27B), the MiniMax-H3 prompt
expander, VisionCaptioner, JoyCaption, and the other model-loading lanes listed in §4.

Standing rules this design must keep:

- Memory evidence is **two measured anchors per cell** (fully resident and fully optimized), and every
  other rung and geometry is **derived**, never measured on a grid.
- **No new memory gates** beyond this admission rule: no CI check, lint, coverage assertion or
  invariant that requires an anchor to exist.
- **The runtime never demotes a stale measurement.** A pin bump or a changed loader closure changes
  nothing at runtime; staleness only tells the capture tooling what to re-measure.
- Measurement campaigns run **once, at the end** of the feature, on the runners, never on Michael's
  dev Mac without a loan.
- Quantization tier is a creative choice. This design never changes a tier the user picked. The existing
  Candle down-tier of a request that did not pick an exact tier (`image_jobs/candle.rs:1140-1150`) stays as
  it is.

## 2. Terms

| Term | Meaning in this document |
|---|---|
| **Cell** | One (catalog model, quant tier, backend) combination, where backend is Candle/CUDA or MLX/Metal. A video or LLM cell is the same triple; job mode and overlays are axes inside it. |
| **Resident anchor** | A measured peak with no memory optimization engaged. |
| **Optimized anchor** | A measured peak with every memory optimization the provider implements engaged at once. Today this is the `optimized` value of `AnchorRegime` (`crates/sceneworks-core/src/memory_calibration.rs:574-581`). |
| **Minimum** | The optimized anchor's peak, derived to the request's geometry (image size, frames, context tokens, training resolution and batch). It is the least memory the job can run in. |
| **Budget** | What the existing `BackendBudget` probe reports for the job: free device memory (Candle) or total unified memory less the OS reserve (MLX), plus memory the worker can reclaim by evicting its own cached models. |
| **Minimum check** | The comparison of minimum against budget that this design adds in front of the existing admission. |
| **Source guard** | The pre-handler model-source step in `run_utility_job_inner` (`crates/sceneworks-worker/src/utility_dispatch.rs:348-425`): it resolves model files, re-verifies resolved bundles, and downloads missing files. |

## 3. Why the current system does not do this

SW-F352 put every lane's *decision* behind one `AdmissionPipeline`, but each lane still computes its *own
number*, from its own source, at its own time. The pipeline converts the legacy `(needed_gb,
available_gb)` pair to bytes and preserves the legacy boundary exactly
(`crates/sceneworks-worker/src/admission/mod.rs:36-48`). Three gaps follow.

### 3.1 No lane uses the minimum as its threshold

- The pipeline admits the first candidate that fits and refuses only when every candidate the lane
  supplied is over budget (`crates/sceneworks-core/src/admission/pipeline.rs:770-780`). Whether the
  least-memory composition is among those candidates is up to each lane.
- No field states "the least memory this cell runs in". The manifest schema
  (`packages/schemas/model-manifest.schema.json`) defines `candle.minMemoryGb` as the measured overall
  peak of the default (lightest) hosted tier plus headroom, `minMemoryGbByTier` as an already-padded
  per-tier floor, and `vramGbByTier` as a raw resident peak. These are hand-curated in
  `config/manifests/registry/evidence.json`; no generator writes them.
- The anchor store has a slot for the optimized anchor (`regime_anchors`), but the code never reads it:
  "never consulted by a lookup" (`crates/sceneworks-core/src/memory_anchor.rs:1960-1968`).

### 3.2 Admission runs after the source guard, and often after the files

The source guard runs for every job type before any handler starts. When files are missing it downloads
them (`ensure_hf_files_cached`, `utility_dispatch.rs:393-425`). Every memory check lives inside a handler.
So a machine that can never run a model can download it in full and only then be refused.

### 3.3 Coverage of recorded numbers is thin

Counted in `config/memory-anchors.json` on the baseline:

- 331 image and video cells: 157 Candle, 174 MLX.
- 218 cells have a derivation anchor; 113 are `analyticOnly` (93 with no retained evidence).
- **7 cells have a fully optimized measurement**: six `minimax_h3_image` regime rows and one
  `ltx_2_5` MLX bf16 anchor.
- The store has **no rows at all** for LLM and vision-language models, training, or audio; its schema
  covers the image and video routing catalog only (`memory_anchor.rs:24-33`).

### 3.4 Lane by lane

| Lane | Number compared today | When it runs | Without evidence |
|---|---|---|---|
| Image, Candle | `predicted_peak_gb` (`vram_gate/budget.rs:142-161`): `vramGbByTier` + headroom, else `minMemoryGbByTier`, else `minMemoryGb`; the shared selector also derives from anchors (`candle_memory_strategy/estimates.rs:513,678`) | Plan phase after `resolve_weights_dir` and `LoadSpec` (`image_jobs/candle.rs:638-2520`); Run recheck in the cache closure (`:3066`) | Unmeasured tier is `Unknown`, which fits (`image_jobs/memory.rs:383`) |
| Image, MLX | Asset bytes (provider footprint, else `sum_safetensors_bytes`) + area-scaled activation headroom (`mlx_fit_gate/calibration.rs:559`, `residency.rs:995`), plus anchor-derived and calibration candidates (`mlx_fit_gate/evidence.rs:551-629`). `mlx.minMemoryGb` is never read for images. | After `resolve_weights_dir` and per-tier `prepare` (`image_jobs/mlx.rs:368-993`); Run recheck after load (`:1358`, `:1500`) | Anchor guards fail open to the weights floor (`evidence.rs:563-571`) |
| Image, imported checkpoints | On-disk weight bytes + overlays + headroom (`image_jobs/base_admission.rs:277-345`, `:582-603`) | After the prepared `LoadSpec` | Floor only |
| Video, Candle Wan | `predicted_peak_gb` + adapter bytes (`vram_gate/video.rs:450-479`), else an on-disk weights floor (`:366`) | Pre-load, but after the snapshot is resolved; `wan_weight_bytes` reads disk eagerly (`video_jobs/candle.rs:844-848`) | Weights floor |
| Video, MLX and native | Ladder over the loaded provider contract (`video_admission.rs:1655-1656`), fitted curve (1 curve in `video-memory-curves.json`: `ltx_2_3` MLX q8 t2v) or anchors | **After model load** (`video_admission.rs:2024-2052`, `:3194`; caller `video_jobs/wan.rs:3747`) | **Admits** with no memory context (`video_admission.rs:22-27`, `:2382-2423`), except H3 CUDA and `VideoFailClosed` families |
| Video, SVD / Mochi | Hard-coded constant (`fit_gate::SVD_VALIDATED_PROFILE_MIN_VRAM_GB`) / on-disk bytes of present co-requisites (`video_jobs/mochi.rs:284-292`) | Before snapshot (SVD); before tier download (Mochi) | Mochi admits with no directory |
| Training, Iris-3B | Hard-coded `IRIS_MEMORY_FLOORS_GIB`, 18 rows; adapter rows are declared, not measured (`sceneworks-options/src/training_validation/iris.rs:431-461`) | Worker: before install check and load (`training_jobs.rs:3735`); API: at submit (`apps/rust-api/src/training.rs:3030`, `iris_curricula.rs:212`) | Refuses (fail-closed family) |
| Training, every other LoRA family and full fine-tune | **None.** The worker only evicts resident engines (`training_jobs.rs:3559-3565`). The full fine-tune gate file was deleted (commit `9b15f59f46`). | — | Admits |
| Describer, Qwen3.8-27B batch describe | `minMemoryGbByTier` (MLX) / `predicted_peak_gb` (Candle) via `admit_batch_describe_qwen38` (`admission/utility.rs:317-381`), basis `Floor` | After source guard and file-presence check (`batch_describe_jobs.rs:2537-2545`) | Admits |
| Describer, Loop | `minMemoryGbByTier` via `fit_gate::fit_decision`, outside the pipeline (`loop_utility.rs:75-115`) | After snapshot file check (`:68`) | — |
| Rewrite, FilmPlan (Qwen3.8-27B), H3 expander, VisionCaptioner, JoyCaption | **None** (`prompt_refine_parse.rs:286-320`; `prompt_refine_jobs.rs:1084-1095` only evicts; `batch_describe_jobs.rs:2523-2531`, `:2569-2574`). JoyCaption has no evidence entry. | — | Admits |
| SenseNova VQA/interleave | `mlx.minMemoryGb` / declarations (`sensenova_jobs.rs:193-258`) | After source guard | MLX admits unpriced |
| Audio (YuE, YuE2) | Lane-local host and device numbers (`admission/audio.rs`) | After source guard | Per family |
| Not routed at all | Segmentation (SAM3), video and dataset upscale (SeedVR2, Real-ESRGAN), ControlNet training, training caption outside Loop, CLIP analysis, prompt refine (`admission/mod.rs:302-390`) | — | Admits |

SW-F394 (unmerged) adds a refusal **before unloading** cached engines for Qwen4 (`refiner_cold_load_free_gb`
with `needed_gb`), still after the source guard. It does not refuse before verification. Merging `main`
into SW-F394 conflicts in `batch_describe_jobs.rs` (`qwen38_fit_refusal` vs `describer_fit_refusal`) and
`refine_model_cache.rs` (`candle_refiner_budget`); taking SW-F394's side as-is would move the describer
back outside `AdmissionPipeline`.

### 3.5 File verification

`VerifiedSourceCache` (`crates/sceneworks-core/src/verified_source_cache.rs`) already hashes a file once and
reuses the verdict while the file's stamp is unchanged. API admission and the worker share its store
(`<data_dir>/models/portable-attempts/.verified-sources`, `:61`). It covers files read in place: portable
bindings, the resolved-cache bundles the source guard re-verifies, Hugging Face snapshot entries, training
and Iris curricula sources. The cache keys each record on `sha256(realpath)` (`:173-175`); the stamp is size,
modification time and, on Unix, device, inode and ctime; on Windows, creation and last-write time, volume
serial, file index and NTFS change time (`checkpoint_plan_store.rs:272-304`).

A model is hashed again, beyond its first verification, in these cases:

| Case | What happens | Where |
|---|---|---|
| Windows volume with no change time (FAT, exFAT, some SMB) | Never recorded; hashed **on every job** | `verified_source_cache.rs:15-19`, `checkpoint_plan_store.rs:439-448` |
| Unix FAT/exFAT/SMB | Recorded; a same-size rewrite with a restored modification time is not detected | `verified_source_cache.rs:15-18` |
| Modification time in the future | Never recorded; hashed on every job until that time passes | `verified_source_cache.rs:122-134` |
| Record store not writable | Logged once; hashed on every job | `:143-160` |
| Model folder moved or renamed | Realpath changes, so the key changes: one re-hash, old record orphaned | `:173-175` |
| chmod, or a hard link added | ctime moves: one re-hash | stamp match `checkpoint_plan_store.rs:413-417` |
| Download that finishes as `.partial` | Verified without a record, then renamed into place: one re-hash on first use | `crates/sceneworks-worker/src/downloads.rs:578-593`, `:678-682`, `:2160-2179` |
| Model import | Hash written only to the install marker, not the cache: one re-hash on first use | `model_jobs/import.rs:647-673`, `:2118-2136` |

So "once per model" already holds on APFS, ext4 and NTFS for a model that stays where it is. The gaps are
Windows FAT/exFAT/SMB volumes (every job), future-dated files, an unwritable store, and one avoidable
re-hash after a move, a metadata change, a partial download or an import.

## 4. Scope: which lanes

Every job type that loads a model with a meaningful memory footprint gets a minimum and the minimum check:

- **Image:** every `ImageRoute` (MLX) and `CandleImageRoute` (Candle), including bespoke edit/control,
  imported checkpoints, MOSS, InstantID, SenseNova, Iris restoration and depth, DLSS 5, StarVector.
- **Video:** every `VideoRoute` and `CandleVideoRoute`, including SVD, Mochi, H3, SCAIL-2, VACE-Fun and
  video upscale (SeedVR2).
- **Training:** LoRA training for every trainable family on both backends, full fine-tune, Iris-3B
  training, ControlNet training.
- **Language and vision-language:** tiered describers (Qwen3.8-27B, Qwen4-35B-A3B after SW-F394 merges),
  Loop, Rewrite, FilmPlan, the MiniMax-H3 prompt expander, VisionCaptioner, JoyCaption, training caption,
  prompt refine (Anubis), SenseNova VQA and interleave.
- **Audio:** YuE, YuE2 and its transcription.
- **Other model jobs:** RefMod extraction, SAM3 segmentation, dataset upscale.

Small ONNX utilities (person/pose detection, SCRFD/ArcFace face utilities) and CPU/I/O jobs stay
unrouted, as SW-F352 classified them. Their footprint is far below any supported machine. Decision **D9**
asks Michael to confirm that boundary.

## 5. Decisions for Michael

Each decision lists the options and a recommendation. The requirements in §6 are written to the
recommendation; a different answer changes the named requirement.

**D1 — Where the minimum lives.**
- (a) *Recommended.* The checked-in anchor store `config/memory-anchors.json`, as optimized-regime rows.
  The store is already packaged into the binary (`PACKAGED_MEMORY_ANCHORS`, `include_str!`), already
  validated byte-for-byte against the retained capture it came from, and already has the regime axis.
  The generated memory matrix (`docs/generated/memory-matrix.{json,md}`) publishes the same number per
  cell for people to read. The runtime never reads the matrix.
- (b) A new field in `config/manifests/registry/evidence.json`. This restates a measured number in a
  second hand-maintained table, the drift pattern SGA is removing.
- (c) The runtime reads `memory-matrix.json`. That generated file is about 236k lines, partly built by
  parsing Rust sources, and today holds no byte minimum.
- Michael's words were "in the memory matrix". Under (a) the matrix shows the minimum; the anchor store
  is where the matrix generator and the runtime both read it.

**D2 — Which geometry the minimum is taken at.**
- (a) *Recommended.* Derive the optimized anchor to the **request's** geometry with the existing
  derivation law. A 2048² image or a 10-second video needs more than the anchor's 1024² or 5-second
  geometry, even fully optimized.
- (b) One number per cell, at the anchor geometry. Simpler, but it admits large requests that cannot
  fit and refuses small requests that could.

**D3 — A cell with no minimum.**
- (a) *Recommended.* The minimum check abstains for that cell, records `minimum: none` in the job's
  memory stamp, and the lane's current admission runs unchanged. No job that runs today is refused
  for lack of a measurement. The feature is not complete until every shipped cell has a minimum (E9),
  so this is the state during delivery and for models added later, not a permanent exemption.
- (b) Refuse until measured. Every unmeasured cell becomes unusable at once: 113 analytic-only image
  and video cells, every LLM cell and every training cell.
- (c) Use the catalog's total weight bytes as a stand-in. Wrong for optimized regimes that stream
  transformer blocks: their true minimum is **below** total weight bytes, so this refuses jobs that fit.

**D4 — What happens above the minimum.**
- (a) *Recommended.* A job whose budget covers its minimum is **not refused for memory**. The lane's
  existing ladder still picks the cheapest-cost composition that fits; when the lane's own estimate
  refuses every composition it supplied, admission selects the optimized composition instead of
  refusing. This is what "the minimum gates admission" means operationally.
- (b) The minimum check is an additional early refusal only; the lane's estimator can still refuse
  above the minimum. This keeps today's refusals in lanes whose ladder never reaches the optimized
  composition (for example the MLX residency weights floor), which is the behaviour Michael said is
  wrong.
- Risk of (a): a derived minimum that is too low lets a job start and fail with out-of-memory at run
  time. That is the accepted runtime-catching trade-off; the fix is a better anchor, not a gate.

**D5 — Derived minimums before the campaign.**
- (a) *Recommended.* Where a cell has a resident or staged anchor and the law can derive the optimized
  regime from it (image law: architecture bounds replace the bounded phases), the derived value serves as
  the minimum with basis `anchor_derived` until the campaign measures it. This covers up to 218 image and
  video cells without new measurement.
- (b) Only measured optimized anchors count; all other cells abstain (D3) until the campaign.

**D6 — Windows volumes with no change time** (FAT, exFAT, some SMB). See §3.5: today their files are
hashed on every job.
- (a) *Recommended.* Record them and trust a record whose size, last-write time, volume serial and file
  index match, the same guarantee Unix FAT/exFAT already gets. Re-hash only when one of those changes.
- (b) Keep hashing on every job there.
- Risk of (a): a file rewritten with the same size and a restored last-write time is not caught. That
  needs deliberate effort; the load fails or produces wrong output, which the runtime catches.

**D7 — Metadata-only changes.** Today a chmod or a new hard link changes ctime and forces a re-hash.
- (a) *Recommended.* Use size, modification time and file identity (inode and device) as the change
  signal; ignore ctime.
- (b) Keep ctime.

**D8 — New refusals (SGA ADM-7).** ADM-7 forbids newly refusing a cell admitted today unless approved.
This design newly refuses exactly one class: **jobs whose budget is below their minimum**, on lanes that
admit them today (fail-open video, ungated training, ungated describers). Those jobs cannot complete; today
they fail later with out-of-memory or a swapped-out machine.
- (a) *Recommended.* Approve that class as one ADM-7 exception. The decision-diff lists every newly
  refused cell with its minimum and budget.
- (b) Approve per lane.

**D9 — Unrouted small utilities** stay without a minimum (§4). Confirm or name the ones to include.

## 6. Requirements

### E1 — One minimum per cell, recorded with the measurements

Every shipped cell has at most one minimum, held in the anchor store as an optimized-regime row (D1).
The row carries everything the derivation needs (component bytes, architecture facts, the measured
regime, the anchor geometry), so deriving the minimum reads no model file and needs no loaded model.

The memory matrix publishes, for each cell, the minimum at the anchor geometry, its basis (`measured`,
`anchor_derived` or `none`) and the source capture.

**Accept:** for a cell with an optimized row, the minimum for a request is computed from the packaged store
and the request alone, in a test with no model directory present; the matrix row for that cell shows the
same bytes.

### E2 — Anchors cover every job kind

The anchor schema gains the geometry axes each job kind needs, keeping two anchors per cell and deriving
everything else:

| Job kind | Geometry axes | Derivation |
|---|---|---|
| Image | width, height, batch, references | Existing image law (`MemoryAnchor::derive_image_phase_peaks`) |
| Video | width, height, frames | Existing video law (`derive_video_phase_peaks`) |
| LLM / VLM | prompt + output tokens, image tokens, batch | Weights + KV cache bytes per token × tokens (from layer count, KV heads, head width, KV dtype) + vision encoder activation; residue from the anchor |
| Training | resolution, batch, adapter rank or full | Weights + trainable-parameter optimizer state + activation scaled in pixels × batch; residue from the anchor |
| Audio | duration or tokens | Linear in tokens; residue from the anchor |

A request outside what the law can derive (different transformer variant or decoder, the cases
`memory_anchor.rs` already refuses to derive) has no minimum and falls under D3.

Two request features add to the cell's minimum rather than needing cells of their own:

- **Overlays** (LoRAs, IP-Adapter, control weights) add their recorded byte size, taken from the LoRA or
  import record, never from a file read. The H3 `lora` regime rows check that this addition holds.
- **Imported checkpoints** of a known family use that family's cell at the same tier, adjusted by the
  difference between the import record's weight bytes and the family's component bytes.

**Accept:** a fixture anchor of each job kind derives a minimum at two request geometries, and the larger
geometry yields the larger minimum.

### E3 — The minimum check runs before the source guard

For every routed job, the worker computes the minimum and probes the budget **before** the source guard
runs, using only the job payload, the packaged catalog and the anchor store. If the budget is below the
minimum, the job is refused there: nothing is resolved, verified, downloaded, evicted or loaded.

This builds on SW-F352's Plan phase: the minimum check is an `AdmissionPhase::Plan` evaluation through
`AdmissionPipeline` with a single candidate, so its refusal is the existing typed `AdmissionRefusal`.

When the request did not pick an exact tier, the existing Candle down-tier may still choose a lighter one
down to the request's quality floor. The check then uses the smallest minimum among those tiers; the tier
itself is still chosen later, as today.

**Accept:** a job whose minimum exceeds the budget is refused with no file read and no download attempt
(asserted by a source guard and download stub that fail the test if called); the refusal names the
model, tier, backend, minimum bytes, budget bytes and basis.

### E4 — The API refuses at submit when it can know

Where the API and the worker share the machine (desktop, co-located MLX), the API runs the same minimum
check at submit and refuses before queueing. Where the worker is remote, the API defers to the worker, as
Iris training does today (`admit_iris_training_api`).

**Accept:** on a co-located host, a submit whose minimum exceeds the budget returns the typed admission
refusal and creates no job.

### E5 — Above the minimum, no memory refusal

When the budget covers the minimum, admission does not refuse for memory (D4). The lane's ladder chooses
the cheapest-cost composition that fits; if none of the lane's own candidates fits, admission selects the
optimized composition. Tier is never changed. The job's memory stamp (`advanced.memoryStrategy`, one
writer per SGA ADM-5) records the minimum, its basis and the selected composition.

**Accept:** for one cell per job kind, a budget one byte above the minimum is admitted with the optimized
composition, and one byte below is refused (E3).

### E6 — Every lane runs the optimized composition it is admitted to

A lane that can be admitted at its minimum must be able to execute the optimized composition: every
memory optimization its provider implements, engaged at once. Where a lane today cannot select that
composition (for example the MLX residency weights floor, or LLM lanes without a residency ladder), the
lane gains it.

**Accept:** for each lane in §4, a weights-free or tiny-fixture test shows the lane builds the optimized
composition when admission selects it. Real-weight confirmation is the campaign's (E9).

### E7 — Measurements are trusted as recorded

The minimum check never reads loader-closure digests, currency, `is_current` or a stale reason. A pin
bump changes no minimum.

**Accept:** a test with a deliberately stale anchor admits and refuses exactly as with a current one.

### E8 — Verification runs once per model and stays valid until the model changes

A model's files are verified at most once and the record stays valid until the model changes. "Changes"
means: the catalog revision changes, the file set changes, or a file's content changes as detected by its
size, modification time and file identity (D6, D7).

- The cache keys a record on the file's identity (device and inode on Unix; volume serial and file
  index on Windows), not its absolute path, so moving or renaming a model folder within a volume keeps
  its records valid and a hard link shares its target's record. Where the file system reports no stable
  identity, the realpath key stays.
- Download completion writes the record for the files it verified, after the rename into place.
- Model import writes the record for the hashes it computed.
- Windows volumes with no change time are recorded under D6; ctime is dropped from the match under D7.
- A file with a future modification time is recorded. Any later write sets its modification time to the
  current time, which differs from the recorded future time, so the change is still detected.
- When the record store cannot be written, the worker writes records to a fallback location under its
  own data directory and logs that once, instead of hashing on every job.

**Accept:** after one verification, a second job on the same model performs no hash, including after a
folder move within the volume, a chmod, a completed `.partial` download, an import, and on a Windows
FAT/exFAT fixture; changing one byte of a file (with a new modification time) causes exactly one re-hash.

### E9 — Every shipped cell has a minimum at feature end

At feature completion, every cell of every lane in §4 has a measured optimized anchor, or an approved
reason it cannot have one. Where a cell has no anchor at all, the same capture run also records its
resident anchor, so the cell has both anchors the evidence rule calls for. Captures run once, at the end,
on the CUDA and Mac runners through the existing campaign workflow.

This is a completion criterion of the feature, not a CI check: nothing fails a build when a new model
lands without an anchor (D3 covers it at runtime).

**Accept:** the regenerated matrix lists a minimum with basis `measured` for every shipped cell in §4, or
the approved reason.

### E10 — Existing behaviour is kept wherever this design does not change it

- Budget probes, eviction credit, OS reserve and probe-unavailable postures stay as SW-F352 declared them
  (SGA ADM-2, ADM-8).
- New refusals are exactly the D8 class, listed by the decision-diff.
- The Run-phase recheck after load stays.

**Accept:** the SW-F352 decision-diff suite shows no new refusal outside the D8 class.

## 7. Feature acceptance tests

1. **AT1, refuse before files.** On a CUDA runner and on a Mac runner, a job for a cell whose minimum
   exceeds the budget is refused within one second of claim, with no download, no file verification
   and no eviction in the job log. The existing small-machine emulation caps
   (`SCENEWORKS_CUDA_VRAM_CAP_GB`, `SCENEWORKS_MLX_MEMORY_CAP_GB`, `admission/budget.rs:126-144`) set the
   budget.
2. **AT2, admit at the minimum.** For one image, one video, one LLM and one training cell, with the budget
   capped just above the measured minimum, the job completes with the optimized composition stamped.
3. **AT3, verify once.** Two consecutive jobs on the same freshly downloaded model: the second job's log
   shows no hashing. Repeated after moving the model folder.
4. **AT4, coverage.** The final matrix shows a measured minimum for every shipped cell in §4 (E9).
5. **AT5, no unapproved refusals.** The decision-diff over the public cells shows new refusals only in the
   D8 class.

## 8. Relationship to other work

- **SW-F352 (SGA APP-4), complete.** Provides `AdmissionPipeline`, `BackendBudget`, postures, typed
  refusals, the single stamp writer and the route inventory. This design changes the *input number* and
  the *timing*; it reuses all of that. SW-7402 (validate evidence before `AdmitOnProbeUnavailable`) stays
  its own bug.
- **SW-F394 (Qwen4 describer), in flight.** Its pre-unload refusal and `TieredDescriber` table are kept;
  the minimum check moves the refusal earlier, in front of the source guard. SW-F394 should merge `main`
  first and keep the describer inside `AdmissionPipeline`.
- **Shared Generation Architecture.** ENG-13 later migrates memory-contract data into the engine; the
  anchor rows defined here are what it migrates for these cells.
