# Minimum-memory admission: requirements

**Status:** draft 0.8, **approved by Michael on 2026-12-06**. Tracked in CodeGraph as feature **SW-F398**
(items SW-7417 to SW-7427; mapping in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) §2). Decisions D1–D13
are in §5. Review dispositions are in [REVIEW_LOG.md](REVIEW_LOG.md).

**Code baseline:** SceneWorks `main` at `f9dd64cb4f` (2026-12-05). This baseline already contains SW-F352,
the shared admission pipeline (PR #3608, merged as `1bb520942c`). The first trace of this problem was taken
on `feature/sw-f394-qwen4-image-describer`, which predates that merge; every current-state claim below was
re-checked on `main`.

## 1. What Michael asked for

Michael stated the intended design while reviewing SW-F394 (the Qwen4 image describer):

1. The memory-ladder measurements record each model's **absolute minimum memory**, and that number
   **gates admission**.
2. Admission on that number runs **from catalog data alone**, before anything checks or fetches a model
   file.
3. **File checks run once per model** and stay valid until the model changes.

This applies to every job lane that loads a model: image (Candle and MLX), video, LoRA and full fine-tune
training, every describer (including Rewrite and FilmPlan on Qwen3.8-27B), the MiniMax-H3 prompt expander,
VisionCaptioner, JoyCaption, and the other model-loading lanes in §4.

Standing rules this design keeps:

- Memory evidence is **two measured anchors per model quant** (§2): fully resident and fully optimized.
  Every composition between them, every request geometry and every job mode is **derived**, never measured
  on a grid and never derived from one anchor alone. Michael changed the rule from one anchor to two some
  months ago and restated it on 2026-12-06. It is written in `FEATURE_DEVELOPMENT.md` (memory-fit matrix:
  measure the lowest- and highest-memory fits, estimate between) and in the SW-F363 regime rows, but the
  runtime store and derivation code still follow the one-anchor design (§3.3). `AGENTS.md` states it only for a new model's
  fit matrix; PR #3618 rewrites that bullet as the general rule.
- A still-image model quant may add one optional `resident_large` measurement: the fully resident composition
  at a strictly larger size. It only prices larger resident requests from the measured per-pixel growth and is
  never a resident, optimized or minimum anchor (`AGENTS.md`, two-anchor memory rule).
- **No new refusals** (D8). The minimum never refuses a job that today's admission runs; such a job runs
  and the user is warned it may run out of memory. Where today's refusal rule reads only catalog data, the
  refusal moves in front of any model file; where it reads model files, the user is warned at submit and the
  refusal stays where it is today (D12).
- **No new memory gates** beyond this admission rule: no CI check, lint, coverage assertion or invariant
  that requires an anchor to exist.
- **The runtime never demotes a stale measurement.** A pin bump or a changed loader closure changes nothing
  at runtime; staleness only tells the capture tooling what to re-measure.
- Measurement campaigns run **once, at the end** of the feature, on the CI runners, never on Michael's dev
  Mac without a loan.
- Quantization tier is a creative choice. This design never changes a tier the user picked (see D10 for a
  request that did not pick an exact tier).

## 2. Terms

| Term | Meaning in this document |
|---|---|
| **SW-F352** | The completed CodeGraph feature (part "APP-4" of the Shared Generation Architecture, "SGA", in `docs/architecture/shared-generation-architecture/`) that routed every lane's memory decision through one `AdmissionPipeline`. Its requirements are numbered ADM-1…ADM-8; ADM-7 forbids newly refusing a request that is admitted today unless Michael approves the exception. |
| **Model quant** | One (catalog model, quant tier, backend, transformer variant, decoder) combination: the unit the two anchors are measured for. A variant or decoder that loads different weights is a different model quant; job mode is not part of it. |
| **Cell** | One (catalog model, quant tier, backend, job mode, transformer variant, decoder) combination: the unit admission prices. Every cell of a model quant is derived from that model quant's two anchors. Backend is Candle/CUDA or MLX/Metal. Job mode is text-to-image, edit, image-to-video and so on. This matches the identity the anchor lookups already refuse to cross (`candle_memory_strategy/estimates.rs:663-665,695-703`, `memory_anchor.rs:41-44`). |
| **Request geometry** | The size of the work inside a cell: image width, height and batch; video frames; reference count and size; LLM prompt, output and image tokens; training resolution, batch and adapter rank. |
| **Anchor geometry** | The request geometry at which an anchor was captured. |
| **Equivalent measure** | A memory optimization that SW-F352 lets admission choose on its own because it keeps the requested output within a recorded quality bound (`FeatureClass::Equivalent`; `crates/sceneworks-core/src/admission/features.rs:155-173`). Tiled decode, chunked attention, staged residency and windowed transformer residency are examples. Recipe and diagnostic features are not. |
| **Optimized composition** | Every equivalent measure the engine implements for the cell **today**, engaged at once. |
| **Resident anchor** | A measured peak of the model quant with no memory optimization engaged (the `:resident` regime row). For an engine that stages every request (`enginesThatAlwaysStage` in `config/anchor-lane-default-strategy.json`; today MLX `minimax_h3_image`), its staged composition is the resident anchor. The Candle lane-default base row, which engages staged residency, is not the resident anchor. |
| **Optimized anchor** | A measured peak of the model quant in its optimized composition. The store's `optimized` regime (`memory_calibration.rs:574-581`) is the slot for it. Where the engine implements no equivalent measure, one capture is both anchors. A speed feature that raises peak memory (E11) is left out of the optimized composition and engaged in the resident anchor. |
| **Today's refusal rule** | Each lane's memory refusal decision as it is at `f9dd64cb4f`, with its own inputs (its constants, tables and estimates). It is kept unchanged as the only condition under which a memory refusal can happen (D8); the minimum never feeds it. |
| **Minimum** | The memory the request needs in the cell's optimized composition at the request geometry. It is the least memory the job can run in. |
| **Basis** | Where a minimum came from: `measured` (the optimized anchor at its own geometry), `anchor_derived` (scaled from an anchor), `floor` (a declared value kept from today's tables) or `none` (no minimum). These are `EvidenceBasis` values from SW-F352 (`admission/posture.rs:29-43`). |
| **Capacity** | The most memory the machine could ever give a job: device VRAM total (Candle) or unified memory total (MLX), less the reserve SW-F352 already applies. |
| **Live budget** | What SW-F352's `BackendBudget` probe reports now: free VRAM or unified memory, plus memory the worker can reclaim by evicting its own idle cached models. |
| **Source guard** | The worker's pre-handler model-source step in `run_utility_job_inner` (`crates/sceneworks-worker/src/utility_dispatch.rs:348-425`): it resolves model files, re-verifies resolved bundles, and downloads missing files. |
| **Binding capture** | The API's submit-time step `capture_portable_model_binding` (`apps/rust-api/src/jobs.rs:316`; also `generation.rs:94`, `training.rs:14`), which hashes installed files (`portable_admission.rs:663-680`). |
| **Decision-diff** | SW-F352's test suite that compares admission decisions before and after a change over the public cells (`crates/sceneworks-core/src/admission/decision_diff_tests.rs`). |
| **Route family** | SW-F352's `AdmissionRouteFamily`: a group of routes sharing one declared posture for missing evidence and an unavailable probe (`admission/posture.rs:419-470`). A fail-closed family refuses when evidence is missing. |

## 3. Why the current system does not do this

SW-F352 put every lane's *decision* behind one `AdmissionPipeline`, but each lane still computes its *own
number*, from its own source, at its own time. The pipeline converts the legacy `(needed_gb,
available_gb)` pair to bytes and preserves the legacy boundary exactly
(`crates/sceneworks-worker/src/admission/mod.rs:36-48`).

### 3.1 No lane uses the minimum as its threshold

- The pipeline admits the first candidate that fits and refuses only when every candidate the lane
  supplied is over budget (`crates/sceneworks-core/src/admission/pipeline.rs:770-780`). Whether the
  optimized composition is among those candidates is up to each lane.
- No field states the least memory a cell runs in. The manifest schema
  (`packages/schemas/model-manifest.schema.json`) defines `candle.minMemoryGb` as the measured overall peak
  of the default (lightest) hosted tier plus headroom, `minMemoryGbByTier` as an already-padded per-tier
  floor, and `vramGbByTier` as a raw resident peak. These are hand-curated in
  `config/manifests/registry/evidence.json`; no generator writes them.
- The anchor store has a slot for the optimized anchor (`regime_anchors`), but the code never reads it:
  "never consulted by a lookup" (`crates/sceneworks-core/src/memory_anchor.rs:1960-1968`).

### 3.2 Admission runs after file checks, and often after downloads

- **Worker.** The source guard runs for every job type before any handler starts. When files are missing
  it downloads them (`ensure_hf_files_cached`, `utility_dispatch.rs:393-425`). Every memory check lives
  inside a handler, after the guard.
- **API.** Binding capture hashes installed files at submit, before any memory check.

So a machine that can never run a model can download it in full, verify it, and only then be refused.

### 3.3 The recorded numbers cannot be used without files today

- **The measurements exist.** `main` holds 426 executed real-weight captures (every JSON record under
  `docs/calibration/` and in `docs/generated/memory-calibration-evidence.json`), covering 61 models and 293
  (model, backend, tier) combinations; every memory-campaign branch on the remote is merged. Of those
  combinations, **84 have a capture with every measure the engine implements for that model engaged** —
  a fully optimized measurement — 147 were captured only in resident, staged or partly bounded
  compositions, and 62 have no implemented-measure row in the generated matrix to classify them against.
  The per-combination table is in [evidence/executed-captures.md](evidence/executed-captures.md).
- **Both anchors exist for few model quants.** Counting only the 231 classified combinations, with
  "resident" meaning a capture with nothing engaged (or the staged capture of an engine that always stages):
  54 have both anchors, 85 have only the resident anchor, 30 only the optimized anchor, and 62 have
  neither (their only captures are Candle lane-default staged rows). Of the 54, 44 are combinations whose
  engine implements no measure, where one capture is both anchors; **10 are real resident-and-optimized
  pairs**: `flux2_dev`, `flux_dev` and `flux_schnell` Candle q4; `ltx_2_5` MLX bf16; `minimax_h3_image` MLX
  bf16, q4 and q8; `qwen_image` MLX bf16, q4 and q8. Per combination: the "Resident" column of
  [evidence/executed-captures.md](evidence/executed-captures.md).
- **The runtime store does not hold them, and the code still follows one anchor.** `config/memory-anchors.json` keeps one derivation anchor per
  cell, and the image law needs that anchor to be unbounded (next bullet), so the extractor keeps the
  resident or staged capture and leaves deeper captures in the corpus. The store has 331 image and video
  combinations (157 Candle, 174 MLX): 218 with a derivation anchor (37 of those carry an
  `underivedReason`) and 113 `analyticOnly` (93 with no retained evidence). Only 7 of its rows are fully
  optimized captures: six `minimax_h3_image` regime rows and one `ltx_2_5` MLX bf16 anchor. The matrix
  shows bounded rungs as "Anchored" because it **derives** them from the one anchor, not because they
  were measured. The regime rows that hold the second anchor exist for `minimax_h3_image` only (commit
  `a32a72c37e`), and the lookups never read them. The `memory_anchor.rs` module header and
  `docs/memory-strategy-contract.md:80-95` still describe one anchor plus analytic derivation as
  self-sufficient.
- **Job kinds.** The store has no rows for LLM and vision-language models, training or audio; its schema
  covers the image and video routing catalog only (`memory_anchor.rs:24-33`). Some of those models have
  hand-entered numbers in `evidence.json` instead (for example `minMemoryGbByTier` for the describers;
  Qwen4's are marked `measured: true` on the SW-F394 branch), and Iris training has its constant table.
  Peak memory reported by other real-weight runs (Tier 2 A/B, acceptance and real-weights workflows) is
  not recorded in any evidence file.
- **The law cannot scale an optimized anchor.** The image law returns nothing for an anchor measured with
  tiled decode, chunked attention or a windowed transformer (`memory_anchor.rs:4556-4561`, MLX
  `:4680-4686`); this is deliberate, and the video law has the same guard (`:46-52`). It derives an
  optimized *request* from a resident or staged anchor, pricing the bounded phases from architecture
  bounds.
- **The law's inputs come from files.** It takes component bytes and architecture facts as arguments. No
  packaged row carries component bytes ("every packaged row is `None`", `memory_anchor.rs:2650-2656`); the
  worker supplies them from the provider contract, which is built from a `LoadSpec` over a weights
  directory (`memory_route_registry.rs:1405-1410`) or, for video, from the loaded generator
  (`video_admission.rs:2381`). The catalog has no file sizes either: the schema's `sizeBytes`
  (`model-manifest.schema.json:36-40`) is unused in `builtin.models.jsonc`.
- **Overlays.** The LoRA record has no size field. Adapter bytes come from prepared file pins
  (`image_jobs/base_admission.rs:511-524`) and depend on engine and tier (`adapters.rs:154-173`).

### 3.4 Lane by lane

| Lane | Number compared today | When it runs | Without evidence |
|---|---|---|---|
| Image, Candle (incl. `ImageDetail`) | `predicted_peak_gb` (`vram_gate/budget.rs:142-161`): `vramGbByTier` + headroom, else `minMemoryGbByTier`, else `minMemoryGb`; the shared selector also derives from anchors (`candle_memory_strategy/estimates.rs:513,678`) | After `resolve_weights_dir` and `LoadSpec` (`image_jobs/candle.rs:638-2520`); Run recheck in the cache closure (`:3066`) | Unmeasured tier is `Unknown`, which counts as fitting (`image_jobs/memory.rs:383-384`) |
| Image, MLX | Asset bytes (provider footprint, else `sum_safetensors_bytes`) + area-scaled activation headroom (`mlx_fit_gate/calibration.rs:559`, `residency.rs:995`), plus anchor-derived and calibration candidates (`mlx_fit_gate/evidence.rs:551-629`). `mlx.minMemoryGb` is never read for images. | After `resolve_weights_dir` and per-tier `prepare` (`image_jobs/mlx.rs:368-993`); Run recheck after load (`:1358`, `:1500`) | Anchor guards fail open to the weights floor (`evidence.rs:563-571`) |
| Image, imported checkpoints | On-disk weight bytes + overlays + headroom (`image_jobs/base_admission.rs:277-345`, `:559-581`) | After the prepared `LoadSpec` | Floor only |
| Video, Candle Wan | `predicted_peak_gb` + adapter bytes (`vram_gate/video.rs:450-479`), else an on-disk weights floor (`:366`) | Pre-load, after the snapshot is resolved; `wan_weight_bytes` reads disk eagerly (`video_jobs/candle.rs:844-848`) | Weights floor |
| Video, MLX and native | Ladder over the loaded provider contract (`video_admission.rs:1655-1656`), the one fitted curve in `video-memory-curves.json` (`ltx_2_3` MLX q8 text-to-video) or anchors | **After model load** (`video_admission.rs:2024-2052`, `:3194`; caller `video_jobs/wan.rs:3747`) | **Admits** with no memory context (`video_admission.rs:22-27`, `:2382-2423`), except H3 on CUDA and the fail-closed families (H3, SCAIL-2, VACE-Fun) |
| Video, SVD / Mochi | Hard-coded constant (`fit_gate::SVD_VALIDATED_PROFILE_MIN_VRAM_GB`, `fit_gate.rs:258`) / on-disk bytes of present co-requisites (`video_jobs/mochi.rs:284-292`) | Before snapshot (SVD); before tier download (Mochi) | Mochi admits with no directory |
| Training, Iris-3B | Hard-coded `IRIS_MEMORY_FLOORS_GIB`, 18 rows keyed by backend, artifact (adapter, full, full with activation checkpointing) and resolution; the 6 adapter rows are declared, not measured; the floor is one rank's floor plus the REPA teacher, times the ranks sharing the busiest device (`sceneworks-options/src/training_validation/iris.rs:431-461`; `training_jobs.rs:3723-3732`) | Worker: before install check and load (`training_jobs.rs:3735`); API: at submit (`apps/rust-api/src/training.rs:3030`, `iris_curricula.rs:212`) | Refuses (fail-closed family) |
| Training, every other LoRA family, full fine-tune, ControlNet | **None.** The worker only evicts resident engines (`training_jobs.rs:3559-3565`). The dead full fine-tune gate was deleted (commit `9b15f59f46`). | — | Admits |
| Describer, Qwen3.8-27B batch describe | `minMemoryGbByTier` (MLX) / `predicted_peak_gb` (Candle) via `admit_batch_describe_qwen38` (`admission/utility.rs:317-381`), basis `floor` | After source guard and file-presence check (`batch_describe_jobs.rs:2537-2545`) | Admits |
| Describer, Loop | `minMemoryGbByTier` via `fit_gate::fit_decision`, outside the pipeline (`loop_utility.rs:75-115`) | After snapshot file check (`:68`) | — |
| Rewrite, FilmPlan (Qwen3.8-27B), H3 expander, VisionCaptioner, JoyCaption | **None** (`prompt_refine_parse.rs:286-320`; `prompt_refine_jobs.rs:1084-1095` only evicts; `batch_describe_jobs.rs:2523-2531`, `:2569-2574`). JoyCaption has no evidence entry. | — | Admits |
| SenseNova VQA and interleave | `mlx.minMemoryGb` and declarations (`sensenova_jobs.rs:193-258`) | After source guard | MLX admits unpriced |
| Audio (YuE, YuE2) | Lane-local host and device numbers (`admission/audio.rs`) | After source guard | Per family |
| Not routed | SAM3 segmentation, video and dataset upscale (SeedVR2, Real-ESRGAN), ControlNet training, training caption outside Loop, CLIP analysis, prompt refine, model convert (`admission/mod.rs:302-390`) | — | Admits |

SW-F394 (unmerged) adds a refusal **before unloading** cached engines for Qwen4 (`refiner_cold_load_free_gb`
with `needed_gb`), still after the source guard. Merging `main` into SW-F394 conflicts in
`batch_describe_jobs.rs` (`qwen38_fit_refusal` vs `describer_fit_refusal`) and `refine_model_cache.rs`
(`candle_refiner_budget`); taking SW-F394's side as-is would move the describer back outside
`AdmissionPipeline`.

### 3.5 File verification

`VerifiedSourceCache` (`crates/sceneworks-core/src/verified_source_cache.rs`) already hashes a file once and
reuses the verdict while the file's stamp is unchanged. API admission and the worker share its store
(`<data_dir>/models/portable-attempts/.verified-sources`, `:61`). It covers files read in place: portable
bindings, the resolved-cache bundles the source guard re-verifies, Hugging Face snapshot entries, and training
and Iris curricula sources. The cache keys each record on `sha256(realpath)` (`:173-175`). The stamp is size,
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
Windows FAT/exFAT/SMB volumes and future-dated files (every job), an unwritable store (every job), and one
avoidable re-hash after a move, a metadata change, a partial download or an import.

`SourceStampV1` is also used by `resolved_cache/produced.rs` and `model_artifacts/provenance.rs`. Changes in
this design apply to `VerifiedSourceCache` only.

## 4. Scope: which lanes

Every job type that loads a model with a meaningful memory footprint gets a minimum and both checks (§6):

- **Image:** every `ImageRoute` (MLX) and `CandleImageRoute` (Candle), including image detail, bespoke
  edit and control, imported checkpoints, MOSS, InstantID, SenseNova, Iris restoration and depth, DLSS 5 and
  StarVector.
- **Video:** every `VideoRoute` and `CandleVideoRoute`, including SVD, Mochi, H3, SCAIL-2, VACE-Fun and video
  upscale (SeedVR2).
- **Training:** LoRA training for every trainable family on both backends, full fine-tune, Iris-3B training
  and ControlNet training.
- **Language and vision-language:** tiered describers (Qwen3.8-27B; Qwen4-35B-A3B once SW-F394 merges),
  Loop, Rewrite, FilmPlan, the MiniMax-H3 prompt expander, VisionCaptioner, JoyCaption, training caption,
  prompt refine (Anubis), SenseNova VQA and interleave.
- **Audio:** YuE, YuE2 and its transcription.
- **Other model jobs:** RefMod extraction, SAM3 segmentation, dataset upscale.

D9 settles the rest: small ONNX utilities (person and pose detection, SCRFD and ArcFace), CLIP analysis
(`ImageAiAnalysis`, `DatasetAnalysis`, `CatalogAnalysis`) and model convert (`ModelConvert`, which converts
LTX weights).

## 5. Decisions for Michael

Each decision lists the options and the recommendation the drafts carried. **Michael decided all eleven on
2026-12-06:** the recommendation for D1–D6, D9 and D10; option (b) for D7; for D8 and D11 an answer outside
the listed options, recorded under each. The requirements in §6 follow these decisions. D12, new in draft
0.6, is decided (a). D13, new in draft 0.7, is decided: restart the worker, never terminate the app.

**D1 — Where the minimum lives.**
- (a) *Recommended.* The checked-in anchor store `config/memory-anchors.json`. The store is packaged into the
  binary (`PACKAGED_MEMORY_ANCHORS`, `include_str!`), validated byte-for-byte against the retained capture it
  came from, and already has the regime axis. The generated memory matrix (`docs/generated/memory-matrix.md`
  and `.json`) publishes the same number per cell for people to read. The runtime never reads the matrix.
- (b) A new field in `config/manifests/registry/evidence.json`: a second hand-maintained copy of a measured
  number, the drift pattern SGA is removing.
- (c) The runtime reads `memory-matrix.json`, a generated file of about 236k lines that holds no byte
  minimum today.
- Michael said "in the memory matrix". Under (a) the matrix shows the minimum; the store is where both the
  matrix generator and the runtime read it.

**D2 — Which geometry the minimum is taken at.**
- (a) *Recommended.* Scale to the **request** geometry. A 2048² image or a 10-second video needs more than
  the anchor's 1024² or 5-second geometry, even fully optimized.
- (b) One number per cell at the anchor geometry. It admits large requests that cannot fit and refuses small
  requests that could.

**D3 — A cell or request with no minimum.**
- (a) *Recommended.* Both checks abstain, the job's memory stamp records basis `none`, and the lane's
  current admission runs unchanged. No job that runs today is refused for lack of a measurement. This is the
  state while the feature is delivered and for models added later; E9 requires every shipped model quant to
  have both anchors before the feature completes.
- (b) Refuse until measured. Every unmeasured cell becomes unusable at once.
- (c) Use total weight bytes as a stand-in. Wrong for compositions that stream transformer blocks: their
  true minimum is **below** total weight bytes, so this refuses jobs that fit.

**D4 — What happens when the live budget covers the minimum.**
- (a) *Recommended.* The job is **not refused for memory** at any phase. The lane's existing ladder still
  picks the cheapest-cost composition that fits; when none of the lane's own candidates fits, admission
  selects the optimized composition instead of refusing.
- (b) The minimum check is only an additional early refusal; the lane's estimate can still refuse above the
  minimum. This keeps today's refusals in lanes whose ladder never reaches the optimized composition, for
  example the MLX residency weights floor.
- Risk of (a): a minimum that is too low lets a job start and run out of memory. On CUDA that is a
  catchable allocation failure. **On a Mac it is not clean:** unified-memory overcommit shows up as swap,
  a GPU watchdog kill, or a kernel panic of the whole machine. Approving (a) accepts that risk for a
  minimum with basis `anchor_derived`; a `measured` minimum carries it only for geometry scaling.

**D5 — Interim minimums before the campaign.** This is about the feature branch before MMA-9 only. The
two-anchor rule (§1) governs the end state either way: one-anchor derivation never stands as final
evidence.
- (a) *Recommended.* Where a model quant has a resident or staged anchor but no optimized anchor, the
  existing law derives the optimized composition from that one anchor once its row carries component bytes
  and architecture facts (E1). That value serves as the minimum with basis `anchor_derived` until the
  campaign measures the optimized anchor. It can cover the 181 image and video combinations whose anchor
  is derivable, without new measurement.
- (b) Only measured optimized anchors count; all other cells abstain (D3) until the campaign.

**D6 — Windows volumes with no change time** (FAT, exFAT, some SMB). Today their files are hashed on every
job.
- (a) *Recommended.* Record them and trust a record whose size, last-write time, volume serial and file index
  match, the same guarantee Unix FAT/exFAT already gets.
- (b) Keep hashing on every job there.
- Risk of (a): a same-size rewrite that restores the last-write time is not caught there.

**D7 — Metadata-only changes.** Today a chmod or a new hard link changes ctime and forces a re-hash. The code
treats ctime as the signal that catches a same-size rewrite that restores the modification time
(`checkpoint_plan_store.rs:419-422`).
- (a) Keep ctime. *Recommended.* The cost is one re-hash after a chmod or a new hard link, which is rare.
- (b) Drop ctime from the `VerifiedSourceCache` match. Risk: a same-size in-place rewrite that restores the
  modification time (`cp -p`, `rsync -t`, re-extracting an archive) is no longer detected on APFS, ext4 and
  NTFS. The load then fails or produces wrong output.
- **Decided: (b).** Michael: "Drop ctime, the risk is low, these are the users files and the user's
  machine." 

**D8 — New refusals under SW-F352's ADM-7.** This design newly refuses requests whose budget is below their
minimum. Two kinds:
- On lanes that admit today without a number (fail-open video, ungated training, ungated describers): these
  jobs would run out of memory or swap.
- Where an `anchor_derived` minimum, widened by `ANCHOR_ALLOCATOR_ENVELOPE_MARGIN`, exceeds the lane's
  current estimate (for example Candle, where an unmeasured tier counts as fitting today): some of these
  jobs would have completed.
- (a) *Recommended.* Approve both as one ADM-7 exception class. The decision-diff lists each newly refused
  cell with its minimum, budget and basis, the measured and derived kinds separately, and the refusal latency
  ADM-7 asks for.
- (b) Approve only the measured kind; derived minimums never refuse, they only select compositions.
- **Decided: neither. No new refusals.** Michael: "No new refusals. Let it run out of memory. I'm not going
  to refuse on a guess. We should however warn the user that running out of memory is a possibility." A
  request below its minimum is refused only where today's admission refuses it too; every other such
  request runs with an out-of-memory warning (E5). ADM-7 holds with no exception class. This also settles
  D4's risk: on a Mac an out-of-memory run can mean swap, a GPU watchdog kill or a kernel panic, and the job
  runs anyway, with the warning.

**D9 — Lanes outside §4.** Small ONNX utilities, CLIP analysis and model convert.
- (a) *Recommended.* Add model convert (it holds large LTX weights in host memory); leave the ONNX and CLIP
  utilities unrouted, as SW-F352 classified them.
- (b) Add all of them. (c) Add none.

**D10 — A request that did not pick an exact tier.** The Candle down-tier (`image_jobs/candle.rs:1140-1150`)
today moves such a request to a lighter tier when the requested tier's estimate does not fit.
- (a) *Recommended.* Keep the requested tier and run it in a cheaper composition while its minimum fits;
  down-tier only when the requested tier's minimum does not fit, as far as the request's quality floor.
  Tier stays the creative choice; memory is solved by compositions first.
- (b) Keep today's down-tier order: lighter tier first, then compositions.
- **Decided: (a)**, made precise in review round 3: down-tier only to an installed tier between the
  request's quality floor and the requested tier whose minimum fits, and never below the tier today's
  chooser would pick. Which tiers are installed is known only after resolution
  (`image_jobs/memory.rs:257-275`), so the down-tier choice is made there, never before the source guard, and
  never triggers a download of another tier. When no tier's minimum fits, D8 applies to the requested
  tier.

**D11 — Optimizations the engine does not implement yet.** For some lanes (for example LLM layer streaming,
trainer block swap) the engine may lack an equivalent measure that would lower the minimum.
- (a) *Recommended.* The minimum is defined by what the engine implements today. A new engine optimization
  is a separate feature Michael decides on; it is not part of this one.
- (b) Add the missing optimizations inside this feature.
- **Decided: (b), widened to speed.** Michael: "If we can identify new optimizations, that includes speed
  optimization as well as memory, we create a new task and implement. If I'm going to go through this pain
  of remeasuring a whole bunch of models, I want these running as fast and efficient as possible." E11 adds
  a survey of memory and speed optimizations; each one found becomes its own task in this feature, and the
  campaign measures after they land.

**D12 — Lanes whose refusal rule reads model files.** (Raised by review round 3.) Today's refusal rule
reads only catalog data for Iris training, the Qwen3.8 describer, Loop, SenseNova and SVD. For Candle and
MLX image, and every video lane except SVD, it reads model files or the loaded model (E3 table). Under D8
those lanes cannot refuse before the files are checked, so a machine that can never run a model still
downloads it before today's refusal.
- (a) *Recommended.* Warn, then keep today's refusal where it is. The API's submit warning (E4) reaches the
  user before the job runs, so the user can cancel before any download. This is D8 as stated.
- (b) Refuse before any file when the machine's **capacity** (not its live budget) is below a **measured**
  minimum. It stops the download on a machine that measurement says can never run the request. It is a
  new refusal wherever today's rule would have admitted, so it needs an exception to D8.
- (c) Hold the job before its download and ask the user to confirm, showing the minimum and the download
  size. No refusal, but a new step in the queue that waits on the user.
- **Decided: (a)** (Michael, 2026-12-06).

**D13 — Last-resort termination of the Mac worker.** (Raised with E12.) E12 stops a job cooperatively,
through its cancel flag at the engine's next eval point, when system memory pressure turns critical. One
engine eval can allocate a lot before it returns, so pressure can stay critical after the cancel.
- (a) *Recommended.* If pressure stays critical for a short grace period after the cancel (about 10
  seconds; the exact value set in MMA-11), the desktop app, a separate process, terminates the worker
  sidecar and restarts it. Risk: a signal during a Metal command buffer has wedged the Mac's GPU client
  until reboot before (2026-08-17). A kernel panic also ends in a reboot, and loses unsaved work in every
  app.
- (b) Never terminate. Rely on the soft limit and the cooperative stop; a burst inside one eval can still
  freeze or panic the Mac.
- **Decided: (a), worker only.** Michael: "Restart the worker, but never terminate the app." The MLX
  worker is already its own process: the desktop app launches the API binary a second time in worker mode
  (`SCENEWORKS_WORKER_ONLY=1`, `SCENEWORKS_GPU_ID=mlx`; `apps/desktop/src/setup.rs:84-87`, `:2300-2325`) and
  supervises it. The last resort terminates that process only, and the supervisor restarts it. The desktop
  app and the API sidecar are never terminated.

## 6. Requirements

### E1 — Two anchors per model quant, recorded with the measurements, usable without files

Every shipped model quant has two anchor rows in the anchor store (D1): a resident anchor and an optimized
anchor. The minimum of every cell of that model quant is its optimized anchor, scaled by E2. Before the
campaign, a model quant missing its optimized anchor uses the interim minimum of D5. The extractor
promotes every resident and fully optimized capture already in the corpus (139 resident and 84 optimized
combinations in [evidence/executed-captures.md](evidence/executed-captures.md)) to anchor rows, so existing
measurements are used before anything is re-captured. Candle lane-default staged rows stay in the store as
recorded captures and serve as D5 interim sources; they are not one of the two anchors.

Compositions between the two anchors (the ladder's partly optimized rungs) are derived from both anchors:
the existing per-phase law starts from the resident anchor and takes each bounded term the composition
engages from the optimized anchor's measured phase, in place of today's architecture-bound estimate. A
derived value then lies between the two anchors' peaks at the same geometry; the matrix reports any that
does not, as a report, never a check. Every anchor row the
minimum uses carries the facts the law needs: component bytes at the row's tier, architecture facts, the
measured composition, the anchor geometry and the cell identity. The capture and extraction tooling writes
them; it may read model files and configs while doing so. The runtime reads none.

The lookups read both anchors wherever the store keeps them (`regime_anchors`, and ordinary anchors that
are a resident or fully optimized capture, like `ltx_2_5` MLX bf16). Each row says which anchor it is, so
no row can stand in for the other anchor.

The memory matrix publishes, for each cell, the minimum at the anchor geometry, its basis and its source
capture. Where a cell has both anchors, the matrix also reports how far the resident-derived minimum is from
the measured one. That figure is a report, never a check.

**Accept:**
- For a cell with each basis, a test computes the minimum from the packaged store and a request payload
  with no model directory present; the matrix row shows the same bytes.
- For a model quant with both anchors, a partly optimized composition derives to a value between the two
  anchors' peaks.

### E2 — The minimum scales to the request geometry for every job kind

The law gains a scaling rule for a measured optimized anchor: per phase, the bounded terms (the transformer
window, the decode tile, the attention chunk) do not depend on geometry and are kept from the anchor; the
terms that do (latents, conditioning tokens, retained state, KV cache, activations) are scaled from the
anchor geometry to the request geometry. Each job kind states its geometry axes:

| Job kind | Geometry axes | Scaled terms |
|---|---|---|
| Image | width, height, batch, reference count and size | Latents and conditioning by area × batch; references by their own size |
| Video | width, height, frames | Latents by area × latent frames |
| LLM / VLM | prompt + output tokens, image tokens, batch | KV cache bytes per token × tokens (from layer count, KV heads, head width, KV dtype); vision encoder activation by image tokens |
| Training | resolution, batch, adapter rank or full or full with activation checkpointing, ranks per busiest device, teacher model (REPA) | Activations by pixels × batch; trainable parameters' optimizer state by rank; per-rank floor × ranks sharing the device; teacher added once |
| Audio | duration or tokens | Linear in tokens |

Request features that are not geometry:

- **Overlays** (LoRAs, IP-Adapter, control weights) add their recorded byte size for the engine and tier.
  LoRA and import records gain a recorded size; a LoRA not yet downloaded uses the size from its download
  metadata. With no size, the overlay part is unpriced and stamped so.
- **Imported checkpoints** of a known family use that family's cell at the same tier, adjusted by the
  difference between the import record's weight bytes and the family's component bytes.

**Job mode is derived, not measured.** Anchors are per model quant, so each job kind's rule covers its
modes: a mode's extra conditioning (edit references, an image-to-video start frame, a control image) is a
geometry term, and a component that only that mode loads adds its recorded bytes from the anchor row plus
its activation from architecture facts, with basis `anchor_derived`. Today the lookups refuse across mode
(`candle_memory_strategy/estimates.rs:663-665,695-703`); this requirement removes that refusal for modes of
the same model quant.

A request the law cannot scale (a different variant or decoder, which is a different model quant) has no
minimum and falls under D3.

**Accept:** a fixture optimized anchor of each job kind scales to two request geometries, the larger one
yielding the larger minimum, and scaling a request back to the anchor geometry returns the anchor's peak.

### E3 — The worker checks the minimum before the source guard

At claim, before the source guard runs, the worker computes the minimum from the payload, the packaged
catalog and the anchor store, and probes the live budget. Nothing is resolved, verified, downloaded,
evicted or loaded first. Reading a user's input image size for the request geometry is allowed; reading a
model file is not.

When the live budget is below the minimum, the worker refuses there only if today's refusal rule can be
evaluated exactly, on the same inputs, before the source guard, and refuses. An approximation of that rule
is not enough, because it could refuse a job today's rule admits. Otherwise the job continues with the
out-of-memory warning (E5), and today's refusal rule runs where it runs today.

| Lane | What today's refusal rule reads | Below the minimum, before the source guard |
|---|---|---|
| Iris training (worker and API) | Catalog and `IRIS_MEMORY_FLOORS_GIB` (`admission/training.rs:153`) | Refuse where the rule refuses |
| Qwen3.8 describer, Loop, SenseNova | Catalog numbers | Refuse where the rule refuses |
| SVD | The 18 GB constant (`fit_gate.rs:258`) | Refuse where the rule refuses |
| Candle image | Catalog `predicted_peak_gb` (`vram_gate/budget.rs:142-161`), but installed tiers (`image_jobs/memory.rs:257-275`) and the shared selector's `LoadSpec` over the weights folder (`:433-442`, `:816-825`, `:887`) can turn a refusal into an admission | Warn; today's rule refuses after resolution |
| MLX image | Safetensors sums, a text-encoder hash and the loaded contract (`image_jobs/memory.rs:186-195`; `mlx_fit_gate/residency.rs:288`, `:402-414`; `mlx_fit_gate/evidence.rs:617-636`) | Warn; today's rule refuses after the files |
| Video other than SVD | The loaded generator and a post-load snapshot (`video_admission.rs:2370-2420`) | Warn; today's rule refuses after load |
| Other describers and captioners, non-Iris training, audio, RefMod, utilities | Classified by each lane's item; a lane with no memory refusal today never refuses | As classified |

A refusal moved in front of the source guard compares with the budget at claim; today it compares with the
budget after the download. Memory that other processes free during a long download is therefore not
counted. This edge is accepted.

The check is an `AdmissionPhase::Plan` evaluation through `AdmissionPipeline`, so a refusal is SW-F352's
typed `AdmissionRefusal`.

**Accept:**
- A job in a "refuse" row of the table, below its minimum and refused by today's rule, is refused with no
  source guard, download or eviction call (stubs fail the test if called); the refusal names model, tier,
  backend, minimum, budget and basis.
- A job in a "warn" row below its minimum continues, carries the warning, and is refused or admitted later
  exactly as today.

### E4 — The API warns at submit, before binding capture

At submit, before binding capture, the API computes the same minimum and compares it with the **capacity**
of the machine that will run the job, not with its live budget: a job queued behind another must not be
flagged because another job is running now. On a co-located host the API reads capacity itself. For a
remote worker it uses the largest memory total among the compatible workers' reports
(`utilization.memory_total_mb`, `apps/rust-api/src/workers.rs:152-188`), as `host_capabilities` picks a
worker, and skips the comparison when none is known.

The API adds no memory refusal (D8). Today's submit-time refusals stay as they are: the geometry envelope
(`apps/rust-api/src/generation.rs:617-632`) and Iris training admission (`admit_iris_training_api`). When the
minimum exceeds capacity, the job is created and the submit response and the job's warning field carry the
warning (E5), so the app can show it before the job runs and the user can cancel it before any download.

**Accept:** on a co-located host, a submit whose minimum exceeds capacity creates the job and returns the
warning, and the minimum is computed before binding capture with no model file read; a submit whose minimum
fits capacity carries no warning.

### E5 — No new refusals; a warning below the minimum

**At or above the minimum**, admission does not refuse for memory at any phase (D4). The lane's ladder
chooses the cheapest-cost composition that fits; if none of the lane's own candidates fits, admission
selects the optimized composition.

**Below the minimum**, a refusal happens only where today's refusal rule refuses the same request (D8), at
the point E3's table names; otherwise the job runs in the optimized composition with the warning. The
Run-phase recheck after loading follows the same rule.

**Replay pins.** A request with an exact-replay rung pin (`advanced.memoryStrategy` bound as
`exact_replay_memory_pin`, `image_request.rs:650-656`) keeps today's behaviour: the pinned rung runs or is
refused with `replay_unavailable`. Admission never switches its composition.

**The warning.** It is a field of the job record, outside the payload, so it is neither a request input
nor stripped with the payload (`apps/web/src/pageJobState.js:8-15`). It holds the minimum, its basis, the
capacity or live budget it was compared with, and the phase (submit, claim or Run). The API writes it at
submit (E4); the worker updates it at claim and Run. The worker's memory stamp (`advanced.memoryStrategy`,
one writer per SW-F352 ADM-5) still records the minimum, its basis and the selected composition, and only
the worker writes it. The app shows the warning in the submit result and on the job card, in the full and
simple interfaces. It says the job may run out of memory; on a Mac, that it may slow the machine before
E12 stops it. A
request with no minimum (D3) carries no warning.

**Accept:** for one cell per job kind:
- a live budget one byte above the minimum is admitted with the optimized composition and no warning;
- one byte below, on a request today's rule admits, the job runs and its job card shows the warning;
- one byte below, on a request today's rule refuses, the job is refused at the point E3 names.

### E6 — Every lane can run the optimized composition

A lane admitted at its minimum must be able to build and run the cell's optimized composition. Where a lane
today cannot select a composition the engine already implements (for example the MLX residency weights
floor, or LLM lanes that never ask the engine for its memory savings), the lane gains that selection. So do
the equivalent memory optimizations E11 adds.

**Accept:** for each lane in §4, a weights-free or tiny-fixture test shows the lane builds the optimized
composition when admission selects it. Real-weight confirmation is the campaign's (E9).

### E7 — Measurements are trusted as recorded

The checks never read loader-closure digests, currency, `is_current` or a stale reason. A pin bump changes
no minimum.

**Accept:** a test with a deliberately stale anchor admits and refuses exactly as with a current one.

### E8 — Verification runs once per model and stays valid until the model changes

A model's files are verified at most once, and the record stays valid until the model changes: its catalog
revision changes, its file set changes, or a file's content changes as detected by the stamp.

- `VerifiedSourceCache` keys a record on the file's identity (device and inode on Unix; volume serial and
  file index on Windows), not its absolute path. Moving or renaming a model folder within a volume keeps its
  records, and a hard link shares its target's record. Where the file system reports no stable identity, the
  realpath key stays.
- Download completion writes the record for the files it verified, after the rename into place.
- Model import writes the record for the hashes it computed.
- Windows volumes with no change time are recorded under D6.
- `VerifiedSourceCache` drops ctime (D7) from every stamp comparison it makes: the record lookup
  (`verified_source_cache.rs:188-193`) and the before- and after-read checks in `record_hashed`,
  `attest_recorded` and `record_verified_stamp` (`:302-345`). A chmod or a new hard link no longer forces a
  re-hash. `attest_recorded` passes the recorded digest to the loader seal, so the risk D7 accepts reaches
  loader seals too. The stamp still records ctime, so the other users below are unaffected.
- A file with a future modification time is recorded. A later write sets the modification time to the
  current time, which differs from the recorded future time, so an ordinary change is still detected. A
  rewrite that restores the same future time is not detected, the risk D7 accepts.
- When the record store cannot be written, records go to a fallback location under the worker's data
  directory, logged once, instead of hashing on every job.
- Other `SourceStampV1` users (`resolved_cache/produced.rs`, `model_artifacts/provenance.rs`) keep today's
  match.

**Accept:** after one verification, a second job on the same model performs no hash after a folder move
within the volume, a chmod, a completed `.partial` download, an import, and on a Windows FAT/exFAT fixture; changing
one byte of a file with a new modification time causes exactly one re-hash.

### E9 — Every shipped model quant has both anchors at feature end

At feature completion every shipped model quant of every lane in §4 has a measured resident anchor and a
measured optimized anchor (one capture where the engine implements no measure). Captures already in the
corpus count, except for a model quant whose optimized composition or speed an E11 task changed: its
anchors are captured again. The campaign runs after every E11 task is complete, and measures only the
anchors still missing. Captures run once, at the end, through the existing campaign workflow on the
CUDA and Mac runners. A cell the runners cannot capture (for example gated weights the runners cannot
download) is raised to Michael during the campaign with its reason, for his decision; there is no
pre-approved exception list.

This is a completion criterion of the feature, not a CI check: nothing fails a build when a later model lands
without an anchor (D3 covers it at runtime).

**Accept:** the regenerated matrix lists both anchors for every shipped model quant in §4, and a minimum
with basis `measured` (at anchor geometry and mode) or `anchor_derived` from that model quant's measured
optimized anchor for every shipped cell; or Michael's recorded decision for a model quant that could not be
captured.

### E10 — Existing behaviour is kept where this design does not change it

- Budget probes, eviction credit, OS reserve and probe-unavailable postures stay as SW-F352 declared them
  (ADM-2, ADM-8).
- No request admitted today is refused (D8): ADM-7 holds with no exception class.
- A cell with basis `floor` (the Iris declared adapter rows, the Qwen3.8 batch describe floor) keeps that
  value as its minimum until the campaign measures it.
- The constants and tables today's refusal rule reads (the SVD 18 GB constant, `IRIS_MEMORY_FLOORS_GIB`,
  the Qwen3.8 floor, the Mochi on-disk read, the lane estimates) stay, as inputs of that rule only. The
  minimum replaces them everywhere else. Measuring a model never changes what today's rule refuses.

**Accept:** the decision-diff shows no new refusal, both on the starting store and after the store is
regenerated from the campaign's captures.

### E11 — Missing memory and speed optimizations are found and implemented before the campaign

Before the campaign, every engine lane in §4 is surveyed for memory and speed optimizations its engine
lacks (D11). The survey compares each lane with what other lanes and backends in SceneWorks and inference
already implement, and with established techniques for its job kind (for example layer streaming and
speculative decoding for LLMs, block swap and activation checkpointing for trainers, fused or chunked
attention kernels, tiled decode). A **finding** is a missing optimization with its expected memory or speed
effect and the source of that expectation (an implementation elsewhere, a paper, or a timing probe). Each
finding becomes its own task in this feature, in the repository it changes, and is implemented in this
feature. Timing probes run on the CI runners through an explicit workflow, never on Michael's dev Mac
without a loan.

- A memory optimization that keeps the output within SW-F352's recorded quality bound is an equivalent
  measure: it joins the optimized composition, so the campaign measures it.
- A speed optimization that keeps output equivalent is on by default. If it raises peak memory (for example
  a speculative-decoding draft model), it is a rung admission can drop: it is engaged in the resident
  anchor, left out of the optimized composition, and turned on only when the budget covers it, so it never
  causes an out-of-memory run that would not happen today.
- An optimization that changes the output beyond the recorded quality bound is not chosen by admission.
  Its task asks Michael whether it ships as a user option, because tier and quality are creative choices; a
  declined one is closed with his decision.

**Accept:** the survey's findings table lists, per lane, what was checked and what was found, with each
finding's effect, source and task.

### E12 — Running out of memory fails the job, not the Mac

D8 lets a job run below its minimum. On CUDA running out of memory is a catchable allocation error. On a
Mac it is not: unified-memory exhaustion today ends in heavy swap, a watchdog timeout or a kernel panic. On
2026-09-21 an 8B LLM job grew the process to 90 GB and the 128 GB dev Mac panicked on a watchdog
timeout. The MLX limit the worker had applied was 135 GB on a 137 GB host, so it bounded nothing: the derived
default sits at about total memory (`generator_cache.rs:840-866`), and MLX's limit only delays allocations,
it does not fail them. macOS offers no public hard memory cap for a process that this design could rely
on, as far as the author knows. So the worker bounds itself:

- **A limit that leaves room for the OS.** The derived default MLX memory limit becomes unified memory less
  the OS reserve SW-F352 already applies, and an MLX cache limit returns freed buffers. A user's Settings
  ceiling still overrides both. The wired limit stays untouched on the derived path (#1947).
- **A cooperative stop.** While an MLX job runs, a worker thread reads the system memory-pressure level and
  the worker's physical footprint (`proc_pid_rusage` `ri_phys_footprint`, the reading the CI guard
  `scripts/ci/iris-mlx-real-weights/tree_guard.py` uses) about four times a second. When pressure turns
  critical, it sets the job's cancel flag with reason "out of memory". The engine stops at its next eval
  point; no signal interrupts a Metal command buffer. The worker drops its cached models and the job fails
  with a typed out-of-memory error naming the peak footprint, the minimum and the budget. Pressure that is
  only elevated (swap without danger) does not stop a job.
- **A last resort (D13).** If pressure is still critical about 10 seconds after the cancel, the desktop
  app terminates the MLX worker process, and only that process, and its supervisor restarts the worker.
  The desktop app and the API sidecar keep running; the job fails with the same typed error. macOS itself
  can still end any process under critical pressure; this guard exists to stop the job before that.

This is a job failure, not a refusal: the job was admitted and ran, so ADM-7 and D8 are unaffected, and it
is not a memory gate.

**Accept:**
- With a stubbed pressure source turning critical mid-job, the job fails with the typed out-of-memory error
  at its next eval point, the worker stays up and the next job runs.
- With the stub held critical past the grace period, the MLX worker process is terminated and restarted,
  the API and desktop app processes keep their process ids, and the next job runs on the new worker.
- On a CI Mac runner, a real-weight job sized above the runner's memory ends with that error and the
  runner's memory pressure returns to normal without a reboot.

## 7. Feature acceptance tests

1. **AT1, refuse before files.** On a CUDA runner and on a Mac runner, an Iris training job below its
   minimum that today's rule refuses is refused within one second of claim, with no download, no file verification and no
   eviction in the job log; the same submit on the co-located desktop API is accepted with the warning,
   computed before binding capture. The
   small-machine emulation caps (`SCENEWORKS_CUDA_VRAM_CAP_GB`, `SCENEWORKS_MLX_MEMORY_CAP_GB`,
   `admission/budget.rs:126-144`) set the budget.
2. **AT2, admit at the minimum.** For one image, one video, one LLM and one training cell, with the budget
   capped just above the measured minimum, the job completes with the optimized composition stamped.
3. **AT3, verify once.** Two consecutive jobs on the same freshly downloaded model: the second job's log shows
   no hashing. Repeated after moving the model folder.
4. **AT4, coverage.** The final matrix shows both measured anchors for every shipped model quant in §4 (E9).
5. **AT5, no new refusals.** The decision-diff over the public cells shows no request newly refused.
6. **AT6, warn below the minimum.** A video job below its minimum on a lane that admits it today runs, and
   the app shows the out-of-memory warning in the submit result and on the job card.
7. **AT7, optimizations landed.** Every task the E11 survey created is complete, and the campaign's captures
   were taken at the pin that contains them.
8. **AT8, out of memory on a Mac.** A real-weight MLX job far above a CI Mac runner's memory fails with the
   typed out-of-memory error, and the runner keeps running jobs without a reboot (E12).

## 8. Relationship to other work

- **SW-F352, complete.** Provides `AdmissionPipeline`, `BackendBudget`, postures, typed refusals, the single
  stamp writer and the route inventory. This design changes the *number* each lane compares and *when* it
  compares it, and reuses all of that. SW-7402 (validate evidence before `AdmitOnProbeUnavailable`) stays its
  own bug.
- **SW-F394, in flight.** Its pre-unload refusal and `TieredDescriber` table (the per-describer settings
  table in `sceneworks-core/src/dataset_batch_describe.rs:71-147` on that branch) are kept; the minimum check
  moves the refusal in front of the source guard. SW-F394 should merge `main` first and keep the describer
  inside `AdmissionPipeline`.
- **Shared Generation Architecture.** Its ENG-13 later moves memory-contract data into the engine; the
  anchor rows defined here are what it moves for these cells.
