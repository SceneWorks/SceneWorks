# Minimum-memory admission: implementation plan

**Status:** draft 0.1, for review with [REQUIREMENTS.md](REQUIREMENTS.md). No CodeGraph items exist. After
Michael approves a reviewed draft, this plan becomes one SW feature written with a single `create_work`
call, every item `ready`, with the `blocked_by` edges below.

The plan follows the requirements' recommended decisions (D1–D9). A different answer to a decision changes
the items named in §4.

## 1. Shape

- **Repository:** `SceneWorks/SceneWorks`. MMA-5 and MMA-6 each start with a bounded inspection of whether
  the engine (`SceneWorks/inference`) already exposes the optimized composition for every LLM and training
  lane (E6). If a lane needs engine work, that item gains a mirrored inference branch and the feature
  gains one inference pin bump in the terminal item.
- **Delivery:** one pushed feature branch per affected repository. Each item gets its own local branch and
  worktree, one independent local review, a local merge into the feature branch and a push, with no task
  PR and no CI wait. One final PR per repository after feature acceptance.
- **Walking skeleton first:** MMA-1 delivers the whole path (catalog → minimum → refusal before the source
  guard → stamp → API submit refusal) for the cells that already have an optimized row.
- **One terminal item:** MMA-9 owns the measurement campaign, store and matrix regeneration, the
  decision-diff, the feature-end review and the final PRs.

## 2. Items

Sizes are hand-written changed lines, excluding generated files and recorded fixtures. Confidence in each
size is low to medium; the inspections inside MMA-5 and MMA-6 can move them.

### MMA-1 · story · Refuse below the minimum before touching files (walking skeleton)

- **Goal:** for every routed job, compute the minimum from the payload, catalog and anchor store and refuse
  before the source guard when the budget is below it; the API does the same at submit on a co-located
  host. Closes gaps §3.1 (threshold) and §3.2 (timing) for the cells that already have optimized rows.
- **Acceptance:**
  - A `minimax_h3_image` job capped below its optimized minimum is refused with a typed refusal naming
    model, tier, backend, minimum, budget and basis, and the source guard and downloader are never called.
  - The same job capped at or above the minimum proceeds; its `advanced.memoryStrategy` stamp records the
    minimum and its basis.
  - On a co-located host, the API refuses that submit and creates no job.
- **Inherits:** E1, E3, E4, E7, E10.
- **Touches:** new `crates/sceneworks-core/src/admission/minimum.rs`; `memory_anchor.rs` (a minimum lookup
  that reads `regime_anchors` optimized rows; derivation lookups stay on `anchors`);
  `crates/sceneworks-worker/src/utility_dispatch.rs` (call before `begin_source_guard_before_fetch_cancelable`,
  `:348`); `admission/decision.rs` stamp; `apps/rust-api` job submit.
- **Blocked by:** none.
- **Size:** ~900 lines.
- **Validation:** cfg-free unit tests in `sceneworks-core`; a worker test with stubbed source guard and
  downloader that fail when called; an API test on the co-located path.

### MMA-2 · task · Anchor rows that derive a minimum for every job kind, and the matrix shows it

- **Goal:** extend the anchor schema and extractor so every job kind (image, video, LLM/VLM, training,
  audio) can hold resident and optimized rows that carry component bytes, architecture facts and geometry,
  and derive the minimum at request geometry with no files. Add the D5 derived minimum for image and video
  cells that have a resident or staged anchor. The memory matrix publishes minimum, basis and source per
  cell.
- **Acceptance:**
  - A fixture anchor of each job kind derives a minimum at two geometries, larger geometry larger minimum,
    with no model directory present.
  - Every image and video cell with a derivable anchor reports a minimum with basis `anchor_derived`; a
    cell outside the derivable domain reports `none`.
  - The regenerated `memory-matrix.md` shows the minimum column with the same bytes the runtime computes.
- **Inherits:** E1, E2, E7.
- **Touches:** `memory_anchor.rs`, `memory_calibration.rs` (`AnchorRegime`, plan rows),
  `scripts/extract-memory-anchors.mjs`, `scripts/generate-memory-matrix.mjs`,
  `config/memory-calibration-plan.json` (planned optimized captures for every shipped cell).
- **Blocked by:** MMA-1.
- **Size:** ~1,600 lines.
- **Validation:** extractor and generator tests assert shape, not pinned counts; Rust derivation tests per
  job kind.

### MMA-3 · story · Image lanes: the minimum is the only memory refusal

- **Goal:** every image route family (MLX request and residency policy, bespoke edit/control, Candle main,
  bespoke ladder and floor, conditioning, Krea control, imported checkpoints, MOSS, InstantID, SenseNova,
  Iris restoration and depth, DLSS 5, StarVector) refuses only below the minimum and runs the optimized
  composition when its own candidates do not fit. Imported checkpoints use their family cell (E2).
- **Acceptance:**
  - With the budget one byte above a cell's minimum, a job on each of MLX and Candle that today is refused
    by the lane estimate (for example the MLX residency weights floor) is admitted with the optimized
    composition.
  - An imported SDXL checkpoint is refused below, and admitted above, the `sdxl` cell's minimum adjusted
    for its import-record bytes, with no file read before the refusal.
- **Inherits:** E3, E5, E6, E10.
- **Touches:** `admission/image.rs`, `image_jobs/{mlx,candle,base_admission}.rs`,
  `mlx_fit_gate/{residency,request}.rs`, `candle_memory_strategy/`.
- **Blocked by:** MMA-2.
- **Size:** ~1,500 lines.
- **Validation:** weights-free tests per route family at one byte above and below; existing SW-F352
  decision-diff suite.

### MMA-4 · story · Video lanes: minimum before the snapshot, optimized composition after

- **Goal:** every video route (Wan, LTX, H3, SCAIL-2, VACE-Fun, Mochi, SVD, ComfyUI Wan, video upscale)
  gets the pre-guard minimum check; the post-load admission no longer admits without memory context and
  selects the optimized composition when the budget covers only the minimum. The SVD constant and Mochi
  disk reads are replaced by the minimum.
- **Acceptance:**
  - A Wan and an LTX job below their minimum are refused before the snapshot is resolved.
  - A video job whose request lies outside packaged curves but has a minimum runs with a stamped memory
    context instead of the fail-open path (`video_admission.rs:2382-2423`).
- **Inherits:** E3, E5, E6, E10.
- **Touches:** `admission/video.rs`, `video_admission.rs`, `vram_gate/video.rs`,
  `video_jobs/{candle,wan,mochi}.rs`, `fit_gate.rs` (SVD constant).
- **Blocked by:** MMA-2.
- **Size:** ~1,300 lines.
- **Validation:** weights-free tests at one byte above and below; existing video admission tests.

### MMA-5 · story · Language and vision-language lanes gated on the minimum

- **Goal:** tiered describers (Qwen3.8-27B, Qwen4-35B-A3B), Loop, Rewrite, FilmPlan, the H3 prompt expander,
  VisionCaptioner, JoyCaption, training caption, prompt refine (Anubis) and SenseNova VQA/interleave get the
  minimum check and run their optimized composition at the minimum. Loop moves inside `AdmissionPipeline`.
  The item starts by confirming which memory savings each engine implements; any lane without one gains
  it (inference work if needed). SW-F394's pre-unload refusal is kept as the Run-phase step.
- **Acceptance:**
  - A Rewrite job and a JoyCaption job below their minimum are refused before the source guard.
  - A Qwen3.8-27B describe job capped just above its minimum completes with the optimized composition
    stamped (tiny-fixture or weights-free test here; real weights in MMA-9).
- **Inherits:** E2, E3, E5, E6.
- **Touches:** `batch_describe_jobs.rs`, `prompt_refine_{jobs,parse}.rs`, `loop_utility.rs`,
  `refine_model_cache.rs`, `caption_jobs.rs`, `sensenova_jobs.rs`, `admission/utility.rs`; inference
  `mlx-llm` / candle LLM crates only if the inspection finds a missing saving.
- **Blocked by:** MMA-2; SW-F394 merged to `main` (external).
- **Size:** ~1,400 lines in SceneWorks; inference size unknown until the inspection.
- **Validation:** weights-free tests per lane; one tiny-fixture LLM load per backend where CI already has
  one.

### MMA-6 · story · Training lanes gated on the minimum

- **Goal:** LoRA training for every trainable family, full fine-tune, Iris-3B and ControlNet training get
  the minimum check at the worker and at API submit; the hard-coded `IRIS_MEMORY_FLOORS_GIB` table is
  replaced by anchor rows. The item starts by confirming the memory savings each trainer implements
  (gradient checkpointing, optimizer-state precision, block swap) and adds any that a lane lacks.
- **Acceptance:**
  - A non-Iris LoRA training job and a full fine-tune job below their minimum are refused before the
    source guard and, on a co-located host, at submit.
  - Iris training refuses and admits from anchor rows at the same boundaries the old table produced for
    its measured rows.
- **Inherits:** E2, E3, E4, E5, E6.
- **Touches:** `admission/training.rs`, `training_jobs.rs`, `iris_training.rs`,
  `sceneworks-options/src/training_validation/iris.rs`, `apps/rust-api/src/{training,iris_curricula}.rs`.
- **Blocked by:** MMA-2.
- **Size:** ~1,300 lines; inference size unknown until the inspection.
- **Validation:** weights-free tests per training kind; API tests for submit refusal.

### MMA-7 · story · Audio and remaining model jobs gated on the minimum

- **Goal:** YuE, YuE2 and its transcription, RefMod extraction, SAM3 segmentation and dataset upscale get
  the minimum check and the optimized composition at the minimum. One mechanism, applied per lane:

  | Lane | Today | Change |
  |---|---|---|
  | YuE / YuE2 | Lane-local numbers in `admission/audio.rs` | Minimum check before guard; audio anchor rows |
  | RefMod | `admit_refmod_*` | Minimum check before guard |
  | SAM3, dataset upscale | Not routed | Routed with a minimum |
- **Acceptance:**
  - Each lane in the table refuses below its minimum before the source guard and admits above it.
- **Inherits:** E2, E3, E5, E6.
- **Touches:** `admission/{audio,utility,mod}.rs`, `audio` job handlers, `refmod_jobs.rs`, segmentation and
  dataset upscale handlers.
- **Blocked by:** MMA-2.
- **Size:** ~800 lines.
- **Validation:** weights-free tests per lane.

### MMA-8 · story · Verify each model once until it changes

- **Goal:** close the re-hash cases in REQUIREMENTS §3.5: identity-keyed records, records written by
  downloads and imports, Windows FAT/exFAT/SMB recorded (D6), ctime dropped (D7), future-dated files
  recorded, fallback store when the main store is unwritable.
- **Acceptance:**
  - After one verification, a second job performs no hash after a folder move within the volume, a chmod,
    a completed `.partial` download, an import, and on a Windows FAT/exFAT fixture.
  - Changing one byte of a file with a new modification time causes exactly one re-hash.
- **Inherits:** E8.
- **Touches:** `crates/sceneworks-core/src/{verified_source_cache,checkpoint_plan_store}.rs`,
  `crates/sceneworks-worker/src/downloads.rs`, `model_jobs/import.rs`.
- **Blocked by:** none.
- **Size:** ~700 lines.
- **Validation:** unit tests with temporary directories on each OS lane; Windows FAT behaviour by a
  stamp fixture with a zero change time.

### MMA-9 · task · Measure every shipped cell's minimum and integrate

- **Goal:** terminal item. Capture the optimized anchor for every shipped cell in REQUIREMENTS §4 that
  lacks one, and the resident anchor in the same run where a cell has no anchor at all; regenerate the
  store and matrix; run the decision-diff; bump the inference pin if MMA-5 or MMA-6 changed the engine;
  feature-end review; final PR per repository.
- **Acceptance:**
  - The final matrix shows a measured minimum for every shipped cell in §4, or an approved reason (AT4).
  - AT1–AT3 pass on a CUDA runner and a Mac runner.
  - The decision-diff shows new refusals only in the D8 class (AT5).
- **Inherits:** E9, E10.
- **Touches:** `config/memory-anchors.json`, `config/memory-calibration-plan.json`, `docs/generated/*`,
  `.github/workflows/memory-catalog-campaign.yml` (dispatch only, no new gate).
- **Blocked by:** MMA-3, MMA-4, MMA-5, MMA-6, MMA-7, MMA-8.
- **Validation:** the campaign itself is the evidence, dispatched once through the existing workflow on
  the CUDA and Mac runners after the runner inventory check; not on Michael's dev Mac.

## 3. Dependencies

```text
MMA-1 ──► MMA-2 ──┬──► MMA-3 ──┐
                  ├──► MMA-4 ──┤
                  ├──► MMA-5 ──┤  (MMA-5 also waits for SW-F394 on main)
                  ├──► MMA-6 ──┼──► MMA-9
                  └──► MMA-7 ──┤
MMA-8 ─────────────────────────┘
```

MMA-3 to MMA-7 touch disjoint handler files and can run in parallel once MMA-2 lands. MMA-8 can start at
once.

## 4. Where a decision changes the plan

| Decision | If answered differently |
|---|---|
| D1 (b) or (c) | MMA-1 and MMA-2 read and write the registry evidence or the matrix instead of the anchor store; MMA-2 gains a sync step. |
| D2 (b) | MMA-2 drops request-geometry derivation for the minimum; smaller, but the check admits large requests that cannot fit. |
| D3 (b) | Every unmeasured cell refuses from MMA-1 onward; MMA-9's campaign must run before the feature branch is usable. |
| D4 (b) | MMA-3 to MMA-7 lose their "optimized composition when own candidates do not fit" criterion; E6 shrinks. |
| D5 (b) | MMA-2 drops the derived minimum; image and video cells abstain until MMA-9. |
| D6, D7 (b) | MMA-8 keeps today's behaviour on those cases. |
| D9 | MMA-7 gains the named utilities. |

## 5. Campaign size (MMA-9)

These are my estimates, not measurements. Confidence: low.

| Job kind | Cells needing an optimized capture | Of which also need a resident capture | Minutes per capture (load + a few steps) |
|---|---|---|---|
| Image and video | ~324 of 331 (7 have one) | 113 (`analyticOnly`) | 3–10 |
| LLM / VLM | ~40 (about 7 models × 3 tiers × 2 backends) | all | 2–5 |
| Training | ~50 (trainable families × backends × LoRA/full) | all | 5–15 |
| Audio and other | ~20 | all | 3–10 |

That is roughly 550–600 captures and 40–80 runner-hours, split across the CUDA runners and the two Mac
runners, so about 2–4 days of wall time. Weight downloads for the 93 cells with no retained evidence are
extra. The runner count comes from the live inventory at dispatch, not from this table.

## 6. Out of plan, recorded so it is not lost

- **SW-F352 posture mismatch.** The main MLX and Candle image bridges hard-code
  `RouteFailurePolicy::legacy_ordinary()` (`admission/image.rs:406`, `:817`) instead of the declared
  route profile, so `MlxImageRequest`'s declared fail-closed posture is not applied. MMA-3 touches these
  lines; whether to apply the declared posture there is a question for Michael, because it changes
  behaviour outside this design.
- **Stale comment.** `apps/rust-api/src/training.rs:3019-3025` still describes a full fine-tune refusal that
  no longer exists. MMA-6 rewrites that block.
