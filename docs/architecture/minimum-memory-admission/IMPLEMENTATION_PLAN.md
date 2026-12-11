# Minimum-memory admission: implementation plan

**Status:** draft 0.8, **approved by Michael on 2026-12-06** with [REQUIREMENTS.md](REQUIREMENTS.md). Written
to CodeGraph as feature **SW-F398** in one `create_work` call; every item `ready`, with the `blocked_by` edges
below.

| Plan item | CodeGraph | Plan item | CodeGraph |
|---|---|---|---|
| MMA-1 | SW-7417 | MMA-7 | SW-7423 |
| MMA-2 | SW-7418 | MMA-8 | SW-7424 |
| MMA-3 | SW-7419 | MMA-9 | SW-7427 |
| MMA-4 | SW-7420 | MMA-10 | SW-7425 |
| MMA-5 | SW-7421 | MMA-11 | SW-7426 |
| MMA-6 | SW-7422 | OPT-1 onward | created by MMA-10 |

The plan follows Michael's decisions of 2026-12-06 (REQUIREMENTS §5): the recommendations for D1–D6, D9
and D10; D7 (b), drop ctime; D8, no new refusals and a warning below the minimum; D11, survey and implement
missing memory and speed optimizations before the campaign. D12 (new in draft 0.6): (a).

## 1. Shape

- **Repositories:** `SceneWorks/SceneWorks`, and `SceneWorks/inference` for the engine tasks the D11 survey
  (MMA-10) creates; the `mlx-rs` fork too if a finding changes it. One feature branch per repository,
  mirrored, pushed before task work. Pins follow `FEATURE_DEVELOPMENT.md`: a SceneWorks task that needs new
  engine code carries an interim feature pin in the same batch, through
  `node scripts/bump-inference.mjs --sha <inference-feature-sha40>`, so the feature branch always builds;
  MMA-9 sets the final pin to the inference `main` merge before the campaign.
- **Delivery:** one pushed feature branch per repository. Each item gets its own local branch and worktree, one independent
  local review, a local merge into the feature branch and a push, with no task PR and no CI wait. One final
  PR to `main` per repository after feature acceptance.
- **Walking skeleton first:** MMA-1 delivers both paths end to end. The warning path runs on the image
  cells that already have a measured optimized anchor (the six `minimax_h3_image` rows; the three MLX ones
  also have their resident anchor): packaged store → minimum → warning before the source guard → API warning
  before binding capture → job warning field → the warning on the job card. The early-refusal path runs on
  Iris training, whose refusal rule reads only catalog data: minimum → today's refusal rule → refusal before
  the source guard.
- **Shared seam:** MMA-1 adds one minimum provider per job kind behind a single call in
  `utility_dispatch.rs` and in the API submit path. Lane items add their provider in their own module and
  touch the shared files only to register it.
- **Optimizations before measurement:** MMA-10 surveys every lane for missing memory and speed
  optimizations; each finding becomes its own task (OPT-1 onward, added with `sync_plan` as found), and
  every such task blocks MMA-9, so the campaign measures the optimized engines once.
- **One terminal item:** MMA-9 owns the final inference pin, the measurement campaign, store and matrix
  regeneration, the decision-diff, the feature-end review and the final PR per repository.

## 2. Items

Sizes are hand-written changed lines, excluding generated files and recorded fixtures. Confidence in each
size: low to medium.

### MMA-1 · story · Decide on the minimum before any file is touched, and warn below it (walking skeleton)

- **Goal:** build the seam every lane plugs into: a minimum provider per job kind and a today's-refusal-rule
  provider per lane, called before the source guard and at API submit, and a job warning field the app
  shows. Wire it for `minimax_h3_image` (warning path) and Iris training (early-refusal path). Closes
  REQUIREMENTS §3.1 and §3.2 for those cells.
- **Acceptance:**
  - An Iris training job below its minimum that today's rule refuses is refused with a typed refusal naming
    model, tier, backend, minimum, budget and basis; the source guard, downloader and evictor are never
    called.
  - A `minimax_h3_image` job below its minimum runs to today's decision point with the warning in its job
    record, and the job card in both interfaces shows it; its replay-pinned variant keeps today's pinned
    behaviour.
  - On a co-located host a submit whose minimum exceeds capacity is accepted with the warning in its
    result, computed before binding capture.
- **Inherits:** E1, E2, E3, E4, E5, E7, E10.
- **Touches:** new `crates/sceneworks-core/src/admission/minimum.rs` (minimum provider trait, image provider,
  image optimized-anchor scaling rule; refusal-rule provider trait); `memory_anchor.rs` (two-anchor lookup;
  component bytes and architecture facts on the six H3 rows); `admission/training.rs` (Iris refusal rule
  behind the trait, `:153`); `crates/sceneworks-worker/src/utility_dispatch.rs` (call before
  `begin_source_guard_before_fetch_cancelable`, `:348`); the job record schema and store (warning field);
  `apps/rust-api/src/{jobs,generation}.rs` (call before `capture_portable_model_binding`);
  `apps/web/src/components/WorkerProgressCard.jsx`, `apps/web/src/simple/SimpleJobCard.jsx` (job card),
  `apps/web/src/createJob.js`, `apps/web/src/api/jobs.js` (`submitJobRequest`),
  `apps/web/src/hooks/useJobCreators.js`, `apps/web/src/api/trainingResources.js` (submit result).
- **Blocked by:** none.
- **Size:** ~1,900 lines.
- **Validation:** cfg-free unit tests in `sceneworks-core`; worker and API tests with stubs that fail when
  the guard, downloader, evictor or binding capture is called; web component tests for the job card and
  submit result.

### MMA-2 · task · Two anchors per image and video model quant, usable without files; the matrix shows them

- **Goal:** the extractor writes component bytes (every component, including ones only some modes load),
  architecture facts and model-quant identity into every image and video anchor row, reading the pinned
  artifacts' file sizes and configs at extraction time, and marks each row as the resident or the optimized
  anchor. It promotes every resident and fully optimized capture already in the corpus (139 and 84
  combinations, REQUIREMENTS §3.3). The law derives partly optimized compositions between the two anchors,
  and derives job modes from the model quant's anchors instead of refusing across mode (E1, E2). Model
  quants missing the optimized anchor use the D5 interim minimum with no files at runtime. LoRA and import
  records gain a recorded size. `config/memory-calibration-plan.json` plans the missing anchors for MMA-9.
  The matrix publishes both anchors per model quant and the minimum, basis and source per cell, plus the
  resident-derived-versus-measured optimized difference where both exist.
- **Acceptance:**
  - For a model quant with both anchors, a partly optimized composition derives to a value between them, and
    an edit-mode request derives a minimum from the text-to-image anchors, in tests with no model directory
    present.
  - Every image and video cell with a derivable anchor reports a minimum (basis `measured` or
    `anchor_derived`); a cell outside the derivable domain reports `none`.
  - The regenerated `memory-matrix.md` shows the anchor and minimum columns with the bytes the runtime
    computes, and a LoRA request adds the LoRA record's recorded size.
- **Inherits:** E1, E2, E7.
- **Touches:** `scripts/extract-memory-anchors.mjs`, `scripts/generate-memory-matrix.mjs`,
  `memory_anchor.rs` (row fields, two-anchor lookup, cross-mode derivation; module header rewritten to the
  two-anchor rule), `candle_memory_strategy/estimates.rs` (mode identity), `docs/memory-strategy-contract.md`
  (§ on derivation), `config/memory-calibration-plan.json` (planned resident and optimized rows per shipped
  model quant), LoRA manifest and import record schemas.
- **Blocked by:** MMA-1.
- **Size:** ~1,900 lines.
- **Validation:** extractor and generator tests assert shape, not pinned counts; Rust derivation tests over
  the packaged store.

### MMA-3 · story · Image lanes: no refusal above the minimum, warning below it

- **Goal:** every image route family (MLX request and residency policy, bespoke edit and control, Candle
  main, image detail, bespoke ladder and floor, conditioning, Krea control, imported checkpoints, MOSS,
  InstantID, SenseNova, Iris restoration and depth, DLSS 5, StarVector) refuses only below the minimum and
  only where today's rule refuses, after resolution as today (REQUIREMENTS E3 table), warns otherwise, and
  runs the optimized composition when its own candidates do not fit. Replay-pinned requests keep today's
  behaviour. Imported checkpoints use their family cell (E2). The Candle down-tier follows D10 as decided:
  installed tiers only, after resolution, never below today's chooser.
- **Acceptance:**
  - With the live budget one byte above a cell's minimum, a job on MLX and one on Candle that today is
    refused by the lane estimate (for example the MLX residency weights floor) is admitted with the
    optimized composition.
  - A Candle job on an unmeasured tier (admitted today as `Unknown`) below its minimum runs with the
    warning; an imported SDXL checkpoint's minimum is the `sdxl` cell's adjusted for its import-record bytes,
    with no file read.
  - A request without an exact tier keeps its requested tier while that tier's minimum fits, and never
    lands on an uninstalled tier or below the tier today's chooser picks.
- **Inherits:** E3, E5, E6, E10.
- **Touches:** `admission/image.rs`, `image_jobs/{mlx,candle,base_admission}.rs`,
  `mlx_fit_gate/{residency,request}.rs`, `candle_memory_strategy/`.
- **Blocked by:** MMA-2.
- **Size:** ~1,600 lines.
- **Validation:** weights-free tests per route family at one byte above and below; the SW-F352
  decision-diff suite.

### MMA-4 · story · Video lanes: minimum before the snapshot, optimized composition after

- **Goal:** add the video scaling rule for optimized anchors and a video minimum provider; every video route
  (Wan, LTX, H3, SCAIL-2, VACE-Fun, Mochi, SVD, ComfyUI Wan, video upscale) gets the pre-guard check. The
  post-load admission records a memory context whenever a minimum exists, and selects the optimized
  composition when the live budget covers only the minimum; it refuses only where today's rule refuses.
  The SVD constant and the Mochi disk read stay as inputs of today's rule only; the minimum replaces them as
  the number admission prices with.
- **Acceptance:**
  - An SVD job below its minimum that today's rule refuses is refused before the source guard; a job on a
    fail-closed family (H3, SCAIL-2, VACE-Fun) below its minimum gets the warning before the source guard
    and is refused after load exactly where it is refused today.
  - A Wan or LTX job below its minimum, which the fail-open path admits today
    (`video_admission.rs:2382-2423`), runs with the warning and a stamped memory context.
- **Inherits:** E2, E3, E5, E6, E10.
- **Touches:** `admission/minimum.rs` (video provider), `admission/video.rs`, `video_admission.rs`,
  `vram_gate/video.rs`, `video_jobs/{candle,wan,mochi}.rs`, `fit_gate.rs`.
- **Blocked by:** MMA-2.
- **Size:** ~1,500 lines.
- **Validation:** weights-free tests at one byte above and below; existing video admission tests.

### MMA-5 · story · Language and vision-language lanes gated on the minimum

- **Goal:** add the LLM/VLM anchor kind and scaling rule (tokens, image tokens, batch) and a provider; tiered
  describers (Qwen3.8-27B, Qwen4-35B-A3B), Loop, Rewrite, FilmPlan, the H3 prompt expander,
  VisionCaptioner, JoyCaption, training caption, prompt refine (Anubis) and SenseNova VQA and interleave get
  the pre-guard check and select the optimized composition their engine already implements. Loop moves
  inside `AdmissionPipeline`. SW-F394's pre-unload refusal stays as the Run-phase step. Qwen3.8's `floor`
  basis stays until measured (E10).
- **Acceptance:**
  - A Rewrite job and a JoyCaption job below their minimum run with the warning (their lanes admit today);
    a Qwen3.8-27B describe job that today's rule refuses is refused before the source guard.
  - A Qwen3.8-27B describe job with the budget at its minimum is admitted with the optimized composition
    stamped (weights-free test here; real weights in MMA-9).
- **Inherits:** E2, E3, E5, E6.
- **Touches:** `admission/minimum.rs` (LLM provider), `batch_describe_jobs.rs`,
  `prompt_refine_{jobs,parse}.rs`, `loop_utility.rs`, `refine_model_cache.rs`, `caption_jobs.rs`,
  `sensenova_jobs.rs`, `admission/utility.rs` (describer functions only).
- **Blocked by:** MMA-2; SW-F394 merged to `main` (external).
- **Size:** ~1,600 lines.
- **Validation:** weights-free tests per lane.

### MMA-6 · story · Training lanes gated on the minimum

- **Goal:** add the training anchor kind and scaling rule (resolution, batch, rank or full, ranks per busiest
  device, teacher) and a provider; LoRA training for every trainable family, full fine-tune, Iris-3B and
  ControlNet training get the pre-guard check at the worker and the capacity check at API submit. Iris
  minimums come from anchor rows (its 6 declared adapter rows stay as basis `floor` until measured);
  `IRIS_MEMORY_FLOORS_GIB` stays as the input of today's Iris refusal rule only (MMA-1 put it behind the
  trait).
- **Acceptance:**
  - A non-Iris LoRA training job and a full fine-tune job below their minimum (ungated today) run with the
    warning, shown at submit on a co-located host.
  - Iris training refuses exactly where the old table refuses, including the ranks-per-device and teacher
    terms, and warns where its anchor minimum exceeds the budget but the table admits.
- **Inherits:** E2, E3, E4, E5, E6, E10.
- **Touches:** `admission/minimum.rs` (training provider), `admission/training.rs`, `training_jobs.rs`,
  `iris_training.rs`, `sceneworks-options/src/training_validation/iris.rs`,
  `apps/rust-api/src/{training,iris_curricula}.rs` (and the stale comment at `training.rs:3019-3025`).
- **Blocked by:** MMA-2.
- **Size:** ~1,500 lines.
- **Validation:** weights-free tests per training kind; API tests for the submit warning and the
  unchanged Iris refusal.

### MMA-7 · story · Audio and remaining model jobs gated on the minimum

- **Goal:** one mechanism applied per lane:

  | Lane | Today | Change |
  |---|---|---|
  | YuE, YuE2, transcription | Lane-local numbers in `admission/audio.rs` | Audio anchor kind and provider; pre-guard check |
  | RefMod | `admit_refmod_*` | Pre-guard check |
  | SAM3, dataset upscale | Not routed | Routed with a minimum |
  | Model convert (D9 a) | Not routed | Routed on host memory |
- **Acceptance:**
  - Each lane in the table admits above its minimum; below it, a lane that refuses today refuses before the
    source guard where its rule reads only catalog data (otherwise where it refuses today), and a lane that
    admits today runs with the warning.
- **Inherits:** E2, E3, E5, E6.
- **Touches:** `admission/minimum.rs` (audio provider), `admission/{audio,mod}.rs`,
  `admission/utility.rs` (RefMod functions only), audio, RefMod, segmentation, dataset upscale and model
  convert handlers.
- **Blocked by:** MMA-2.
- **Size:** ~900 lines.
- **Validation:** weights-free tests per lane.

### MMA-8 · story · Verify each model once until it changes

- **Goal:** close the re-hash cases in REQUIREMENTS §3.5 inside `VerifiedSourceCache`: identity-keyed records,
  records written by downloads and imports, Windows FAT/exFAT/SMB recorded (D6), ctime dropped from the
  match (D7),
  future-dated files recorded, a fallback store when the main store is unwritable.
- **Acceptance:**
  - After one verification, a second job performs no hash after a folder move within the volume, a chmod,
    a completed `.partial` download, an import, and on a Windows FAT/exFAT fixture.
  - Changing one byte of a file with a new modification time causes exactly one re-hash.
- **Inherits:** E8.
- **Touches:** `crates/sceneworks-core/src/verified_source_cache.rs`, `checkpoint_plan_store.rs` (stamp
  helpers only; `resolved_cache/produced.rs` and `model_artifacts/provenance.rs` keep today's match),
  `crates/sceneworks-worker/src/downloads.rs`, `model_jobs/import.rs`.
- **Blocked by:** none.
- **Size:** ~700 lines.
- **Validation:** unit tests with temporary directories on each OS lane; Windows FAT behaviour through a
  stamp fixture with a zero change time.

### MMA-9 · task · Capture both anchors of every shipped model quant and integrate

- **Goal:** terminal item. Merge the inference feature PR after its required CI; set the final pin with
  `node scripts/bump-inference.mjs --sha <inference-main-sha40>` (it rewrites the five pin sites and
  `Cargo.lock`; a search for the previous revision then finds nothing); then capture each missing resident and optimized anchor for every shipped model quant in REQUIREMENTS §4, and
  re-capture both anchors of each model quant an MMA-10 finding changed, with component bytes and
  architecture facts recorded; raise any model quant the runners cannot capture to Michael; regenerate the
  store and matrix; run the decision-diff; feature-end review; one final PR per repository, inference
  first.
- **Acceptance:**
  - The final matrix shows both measured anchors for every shipped model quant in §4, or Michael's recorded
    decision for one that could not be captured (AT4).
  - AT1–AT3 pass on a CUDA runner and a Mac runner.
  - The decision-diff shows no new refusal on the regenerated store (AT5); AT6 to AT8 pass.
- **Inherits:** E9, E10.
- **Touches:** the inference pin sites, `config/memory-anchors.json`, `config/memory-calibration-plan.json`,
  `docs/generated/*`; the existing `.github/workflows/memory-catalog-campaign.yml` is dispatched, not
  changed.
- **Blocked by:** MMA-3, MMA-4, MMA-5, MMA-6, MMA-7, MMA-8, MMA-10, MMA-11, and every task MMA-10 creates.
- **Validation:** the campaign is the evidence, dispatched once through the existing workflow on the CUDA
  and Mac runners after the live runner inventory check; not on Michael's dev Mac.

### MMA-10 · task · Survey every lane for missing memory and speed optimizations

- **Goal:** for each engine lane in REQUIREMENTS §4 (image Candle and MLX, video, LLM and VLM, training,
  audio, the utilities in MMA-7), compare what its engine implements with what other lanes and backends in
  SceneWorks and inference already implement, and with established techniques for its job kind. Record each
  missing optimization as a finding (REQUIREMENTS E11: expected effect plus its source), whether it keeps
  output equivalent, whether it raises peak memory, the repository it changes and a size estimate, and
  create one CodeGraph task per finding (OPT-1 onward) with `sync_plan`, each blocking MMA-9. A finding
  that changes output beyond the recorded quality bound is created with a blocking question to Michael
  about shipping it as a user option.
- **Starting points, not findings:** LLM layer streaming and trainer block swap (named in D11); Qwen3.8-27B
  decoding speed, where a 2026-11-18 comparison on an M5 Max at int8 recorded about 55 tokens/s for Splash
  with DFlash2 against about 18.5 for MLX MTP; the MLX image lanes whose residency weights floor never
  reaches the bounded measures the Candle lane has (REQUIREMENTS §3.4).
- **Acceptance:**
  - `evidence/optimization-survey.md` lists every lane in §4 with what was checked and, per finding, its
    effect, source and task, or "nothing found" with what was checked.
- **Inherits:** E11.
- **Touches:** `docs/architecture/minimum-memory-admission/evidence/optimization-survey.md` (new); read-only
  across the repositories. Timing probes, where a finding needs one, run on the CI runners through an
  explicit dispatched workflow after the live runner inventory check, never on Michael's dev Mac without a
  loan.
- **Blocked by:** none.
- **Size:** no code; about 2–4 agent-days of reading and small timing probes. Confidence: low.
- **Validation:** the survey table is reviewed once by an independent reviewer for missed lanes.

### OPT-1 onward · tasks · One per optimization MMA-10 finds

Created by MMA-10, not now: their number and sizes are unknown until the survey. Each follows the same
delivery as the other items (its own branch and worktree, one local review, merge into the feature branch
of its repository). An inference task lands on the inference feature branch; the SceneWorks task that first
uses it carries the interim feature pin in the same batch, and MMA-9 sets the final pin. A task whose
optimization Michael declines as a user option is closed with his decision. A task that changes a lane's composition selection in SceneWorks merges after that lane's item
(MMA-3 to MMA-7).

### MMA-11 · story · Running out of memory fails the job, not the Mac

- **Goal:** on MLX, a job that exhausts memory ends as a typed out-of-memory job failure while the worker
  and the machine stay up (REQUIREMENTS E12): a derived MLX memory limit that leaves the OS reserve, a
  cache limit, an in-process guard that stops the job through its cancel flag when system memory pressure
  turns critical, and the last-resort restart of the MLX worker process D13 decides (never the app or
  the API).
- **Acceptance:**
  - With a stubbed pressure source turning critical mid-job, the job stops at its next engine eval point,
    fails with the typed out-of-memory error naming peak footprint, minimum and budget, the worker drops
    its cached models, and the next job runs.
  - The derived default MLX limit equals unified memory less the OS reserve; a user's Settings ceiling
    still overrides it.
  - With the stub held critical past the grace period after the cancel, the desktop app terminates and
    restarts the MLX worker process only; the API and desktop app keep their process ids, and the job fails
    with the same error.
- **Inherits:** E5, E10, E12.
- **Touches:** `crates/sceneworks-worker/src/generator_cache.rs` (derived limit `:840-866`, cache limit);
  new `crates/sceneworks-worker/src/memory_guard.rs` (footprint and pressure reader, cancel); the job
  error type and failure text; `apps/desktop/src/setup.rs` (last-resort watch on the `mlx_worker` child, restart through the existing
  worker supervisor, failure text).
- **Blocked by:** none.
- **Size:** ~900 lines.
- **Validation:** unit tests with stubbed footprint and pressure sources; a real-weight check of the
  guard in MMA-9 on a CI Mac runner, never on Michael's dev Mac.

## 3. Dependencies

```text
MMA-1 ──► MMA-2 ──┬──► MMA-3 ──┐
                  ├──► MMA-4 ──┤
                  ├──► MMA-5 ──┤  (MMA-5 also waits for SW-F394 on main)
                  ├──► MMA-6 ──┼──► MMA-9
                  └──► MMA-7 ──┤
MMA-8 ─────────────────────────┤
MMA-10 ──► OPT-1…n ────────────┤
MMA-11 ────────────────────────┘
```

MMA-3 to MMA-7 can run in parallel once MMA-2 lands. They share three files, each in a separate part:
`admission/minimum.rs` (one provider each), the registration call in `utility_dispatch.rs`, and
`admission/utility.rs` (MMA-5 the describer functions, MMA-7 the RefMod functions). Merge them into the
feature branch one at a time. MMA-8, MMA-10 and MMA-11 can start at once.

## 4. How the decisions shaped the plan

| Decision | Effect on the plan |
|---|---|
| D1–D6, D9, D10 (recommendations) | As in the items above. |
| D7 (b) | MMA-8 drops ctime from the `VerifiedSourceCache` match and adds the chmod case to its acceptance. |
| D8 (no new refusals) | MMA-1 builds the warning path and the today's-refusal-rule seam end to end, including the app; MMA-3 to MMA-7 refuse below the minimum only where today's rule refuses, at the point REQUIREMENTS E3 names, and warn otherwise; the API never refuses on the minimum. |
| D10 (a), made precise | MMA-3 down-tiers only to installed tiers after resolution, never below today's chooser. |
| D11 (b), widened to speed | MMA-10 and the tasks it creates; a mirrored inference feature branch with interim pins; MMA-9 sets the final pin and re-captures model quants the tasks changed. |
| D13 (a), worker only | MMA-11 terminates and restarts only the MLX worker process; never the app or the API. |
| D12 (a) | Lanes whose refusal rule reads model files warn at submit and before the source guard, and refuse where they refuse today. |

## 5. Campaign size (MMA-9)

These are my estimates, not measurements. Confidence: low. Draft 0.4 counts anchors per model quant, as the
two-anchor rule requires; draft 0.3 counted optimized captures per job mode, which over-counted modes and
under-counted resident anchors.

Starting point, image and video (REQUIREMENTS §3.3): about 331 shipped model quants. 139 classified
combinations already have a resident anchor and 84 an optimized anchor; the 62 unclassified combinations
hold some more resident captures. About one in five combinations engages no measure (48 of 231 classified),
where one capture is both anchors. Whether every corpus combination is a shipped model quant was not
checked.

| Job kind | Optimized captures | Resident captures | Minutes per capture (load + a few steps) |
|---|---|---|---|
| Image and video | ~190–250 | ~130–190 | 3–10 |
| LLM / VLM | ~40 (about 7 models × 3 tiers × 2 backends) | ~40 | 2–5 |
| Training | ~50 (trainable families × backends × adapter or full) | ~50 | 5–15 |
| Audio and other | ~20 | ~20 | 3–10 |

Total: about 540–660 captures, roughly 30–110 runner-hours at the per-capture minutes above, plus a
re-capture of both anchors for every model quant an MMA-10 task changes. That addition is unknown until
the survey; if a task changes a whole engine lane, it can approach a full re-capture of that lane. Spread over
the CUDA runners and the two Mac runners, that is about 2–5 days of wall time, plus weight downloads for the
93 combinations with no retained evidence. The runner count comes from the live inventory at dispatch, not
from this table.

## 6. Out of plan, recorded so it is not lost

- **SW-F352 posture mismatch.** The main MLX and Candle image bridges hard-code
  `RouteFailurePolicy::legacy_ordinary()` (`admission/image.rs:406`, `:817`) instead of the declared route
  profile, so `MlxImageRequest`'s declared fail-closed posture is not applied. MMA-3 edits these lines;
  applying the declared posture changes behaviour outside this design, so it is a question for Michael.
- **Stale doc comment.** `candle_memory_strategy/estimates.rs:647` still describes a loader-closure currency
  check that no longer exists. MMA-3 corrects the comment while it edits that file.
- **`AGENTS.md` states the two-anchor rule narrowly.** Its memory-fit bullet covered only a new model's
  fit matrix and never named the two anchors or "per model quant"; the calibration runbook, the anchor-plan
  schema and the harness cite it as "the AGENTS.md two-anchor rule". PR #3618 (separate from this design)
  rewrites the bullet as the general rule.
