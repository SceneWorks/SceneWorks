# Minimum-memory admission: implementation plan

**Status:** draft 0.4, for review with [REQUIREMENTS.md](REQUIREMENTS.md). No CodeGraph items exist. After
Michael approves a reviewed draft, this plan becomes one SW feature written with a single `create_work`
call, every item `ready`, with the `blocked_by` edges below.

The plan follows the requirements' recommended decisions (D1–D11). A different answer changes the items
named in §4.

## 1. Shape

- **Repository:** `SceneWorks/SceneWorks` only. Under D11 (a) no engine optimization is added, so no
  inference branch or pin bump is planned. If an item finds the engine already implements a measure but does
  not expose it to SceneWorks, that item surfaces it to Michael before widening.
- **Delivery:** one pushed feature branch. Each item gets its own local branch and worktree, one independent
  local review, a local merge into the feature branch and a push, with no task PR and no CI wait. One final
  PR to `main` after feature acceptance.
- **Walking skeleton first:** MMA-1 delivers the whole path (packaged store → minimum → worker refusal
  before the source guard → API refusal before binding capture → stamp) for the image cells that already
  have a measured optimized anchor (the six `minimax_h3_image` rows; the three MLX ones also have their
  resident anchor, so the skeleton covers both anchors).
- **Shared seam:** MMA-1 adds one minimum provider per job kind behind a single call in
  `utility_dispatch.rs` and in the API submit path. Lane items add their provider in their own module and
  touch the shared files only to register it.
- **One terminal item:** MMA-9 owns the measurement campaign, store and matrix regeneration, the
  decision-diff, the feature-end review and the final PR.

## 2. Items

Sizes are hand-written changed lines, excluding generated files and recorded fixtures. Confidence in each
size: low to medium.

### MMA-1 · story · Refuse below the minimum before any file is touched (walking skeleton)

- **Goal:** for image jobs on cells with a measured optimized anchor, compute the minimum at request geometry
  from the packaged store alone; refuse in the worker before the source guard against the live budget, and
  in the API before binding capture against capacity. Closes REQUIREMENTS §3.1 and §3.2 for those cells and
  builds the seam every lane plugs into.
- **Acceptance:**
  - A `minimax_h3_image` job with a live budget below its minimum is refused with a typed refusal naming
    model, tier, backend, minimum, budget and basis; the source guard, downloader and evictor are never
    called.
  - The same job with the budget at its minimum proceeds, and its `advanced.memoryStrategy` stamp records
    the minimum and basis.
  - On a co-located host the API refuses a submit whose minimum exceeds capacity without calling binding
    capture, and accepts one that fits capacity but not the live budget.
- **Inherits:** E1, E2, E3, E4, E7, E10.
- **Touches:** new `crates/sceneworks-core/src/admission/minimum.rs` (provider trait, image provider, image
  optimized-anchor scaling rule); `memory_anchor.rs` (optimized-row lookup over `regime_anchors` and
  fully-optimized `anchors`; component bytes and architecture facts on the six H3 rows);
  `crates/sceneworks-worker/src/utility_dispatch.rs` (call before `begin_source_guard_before_fetch_cancelable`,
  `:348`); `admission/decision.rs` (stamp fields); `apps/rust-api/src/{jobs,generation}.rs` (call before
  `capture_portable_model_binding`).
- **Blocked by:** none.
- **Size:** ~1,400 lines.
- **Validation:** cfg-free unit tests in `sceneworks-core`; worker and API tests with stubs that fail when
  the guard, downloader, evictor or binding capture is called.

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

### MMA-3 · story · Image lanes: the minimum is the only memory refusal

- **Goal:** every image route family (MLX request and residency policy, bespoke edit and control, Candle
  main, image detail, bespoke ladder and floor, conditioning, Krea control, imported checkpoints, MOSS,
  InstantID, SenseNova, Iris restoration and depth, DLSS 5, StarVector) refuses only below the minimum and
  runs the optimized composition when its own candidates do not fit. Imported checkpoints use their family
  cell (E2). The Candle down-tier follows D10.
- **Acceptance:**
  - With the live budget one byte above a cell's minimum, a job on MLX and one on Candle that today is
    refused by the lane estimate (for example the MLX residency weights floor) is admitted with the
    optimized composition.
  - An imported SDXL checkpoint is refused below, and admitted above, the `sdxl` cell's minimum adjusted
    for its import-record bytes, with no file read before the refusal.
  - A request without an exact tier keeps its requested tier while that tier's minimum fits.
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
  post-load admission no longer admits without memory context when a minimum exists, and selects the
  optimized composition when the live budget covers only the minimum. The SVD constant and the Mochi disk
  reads are replaced by the minimum.
- **Acceptance:**
  - A Wan and an LTX job below their minimum are refused before the snapshot is resolved.
  - A video job outside the packaged curves but with a minimum runs with a stamped memory context instead
    of the fail-open path (`video_admission.rs:2382-2423`).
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
  - A Rewrite job and a JoyCaption job below their minimum are refused before the source guard.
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
  ControlNet training get the pre-guard check at the worker and the capacity check at API submit.
  `IRIS_MEMORY_FLOORS_GIB` is replaced by anchor rows; its 6 declared adapter rows stay as basis `floor`
  until measured.
- **Acceptance:**
  - A non-Iris LoRA training job and a full fine-tune job below their minimum are refused before the source
    guard and, on a co-located host, at submit.
  - Iris training refuses and admits at the same boundaries the old table produced, including the
    ranks-per-device and teacher terms.
- **Inherits:** E2, E3, E4, E5, E6, E10.
- **Touches:** `admission/minimum.rs` (training provider), `admission/training.rs`, `training_jobs.rs`,
  `iris_training.rs`, `sceneworks-options/src/training_validation/iris.rs`,
  `apps/rust-api/src/{training,iris_curricula}.rs` (and the stale comment at `training.rs:3019-3025`).
- **Blocked by:** MMA-2.
- **Size:** ~1,500 lines.
- **Validation:** weights-free tests per training kind; API tests for submit refusal.

### MMA-7 · story · Audio and remaining model jobs gated on the minimum

- **Goal:** one mechanism applied per lane:

  | Lane | Today | Change |
  |---|---|---|
  | YuE, YuE2, transcription | Lane-local numbers in `admission/audio.rs` | Audio anchor kind and provider; pre-guard check |
  | RefMod | `admit_refmod_*` | Pre-guard check |
  | SAM3, dataset upscale | Not routed | Routed with a minimum |
  | Model convert (D9 a) | Not routed | Routed on host memory |
- **Acceptance:**
  - Each lane in the table refuses below its minimum before the source guard and admits above it.
- **Inherits:** E2, E3, E5, E6.
- **Touches:** `admission/minimum.rs` (audio provider), `admission/{audio,mod}.rs`,
  `admission/utility.rs` (RefMod functions only), audio, RefMod, segmentation, dataset upscale and model
  convert handlers.
- **Blocked by:** MMA-2.
- **Size:** ~900 lines.
- **Validation:** weights-free tests per lane.

### MMA-8 · story · Verify each model once until it changes

- **Goal:** close the re-hash cases in REQUIREMENTS §3.5 inside `VerifiedSourceCache`: identity-keyed records,
  records written by downloads and imports, Windows FAT/exFAT/SMB recorded (D6), ctime per D7,
  future-dated files recorded, a fallback store when the main store is unwritable.
- **Acceptance:**
  - After one verification, a second job performs no hash after a folder move within the volume, a
    completed `.partial` download, an import, and on a Windows FAT/exFAT fixture.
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

- **Goal:** terminal item. Capture each missing resident and optimized anchor for every shipped model quant
  in REQUIREMENTS §4, with component bytes and architecture facts recorded; raise any model quant the
  runners cannot capture to Michael; regenerate the store and matrix; run the decision-diff; feature-end
  review; final PR.
- **Acceptance:**
  - The final matrix shows both measured anchors for every shipped model quant in §4, or Michael's recorded
    decision for one that could not be captured (AT4).
  - AT1–AT3 pass on a CUDA runner and a Mac runner.
  - The decision-diff shows new refusals only in the D8 class (AT5).
- **Inherits:** E9, E10.
- **Touches:** `config/memory-anchors.json`, `config/memory-calibration-plan.json`, `docs/generated/*`; the
  existing `.github/workflows/memory-catalog-campaign.yml` is dispatched, not changed.
- **Blocked by:** MMA-3, MMA-4, MMA-5, MMA-6, MMA-7, MMA-8.
- **Validation:** the campaign is the evidence, dispatched once through the existing workflow on the CUDA
  and Mac runners after the live runner inventory check; not on Michael's dev Mac.

## 3. Dependencies

```text
MMA-1 ──► MMA-2 ──┬──► MMA-3 ──┐
                  ├──► MMA-4 ──┤
                  ├──► MMA-5 ──┤  (MMA-5 also waits for SW-F394 on main)
                  ├──► MMA-6 ──┼──► MMA-9
                  └──► MMA-7 ──┤
MMA-8 ─────────────────────────┘
```

MMA-3 to MMA-7 can run in parallel once MMA-2 lands. They share three files, each in a separate part:
`admission/minimum.rs` (one provider each), the registration call in `utility_dispatch.rs`, and
`admission/utility.rs` (MMA-5 the describer functions, MMA-7 the RefMod functions). Merge them into the
feature branch one at a time. MMA-8 can start at once.

## 4. Where a decision changes the plan

| Decision | If answered differently |
|---|---|
| D1 (b) or (c) | MMA-1 and MMA-2 read and write registry evidence or the matrix instead of the store; MMA-2 gains a sync step. |
| D2 (b) | The scaling rules in MMA-1 and MMA-4 to MMA-7 drop out; each provider returns the anchor value. |
| D3 (b) | Every unmeasured cell refuses from MMA-1 onward; MMA-9's campaign must run before the feature branch is usable. |
| D4 (b) | MMA-3 to MMA-7 lose "optimized composition when own candidates do not fit"; E6 shrinks. |
| D5 (b) | MMA-2 drops the interim one-anchor minimum; model quants without a measured optimized anchor abstain until MMA-9. |
| D6, D7 | MMA-8 changes only its stamp-match rule. |
| D8 (b) | MMA-3 to MMA-7 never refuse on an `anchor_derived` minimum. |
| D9 | MMA-7 gains or loses the named utilities. |
| D10 (b) | MMA-3 drops its third criterion. |
| D11 (b) | MMA-5 and MMA-6 gain engine work in `SceneWorks/inference` (mirrored branch, pin bump in MMA-9); sizes unknown until inspected, likely more than one item each. |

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

Total: about 540–660 captures, roughly 30–110 runner-hours at the per-capture minutes above. Spread over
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
- **The two-anchor rule is missing from `AGENTS.md`.** `docs/calibration-runbook.md:166`,
  `packages/schemas/memory-anchor-plan.schema.json` and `scripts/memory-calibration-harness.mjs:1614` cite
  "the AGENTS.md two-anchor rule", and `AGENTS.md` does not contain it; `FEATURE_DEVELOPMENT.md` does. Adding
  it to `AGENTS.md` is a one-paragraph doc change that does not depend on this design.
