# Review log

This log records the disposition of every review finding against the minimum-memory admission documents.
A finding is **Accepted** (the docs changed), **Modified** (accepted in a different form, with the reason),
**Rejected** (with the reason) or **Open** until the author records a disposition. A review does not
approve the requirements; only Michael does.

## Draft history

| Draft | Date | Change |
|---|---|---|
| 0.1 | 2026-12-05 | First draft, written against `main` `f9dd64cb4f` after four read-only code traces (image; video and training; describers; evidence and verification). |
| 0.2 | 2026-12-05 | Round 0 dispositions below. Main changes: cell includes job mode, variant and decoder; a new scaling rule for optimized anchors; anchor rows carry component bytes and architecture facts; the API checks capacity before binding capture; the worker checks the live budget before the source guard; D7 now keeps ctime; D10 and D11 added; campaign recomputed. |
| 0.3 | 2026-12-05 | Michael's round 1 correction below: the measurement counts now cover the whole capture corpus, not only the runtime store. |
| 0.4 | 2026-12-06 | Michael's round 1 correction R1-2: two anchors per model quant. New term "model quant"; job mode becomes a derivation axis; E1, E2, E9, D5, AT4, MMA-2, MMA-9 and the campaign size rewritten; §3.3 counts which combinations hold both anchors. |

## Round 0: internal adversarial review of draft 0.1 (2026-12-05)

One independent reviewer read draft 0.1 against the code. It checked 22 code citations (20 correct, 2 wrong)
and reported 20 findings: 2 BLOCKER, 12 MAJOR, 6 MINOR. The author re-checked both blockers and finding 4
in the code before accepting them.

| # | Sev | Finding | Disposition |
|---|---|---|---|
| R0-1 | BLOCKER | The law cannot scale a measured optimized anchor: `derive_image_phase_peaks` returns nothing for an anchor measured with tiled decode, chunked attention or a windowed transformer (`memory_anchor.rs:4556-4561`, MLX `:4680-4686`). MMA-1 relied on a law that does not exist. | **Accepted.** E2 now requires a scaling rule for optimized anchors (bounded terms kept, geometry terms scaled). MMA-1 builds it for images; MMA-4 to MMA-7 for their job kinds. §3.3 states the gap. |
| R0-2 | BLOCKER | Component bytes and architecture facts come from files or a loaded model; no packaged row carries them (`memory_anchor.rs:2650-2656`); the catalog has no file sizes. D5's "218 cells" could not be computed before the source guard; 37 of the 218 carry `underivedReason`. | **Accepted.** E1 requires the capture and extraction tooling to write those facts into each row (tooling may read files; the runtime may not). MMA-1 does it for the six H3 rows, MMA-2 for every image and video row. D5 now says 181. |
| R0-3 | MAJOR | "Cell" was too coarse: lookups refuse across mode, references, overlays, batch, variant and decoder; all H3 rows are text-to-image, so other modes had no minimum forever. | **Accepted.** Cell now includes mode, variant and decoder (§2); references and batch are request geometry scaled by E2; the campaign counts modes. |
| R0-4 | MAJOR | The API hashes files at submit through `capture_portable_model_binding` before any proposed check. | **Accepted.** Confirmed at `apps/rust-api/src/jobs.rs:316` and `portable_admission.rs:663-680`. E4 puts the API check before binding capture; §3.2 and AT1 cover it. |
| R0-5 | MAJOR | A live-budget check at submit refuses work that is merely queued. | **Accepted.** E4 compares against capacity at submit; E3 compares against the live budget at worker claim, when the job is about to run. "Capacity" and "live budget" are defined in §2. |
| R0-6 | MAJOR | E5 ("no refusal above the minimum") conflicted with the kept Run recheck and the Candle down-tier. | **Accepted.** E5 now says the Run recheck refuses only when the live budget at that time is below the minimum. D10 added for the down-tier order. |
| R0-7 | MAJOR | "Optimized" included output-changing measures that SW-F352 forbids admission to choose (DEC-8, MEM-4). | **Accepted.** "Optimized composition" is now every equivalent measure the engine implements today (§2). |
| R0-8 | MAJOR | Overlay and import byte sizes are not recorded anywhere. | **Accepted.** E2 adds a recorded size to LoRA and import records (MMA-2), the download-metadata size for a LoRA not yet downloaded, and stamps an unpriced overlay otherwise. |
| R0-9 | MAJOR | The D8 class was wider than stated: an `anchor_derived` minimum can exceed today's estimate and refuse jobs that would complete; ADM-7 also asks for refusal latency. | **Accepted.** D8 now names both kinds and offers (b), measured-only refusals. The decision-diff lists the kinds separately with latency. |
| R0-10 | MAJOR | D7 reversed a deliberate safeguard without a risk line, and `SourceStampV1` has other users. | **Accepted.** D7 now recommends keeping ctime and states the risk of dropping it. E8 and MMA-8 leave the other stamp users unchanged. The future-dated case names the same risk. |
| R0-11 | MAJOR | On a Mac an under-estimated minimum is swap, a GPU watchdog kill or a kernel panic, not a clean out-of-memory. | **Accepted.** D4's risk line states it and asks Michael to approve it explicitly. |
| R0-12 | MAJOR | MMA-5 and MMA-6 had unbounded engine scope ("lanes gain missing optimizations"). | **Accepted.** D11 added: the minimum is what the engine implements today; new engine optimizations are a separate decision. The plan is SceneWorks-only under D11 (a). |
| R0-13 | MAJOR | Training axes left out Iris ranks per device, the REPA teacher and the full-with-activation-checkpointing artifact; the declared adapter rows were undefined. | **Accepted.** E2's training row adds them; E10 and MMA-6 keep the declared rows as basis `floor` until measured. |
| R0-14 | MAJOR | Campaign arithmetic was wrong (657 captures, not 550–600; 35–112 h, not 40–80 h) and ignored modes. | **Accepted.** Recomputed with modes: about 770–870 captures, 40–150 runner-hours, confidence low. |
| R0-15 | MINOR | "MMA-3 to MMA-7 touch disjoint files" was false; MMA-2 was a 1,600-line chokepoint. | **Accepted.** §3 of the plan names the three shared files and the merge order. The LLM, training, audio and video scaling rules moved into MMA-4 to MMA-7. |
| R0-16 | MINOR | CLIP analysis, model convert and image detail were dropped without being named. | **Accepted.** §4 names image detail; D9 covers CLIP analysis and model convert. |
| R0-17 | MINOR | The `ltx_2_5` optimized row is stored in `anchors`, not `regime_anchors`. | **Accepted.** E1's lookup reads both. |
| R0-18 | MINOR | E9's "approved reason" worked as an exception register. | **Accepted.** E9 now raises each uncapturable cell to Michael during the campaign; no pre-approved list. |
| R0-19 | MINOR | Factual slips: the statement date, the matrix line count, a `base_admission.rs` citation pointing at test code, a stale doc comment in `estimates.rs:647`. | **Accepted.** Date removed (the starting session recorded it as 2026-12-06, after this baseline); line count about 236k; citation now `:559-581`; the stale comment is listed in plan §6. |
| R0-20 | MINOR | Labels used without definition (SGA, APP-4, ADM-*, DEC-8, decision-diff, basis values, fail-closed family, anchor geometry, `TieredDescriber`). | **Accepted.** §2 defines them; §8 explains `TieredDescriber`. |
| R0-Q1 | Question | Are the Candle H3 optimized rows measured or estimated? Their source name contains "estimated-ladder". | **Resolved: measured.** The evidence files (`docs/calibration/sw-f363-candle/*-optimized-evidence.json`) record `"execution": "executed"` and per-phase device peak measurements; "estimated-ladder" is part of the calibration identity string, not the method. |

## Round 1: Michael (2026-12-05)

| # | Finding | Disposition |
|---|---|---|
| R1-1 | "This CAN'T be true: only 7 have a fully optimized measurement. I have run countless real-weight runs across almost every model." | **Accepted; the draft was wrong.** Draft 0.2 counted only `config/memory-anchors.json`, which keeps one unbounded derivation anchor per cell, and counted only captures with all four bounded measures engaged. Re-counted over the whole corpus on `main` (all campaign branches are merged): 426 executed captures, 61 models, 293 (model, backend, tier) combinations; 84 combinations have a capture with every measure the engine implements for that model engaged, 147 were captured only in shallower compositions, 62 could not be classified. Table: [evidence/executed-captures.md](evidence/executed-captures.md). §3.3 rewritten; E1 and MMA-2 now promote the existing fully optimized captures; E9 and the campaign count only cells still missing one (about 690–790 captures, down from 770–870). |
| R1-2 | "I changed that rule a few months back, instead of deriving from one anchor we use 2. We measure the fully optimized, the fully resident, and derive everything else in-between. So we gather two measurements per model quant. I guess it was not captured as a standing rule." | **Accepted; draft 0.3 was built on the old one-anchor design.** Draft 0.3 stated the two-anchor rule in §1 but then designed around one anchor per cell: the minimum came from the optimized anchor alone, intermediate compositions were still derived from one anchor, the resident anchor was captured only for cells with no anchor at all, and cells included job mode, so the campaign counted optimized captures per mode. Draft 0.4: §2 adds "model quant" (model, tier, backend, variant, decoder) as the unit the two anchors are measured for, and defines both anchors; E1 requires both anchors per shipped model quant and derives partly optimized compositions between them; E2 makes job mode a derivation axis instead of a lookup boundary; E9 and AT4 require both anchors at feature end; D5 is limited to the interim before the campaign; MMA-2 and MMA-9 follow; the campaign is now about 540–660 captures and 30–110 runner-hours (confidence low). §3.3 and the evidence table now count both anchors: of 231 classified combinations, 54 have both (10 real pairs, 44 where one capture is both), 85 only resident, 30 only optimized, 62 neither. The rule is now a CodeGraph rule (lesson `b3f8f095`). Where it is written in the repository, and where the code and docs lag, is in REQUIREMENTS §1 and §3.3 and plan §6. |
