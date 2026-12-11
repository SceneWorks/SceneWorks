# Minimum-Memory Admission (SW-F398 / MMA-10): Cross-Lane Memory and Speed Optimization Survey

**Item:** `SW-7425` (`MMA-10`) — Survey every lane for missing memory and speed optimizations  
**Requirements:** `REQUIREMENTS.md` §4, §5 (D9, D11), §6 (E11)  
**Date:** 2026-12-06  
**Inspected baselines (read-only code audit; zero GPU/inference compute run locally):**
- `SceneWorks`: `8122cfb8c1077b2150d407cdeaacf88335dc10e9` (`feature/sw-f398-minimum-memory-admission`, pinning `inference` at `93d72c95ec` in `Cargo.toml:199-202` and `crates/sceneworks-worker/Cargo.toml:49-54`)
- `inference`: `93d72c95ec58447d9c702732b2ea3c0c21668c7e` (`main`)

---

## 1. Classification Legend (E11 Rules)

Every finding is classified strictly under `REQUIREMENTS.md` E11 so the coordinator can create `OPT-1`…`OPT-24` tasks via `sync_plan` (all blocking `MMA-9`):

| Category | Meaning under E11 | Anchor & admission placement |
|---|---|---|
| `equiv-memory` | Lowers peak memory while keeping output within SW-F352's recorded quality bound | Joins **optimized composition**; measured in optimized anchor |
| `equiv-speed-neutral` | Speeds up execution, memory-neutral, output-equivalent | **On by default** in both anchors |
| `equiv-speed-droppable` | Speeds up execution, output-equivalent, **raises peak memory** | **Droppable rung**: engaged in resident anchor, excluded from optimized composition, enabled only when budget covers it |
| `output-changing` | Changes output beyond SW-F352's recorded quality bound | **Blocking question for Michael** (user option only; never chosen automatically by admission) |

Lane admission wiring already owned by `MMA-3`–`MMA-7` and the Mac OOM guard owned by `MMA-11` are explicitly distinguished below and are **not** filed as `OPT` tasks.

---

## 2. Starting Points Investigation & Disposition

The four starting points named in `IMPLEMENTATION_PLAN.md` (`MMA-10`) were verified directly against `SceneWorks` and `inference` source:

| Starting point | Verified status in `SceneWorks` + `inference` (`93d72c95ec`) | Disposition |
|---|---|---|
| **1. LLM layer streaming** | `inference:crates/llm/mlx-llm/src/residency.rs:1-65,408` already implements `SequentialStack` (`EncoderResidency::Sequential`, dropping Gemma-4 21.85 GB layer stack to 1 layer + 2.01 GB embeddings), **but ONLY** in `mlx-llm/src/models/llama.rs:98` for media text encoders. It is **not** implemented for `mlx-llm/src/models/qwen35.rs` (Qwen3.8-27B, Qwen4-35B-A3B, MiniMax-H3-Image-PE, SenseNova-Loop), `joycaption`, or `starvector`, is **not** exposed via `core_llm::LoadSpec` (`core-llm/src/request.rs:1239-1327`), and **`candle-llm` has zero layer streaming across all decoders**. Additionally, `candle-llm/src/provider/vision_tower.rs:1-98` implements `VisionTower::on_demand` + `SmallPieces` **only for `is_qwen4`** (`candle-llm/src/provider.rs:3112`), not for Qwen3.8-27B / Loop / other VLMs or `mlx-llm`. | Confirmed genuine findings → **OPT-1**, **OPT-2** |
| **2. Trainer block swap** | `inference:crates/media/candle-gen/candle-gen-minimax-h3/src/training/{mod.rs:28-40,step.rs:24,171,396,memory.rs:460}` (`MiniMaxH3Dit::window_block` + `plan_block_residency`) and `mlx-gen-minimax-h3/src/training/mod.rs:25-33` already prove and ship 1-block-window streaming during checkpointed training (cutting 33B DiT training weight residency from 50 blocks to 1 block, numerically identical). **Zero other trainers** in `candle-gen` or `mlx-gen` implement trainer block swap (`wan` 14B, `ltx` 19B, `qwen_image_2_1` 20B, `krea_2_raw`/`krea_2_control` 12B, `sd3_5` 8B, `z_image` 6B, `flux3`, `moss_image`, `anima`, `kolors`, `sdxl`, `iris_3b`). Also `flux3` (Lens) trainer lacks gradient checkpointing entirely. | Confirmed genuine findings → **OPT-6**, **OPT-7**, **OPT-8**, **OPT-9** |
| **3. Qwen3.8-27B decoding speed** *(2026-11-18 M5 Max int8: ~55 tok/s Splash+DFlash2 vs ~18.5 MLX MTP)* | Substantial work has already landed since 2026-11-18: SW-F374 wired DFlash2/DSpine linear speculation on MLX q4/q8 (`SceneWorks:docs/qwen4-describer/evidence/comparison-mlx-q8-run47581380562.md:23` now measures **34.9 tok/s** on MLX q8 linear DFlash2 vs 18.5 tok/s MTP), SW-7353 added BF16 shadow LM head (`LoadSpec::draft_lm_head_quantize`) and CUDA block-draft graphs (`inference` `46dc53e37`), SW-7354 added single-dispatch fused Metal & CUDA GDN tree kernels (`inference` `fa626e469`), and SW-7395 added 8 fused Metal decode kernels (`inference` `f361cea0f`). **Five concrete gaps remain:** (a) `SceneWorks:crates/sceneworks-worker/src/block_draft.rs:206-212` never sets `draft_lm_head_quantize` for BF16 targets; (b) `block_draft.rs:218-222` hard-codes `SpeculativeVerify::Linear` for **both** CUDA and MLX citing only CUDA RTX PRO 6000 BF16 — post-SW-7354 single-dispatch Metal GDN tree verification has never been re-benchmarked against Splash's 55.3 tok/s (pre-SW-7354 tree evidence in `sw-7200/speculative-paths.md:119` predates the fused Metal kernel); (c) 6 rows of `AUTO_BLOCK_DRAFT_DECISIONS` (`core-llm/src/speculative.rs:266-364`: Candle Qwen3.8 DFlash2 `q4`, Candle DSpine `q4`/`q8`/`bf16`, and MLX Qwen3.8 DFlash2/DSpine `bf16`) are still `"pending"`; (d) `mlx-llm/src/primitives/decode_kernels.rs` (SW-7395) is gated strictly to `PrecisionProfile::Qwen4` (`mlx-llm/src/models/qwen35.rs:88-172`), excluding Qwen3.8-27B and SenseNova-Loop; (e) batch describe runs continuous batches of 8 with speculation **disabled** (`comparison-mlx-q8-run47581380562.md:12`). Note: `CANDLE_LLM_CUDA_GRAPHS` is already default-on for CUDA (`candle-llm/src/decode/graph.rs:121`). | Confirmed genuine findings → **OPT-3**, **OPT-4**, **OPT-5** |
| **4. MLX image residency floor never reaching bounded measures** | **Two distinct halves:** **(Half A — SceneWorks admission wiring, already owned by MMA-3):** `SceneWorks:crates/sceneworks-worker/src/mlx_fit_gate/residency.rs:960-1035` and `evidence.rs:551-640` refuse at the weights floor before the request selector can engage already-implemented MLX bounded measures (on `flux_dev`, `flux2_klein_9b`, `qwen_image`, `z_image`, `krea_2_*`, `anima`, `chroma`, `kolors`, `sdxl`, and — already upgraded in `inference` `93d72c95ec` ahead of the stale `memory-matrix.json` snapshot — `sana`, `sd3`, `sensenova`, `iris_3b`). **`MMA-3` (`IMPLEMENTATION_PLAN.md:124`) owns fixing that SceneWorks gate.** **(Half B — genuinely missing MLX engine implementations in `inference` `93d72c95ec`):** `mlx-gen-flux2/src/memory_strategy.rs:241-244` (`flux2_dev`, **32B DiT**!) and `mlx-gen-ideogram/src/memory_strategy.rs:397-400` (`ideogram_4`, `ideogram_4_turbo`) still declare `codec: Missing`, `attention: Missing`, `block_stack: Unsupported`, even though `flux2_klein_9b` in the same crate (`:1061`) and Candle `flux2`/`ideogram` already implement all four rungs (`S+D+A+T`). Likewise `qwen_image_2_1` (20B DiT) lacks block streaming and block-causal chunked attention on both backends (`mlx-gen-qwen-image-2-1/src/memory_strategy.rs:1803-1808`), `mlx-gen-chroma/src/memory_strategy.rs:475-478` and `mlx-gen-kolors/src/memory_strategy.rs:959-962` still declare `codec: DecodeGeometryPolicyOnly` (not yet graduated to unconditional `TilingSupported`), `iris_3b_depth`/`iris_3b_restore` lack a bounded-attention carrier (`mlx-gen-iris/src/memory_strategy.rs:448`), and `flux3`, `moss_image`, `instantid_realvisxl`, `supra2_img` lack bounded measures on both backends. | Half A = **MMA-3** (not an OPT task); Half B = confirmed genuine findings → **OPT-10**, **OPT-11**, **OPT-12** |

---

## 3. Complete Lane-by-Lane Survey Table (`REQUIREMENTS.md` §4 + D9a)

Every lane in scope was inspected across both `SceneWorks` and `inference` (`93d72c95ec`). Abbreviations for `RouteMemoryContractSpec` rungs: **S** = `staged_residency`, **D** = `bounded_decode` (tiled VAE), **A** = `bounded_attention` (chunked/FlashAttention), **T** = `bounded_transformer_residency` (block streaming/windowed stack).

### 3.1 Image — Candle (`CandleImageRoute` + special image lanes)

| Lane / Model family | What was checked (`repo:file:line`) | Implemented today (at `93d72c95ec`) | Findings / Disposition |
|---|---|---|---|
| **Flux.1** (`flux_dev`, `flux_schnell`), **PuLID Flux** | `inference:candle-gen-flux/src/memory_strategy.rs`, `candle-gen-pulid/src/memory_strategy.rs`, `candle-gen-flux/src/transformer.rs` | S, D, A, T; FlashAttention (`sdpa_budgeted_bhsd`). Synchronous `copy_to_device` block streaming; no step-cache. | **OPT-15** (async H2D prefetch), **OPT-17** (optional TeaCache) |
| **Flux.2** (`flux2_dev`, `flux2_klein_9b*`) | `inference:candle-gen-flux2/src/{memory_strategy.rs,transformer.rs:825-876}` | S, D, A, T; FlashAttention. Synchronous H2D block copy; no step-cache. | **OPT-15**, **OPT-17** |
| **Ideogram 4 / 4 Turbo**, **Sana 1600M / Sprint**, **Z-Image / Edit / Turbo**, **Krea-2 Turbo** | `inference:candle-gen-{ideogram,sana,z-image}/src/memory_strategy.rs`, `candle-gen-krea/src/{lib.rs:3224,pipeline.rs:724-760}` | S, D, A, T on all of these (`krea_2_turbo` at `lib.rs:3224` has S+D+A+T). Synchronous H2D block copy; no step-cache. | **OPT-15**, **OPT-17** |
| **MiniMax-H3 Image** (`minimax_h3_image` / `CandleImageRoute::MinimaxH3ImageEdit`) | `inference:candle-gen-minimax-h3/src/{image_memory_strategy.rs:171-205,memory_strategy.rs:881-907,dit/model.rs:771}`, `SceneWorks:crates/sceneworks-worker/src/image_jobs/routing.rs:1092` | S (`Unconditional`), D (`TilingSupported`), A (`Chunked` + FlashAttention), T (`Streamable`, 1-block host-to-device window). Synchronous H2D `window_block` copy; no step-cache. | **OPT-15** (async H2D prefetch), **OPT-17** (optional TeaCache) |
| **Krea-2 Raw** & **Krea-2 Control** | `inference:candle-gen-krea/src/lib.rs:3528,4358`, `SceneWorks:docs/generated/memory-matrix.json` | `krea_2_raw` (`lib.rs:3528`) has S only (`codec: Missing`, `attention: Missing`, `block_stack: Unsupported`); `krea_2_control` (`lib.rs:4358`) has S, D, A (`block_stack: StructurallyNotApplicable`, no transformer-window execution path), despite `krea_2_turbo` (`lib.rs:3224`) supporting full S+D+A+T. | **OPT-12**, **OPT-15**, **OPT-17** |
| **Qwen-Image v1 / Edit-2511** & **Edit-2511 Lightning** | `inference:candle-gen-qwen-image/src/{memory_strategy.rs,transformer.rs:731-735}`, `memory-matrix.json` | S, D, A, T on `qwen_image` & `qwen_image_edit_2511`; `qwen_image_edit_2511_lightning` lacks T on Candle (MLX has S+D+A+T). | **OPT-12** (lightning T parity), **OPT-15**, **OPT-17** |
| **Qwen-Image 2.1 / 2.1 Turbo** (20B DiT) | `inference:candle-gen-qwen-image-2-1/src/memory_strategy.rs:819-826` | S, D only. Explicitly declares no block-streaming loader and no block-causal chunked attention (`StructurallyNotApplicable` due to missing implementation, not architecture). | **OPT-11** (20B T+A), **OPT-15**, **OPT-17** |
| **SD 3.5 Large (8B) / Large Turbo / Medium** | `inference:candle-gen-sd3/src/memory_strategy.rs` vs `mlx-gen-sd3/src/memory_strategy.rs:13` | S only (`codec: Missing`, `attention: Missing`, `block_stack: Unsupported`), while MLX already has S, D, A, T! | **OPT-12** (Candle parity D+A+T), **OPT-15**, **OPT-17** |
| **Anima** (`base`, `turbo`, `aesthetic`), **Chroma 1** (`base`, `flash`, `hd`), **Kolors**, **Bernini Image** | `inference:candle-gen-{anima,chroma,kolors,bernini}/src/memory_strategy.rs` vs MLX twins | Candle lacks D+A+T (`anima`, `chroma`, `kolors`) and S+A+T (`bernini_image`), whereas MLX already implements T (+ D/A where effective) on all four! | **OPT-12**, **OPT-15** |
| **SDXL / RealVisXL / Illustrious XL** | `inference:candle-gen-sdxl/src/memory_strategy.rs`, `pipeline.rs:11` | S, D, A + FlashAttention; lacks T (`block_stack: Unsupported`), whereas `mlx-gen-sdxl` already has T (`Streamable`). | **OPT-12** (T parity), **OPT-15** |
| **Iris-3B** (gen, restore, depth) | `inference:candle-gen-iris/src/memory_strategy.rs:10,555-570,621-648` vs `mlx-gen-iris/src/memory_strategy.rs:367-458` | `iris_3b` (gen) has S, A (pixel-space, D structurally N/A); `iris_3b_depth` & `iris_3b_restore` have S & D structurally N/A and declare `attention: Missing` (`:647`, because `DepthRequest`/`TransformRequest` carry no `GenerationMemory` budget); all three declare `block_stack: EagerOnly` (`:569,648`) while MLX already implements `Streamable`! | **OPT-12** (Candle T parity + depth/restore A carrier), **OPT-15** |
| **SenseNova U1 8B** (all 6 variants, image gen) | `inference:candle-gen-sensenova/src/memory_strategy.rs:747-788` vs `mlx-gen-sensenova/src/memory_strategy.rs:938-950` | Already implements **A (`Chunked`) and T (`Streamable` on non-fast, `StreamableWhenMarkerFile` on `fast`)** at `93d72c95ec` (`memory_strategy.rs:750-788`; S & D structurally N/A). Synchronous H2D block streaming; no step-cache. | **OPT-15** (async H2D prefetch only; already full A+T on Candle) |
| **Flux3 / Lens** (`flux3_klein`, `flux3_klein_base`), **MOSS-Image** (`base`, `sft`), **InstantID RealVisXL**, **Supra2-Img** | `inference:candle-gen-{flux3,moss-image,instantid,supra2}/src/memory_strategy.rs` | `flux3` & `instantid`: S only (`D/A/T` Missing/Unsupported); `moss_image` & `supra2`: none (`S/D/A/T` Unsupported/Missing). | **OPT-12**, **OPT-15** |
| **Mage-Flow** (6 variants) | `SceneWorks:docs/architecture/minimum-memory-admission/evidence/executed-captures.md:128-163`, `mlx_fit_gate/residency.rs:1026-1031` | Staged TE/VAE mirror; inherits underlying DiT execution contract; no separate Candle engine gap beyond matrix classification (`MMA-2`). | Nothing separate beyond **OPT-15** / **MMA-2** |
| **ImageDetail** (tiled ControlNet detail refine) | `SceneWorks:crates/sceneworks-worker/src/image_jobs/detail.rs:184,891` | Already spatially tiled; delegates denoise/VAE to underlying Candle image engine (`sdxl`, `flux`, etc.). | Nothing lane-specific (inherits **OPT-12**, **OPT-15**) |
| **Imported checkpoints** | `SceneWorks:crates/sceneworks-worker/src/image_jobs/base_admission.rs:277-345,559-581` | Reuses family Candle engine (`sdxl`, `flux`, etc.); admission pricing is owned by `MMA-3`. | Nothing lane-specific (inherits **OPT-12**, **OPT-15**) |
| **DLSS 5** | `SceneWorks:crates/sceneworks-worker/src/dlss5_jobs.rs:1-35,80,309` | Invokes user's external NVIDIA binary `video2dlssnr`; zero SceneWorks/inference model execution code. | **Nothing found** (external binary; checked `dlss5_jobs.rs:1-315`) |
| **StarVector 1B / 8B** (Candle) | `inference:crates/llm/candle-llm/src/{starvector.rs:365-557,starvector_8b.rs:47-55}` | Runs StarCoder2 + SigLIP vision tower resident (`SiglipVisionTower::from_weights`), no decoder layer streaming, no staged vision tower. | **OPT-1**, **OPT-2** |

### 3.2 Image — MLX (`ImageRoute` + special image lanes)

| Lane / Model family | What was checked (`repo:file:line`) | Implemented today (at `93d72c95ec`) | Findings / Disposition |
|---|---|---|---|
| **Flux.2 Dev** (32B DiT — t2i, edit, control) | `inference:mlx-gen-flux2/src/memory_strategy.rs:219-282` vs `:1030-1065` (`flux2_klein_9b`) | **S only** (`codec: Missing`, `attention: Missing`, `block_stack: Unsupported`, `pinned_load_shape: EagerMaterialization`), despite `flux2_klein_9b` in the **same crate** and `candle-gen-flux2` having full S+D+A+T! | **OPT-10** (D+A+T for 32B DiT), **OPT-17** |
| **Ideogram 4 / 4 Turbo** | `inference:mlx-gen-ideogram/src/memory_strategy.rs:395-405` vs `candle-gen-ideogram` | **S only** (`codec: Missing`, `attention: Missing`, `block_stack: Unsupported`), while Candle already has S+D+A+T. Uncompiled epilogues. | **OPT-10** (D+A+T), **OPT-16** (`compile`), **OPT-17** |
| **Qwen-Image 2.1 / 2.1 Turbo** (20B DiT) | `inference:mlx-gen-qwen-image-2-1/src/memory_strategy.rs:1803-1808` | S, D only. Explicitly lacks block-streaming loader and block-causal chunked attention. Also uncompiled epilogues. | **OPT-11** (20B T+A), **OPT-16**, **OPT-17** |
| **Flux.1** (`flux_dev`, `flux_schnell`), **PuLID Flux**, **Flux.2 Klein 9B**, **Qwen-Image v1 / Edit-2511**, **Z-Image / Edit / Turbo**, **MiniMax-H3 Image** | `inference:mlx-gen-{flux,pulid,flux2,qwen-image,z-image,minimax-h3}/src/memory_strategy.rs` | All 4 rungs (S, D, A, T) + `transforms::compile` implemented in `inference` `93d72c95ec`! (SceneWorks residency-floor bypass is owned by `MMA-3`.) | **OPT-17** (optional TeaCache only) |
| **SD 3.5** (`large`, `large_turbo`, `medium`), **Sana 1600M / Sprint**, **Anima**, **Krea-2 Raw/Turbo**, **Bernini Image**, **SenseNova U1 8B** | `inference:mlx-gen-{sd3,sana,anima,krea,bernini,sensenova}/src/memory_strategy.rs` | All already implement S (except `bernini` `:1062` `Unsupported`, and `sensenova` `:938` structurally N/A), D (where applicable), A (`Chunked` / `sdpa_budgeted`), and T (`Streamable`) in `inference` `93d72c95ec`! (Note: `memory-matrix.json` is stale for `sana`/`sd3`/`sensenova`; SceneWorks floor fix is `MMA-3`.) **Missing:** `transforms::compile` epilogue fusion across all of these crates. | **OPT-16** (`compile` fusion), **OPT-17** (optional TeaCache) |
| **Chroma 1** (`base`, `flash`, `hd`) | `inference:mlx-gen-chroma/src/memory_strategy.rs:22-24,44-50,475-490` | S (`Unconditional`) + T (`Streamable`) implemented. Declares `codec: DecodeGeometryPolicyOnly` (`:475-478`, route-blind `Missing` — `Vae::decode_tiled` with SC-19753 full-image GroupNorm is not yet graduated to unconditional `TilingSupported`) and `attention: Missing` (`:480`, measured **−0.001%** peak movement on Metal because MLX's fused SDPA already streams scores). Lacks `transforms::compile`. | **OPT-12** (unconditional `TilingSupported` graduation), **OPT-16** (`compile`), **OPT-17** |
| **Kolors** | `inference:mlx-gen-kolors/src/memory_strategy.rs:28-30,957-974` | S (`Unconditional`) + T (`Streamable` over U-Net + ChatGLM3-6B) implemented. Declares `codec: DecodeGeometryPolicyOnly` (`:959-962`, route-blind `Missing` — same SC-19753 tiled VAE as SDXL, not yet graduated to unconditional `TilingSupported`) and `attention: Missing` (`:29,964` — **not a stale matrix**: `sdpa_budgeted_bhsd` was measured on Metal and moves peak **0.00% at both request and U-Net scopes** while losing query-row bit-exactness). Lacks `transforms::compile`. | **OPT-12** (unconditional `TilingSupported` graduation), **OPT-16** (`compile`), **OPT-17** |
| **SDXL / RealVisXL / Illustrious XL** | `inference:mlx-gen-sdxl/src/{memory_strategy.rs:20-22,765-792,lib.rs:814-824}` | S, D (`TilingSupported`, graduated post-SC-19753), T (`Streamable`) + `transforms::compile` implemented in `93d72c95ec`. `attention: Missing` (`:21,782`) is **measured, not stale**: `sdpa_budgeted_bhsd` reaches every site and moves peak **0.00% at both request and U-Net scopes** on Metal fused SDPA while losing query-row bit-exactness. | **Nothing found** (all effective rungs S+D+T+compile implemented; `attention` measured 0.00% gain on Metal; floor bypass is `MMA-3`) |
| **Iris-3B** (gen, depth, restore) | `inference:mlx-gen-iris/src/memory_strategy.rs:34-36,367-396,431-458` | `iris_3b` (gen) has S, A (`Chunked`), T (`Streamable`; D structurally N/A). `iris_3b_depth` & `iris_3b_restore` have T (`Streamable`; S & D structurally N/A) but declare `attention: Missing` (`:448`, because encoder-free requests carry no `GenerationMemory` budget). All three lack `transforms::compile`. | **OPT-12** (`iris_3b_depth`/`iris_3b_restore` bounded-attention carrier), **OPT-16** (`compile`) |
| **Flux3 / Lens**, **MOSS-Image**, **InstantID RealVisXL**, **Supra2-Img** | `inference:mlx-gen-{flux3,moss-image,instantid,supra2}/src/memory_strategy.rs` | `flux3` & `instantid`: S only (`D/A/T` Missing/Unsupported); `moss_image` & `supra2`: none (`S/D/A/T` Unsupported/Missing). All lack `compile`. | **OPT-12**, **OPT-16** |
| **ImageDetail**, **Imported checkpoints** | `SceneWorks:crates/sceneworks-worker/src/image_jobs/{detail.rs,mlx.rs,base_admission.rs}` | Inherit underlying MLX image engines; floor bypass owned by `MMA-3`. | Nothing lane-specific |
| **StarVector 1B / 8B** (MLX) | `inference:crates/llm/mlx-llm/src/{starvector_1b.rs,starvector_8b.rs:48-57,297}` | StarCoder2 + SigLIP vision tower resident; no decoder layer streaming, no staged vision tower. | **OPT-1**, **OPT-2** |

### 3.3 Video — Candle & MLX (`VideoRoute` & `CandleVideoRoute`)

| Lane / Model family | What was checked (`repo:file:line`) | Implemented today (at `93d72c95ec`) | Findings / Disposition |
|---|---|---|---|
| **Wan 2.2** (14B T2V, 14B I2V, 5B TI2V, **VACE-Fun 14B**, **ComfyUI Wan**) | `inference:candle-gen-wan/src/{memory_strategy.rs,i2v_memory_strategy.rs,lib.rs:974-985}`, `mlx-gen-wan/src/{memory_strategy.rs,i2v_memory_strategy.rs}`, `SceneWorks:video_jobs/wan.rs:1272,3293` | Both backends have D (tiled 3D VAE) and S on I2V (`mlx-gen-wan/src/memory_strategy.rs` has `staged: Unsupported` on T2V/TI2V!). **Both backends lack A (`attention: Missing`) and T (`block_stack: Unsupported/EagerOnly`)** on a 14B dual-expert (28 GB BF16) video DiT! MLX has `compile`; Candle has no async H2D prefetch. | **OPT-13** (S+A+T for Wan/VACE-Fun), **OPT-15**, **OPT-17** |
| **SCAIL-2 14B** | `inference:candle-gen-scail2/src/memory_strategy.rs`, `mlx-gen-scail2/src/memory_strategy.rs` | **Zero** memory rungs on either backend (`staged: Unsupported`, `codec: Missing`, `attention: Missing`, `block_stack: Unsupported`) despite 14B Wan-architecture DiT and internal VAE tiling code! MLX also lacks `compile`. | **OPT-13** (S+D+A+T), **OPT-15**, **OPT-16**, **OPT-17** |
| **Krea Realtime 14B** (MLX) | `inference:mlx-gen-krea-realtime/src/memory_strategy.rs` | Zero memory rungs (`S/D/A/T` Unsupported/Missing); lacks `compile`. | **OPT-13**, **OPT-16** |
| **LTX-2.5** (19B audio-video DiT) | `inference:candle-gen-ltx/src/memory_strategy_2_5.rs:375-384`, `mlx-gen-ltx/src/memory_strategy_2_5.rs`, `mlx-llm/src/residency.rs:11-16` | MLX: full S (`SequentialStack` Gemma TE) + D + A + T + `compile`. **Candle: D + A + T, but `staged_residency: Unsupported` (`:375`)** — Gemma-4 text encoder (~26 GB BF16) is not staged on Candle! Also Candle lacks async H2D prefetch. | **OPT-14** (Candle staged TE), **OPT-15**, **OPT-17** |
| **LTX-2.3** (19B video DiT) | `inference:candle-gen-ltx/src/memory_strategy.rs`, `mlx-gen-ltx/src/memory_strategy.rs` | Candle: D only (`S/A/T` Unsupported/Missing). MLX: S + D only (`A/T` Missing/Unsupported) — even though `ltx_2_5` in the **exact same crate** already implements A (`Chunked`) and T (`Streamable`)! | **OPT-14** (LTX-2.3 S+A+T parity with LTX-2.5), **OPT-15**, **OPT-17** |
| **MiniMax-H3 / H3-Ref** (video) | `inference:candle-gen-minimax-h3/src/{memory_strategy.rs,dit/model.rs:771}`, `mlx-gen-minimax-h3/src/memory_strategy.rs` | Both backends already implement all 4 rungs (S, D, A, T) + MLX `compile`. Candle uses synchronous `window_block` H2D copy. | **OPT-15** (async H2D prefetch), **OPT-17** (optional TeaCache) |
| **Bernini** (video) | `inference:candle-gen-bernini/src/memory_strategy.rs`, `mlx-gen-bernini/src/memory_strategy.rs` | MLX has D, A, T (lacks S & `compile`); Candle has D only (lacks S, A, T). | **OPT-12** (Candle Bernini A+T), **OPT-15**, **OPT-16** |
| **Mochi 1** (10B video DiT) | `inference:candle-gen-mochi/src/`, `mlx-gen-mochi/src/` | No `memory_strategy.rs` on either backend; `staged` absent, `block_stack` absent, MLX lacks chunked attention & `compile` (only basic VAE tiling exists). | **OPT-14** (S+D+A+T), **OPT-15**, **OPT-16**, **OPT-17** |
| **SVD** | `inference:candle-gen-svd/src/memory_strategy.rs`, `mlx-gen-svd/src/memory_strategy.rs` | Both declare `S/D/A/T` Unsupported/Missing despite internal frame-chunked/tiled VAE decode code in both crates! | **OPT-14** (wire D+S in contract) |
| **Video upscale (SeedVR2 3B/7B)** | `inference:candle-gen-seedvr2/src/lib.rs:1-30`, `mlx-gen-seedvr2/src/lib.rs:1-30` | Both have temporal chunking; Candle has HD spatial tiling (`lib.rs:18`), **MLX explicitly lacks HD spatial tiling (`lib.rs:27`)**. **Both lack staged VAE/DiT residency and 1-step DiT block streaming** (huge win on 7B with ~0 speed penalty since it is 1-step!). | **OPT-23**, **OPT-16** |

### 3.4 Language and Vision-Language — Candle & MLX

| Lane / Model | What was checked (`repo:file:line`) | Implemented today (at `93d72c95ec`) | Findings / Disposition |
|---|---|---|---|
| **Qwen3.8-27B Describer**, **Rewrite**, **FilmPlan**, **MiniMax-H3 Prompt Expander** | `SceneWorks:crates/sceneworks-worker/src/{batch_describe_jobs.rs:1475-1640,prompt_refine_jobs.rs:995-1085,block_draft.rs:1-250,llm_kv_cache.rs:1-80}`, `inference:crates/contracts/core-llm/src/{request.rs:1239-1327,speculative.rs:263-435}`, `crates/llm/{mlx-llm,candle-llm}/src/{provider.rs,models/qwen35.rs,primitives/decode_kernels.rs}` | CUDA graphs default-on (`candle-llm/src/decode/graph.rs:121`); linear DFlash2 wired on MLX q4/q8 and Candle bf16; KV prefix cache & fused GDN kernels present. **Missing:** (1) layer streaming on MLX `qwen35` & all `candle-llm`; (2) `VisionTower::on_demand` + `SmallPieces` (Qwen3.8 keeps vision tower resident even for text-only Rewrite/FilmPlan/H3-PE!); (3) `draft_lm_head_quantize` unwired in `block_draft.rs:206-212`; (4) `SpeculativeVerify::Linear` hard-coded on MLX without post-SW-7354 fused-Metal tree evaluation & 6 pending `AUTO_BLOCK_DRAFT_DECISIONS` rows; (5) SW-7395 `decode_kernels` gated off for Qwen3.8-27B (`PrecisionProfile::Native`); (6) batch describe runs batches of 8 with speculation disabled. | **OPT-1**, **OPT-2**, **OPT-3**, **OPT-4**, **OPT-5** |
| **Qwen4-35B-A3B Describer** *(pending SW-F394 SceneWorks merge; engine already in `inference` `93d72c95ec`)* | `inference:crates/llm/{candle-llm,mlx-llm}/src/{provider.rs,models/qwen35/qwen4.rs}`, `core-llm/src/speculative.rs:366-420`, `SceneWorks:block_draft.rs:206-212` | Candle has `VisionTower::on_demand` + `SmallPieces` + DFlash2 (`q4/q8/bf16`); MLX has SW-7395 `decode_kernels` + DFlash2 (`q4/q8/bf16`). **Missing:** (1) decoder layer streaming on both backends; (2) `VisionTower::on_demand` + `SmallPieces` on MLX; (3) `draft_lm_head_quantize` wiring in SceneWorks `block_draft.rs` for BF16; (4) batched speculative decode in batch describe. | **OPT-1**, **OPT-2**, **OPT-3**, **OPT-5** |
| **SenseNova-Loop** (Describer & Loop utility) | `SceneWorks:crates/sceneworks-worker/src/loop_utility.rs`, `inference:crates/llm/{mlx-llm,candle-llm}/src/{provider.rs,models/qwen35.rs:79}` | Runs Qwen3.5/3.8 hybrid architecture (`SenseNovaFrozenHf`) with MTP head. Lacks layer streaming, staged vision tower, and SW-7395 `decode_kernels` on MLX (`PrecisionProfile::SenseNovaFrozenHf` excluded at `qwen35.rs:89`). | **OPT-1**, **OPT-2**, **OPT-4** |
| **VisionCaptioner**, **JoyCaption**, **Training Caption** | `SceneWorks:crates/sceneworks-worker/src/caption_jobs.rs:156-565`, `inference:crates/llm/{mlx-llm/src/joycaption.rs:256-284,candle-llm/src/llava.rs:259-300}` | `caption_jobs.rs:561` already sends `Speculative::Auto`. Both JoyCaption and VisionCaptioner keep `SiglipVisionTower` / ViT permanently resident and lack decoder layer streaming on both backends. | **OPT-1**, **OPT-2** |
| **Prompt Refine (Anubis)** | `SceneWorks:crates/sceneworks-worker/src/prompt_refine_jobs.rs:995-1051`, `inference:crates/llm/{mlx-llm,candle-llm}/src/models/llama.rs` | Text-only Llama-family decoder. `mlx-llm` has `SequentialStack` in `models/llama.rs:98`, **not exposed via `LoadSpec`**; `candle-llm` has no layer streaming. Note: compressed KV cache (`llm_kv_cache.rs`) already exists behind `SCENEWORKS_LLM_KV_COMPRESSION=qualified` for long-context Llama-3.2-3B & Qwen3-1.7B only. | **OPT-1** |
| **SenseNova VQA & Interleave** | `SceneWorks:crates/sceneworks-worker/src/sensenova_jobs.rs:193-258,1027`, `inference:crates/media/candle-gen/candle-gen-sensenova/src/memory_strategy.rs:750-788`, `mlx-gen-sensenova/src/memory_strategy.rs:938-950` | Unified 8B multimodal backbone. **Both** Candle (`Streamable` / `StreamableWhenMarkerFile` + `Chunked`) and MLX (`Streamable` + `Chunked`) already implement A+T (S & D structurally N/A). Remaining gaps: Candle async H2D prefetch (**OPT-15**) and MLX `compile` (**OPT-16**). | **OPT-15**, **OPT-16** |

### 3.5 Training — Candle & MLX

| Lane / Training kind | What was checked (`repo:file:line`) | Implemented today (at `93d72c95ec`) | Findings / Disposition |
|---|---|---|---|
| **MiniMax-H3-Image LoRA/LoKr training** | `inference:candle-gen-minimax-h3/src/training/{mod.rs:14-48,step.rs,memory.rs}`, `mlx-gen-minimax-h3/src/training/mod.rs:10-40` | **Gold standard:** staged caption & latent precompute, structural per-block gradient checkpointing, 1-block-window streaming (`window_block` / shard stream), tiled training SDPA (`with_differentiable_attention`), and packed q4/q8 frozen base support. Candle uses synchronous H2D block copy. | **OPT-15** (async H2D prefetch on Candle) |
| **Large DiT LoRA trainers** (`wan` 14B, `ltx` 19B, `qwen_image_2_1` 20B, `krea_2_raw` 12B, `sd3_5` 8B, `z_image` 6B, `moss_image`, `anima`, `kolors`, `sdxl`) | `inference:candle-gen-*/src/training*.rs`, `mlx-gen-*/src/training*.rs`, `candle-gen/src/train/{optim.rs,gradient_checkpoint.rs}`, `mlx-gen/src/train/optim.rs`, `SceneWorks:training_jobs.rs:2783-2895` | All implement gradient checkpointing + latent/caption precomputation (and Candle forces GC on for large families at `training_jobs.rs:2887`). **NONE implement trainer block swap / 1-block streaming!** Also none except `minimax-h3` support QLoRA over packed q4/q8 bases (`qwen-image-2-1/src/training.rs:202-208` explicitly refuses it). | **OPT-6** (trainer block swap), **OPT-9** (optional QLoRA — output-changing), **OPT-15** (async H2D prefetch) |
| **Flux3 / Lens LoRA trainer** | `inference:candle-gen-flux3/src/training/trainer.rs`, `mlx-gen-flux3/src/training/trainer.rs:330-400` | Precomputes latents, **but lacks BOTH gradient checkpointing AND trainer block swap** (only DiT trainer in the workspace without GC!). | **OPT-7** (gradient checkpointing), **OPT-6** (block swap) |
| **ControlNet training** (`krea_2_control`) | `inference:candle-gen-krea/src/{control_train.rs,control_trainer.rs}` | Implements gradient checkpointing + latent caching, but holds the entire frozen 12B Krea DiT + ControlNet copy resident on GPU (no block swap for frozen base blocks). | **OPT-6** (trainer block swap) |
| **Iris-3B training** (`iris_3b`, `iris_3b_depth`, `iris_3b_restore` — adapter & full fine-tune) | `inference:candle-gen-iris/src/train/{mod.rs:1025-1049,model.rs:715-1122}`, `mlx-gen-iris/src/train/mod.rs:868-871,1305-1349,1504-1518`, `gen-core-iris/src/train.rs:1980-1988`, `SceneWorks:crates/sceneworks-options/src/training_validation/iris.rs:602-607` | Implements selective/full activation checkpointing (`ac.should_checkpoint`), DDP/FSDP, and Qwen3-VL text-encoder precompute-and-drop via `TextConditioningMode::Cached` (engine default is `OnTheFly` at `gen-core-iris/src/train.rs:1981`; SceneWorks UI default sets `"cached"`). **Missing:** (1) frozen FP32 DINOv2 REPA teacher (~1.2–4.5 GB) truly stays permanently resident on device during the training loop (`candle-gen-iris/src/train/mod.rs:1042-1049`, `mlx-gen-iris/src/train/mod.rs:1305-1349,1504-1518`), and optimized composition must explicitly enforce `TextConditioningMode::Cached`; (2) **Candle/CUDA discrete VRAM only** (NOT MLX unified memory): full fine-tune holds FP32 AdamW moments + EMA (~24–36 GB on 3B params) in discrete VRAM with no CPU-offloaded FP32 optimizer/EMA option; (3) no trainer block swap for adapter runs; (4) no optional 8-bit AdamW. | **OPT-8** (staged REPA + `Cached` enforcement + Candle/CUDA CPU-offloaded FP32 optimizer/EMA), **OPT-6** (block swap), **OPT-9** (optional 8-bit AdamW — output-changing) |

### 3.6 Audio — Candle & MLX

| Lane / Model | What was checked (`repo:file:line`) | Implemented today (at `93d72c95ec`) | Findings / Disposition |
|---|---|---|---|
| **YuE** (7B Stage1 + 1B Stage2 + Codec/Vocoder) | `inference:crates/audio/candle-audio-yue/src/{engine.rs:8,196-205,stage1.rs:1-15,stage1/lm.rs:1-40,stage2.rs:43,119-205}` | Already stages Stage1 → drop → Stage2 → drop → Codec (`engine.rs:8,202`), uses `StaticKvCache`, and already batches CFG B=2 in Stage 1 (`stage1.rs:6`, `stage1/lm.rs:27-33`). **Missing:** (1) CUDA-graph AR decode (`GraphRunner` not wired for Stage1/Stage2); (2) decoder layer streaming for the 7B Stage 1 Llama on tight GPUs (inherits `candle-llm`). Note: Candle-only (Metal on macOS). | **OPT-19** (CUDA graphs, droppable), **OPT-20** (layer streaming) |
| **YuE2** (**YuE2-3B** MoT AR + NAR + Audio VAE; ~7.26 GB BF16 with AR+NAR twins) | `inference:crates/audio/candle-audio-yue2/src/{generate.rs:16-18,232-300,model.rs:1-36,866-955,nar.rs:46-47,988-1025,engine.rs:610-641}`, `SceneWorks:crates/sceneworks-worker/src/yue2_admission.rs:40-51` | Already has `StaticKvCache`, `sdpa_gqa`, AR offload during NAR (`nar.rs:46-47,988`), and experimental FP8 AR (`fp8.rs`). **Missing:** (1) **Batched B=2 CFG decode** — `generate.rs:232-248,278-283` ALREADY holds both `positive` and `negative` `StaticKvCache`s in memory, yet runs **two sequential B=1 `lm.decode(...)` passes** + two host syncs per token, reading all AR weights **twice per token** (reusing the two existing caches while batching `[2, 1, H]` across AR linear/MLP/`lm_head` projections adds <1 MB activation delta and zero KV padding!); (2) **CUDA-graph AR decode** — `generate.rs:298-299` explicitly notes *"minus the CUDA-graph fields this runtime has no counterpart for"* (~50–150 MB graph workspace, droppable under tight VRAM); (3) MoT layer streaming for tight GPUs. | **OPT-18** (batched B=2 CFG, memory-neutral), **OPT-19** (CUDA graphs, droppable), **OPT-20** (layer streaming) |
| **YuE2 Transcription — SheetSage2 + MERT-v2-FullSong** (`candle-audio-sheetsage2`) | `SceneWorks:crates/sceneworks-worker/src/{admission/audio.rs:8,294-338,yue2_transcription.rs:1-271,yue2_admission.rs:185-199,1070-1091,2006-2020}`, `inference:crates/audio/candle-audio-sheetsage2/src/{weight_plan.rs:7-52,provider.rs:270-363,411-508,pipeline.rs:16-70,model/{mod.rs:191-222,mert.rs:18-19,155-179,298-308,634-659,decoder.rs:50-55,178-194,253-261,weights.rs:21-84}}` | MERT-v2-FullSong 24-layer Conformer (~2.53 GB F32) + SheetSage2 BART decoder (~0.23 GB F32; ~2.76 GB total F32 weights). Already implements chunked MERT self-attention (`ATTENTION_QUERY_CHUNK = 512`, `mert.rs:19,298-308`), streaming 25-state layer mix (`forward_states`, `mert.rs:634-659`, `model/mod.rs:191-204`), sliding 300 s windows (`pipeline.rs:68-70`), incremental BART KV cache + single-pass cross-attention K/V (`decoder.rs:50-55,178-194`), and exclusive residency lock + unload before YuE2 loads (`yue2_transcription.rs:96-109,158-165,235-241`). `weight_plan.rs:13-22,33-38` pins dense F32 (`streamable: false`, required for F32 LoRA merge at `weights.rs:68-73` and F64 GRN at `mert.rs:164-170`). **Missing:** (1) `yue2_transcription.rs:202-206` hard-codes `Device::Cpu` unconditionally even on CUDA hosts, despite `provider.rs:272-275` confirming CUDA already supports every op (including f64 GRN) and only needs validation/routing; (2) `provider.rs:273-283` refuses `Device::Metal` solely due to the 4-line f64 L2 time-reduction in `Grn::forward` (`mert.rs:165-170`) — bridging just that `[1, 1, C]` reduction on CPU F64 unblocks Metal GPU execution for all 24 Conformer layers + BART decoder; (3) `decoder.rs:253-261` copies self-attention KV via `Tensor::cat` per token (up to 5,120 tokens/window) instead of pre-allocated `StaticKvCache`. *(Note: SceneWorks does not ship `whisper-large-v3`; `whisper_base` is only a download-layout smoke fixture in `snapshot_install.rs:122-216`.)* | **OPT-21** (CUDA/Metal GPU acceleration with CPU F64 GRN bridge + BART `StaticKvCache`, droppable to `Device::Cpu`) |

### 3.7 MMA-7 Utilities (RefMod, SAM3, Dataset Upscale, Model Convert)

| Utility lane | What was checked (`repo:file:line`) | Implemented today (at `93d72c95ec`) | Findings / Disposition |
|---|---|---|---|
| **RefMod extraction** | `SceneWorks:crates/sceneworks-worker/src/refmod_engine.rs:199-410,817-918`, `inference:candle-gen-minimax-h3/src/refmod.rs:5-15,96,288`, `mlx-gen-minimax-h3/src/refmod.rs:163,298-325` | Already loads **encode-half only** (`MiniMaxH3VideoVae::load_encode_only`: `encoder.*` + `quant_conv.*`), reuses one loaded VAE across batch items, and encodes **one temporal clip at a time** (`encode_planned_source`). | **Nothing found** (already encode-only and temporally streamed; pre-guard admission is `MMA-7`) |
| **SAM3 segmentation** | `SceneWorks:crates/sceneworks-worker/src/{segment_jobs.rs:8-35,person_segment_sam3.rs:22,62-70,person_segment_sam3_candle.rs:14,58-72,270,305}`, `inference:candle-gen-sam3/src/common.rs:27,84-90`, `mlx-gen-sam3/src/model.rs:90-107` | MLX defaults to **Q8 (~0.9 GB resident, IoU 0.9988 vs F32 3.2 GB)**. **Candle/CUDA runs pure dense F32 (~3.2 GB)** (`common.rs:90`, `person_segment_sam3_candle.rs:58,270`) — 3.5× larger than MLX Q8 and misses CUDA BF16 Tensor Core matmuls, because full Q8_0 GGUF degraded the ViT backbone (`sc-6361`). | **OPT-24** (Candle SAM3 BF16 compute / selective Q8 parity with MLX) |
| **Dataset upscale — SeedVR2** (3B & 7B) | `inference:candle-gen-seedvr2/src/lib.rs:1-30`, `mlx-gen-seedvr2/src/lib.rs:1-30` | Candle has HD spatial tiling + temporal chunking; **MLX lacks HD spatial tiling (`lib.rs:27`)**. Both hold the entire 3B/7B DiT (6–14 GB BF16) + 3D VAE resident simultaneously despite being a **one-step** upscaler where 1-block streaming has virtually zero speed overhead! | **OPT-23** (MLX HD tiling + 1-step block streaming & staged VAE/DiT on both backends), **OPT-16** |
| **Dataset upscale — Real-ESRGAN** | `SceneWorks:crates/sceneworks-worker/src/upscale_jobs.rs:3-65,559,848` | Runs pinned `real_esrgan_x{2,4}.onnx` via ONNX Runtime (`ort`) with CUDA/CoreML EP and spatial tiling already implemented. | **Nothing found** (already spatially tiled ONNX; admission routing is `MMA-7`) |
| **Model convert** (`ModelConvert` — LTX-2.3 & Flux2-Klein) | `SceneWorks:crates/sceneworks-worker/src/model_jobs/convert.rs`, `inference:mlx-gen-ltx/src/convert.rs:401-418,626-715`, `mlx-gen-flux2/src/convert.rs:174-220` | `convert_and_assemble` (`mlx-gen-ltx/src/convert.rs:642-656`) and `build_target_state_dict` (`mlx-gen-flux2/src/convert.rs:174-220`) materialize the **entire 19B LTX-2.3 (~38–45 GB) or Flux2-Klein (~18 GB) transformer in host/unified RAM (`HashMap<String, Array>`)** and cast/quantize all tensors in memory before writing out! | **OPT-22** (streaming tensor/block-by-block safetensors conversion: ~40–76 GB → <2 GB host RAM) |

---

## 4. Concrete Optimization Findings (`OPT-1` … `OPT-24`)

Each entry provides all task-creation fields required for `sync_plan` (coordinator replaces `OPT-N` placeholders with CodeGraph keys after creation; every `OPT-N` blocks `MMA-9`).

### OPT-1 · LLM/VLM decoder layer streaming (`SequentialStack` / block-window residency)
- **Repository:** `both` (`inference` + `SceneWorks`)
- **Category:** `equiv-memory`
- **Expected effect + source:** Cuts decoder weight peak residency from full stack (~13–54 GB on Qwen3.8-27B / Qwen4-35B-A3B / StarVector-8B) to 1–2 layers (~0.4–1.5 GB) + resident embeddings/LM head (~2.0–2.5 GB), numerically identical. Source: `inference:crates/llm/mlx-llm/src/residency.rs:1-65,408` (`SequentialStack` already proven on Gemma-4: 21.85 GB → 1 layer + 2.01 GB embeddings).
- **Peak memory / anchors:** Lowers peak memory; joins optimized composition (measured in optimized anchor).
- **Affected model quants:** `qwen3_8_27b`, `qwen4_35b_a3b`, `minimax_h3_image_pe`, `sensenova_loop`, `vision_captioner`, `joycaption`, `anubis`, `starvector_1b`, `starvector_8b` (all tiers, Candle & MLX).
- **Rough size:** ~2,200 lines (can be split into `mlx-llm` and `candle-llm` sub-tasks if preferred).
- **Files / symbols:**
  - `inference`: `crates/contracts/core-llm/src/request.rs` (`LoadSpec::offload_policy` / `layer_residency`), `crates/llm/mlx-llm/src/{residency.rs,provider.rs,models/qwen35.rs,joycaption.rs,starvector_1b.rs,starvector_8b.rs}`, `crates/llm/candle-llm/src/{provider.rs,models/{qwen35.rs,llama.rs,starcoder2.rs},llava.rs,starvector.rs,starvector_8b.rs}`
  - `SceneWorks`: `crates/sceneworks-worker/src/{batch_describe_jobs.rs,prompt_refine_jobs.rs,loop_utility.rs,caption_jobs.rs,vector_jobs.rs,refine_model_cache.rs}` (after `MMA-5`).
- **Local AC:**
  1. Weights-free / tiny-model unit test on `mlx-llm` (`Qwen35`) and `candle-llm` (`Qwen35` & `Llama`) proves streamed-layer forward matches resident forward token-for-token and reports active stream observation (`StreamObservation`).
  2. `core_llm::LoadSpec` exposes `layer_residency` (`Resident` | `Sequential`) and both providers honor it in load admission pricing (1-layer stack bytes instead of full stack).
  3. SceneWorks selects `Sequential` when admission chooses the optimized composition for an LLM/VLM job.

### OPT-2 · On-demand staged VLM vision tower & `SmallPieces` chunked prefill/vision attention across all VLMs
- **Repository:** `inference`
- **Category:** `equiv-memory`
- **Expected effect + source:** Frees ~1.2–2.0 GB of permanently resident vision-tower weights during text-only tasks on VLM snapshots (Rewrite, FilmPlan, H3-PE on abliterated Qwen3.8-27B) and during VLM autoregressive decode, and shrinks vision attention score tiles from 800 MB (`CONSTRAINED_ATTN_SCORES_BUDGET`) to 50 MB (`SMALL_ATTN_SCORES`) plus chunked prefill activations. Source: `inference:crates/llm/candle-llm/src/provider/vision_tower.rs:1-98` and `candle-llm/src/models/qwen35/qwen4.rs:28-62` (already implemented for Candle Qwen4 only at `candle-llm/src/provider.rs:3112`).
- **Peak memory / anchors:** Lowers peak memory; joins optimized composition.
- **Affected model quants:** `qwen3_8_27b` (Candle & MLX), `qwen4_35b_a3b` (MLX), `sensenova_loop` (Candle & MLX), `vision_captioner`, `joycaption`, `starvector_1b`, `starvector_8b` (all tiers).
- **Rough size:** ~1,100 lines.
- **Files / symbols:**
  - `inference`: `crates/llm/candle-llm/src/provider.rs:3112` (generalize `VisionTower::on_demand` beyond `is_qwen4`), `candle-llm/src/provider/vision_tower.rs`, `candle-llm/src/provider/generate.rs`, `candle-llm/src/{llava.rs,starvector.rs,starvector_8b.rs}`, `crates/llm/mlx-llm/src/{provider.rs:312-380,2463-2471,joycaption.rs,starvector_1b.rs,starvector_8b.rs}` (port `VisionTower::on_demand` + wire existing `chunked_prefill` into production decode under memory pressure).
- **Local AC:**
  1. Tiny-fixture tests on both `candle-llm` and `mlx-llm` prove text-only requests on a Qwen3.8/Qwen4/Loop VLM snapshot load **zero** vision-tower tensors, and image requests drop the vision tower after prefill when optimized/constrained residency is selected.
  2. `SmallPieces` vision-attention tile cap (`SMALL_ATTN_SCORES`) and chunked prefill match full-prefill logits on tiny synthetic Qwen3.5/Qwen3.8 and Qwen4 fixtures on both backends.

### OPT-3 · Qwen3.8-27B & Qwen4 block-draft speed parity (BF16 shadow LM head wiring, pending `AUTO_BLOCK_DRAFT_DECISIONS`, post-SW-7354 MLX adaptive tree)
- **Repository:** `both` (`SceneWorks` + `inference`)
- **Category:** `equiv-speed-droppable` (block draft + optional shadow LM head + tree workspace add ~0.6–4.0 GB peak memory; engaged in resident anchor, excluded from optimized composition, enabled only when budget covers it)
- **Expected effect + source:**
  1. Wiring `LoadSpec::draft_lm_head_quantize` (already implemented in SW-7353, `core-llm/src/request.rs:1300-1307`) in `SceneWorks:block_draft.rs:206-212` avoids reading the ~2.5 GB BF16 `lm_head` during draft steps on BF16 Qwen3.8-27B & Qwen4 (lossless to target verification).
  2. Completing the 6 pending `AUTO_BLOCK_DRAFT_DECISIONS` rows (`core-llm/src/speculative.rs:266-364`: Candle Qwen3.8 DFlash2 `q4`, Candle DSpine `q4`/`q8`/`bf16`, and MLX Qwen3.8 DFlash2/DSpine `bf16`) unlocks DFlash2 where post-SW-7353 CUDA graphs + fused kernels beat MTP.
  3. Re-evaluating `SpeculativeVerify::AdaptiveTree` on MLX M5 Max with SW-7354's single-dispatch fused Metal GDN tree kernel (`mlx-llm/src/primitives/gated_delta.rs:4349`) targets closing the gap between current linear DFlash2 (**34.9 tok/s**, `comparison-mlx-q8-run47581380562.md:23`) and Splash+DFlash2 tree (**55.3 tok/s**, `docs/qwen38-block-draft/REQUIREMENTS.md:39`) — up to **~1.5× faster** if tree wins on MLX!
- **Timing probe needed (CI runners ONLY — not run locally):** Dispatch `speculative_bench` workflow on CI Mac M5 Max and CUDA RTX PRO 6000 comparing: (a) MLX Qwen3.8-27B `{q4, q8, bf16}` linear vs post-SW-7354 `AdaptiveTree` (with `draft_lm_head_quantize: Q8/Q4` on `bf16`); (b) CUDA Qwen3.8-27B `{q4, q8, bf16}` post-SW-7353 DFlash2/DSpine vs MTP (with `draft_lm_head_quantize: Q8/Q4` on `bf16`).
- **Affected model quants:** `qwen3_8_27b`, `minimax_h3_image_pe`, `qwen4_35b_a3b` (`bf16`, `q8`, `q4`) on MLX & Candle/CUDA.
- **Rough size:** ~500 lines + CI timing probe.
- **Files / symbols:**
  - `inference`: `crates/contracts/core-llm/src/speculative.rs:263-435` (`AUTO_BLOCK_DRAFT_DECISIONS` + per-backend recommended `SpeculativeVerify`)
  - `SceneWorks`: `crates/sceneworks-worker/src/block_draft.rs:206-228` (`with_block_draft`, `request_speculation`).
- **Local AC:**
  1. `with_block_draft` sets `spec.draft_lm_head_quantize` for dense `bf16` targets when budget covers the shadow head and leaves it `None` for quantized tiers and optimized-composition runs (unit-tested).
  2. Zero `"pending"` rows remain in `AUTO_BLOCK_DRAFT_DECISIONS` for shipped Qwen3.8-27B and Qwen4 tiers (every row backed by a post-SW-7353/SW-7354 CI campaign run id).
  3. `request_speculation` selects per-backend verified mode (`AdaptiveTree` vs `Linear`) from the measured decision table and drops block draft / tree workspace cleanly when budget covers only the target minimum.

### OPT-4 · Extend `mlx-llm` SW-7395 fused Metal decode kernels (`decode_kernels`) to Qwen3.8-27B and SenseNova-Loop
- **Repository:** `inference`
- **Category:** `equiv-speed-neutral`
- **Expected effect + source:** Replaces thousands of tiny per-step Metal kernel launches (RMSNorm, gated RMSNorm, short depthwise conv, single-row dense linear) with the 8 fused Metal kernels already shipped for Qwen4 in SW-7395 (`mlx-llm/src/primitives/decode_kernels.rs:1-10`, `mlx-llm/src/models/qwen35.rs:88-172`). Expected **~1.10–1.25× faster** plain & speculative decode on MLX, zero extra peak memory. Note: `decode_kernels.rs:4-5` documents minor fp32 reduction-order ULP differences; verify within SW-F352 quality bound (and preserve exact `MLX_LLM_GDN_KERNEL=0` fallback for bit-exact reference tests).
- **Timing probe needed (CI Mac runner ONLY):** Compare MLX Qwen3.8-27B `{q4, q8, bf16}` and SenseNova-Loop decode tok/s and 20-image describer JSON validity with `decode_kernels` on vs off.
- **Affected model quants:** `qwen3_8_27b`, `minimax_h3_image_pe`, `sensenova_loop` (all tiers) on MLX.
- **Rough size:** ~350 lines.
- **Files / symbols:** `inference:crates/llm/mlx-llm/src/models/qwen35.rs:88-172` (`PrecisionProfile::norm`, `gated_norm`, `project`, `convolve`), `mlx-llm/src/primitives/decode_kernels.rs`, `mlx-llm/src/models/qwen35/qwen4/tests.rs:448-475`.
- **Local AC:**
  1. `PrecisionProfile::Native` and `PrecisionProfile::SenseNovaFrozenHf` dispatch through `decode_kernels` on GPU streams when `GDN_KERNEL` is enabled and fall back cleanly when `MLX_LLM_GDN_KERNEL=0` or off-GPU.
  2. Tiny synthetic `Qwen35` and `SenseNovaFrozenHf` numerical equivalence tests verify max abs diff within bf16 rounding tolerance against unfused ops.

### OPT-5 · Batched speculative decoding for tiered dataset describe
- **Repository:** `both` (`inference` + `SceneWorks`)
- **Category:** `equiv-speed-droppable` (batch size B > 1 multiplies KV + GDN recurrent state linearly; engaged when budget covers B > 1 + proposer, dropped to B = 1 in optimized composition)
- **Expected effect + source:** `SceneWorks:docs/qwen4-describer/evidence/comparison-mlx-q8-run47581380562.md:12` documents that production dataset describe sends images in batches of 8 and *"a batch decodes without a proposer (both engines' batched generate runs plain continuous decoding)"*. Adding batched MTP/block-draft verification (or budget/throughput-guided concurrency) combines continuous-batching weight reuse with speculative token acceptance for **~1.3–2.0× dataset throughput** (source: Splash 3.9× at 4 concurrent requests noted in `docs/qwen38-block-draft/REQUIREMENTS.md:188`).
- **Affected model quants:** `qwen3_8_27b`, `qwen4_35b_a3b` (all tiers) on Candle & MLX.
- **Rough size:** ~1,200 lines.
- **Files / symbols:**
  - `inference`: `crates/llm/mlx-llm/src/decode/{continuous.rs,batch.rs,engine.rs}`, `crates/llm/candle-llm/src/decode/{continuous.rs,batch.rs,engine.rs}`
  - `SceneWorks`: `crates/sceneworks-worker/src/batch_describe_jobs.rs:1962-2060`.
- **Local AC:**
  1. Synthetic batched speculative test (`B=2..4`) on `mlx-llm` and `candle-llm` produces greedy outputs identical to `B=1` non-speculative decoding for every sequence in the batch.
  2. `batch_describe_jobs.rs` reports proposer counters and drops batch size to `1` when live budget is near the minimum.

### OPT-6 · Trainer block swap / 1-block-window streaming across large DiT & UNet trainers
- **Repository:** `inference`
- **Category:** `equiv-memory`
- **Expected effect + source:** Reduces device training weight residency from all transformer/UNet blocks to **1 block** during checkpointed forward and reverse-order backward — e.g., Wan 2.2 14B (~28 GB → ~0.7 GB), LTX 19B (~38 GB → ~0.8 GB), Qwen-Image-2.1 20B (~40 GB → ~0.7 GB), Krea-2 Raw & ControlNet 12B (~24 GB → ~0.6 GB), SD3.5 Large 8B (~16 GB → ~0.4 GB), Z-Image 6B (~12 GB → ~0.4 GB), plus Flux3/Lens, MOSS-Image, Anima, Kolors, SDXL, and Iris-3B adapter runs. **100% numerically equivalent.** Source: already proven and shipped for `minimax_h3_image` (33B DiT, 50 blocks → 1 block) in `inference:candle-gen-minimax-h3/src/training/{mod.rs:28-40,step.rs:171,396,memory.rs:460}` and `mlx-gen-minimax-h3/src/training/mod.rs:25-33`.
- **Peak memory / anchors:** Lowers peak memory dramatically; joins optimized composition for every trainable family.
- **Affected model quants:** Every trainable family except `minimax_h3_image`: `wan`, `ltx`, `qwen_image_2_1`, `krea_2_raw`, `krea_2_control`, `sd3_5`, `z_image`, `flux3`, `moss_image`, `anima`, `kolors`, `sdxl`, `iris_3b` (adapter) on Candle & MLX.
- **Rough size:** ~2,500 lines (coordinator may split into Tier-1 ≥12B DiTs `wan`/`ltx`/`qwen_image_2_1`/`krea` and Tier-2 ≤8B trainers for parallel delivery).
- **Files / symbols:**
  - `inference`: shared host-window / shard-stream helper in `crates/media/candle-gen/candle-gen/src/train/` and `crates/media/mlx-gen/src/train/`, wired into `candle-gen-{wan,ltx,qwen-image-2-1,krea,sd3,z-image,flux3,moss-image,anima,kolors,sdxl,iris}/src/train*` and `mlx-gen-{wan,ltx,qwen-image-2-1,krea,sd3,z-image,flux3,moss-image,anima,kolors,sdxl,iris}/src/train*`, plus `TrainingConfig` / residency planner in `gen-core-train`.
- **Local AC:**
  1. Tiny synthetic-model parity test per trainer proves 1-step loss and adapter gradients under 1-block streaming match resident checkpointed training within float tolerance.
  2. Residency planner automatically selects resident blocks when budget covers them and 1-block streaming in optimized composition, with unit tests verifying peak-weight accounting equals 1 block + trunk.

### OPT-7 · Gradient / activation checkpointing for Flux3 / Lens trainer
- **Repository:** `inference`
- **Category:** `equiv-memory`
- **Expected effect + source:** Cuts per-step training activation memory from O(L) (every block's intermediates retained) to O(1) (block boundary inputs only, ~60–80% activation reduction), numerically identical. Source: every other DiT trainer in `candle-gen` and `mlx-gen` already implements gradient checkpointing (`candle-gen/src/train/gradient_checkpoint.rs`, `mlx-gen-z-image/src/training.rs`).
- **Peak memory / anchors:** Lowers peak memory; joins optimized composition.
- **Affected model quants:** `flux3_klein`, `flux3_klein_base` (Lens) training on Candle & MLX.
- **Rough size:** ~450 lines.
- **Files / symbols:** `inference:crates/media/candle-gen/candle-gen-flux3/src/training/trainer.rs`, `crates/media/mlx-gen/mlx-gen-flux3/src/training/trainer.rs`.
- **Local AC:**
  1. `TrainingConfig::gradient_checkpointing = true` runs segmented block recomputation on both Candle and MLX Flux3 trainers and matches non-checkpointed gradients on a tiny fixture.
  2. Uncheckpointed mode remains selectable for resident anchor captures.

### OPT-8 · Iris-3B training memory reductions (staged/precomputed REPA teacher + `TextConditioningMode::Cached` enforcement; Candle/CUDA-only CPU-offloaded FP32 optimizer/EMA for full fine-tune)
- **Repository:** `both` (`inference` + `SceneWorks`)
- **Category:** `equiv-memory`
- **Expected effect + source:**
  1. Qwen3-VL text-encoder precompute-and-drop **already exists** via `TextConditioningMode::Cached` (`mlx-gen-iris/src/train/mod.rs:868-871`, `candle-gen-iris/src/train/mod.rs:1025,1038`; engine default is `OnTheFly` at `gen-core-iris/src/train.rs:1981`, freeing ~8.9 GB when `"cached"` is selected per `SceneWorks:sceneworks-options/src/training_validation/iris.rs:602-607`), whereas the **frozen FP32 DINOv2 REPA teacher** (~1.2–4.5 GB) truly stays permanently resident on device throughout the training loop (`candle-gen-iris/src/train/mod.rs:1042-1049`, `mlx-gen-iris/src/train/mod.rs:1305-1349,1504-1518`). Precomputing/caching REPA teacher tokens before the training loop (or staging the teacher off-device on CUDA when crops vary) and explicitly selecting `TextConditioningMode::Cached` in optimized composition removes both encoders from peak training memory AND avoids redundant teacher forwards across epochs.
  2. **Candle/CUDA discrete VRAM ONLY (NOT MLX unified memory, where CPU and GPU share one physical memory pool so host offload saves zero bytes):** for full fine-tune (`iris_3b`, `iris_3b_depth`, `iris_3b_restore`), FP32 AdamW moments (`m`, `v` ≈ 24 GB) + EMA (≈ 6–12 GB) dominate discrete VRAM; CPU-offloaded FP32 AdamW/EMA updates execute identical FP32 arithmetic in host RAM while cutting peak discrete GPU VRAM by **~24–36 GB**.
- **Peak memory / anchors:** Lowers peak memory; joins optimized composition (Part 1 on both Candle & MLX; Part 2 on Candle/CUDA discrete VRAM only).
- **Affected model quants:** `iris_3b`, `iris_3b_depth`, `iris_3b_restore` training (full & adapter, with/without REPA) on Candle & MLX (Part 1) and Candle/CUDA full fine-tune (Part 2).
- **Rough size:** ~1,100 lines.
- **Files / symbols:**
  - `inference`: `crates/media/candle-gen/candle-gen-iris/src/train/{mod.rs,model.rs}`, `crates/media/mlx-gen/mlx-gen-iris/src/train/{mod.rs,teacher.rs}`, `crates/contracts/gen-core-iris/src/train.rs`
  - `SceneWorks`: `crates/sceneworks-worker/src/iris_training.rs` (enforce `TextConditioningMode::Cached` + staged REPA + CUDA CPU-offloaded optimizer/EMA in optimized composition).
- **Local AC:**
  1. Synthetic Iris-3B tests on both Candle and MLX prove staged/precomputed REPA teacher produces identical flow + REPA loss and drops the REPA teacher (alongside the already-supported `TextConditioningMode::Cached` Qwen3-VL drop) before step 0; optimized composition always selects `TextConditioningMode::Cached`.
  2. Synthetic Candle/CUDA full-finetune test proves CPU-offloaded FP32 AdamW + EMA step matches on-device FP32 AdamW + EMA weights bit-for-bit (or within 1e-6) and is never enabled on MLX unified memory.

### OPT-9 · Optional QLoRA (quantized frozen base) & 8-bit AdamW optimizer (`output-changing` — BLOCKING QUESTION TO MICHAEL)
- **Repository:** `both` (`inference` + `SceneWorks`)
- **Category:** `output-changing`
- **Expected effect + source:** Training adapters over packed q4/q8 frozen DiT weights cuts base weight memory (host + device) by 2×–4× (e.g. Qwen-Image-2.1 20B: 40 GB → 10–20 GB; Wan 14B: 28 GB → 7–14 GB; LTX 19B: 38 GB → 10–19 GB), and 8-bit AdamW cuts full-finetune optimizer state by ~75% (24 GB → 6 GB on Iris-3B). Source: `minimax_h3_image` already ships packed q4/q8 frozen-base training (`candle-gen-minimax-h3/src/training/mod.rs:3`, `mlx-gen-minimax-h3/src/training/mod.rs:26`), whereas `qwen-image-2-1/src/training.rs:202-208` and other trainers explicitly refuse packed tiers. Because quantized frozen weights and 8-bit optimizer states change gradient/weight trajectories slightly relative to dense BF16 / FP32 AdamW, admission may not choose them automatically.
- **Blocking question for Michael:** *"Should we ship optional user-selected QLoRA (training LoRA/LoKr over packed Q4/Q8 frozen base weights, matching MiniMax-H3-Image) on large DiT trainers (`qwen_image_2_1`, `wan`, `ltx`, `sd3_5`, `krea`, `z_image`, `flux3`) and/or an optional 8-bit AdamW optimizer for full fine-tuning (`iris_3b`)? Both change exact training trajectories slightly relative to dense BF16 / FP32 AdamW, so they would ship only as explicit user options, never auto-selected by admission."*
- **Affected model quants:** Large trainable DiTs + Iris-3B full fine-tune (only if Michael approves).
- **Rough size:** ~1,600 lines (closed if declined).
- **Files / symbols:** `inference:crates/media/{candle-gen/candle-gen,mlx-gen}/src/train/optim.rs`, large trainer crates; `SceneWorks:crates/sceneworks-worker/src/training_jobs.rs`, `crates/sceneworks-options/`.
- **Local AC (if approved):**
  1. Explicit user option enables QLoRA on supported packed tiers and 8-bit AdamW on full fine-tune; default stays dense BF16 + FP32 AdamW and admission never auto-enables them.
  2. Tiny synthetic training runs converge cleanly and export portable LoRA/checkpoint artifacts.

### OPT-10 · MLX Image parity: `bounded_decode`, `bounded_attention`, and `bounded_transformer_residency` on `mlx-gen-flux2` (`flux2_dev` 32B) and `mlx-gen-ideogram`
- **Repository:** `inference`
- **Category:** `equiv-memory`
- **Expected effect + source:** Closes the genuine engine half of Starting Point #4! `flux2_dev` is a **32B DiT** (~64 GB BF16 / ~32 GB Q8 / ~16 GB Q4), yet `mlx-gen-flux2/src/memory_strategy.rs:241-244` declares `codec: Missing`, `attention: Missing`, `block_stack: Unsupported` even though `flux2_klein_9b` in the **same crate** (`:1061`) and `candle-gen-flux2` already implement all 4 rungs! Likewise `mlx-gen-ideogram/src/memory_strategy.rs:397-400` lacks D, A, T while `candle-gen-ideogram` implements all 4. Cuts `flux2_dev` MLX DiT peak unified memory from ~64/32/16 GB to ~2–4 GB window + bounded decode/attention.
- **Peak memory / anchors:** Lowers peak memory dramatically; joins optimized composition.
- **Affected model quants:** `flux2_dev` (t2i, edit, control — `bf16`, `q8`, `q4`), `ideogram_4`, `ideogram_4_turbo` (`bf16`, `q8`, `q4`) on MLX.
- **Rough size:** ~1,200 lines.
- **Files / symbols:** `inference:crates/media/mlx-gen/mlx-gen-flux2/src/{memory_strategy.rs,transformer.rs,pipeline.rs}`, `crates/media/mlx-gen/mlx-gen-ideogram/src/{memory_strategy.rs,model.rs,transformer.rs}`.
- **Local AC:**
  1. `dev_memory_contract_spec` and `dev_control_memory_contract_spec` in `mlx-gen-flux2` and `ideogram` contracts in `mlx-gen-ideogram` declare `TilingSupported`, `Chunked`, and `Streamable` and pass `MemoryProviderContract` conformance tests.
  2. Tiny synthetic fixture tests verify numerical equivalence of resident vs S+D+A+T optimized composition for both `flux2_dev` and `ideogram_4`.

### OPT-11 · `qwen_image_2_1` (20B DiT) block streaming & block-causal chunked attention (Candle & MLX)
- **Repository:** `inference`
- **Category:** `equiv-memory`
- **Expected effect + source:** `qwen_image_2_1` and `qwen_image_2_1_turbo` are **20B DiTs** (~40 GB BF16 / ~20 GB Q8 / ~10 GB Q4) whose memory contracts (`candle-gen-qwen-image-2-1/src/memory_strategy.rs:819-826`, `mlx-gen-qwen-image-2-1/src/memory_strategy.rs:1803-1808`) explicitly state *"has no block-streaming loader"* and *"no block-causal variant on this route"*. Adding 1–2 block streaming (matching `qwen_image` v1 and `minimax_h3_image`) and block-causal tiled attention cuts DiT residency by **~90–95%** (~40/20/10 GB → ~1–2 GB window) with zero output change.
- **Peak memory / anchors:** Lowers peak memory; joins optimized composition.
- **Affected model quants:** `qwen_image_2_1`, `qwen_image_2_1_turbo` (`bf16`, `q8`, `q4`) on Candle & MLX.
- **Rough size:** ~1,100 lines.
- **Files / symbols:** `inference:crates/media/candle-gen/candle-gen-qwen-image-2-1/src/{memory_strategy.rs,loader.rs,transformer.rs}`, `crates/media/mlx-gen/mlx-gen-qwen-image-2-1/src/{memory_strategy.rs,transformer.rs,model.rs}`.
- **Local AC:**
  1. Both Candle and MLX `qwen_image_2_1` / `qwen_image_2_1_turbo` contracts declare `Chunked` (block-causal) and `Streamable` and pass contract conformance tests.
  2. Tiny synthetic block-causal attention & streamed-block tests match resident outputs within float tolerance.

### OPT-12 · Image memory-rung parity across remaining Candle & MLX routes (`sd3_5`, `anima`, `chroma`, `kolors`, `bernini`, `sdxl`, `iris_3b*`, `krea_2_raw`/`krea_2_control`, `qwen_image_edit_2511_lightning`, `flux3`, `moss_image`, `instantid`, `supra2`)
- **Repository:** `inference`
- **Category:** `equiv-memory`
- **Expected effect + source:** Brings remaining Candle image engines to full parity with their already-shipped MLX siblings (`Streamable` + `TilingSupported` + `Chunked`, excluding Candle `sensenova` which already ships A+T at `candle-gen-sensenova/src/memory_strategy.rs:750-788`), graduates MLX `chroma` (`mlx-gen-chroma/src/memory_strategy.rs:475-478`) and MLX `kolors` (`mlx-gen-kolors/src/memory_strategy.rs:959-962`) from `DecodeGeometryPolicyOnly` to unconditional `TilingSupported` (matching `mlx-gen-sdxl`), adds a `GenerationMemory` bounded-attention carrier to `DepthRequest`/`TransformRequest` for `iris_3b_depth` & `iris_3b_restore` on both Candle (`candle-gen-iris/src/memory_strategy.rs:647`) and MLX (`mlx-gen-iris/src/memory_strategy.rs:448`), and adds missing rungs on both backends for `flux3`/Lens, `moss_image`, `instantid_realvisxl` (reusing SDXL tiled VAE + chunked attention), and `supra2_img`. Largest single wins: `sd3_5_large` 8B (~16 GB → ~1 GB window on Candle), `krea_2_raw` & `krea_2_control` 12B (`candle-gen-krea/src/lib.rs:3528,4358`, ~24 GB → ~1 GB window on Candle), `chroma1` (~24 GB → ~1 GB window on Candle), `qwen_image_edit_2511_lightning` 20B (T parity on Candle).
- **Peak memory / anchors:** Lowers peak memory; joins optimized composition.
- **Affected model quants:** Candle: `sd3_5_{large,large_turbo,medium}`, `anima_{base,turbo,aesthetic}`, `chroma1_{base,flash,hd}`, `kolors`, `bernini_image`, `bernini`, `sdxl`, `realvisxl*`, `illustrious_xl*`, `iris_3b`, `iris_3b_depth`, `iris_3b_restore`, `krea_2_raw`, `krea_2_control`, `qwen_image_edit_2511_lightning`. MLX: `chroma1_{base,flash,hd}` (D graduation), `kolors` (D graduation), `iris_3b_depth`, `iris_3b_restore` (A carrier). Both backends: `flux3_klein*`, `moss_image*`, `instantid_realvisxl`, `supra2_img`.
- **Rough size:** ~3,000 lines (coordinator may split into `OPT-12a` high-VRAM Candle parity ≥8B `sd3_5`/`chroma`/`krea_2_raw`/`krea_2_control`/`qwen_edit_lightning` and `OPT-12b` remaining Candle + MLX routes).
- **Files / symbols:** `inference:crates/media/candle-gen/candle-gen-{sd3,anima,chroma,kolors,bernini,sdxl,iris,qwen-image,flux3,moss-image,instantid,supra2}/src/{memory_strategy.rs,transformer.rs,pipeline.rs}`, `candle-gen-krea/src/lib.rs:3528,4358`, `crates/media/mlx-gen/mlx-gen-{chroma,kolors,iris,flux3,moss-image,instantid,supra2}/src/{memory_strategy.rs,model.rs}`.
- **Local AC:**
  1. Each updated route's `RouteMemoryContractSpec` declares all structurally applicable rungs (`S`, `D`, `A`, `T`) — noting MLX `chroma`/`kolors` `attention: Missing` remains deliberate due to measured 0.00% Metal fused-SDPA movement — and passes registry conformance tests.
  2. Tiny synthetic equivalence tests confirm resident vs optimized-composition outputs match within recorded tolerance per updated crate.

### OPT-13 · Video DiT block streaming, chunked 3D attention, and staged residency for Wan-family 14B routes (`wan_2_2`, `VACE-Fun`, `scail2_14b`, `krea_realtime_14b`)
- **Repository:** `inference`
- **Category:** `equiv-memory`
- **Expected effect + source:** Wan 2.2 14B (dual-expert = 28 GB BF16), VACE-Fun 14B, SCAIL-2 14B, and Krea-Realtime 14B are among the heaviest models in SceneWorks, yet declare `attention: Missing` and `block_stack: Unsupported/EagerOnly` on both backends (`candle-gen-wan/src/{memory_strategy,i2v_memory_strategy}.rs`, `mlx-gen-wan/src/{memory_strategy,i2v_memory_strategy}.rs`, `candle-gen-scail2`, `mlx-gen-scail2`, `mlx-gen-krea-realtime`; plus `mlx-gen-wan` T2V/TI2V has `staged: Unsupported`). Adding 1-block window streaming + chunked 3D attention + staged TE/VAE cuts 14B video DiT peak memory by **~65–85%** (source: `ltx_2_5` and `minimax_h3` video streaming in the same repo).
- **Peak memory / anchors:** Lowers peak memory; joins optimized composition.
- **Affected model quants:** `wan_2_2` (5B), `wan_2_2_t2v_14b`, `wan_2_2_i2v_14b`, `wan_2_2_vace_fun_14b`, `scail2_14b` (Candle & MLX), `krea_realtime_14b` (MLX), plus ComfyUI Wan (inherits `candle-gen-wan`).
- **Rough size:** ~2,000 lines.
- **Files / symbols:** `inference:crates/media/{candle-gen,mlx-gen}/{wan,scail2}/src/{memory_strategy.rs,i2v_memory_strategy.rs,transformer.rs,lib.rs}`, `mlx-gen-krea-realtime/src/`.
- **Local AC:**
  1. Wan 2.2 (T2V/I2V/TI2V/VACE-Fun), SCAIL-2, and Krea-Realtime contracts declare S, D, A, T and pass conformance tests.
  2. Tiny synthetic video-frame equivalence tests verify S+D+A+T matches resident output on both Candle and MLX.

### OPT-14 · Video bounded measures for `ltx_2_3` (19B), Candle `ltx_2_5` staged Gemma TE, `mochi` (10B), and `svd`
- **Repository:** `inference`
- **Category:** `equiv-memory`
- **Expected effect + source:**
  1. `ltx_2_3` (19B DiT) lacks `bounded_attention` and `bounded_transformer_residency` on both backends (`candle-gen-ltx/src/memory_strategy.rs`, `mlx-gen-ltx/src/memory_strategy.rs`), even though `ltx_2_5` in the **exact same crate** already implements both!
  2. `candle-gen-ltx` (`ltx_2_5` & `ltx_2_3`) declares `staged_residency: Unsupported` (`memory_strategy_2_5.rs:375`) while `mlx-gen-ltx` stages the ~26 GB Gemma text encoder! Staging Gemma (and leveraging OPT-1's `candle-llm` layer streaming) eliminates the ~26 GB text-phase peak on Candle LTX.
  3. `mochi` (10B DiT) lacks `memory_strategy.rs`, staged TE, chunked attention (MLX), and block streaming; `svd` already contains frame-chunked/tiled decode code not yet declared/wired in `memory_strategy.rs`.
- **Peak memory / anchors:** Lowers peak memory; joins optimized composition.
- **Affected model quants:** `ltx_2_3`, `ltx_2_3_eros`, `ltx_2_5` (Candle), `mochi`, `svd` (all tiers, Candle & MLX).
- **Rough size:** ~1,600 lines.
- **Files / symbols:** `inference:crates/media/{candle-gen,mlx-gen}/{ltx,mochi,svd}/src/`.
- **Local AC:**
  1. `ltx_2_3` matches `ltx_2_5`'s S+D+A+T contract on both backends; Candle `ltx_2_5` & `ltx_2_3` drop the Gemma text encoder before DiT allocation.
  2. `mochi` declares & executes S+D+A+T on both backends; `svd` exposes its existing bounded decode & staged residency in `memory_strategy.rs`.
  3. Tiny synthetic equivalence tests pass for each crate.

### OPT-15 · Async H2D double-buffered block prefetch with pinned host memory on Candle/CUDA
- **Repository:** `inference`
- **Category:** `equiv-speed-droppable` (holds 2 blocks on device instead of 1 — adds ~0.3–1.3 GB VRAM + pinned host RAM; engaged whenever budget covers +1 block, dropped to 1-block synchronous window at absolute minimum)
- **Expected effect + source:** Every Candle block-streamed engine (`flux`, `flux2`, `ideogram`, `krea`, `ltx_2_5`, `minimax_h3` image & video, `qwen_image`, `sana`, `sensenova`, `z_image`, H3 trainer, plus OPT-6/11/12/13/14) currently performs synchronous pageable `block.copy_to_device(&self.device)` (`candle-gen-minimax-h3/src/dit/model.rs:781`) before each block's compute. Using pinned host memory (`cuMemHostAlloc`) + a dedicated CUDA H2D copy stream to prefetch block `i+1` while compute executes block `i` hides PCIe transfer latency: **~1.3×–2.0× faster** streamed denoise and block-swapped training steps (established ComfyUI/Diffusers/Musubi-Tuner double-buffered block-swap benchmarks), **100% bit-exact**.
- **Affected model quants:** All Candle/CUDA image, video, and training model quants that support `bounded_transformer_residency` or trainer block swap.
- **Rough size:** ~900 lines.
- **Files / symbols:** `inference:crates/media/candle-gen/candle-gen/src/` (new shared `PinnedBlockPrefetcher` helper) + adoption in `candle-gen-{minimax-h3,flux,flux2,ideogram,krea,ltx,qwen-image,sana,sensenova,z-image}` and trainers.
- **Local AC:**
  1. Shared `PinnedBlockPrefetcher` overlaps H2D copy of block `i+1` on a CUDA copy stream with compute on block `i`, synchronizing via CUDA event before block `i+1` compute, and falls back to synchronous 1-block window when `window_size == 1` or off-CUDA.
  2. Tiny synthetic equivalence test proves bit-exact output vs 1-block synchronous streaming.

### OPT-16 · MLX `transforms::compile` (`retained_compile`) hot-path epilogue fusion across remaining MLX image & video DiTs
- **Repository:** `inference`
- **Category:** `equiv-speed-neutral`
- **Expected effect + source:** Only 8 MLX media crates (`flux`, `flux2`, `ltx`, `minimax-h3`, `qwen-image`, `sdxl`, `wan`, `z-image`) currently use `mlx_rs::transforms::compile` (`retained_compile`) for fused activation/AdaLN/norm epilogues (`mlx-gen-sdxl/src/lib.rs:814-824`); 15+ other MLX media crates (`qwen-image-2-1`, `krea`, `sd3`, `chroma`, `sana`, `ideogram`, `iris`, `flux3`, `bernini`, `anima`, `kolors`, `moss-image`, `sensenova`, `scail2`, `krea-realtime`, `mochi`, `seedvr2`) dispatch unfused Metal kernels for every SiLU/GELU/AdaLN/modulate/RMSNorm op. Expected **~1.10–1.25× faster** denoise steps, memory-neutral, output-equivalent (source: existing MLX `retained_compile` pattern in `mlx-gen-z-image` / `mlx-gen-flux2` / `mlx-gen-wan`).
- **Affected model quants:** All 15+ uncompiled MLX image & video model quants listed above.
- **Rough size:** ~650 lines.
- **Files / symbols:** `inference:crates/layers/mlx-layers/src/` (shared retained-compiled AdaLN/SwiGLU/GEGLU epilogues) + adoption in `mlx-gen-{qwen-image-2-1,krea,sd3,chroma,sana,ideogram,iris,flux3,bernini,anima,kolors,moss-image,sensenova,scail2,krea-realtime,mochi,seedvr2}/src/`.
- **Local AC:**
  1. Shared retained-compiled epilogues live in `mlx-layers` and record compile disposition via `mlx_gen::diagnostics::record_compile`.
  2. Unit tests verify numerical equivalence against eager ops on synthetic inputs for every adopted epilogue.

### OPT-17 · Optional Diffusion Step Caching — TeaCache / First-Block Cache (`output-changing` — BLOCKING QUESTION TO MICHAEL)
- **Repository:** `both` (`inference` + `SceneWorks`)
- **Category:** `output-changing`
- **Expected effect + source:** **1.5×–2.5× faster** multi-step video & image denoising (Wan 14B, LTX 19B, Flux2-Dev, Qwen-Image-2.1, Ideogram-4, SD3.5, Mochi) with negligible extra memory (1 cached residual tensor). Source: TeaCache (CVPR 2025, Liu et al.) and First-Block Cache (WaveSpeed / ComfyUI). Currently **zero** engines in `inference` implement step caching. Because skipping DiT blocks on low-delta timesteps alters exact pixel outputs beyond SW-F352's equivalence bound, it cannot be auto-selected by admission.
- **Blocking question for Michael:** *"Should we ship an optional user-selected TeaCache / First-Block Cache acceleration toggle for multi-step image and video DiTs (Wan 2.2, LTX, Flux2-Dev, Qwen-Image-2.1, SD3.5, Ideogram-4, Mochi)? It gives 1.5×–2.5× faster generation at near-zero memory cost, but skips DiT evaluations on low-change steps so outputs differ slightly from full denoising (never auto-selected by admission)."*
- **Affected model quants:** Multi-step image & video DiTs (only if Michael approves).
- **Rough size:** ~1,100 lines (closed if declined).
- **Files / symbols:** `inference:crates/contracts/gen-core/src/request.rs`, `candle-gen-*` & `mlx-gen-*` denoise loops; `SceneWorks` request schema & UI toggle.
- **Local AC (if approved):**
  1. Default is off; only explicit request opt-in engages step caching, and telemetry records skipped-step count.
  2. Synthetic denoise test verifies threshold `0.0` skips zero steps and reproduces exact uncached output.

### OPT-18 · YuE2 batched B=2 CFG AR decode (reusing existing `positive`/`negative` KV caches)
- **Repository:** `inference`
- **Category:** `equiv-speed-neutral` (both `positive` and `negative` `StaticKvCache`s ALREADY exist simultaneously in `generate.rs:232-248`; keeping the two separate caches avoids any KV padding while batching `[2, 1, H]` across AR linear/MLP/`lm_head` projections adds <1 MB activation delta — memory-neutral, on by default in both anchors)
- **Expected effect + source:** `candle-audio-yue2/src/generate.rs:278-283` runs **two sequential B=1 `lm.decode(...)` passes** + two host syncs per token under CFG (`scale != 1.0`), reading all YuE2-3B AR weights **twice per token**, whereas **YuE v1 Stage 1 (`candle-audio-yue/src/stage1.rs:6`, `stage1/lm.rs:27-33`) already uses CFG batch-of-2**. Keeping the two existing B=1 `StaticKvCache`s (zero extra KV padding when `pos_prefix > neg_prefix`) while batching `[2, 1, H]` across Q/K/V, O, MLP gate/up/down, and `lm_head` halves AR weight-bandwidth reads and host syncs → **~1.6×–1.9× faster** YuE2 AR generation on both CUDA and Metal, memory-neutral, zero output change.
- **Affected model quants:** `yue2` (`bf16`, `q8`, `q4`) on CUDA & macOS.
- **Rough size:** ~400 lines.
- **Files / symbols:** `inference:crates/audio/candle-audio-yue2/src/{generate.rs:232-285,model.rs:885-955}`.
- **Local AC:**
  1. Synthetic YuE2 CFG test proves batched B=2 AR projection decode (reusing separate `positive`/`negative` `StaticKvCache`s with zero KV padding) produces identical tokens and logits (within float tolerance) to sequential 2×B=1 decode while reading AR projection weights once per step.
  2. Memory accounting confirms zero additional KV cache allocation relative to the current sequential CFG path.

### OPT-19 · CUDA-graph AR decode for YuE2 and YuE Stage1/Stage2
- **Repository:** `inference`
- **Category:** `equiv-speed-droppable` (CUDA-graph capture/replay workspace adds ~50–150 MB VRAM; engaged in resident anchor / when VRAM budget covers it, excluded from optimized composition, falls back cleanly off-CUDA or under tight VRAM)
- **Expected effect + source:** Wiring `candle-llm`'s existing `GraphRunner` (`candle-llm/src/decode/graph.rs:121`) into YuE2 AR decode (`candle-audio-yue2/src/generate.rs:298-299` explicitly notes *"minus the CUDA-graph fields this runtime has no counterpart for"*) and YuE Stage1/Stage2 (`candle-audio-yue/src/{stage1.rs,stage2.rs}`) eliminates per-token host kernel-launch overhead → **~1.2×–1.5× faster** CUDA AR token loop, output-equivalent.
- **Affected model quants:** `yue2`, `yue` (`bf16`, `q8`, `q4`) on CUDA.
- **Rough size:** ~450 lines.
- **Files / symbols:** `inference:crates/audio/candle-audio-yue2/src/{generate.rs:232-300,model.rs}`, `crates/audio/candle-audio-yue/src/{stage1/lm.rs,stage2.rs}`.
- **Local AC:**
  1. CUDA-graph decode captures and replays AR steps on synthetic YuE2 and YuE Stage1/Stage2 models when enabled, matching eager logits within float tolerance.
  2. Graph capture is explicitly skipped in optimized composition and off-CUDA (Metal/CPU), adding zero workspace bytes under tight VRAM.

### OPT-20 · Audio decoder layer streaming (YuE 7B Stage1 & YuE2-3B MoT)
- **Repository:** `inference`
- **Category:** `equiv-memory`
- **Expected effect + source:** Extending OPT-1's `candle-llm` layer streaming to YuE Stage 1 (7B Llama) and YuE2-3B MoT (~7.26 GB BF16 with AR+NAR twins, `yue2_admission.rs:49`) cuts peak device weight residency on BF16/Q8 from ~7–14 GB down to ~1.5–2.5 GB (1 layer window + resident embeddings/head), enabling 8–12 GB GPUs to run full-quality audio without OOM, numerically identical.
- **Peak memory / anchors:** Lowers peak memory; joins optimized composition.
- **Affected model quants:** `yue`, `yue2` (`bf16`, `q8`, `q4`) on CUDA & macOS.
- **Rough size:** ~500 lines (builds on OPT-1).
- **Files / symbols:** `inference:crates/audio/candle-audio-yue/src/stage1/lm.rs`, `crates/audio/candle-audio-yue2/src/model.rs`.
- **Local AC:**
  1. Synthetic YuE Stage1 & YuE2 MoT tests prove streamed-layer decode matches resident logits and drops device weight peak to 1 layer + trunk.
  2. Admission pricing accounts for 1-layer stack bytes when optimized composition is selected.

### OPT-21 · SheetSage2 transcription GPU acceleration (CUDA validation + Metal GRN f64 CPU-bridge) & BART `StaticKvCache`
- **Repository:** `both` (`inference` + `SceneWorks`)
- **Category:** `equiv-speed-droppable` (running SheetSage2 + MERT-v2 F32 on CUDA/Metal GPU uses ~4.3 GB device/unified memory vs 0 discrete VRAM on `Device::Cpu`; engaged in resident anchor / when GPU budget covers it, excluded from optimized composition which falls back cleanly to `Device::Cpu`)
- **Expected effect + source:**
  1. `SceneWorks:crates/sceneworks-worker/src/yue2_transcription.rs:202-206` hard-codes `Device::Cpu` unconditionally even on CUDA hosts, despite `inference:crates/audio/candle-audio-sheetsage2/src/provider.rs:272-275` confirming CUDA already supports every op (including ConvNeXt GRN's f64 reduction) and only lacks validation and device routing.
  2. `provider.rs:273-283` refuses `Device::Metal` solely because `Grn::forward` (`model/mert.rs:163-178`) casts `[1, T, C]` to `DType::F64` for L2 time-reduction (`sum_keepdim(1)`), which Candle's Metal backend lacks. Offloading only that tiny GRN L2 reduction to CPU F64 (returning `[1, 1, C]` to Metal) unblocks Metal GPU execution for all 24 MERT-v2 Conformer layers (7,500 frames/window) + BART decoder while preserving bit-exact F64 GRN reduction → **~5×–20× faster** 300 s window transcription on CUDA & Metal, output-equivalent.
  3. Replacing per-token `Tensor::cat(&[&k, &k_new], 2)` in `model/decoder.rs:253-261` with pre-allocated `StaticKvCache` eliminates O(N²) KV reallocations across up to 5,120 tokens/window (same fix already shipped in `candle-audio-yue/src/stage1/lm.rs:15`).
- **Affected model quants:** `yue2` cover transcription (`yue2_sheetsage2` + `yue2_mert_v2_fullsong`, dense F32) on CUDA & macOS.
- **Rough size:** ~450 lines.
- **Files / symbols:**
  - `inference`: `crates/audio/candle-audio-sheetsage2/src/{provider.rs:270-310,model/mert.rs:155-179,model/decoder.rs:50-55,253-261}`
  - `SceneWorks`: `crates/sceneworks-worker/src/{yue2_transcription.rs:202-206,yue2_admission.rs:1070-1091,2276-2315}`.
- **Local AC:**
  1. Synthetic SheetSage2 fixture tests verify Metal (via CPU F64 GRN bridge) and CUDA produce outputs matching `Device::Cpu` within float tolerance, and BART `StaticKvCache` matches `Tensor::cat` decoding token-for-token.
  2. `yue2_transcription.rs` selects CUDA/Metal when GPU budget covers SheetSage2 + window working set and falls back cleanly to `Device::Cpu` in optimized composition or when GPU budget is tight (unit-tested with stub backend).

### OPT-22 · Streaming tensor/block-by-block `ModelConvert` for LTX-2.3 and Flux2-Klein
- **Repository:** `inference`
- **Category:** `equiv-memory`
- **Expected effect + source:** `mlx-gen-ltx/src/convert.rs:642-656` (`convert_and_assemble`) and `mlx-gen-flux2/src/convert.rs:174-220` (`build_target_state_dict`) currently materialize the entire 19B LTX-2.3 (~38–45 GB) or Flux2-Klein (~18 GB) transformer into an in-memory `HashMap<String, Array>`, cast all tensors to BF16, and quantize in memory before writing. Replacing monolithic in-memory `HashMap` assembly with streaming tensor/block-by-block conversion from mmap safetensors directly to sharded output safetensors (or streaming single-file writer with precomputed header) drops peak host/unified RAM during `ModelConvert` from **~40–76 GB down to <2 GB** — **100% bit-identical output**! Directly addresses `REQUIREMENTS.md` D9(a).
- **Peak memory / anchors:** Lowers peak host memory dramatically; joins optimized composition (and is default-on since streaming is also faster due to avoiding swap!).
- **Affected model quants:** `ModelConvert` (`ltx_2_3`, `flux2_klein_9b_true_v2`).
- **Rough size:** ~700 lines.
- **Files / symbols:** `inference:crates/media/mlx-gen/mlx-gen-ltx/src/convert.rs:401-418,626-715`, `crates/media/mlx-gen/mlx-gen-flux2/src/convert.rs:174-260`.
- **Local AC:**
  1. Tiny synthetic LTX-2.3 and Flux2-Klein conversion tests verify streaming output tensors and metadata are byte-for-byte identical to the existing in-memory converter.
  2. Peak live tensor allocation during conversion is bounded to O(1 block / shard) rather than full-checkpoint size (asserted via allocator/map-size test hook).

### OPT-23 · SeedVR2 3B/7B upscaler: MLX HD spatial tiling parity + 1-step DiT block streaming & staged VAE/DiT residency (Candle & MLX)
- **Repository:** `inference`
- **Category:** `equiv-memory`
- **Expected effect + source:**
  1. `mlx-gen-seedvr2/src/lib.rs:27` explicitly documents *"HD spatial tiling (composing VAETiler with temporal chunking) is a tracked follow-up"*, whereas `candle-gen-seedvr2/src/lib.rs:18` already implements HD spatial tiling.
  2. Both `candle-gen-seedvr2` and `mlx-gen-seedvr2` hold the entire 3B/7B DiT (~6–14 GB BF16) and 3D VAE co-resident on GPU. Because SeedVR2 is a **one-step** upscaler (each DiT block runs **once** per temporal chunk!), staging VAE encode → 1-block-streamed DiT → VAE decode cuts SeedVR2-7B peak VRAM from **~16–20 GB down to ~2–3 GB** with **virtually zero speed penalty**!
- **Peak memory / anchors:** Lowers peak memory dramatically; joins optimized composition.
- **Affected model quants:** `seedvr2_3b`, `seedvr2_7b` (`bf16`, `q8`, `q4` — video upscale & dataset upscale) on Candle & MLX.
- **Rough size:** ~1,000 lines.
- **Files / symbols:** `inference:crates/media/mlx-gen/mlx-gen-seedvr2/src/{lib.rs,video.rs,pipeline.rs,dit.rs}`, `crates/media/candle-gen/candle-gen-seedvr2/src/{lib.rs,pipeline.rs,dit.rs}`.
- **Local AC:**
  1. `mlx-gen-seedvr2` composes `VAETiler` with temporal chunking for HD video frames (matching `candle-gen-seedvr2`).
  2. Both backends support staged VAE/DiT residency and 1-block DiT streaming, verified numerically equivalent on tiny synthetic image & video fixtures.

### OPT-24 · Candle SAM3 BF16 compute (or selective Q8) for ~2× VRAM reduction & Tensor Core speedup
- **Repository:** `both` (`inference` + `SceneWorks`)
- **Category:** `equiv-memory` (also speeds up CUDA segmentation via BF16 Tensor Core matmuls)
- **Expected effect + source:** On MLX, SAM3 defaults to Q8 (**~0.9 GB** resident, mask IoU **0.9988** vs F32 ~3.2 GB, `SceneWorks:person_segment_sam3.rs:62-64`). On Candle/CUDA, SAM3 runs **pure dense F32 (~3.2 GB)** (`inference:candle-gen-sam3/src/common.rs:90`, `SceneWorks:person_segment_sam3_candle.rs:58,270`) because naive Q8_0 GGUF degraded the ViT backbone (`sc-6361`). Enabling BF16 compute on CUDA (keeping sensitive norms/positional embeddings in F32, or selective Q8 skipping the sensitive ViT backbone layers while quantizing heads + text encoder) cuts Candle SAM3 VRAM from **~3.2 GB to ~1.0–1.6 GB** and enables CUDA BF16 Tensor Core matmuls (**~1.5–2× faster**), while maintaining mask IoU ≥ 0.998 equivalence.
- **Peak memory / anchors:** Lowers peak memory & speeds up CUDA segmentation; joins optimized composition (and default when IoU ≥ 0.998 verified).
- **Affected model quants:** `sam3` (image box segmentation & video person segmentation) on Candle/CUDA.
- **Rough size:** ~450 lines.
- **Files / symbols:** `inference:crates/media/candle-gen/candle-gen-sam3/src/{common.rs,model.rs,vision.rs}`, `SceneWorks:crates/sceneworks-worker/src/person_segment_sam3_candle.rs:58-126,270-310`.
- **Local AC:**
  1. `candle-gen-sam3` supports BF16 compute (with F32 norms/heads where needed) and selective Q8 quantization on CUDA without the `sc-6361` ViT scale degradation.
  2. Tiny synthetic & fixture box/mask IoU tests verify ≥ 0.998 parity with dense F32.

---

## 5. Summary & Re-Capture Impact for `MMA-9`

| Category | Count | Task IDs |
|---|---:|---|
| `equiv-memory` | 14 | OPT-1, OPT-2, OPT-6, OPT-7, OPT-8, OPT-10, OPT-11, OPT-12, OPT-13, OPT-14, OPT-20, OPT-22, OPT-23, OPT-24 |
| `equiv-speed-neutral` | 3 | OPT-4, OPT-16, OPT-18 |
| `equiv-speed-droppable` | 5 | OPT-3, OPT-5, OPT-15, OPT-19, OPT-21 |
| `output-changing` *(blocking question to Michael)* | 2 | OPT-9 (QLoRA / 8-bit AdamW), OPT-17 (TeaCache / First-Block Cache) |
| **Total** | **24** | **OPT-1 … OPT-24** |

**Re-capture note for `MMA-9`:** Because `OPT-1`, `OPT-2`, `OPT-6`, `OPT-8`, `OPT-10`–`OPT-14`, `OPT-20`, `OPT-23`, and `OPT-24` add equivalent memory measures across LLM/VLM, training, image, video, audio, and utilities (and `OPT-3`, `OPT-5`, `OPT-15`, `OPT-19`, `OPT-21` add droppable speed rungs captured in resident anchors), **all affected model quants should be captured once AFTER these tasks land** (as `IMPLEMENTATION_PLAN.md` §1 & §3 specify: every `OPT-N` blocks `MMA-9`). Models whose optimized composition already includes all structurally applicable rungs on both backends (`flux_dev`, `flux_schnell`, `flux2_klein_9b`, `qwen_image`, `z_image`, `krea_2_turbo`, `minimax_h3_image`, `sensenova_u1_8b*`, `ltx_2_5` MLX) only need re-capture if `OPT-15` (Candle 2-block prefetch rung) changes their resident/prefetched behavior or if they still lack one of the two anchors in `executed-captures.md`.

## CodeGraph Task Mapping (created via `sync_plan` on SW-F398)

| Survey ID | CodeGraph Key |
|---|---|
| OPT-1 | SW-7428 |
| OPT-2 | SW-7429 |
| OPT-3 | SW-7430 |
| OPT-4 | SW-7431 |
| OPT-5 | SW-7432 |
| OPT-6 | SW-7433 |
| OPT-7 | SW-7434 |
| OPT-8 | SW-7435 |
| OPT-9 | SW-7436 |
| OPT-10 | SW-7437 |
| OPT-11 | SW-7438 |
| OPT-12 | SW-7439 |
| OPT-13 | SW-7440 |
| OPT-14 | SW-7441 |
| OPT-15 | SW-7442 |
| OPT-16 | SW-7443 |
| OPT-17 | SW-7444 |
| OPT-18 | SW-7445 |
| OPT-19 | SW-7446 |
| OPT-20 | SW-7447 |
| OPT-21 | SW-7448 |
| OPT-22 | SW-7449 |
| OPT-23 | SW-7450 |
| OPT-24 | SW-7451 |
