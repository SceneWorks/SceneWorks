//! Shared, weight-free protocol helpers for the real SC-15508 backend adapters.
//!
//! Backend binaries deliberately return `gated` until every required measurement and lifecycle
//! scenario has actually executed. A successful model call is not silently promoted into a complete
//! calibration record.

mod adapter_common;
pub use adapter_common::*;
mod protocol_fields;
pub use protocol_fields::*;

use serde_json::{json, Map, Value};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub use sceneworks_core::inference_provenance::INFERENCE_REVISION as INFERENCE_PIN;
pub const QWEN_REPOSITORY: &str = "SceneWorks/qwen-image-mlx";
/// The Qwen-Image-Edit-2511 tiered rehost (sc-22728). Serves BOTH shipped edit catalog ids —
/// `qwen_image_edit_2511` and `qwen_image_edit_2511_lightning` — on both lanes, because they are one
/// checkpoint routed to one engine provider (`qwen_image_edit`; worker `image_jobs/qwen.rs`
/// `qwen_edit_engine_id` and `image_jobs/qwen_edit_candle.rs`). The Candle engine additionally pins
/// this exact repository directory and revision by path suffix (`candle-gen-qwen-image` `edit.rs`
/// `exact_base_tier`), so a re-host under any other name cannot satisfy an edit capture at all.
pub const QWEN_EDIT_REPOSITORY: &str = "SceneWorks/qwen-image-edit-2511-mlx";
/// The built-in Lightning distill LoRA the `qwen_image_edit_2511_lightning` id folds into the MMDiT
/// at load. It is NOT a manifest download — the worker fetches it lazily into the HF cache at a
/// pinned revision (`QWEN_LIGHTNING_LORA_REPO` in the worker's `image_jobs/qwen.rs`, and
/// `QWEN_EDIT_CANDLE_LIGHTNING_LORA_REPO` on the Candle lane) — so the capture is handed its
/// snapshot through its own `SCENEWORKS_QWEN_EDIT_LIGHTNING_LORA_*` family.
pub const QWEN_EDIT_LIGHTNING_REPOSITORY: &str = "lightx2v/Qwen-Image-Edit-2511-Lightning";
/// The one distill file inside that snapshot. The Candle engine refuses any other file name by exact
/// suffix (`edit.rs` `is_exact_lightning_path`), and the MLX worker names the same file, so this is a
/// pinned artifact identity rather than a convenience default.
pub const QWEN_EDIT_LIGHTNING_FILE: &str =
    "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors";
pub const FLUX2_REPOSITORY: &str = "SceneWorks/flux2-dev-mlx";
/// The FLUX.2-klein-9B tiered rehost (sc-22727) — the `flux2_klein_9b` catalog model's artifact,
/// bound through `SCENEWORKS_FLUX2_KLEIN_*`. The engine discriminates it from the KV rehost by the
/// snapshot path AND by `LoadSpec::resolved_route` (`turnkey_identity` /
/// `KleinArtifactInventory::validate_resolved_route` in `mlx-gen-flux2/src/artifact_inventory.rs`),
/// which is why the two variants get separate env families rather than one shared "klein" family.
pub const FLUX2_KLEIN_REPOSITORY: &str = "SceneWorks/flux2-klein-9b-mlx";
/// The FLUX.2-klein-9B **KV-cache** rehost (sc-22727): a separately distilled checkpoint of the same
/// architecture, loaded through the SAME engine provider id `flux2_klein_9b`
/// (`crates/sceneworks-worker/src/engines.rs` — `sceneworks_id: flux2_klein_9b_kv`,
/// `engine_id: flux2_klein_9b`) from its own artifact, through `SCENEWORKS_FLUX2_KLEIN_KV_*`.
pub const FLUX2_KLEIN_KV_REPOSITORY: &str = "SceneWorks/flux2-klein-9b-kv-mlx";
pub const KREA_REPOSITORY: &str = "SceneWorks/krea-2-turbo-mlx";
/// The UNDISTILLED Krea 2 base rehost (sc-22735) — the `krea_2_raw` provider's own artifact, on
/// BOTH lanes. Bound through the separate `SCENEWORKS_KREA_RAW_*` family for the same reason
/// `z_image` does not ride the Turbo family: Raw runs TRUE classifier-free guidance (two DiT
/// forwards per step) over its own 12B checkpoint, so a Raw plan satisfied by Turbo weights would
/// file Turbo's peaks under the base model's name.
pub const KREA_RAW_REPOSITORY: &str = "SceneWorks/krea-2-raw-mlx";
/// The Krea Realtime 14B rehost (sc-22735) — the autoregressive VIDEO member of the family, and
/// MLX-only: `mlx-gen-krea-realtime` is the only engine that registers the provider, the worker
/// refuses the job off macOS by name (`video_jobs/mod.rs`), and every shipped download is
/// `platforms: ["macos"]`. Each `<tier>/` subdir is a complete, self-contained tree — the Krea DiT
/// at that tier plus the stock Wan 2.1 z16 VAE, UMT5 encoder and tokenizer — so the capture binds
/// one root, not a tier root plus co-requisites.
pub const KREA_REALTIME_REPOSITORY: &str = "SceneWorks/krea-realtime-14b-mlx";
/// The FLUX.1 [dev] tiered rehost (sc-22726). It serves BOTH the `flux1_dev` text-to-image provider
/// and the `pulid_flux` character route, on both lanes: the worker resolves the PuLID backbone from
/// exactly this repo (`image_jobs/pulid.rs` `PULID_FLUX_REPO`, `image_jobs/pulid_candle.rs`
/// `PULID_CANDLE_FLUX_REPO`), so both bind the one `SCENEWORKS_FLUX1_DEV_*` family — the way
/// `z_image_edit` rides the Turbo family.
pub const FLUX1_DEV_REPOSITORY: &str = "SceneWorks/flux1-dev-mlx";
/// The FLUX.1 [schnell] tiered rehost (sc-22726), the `flux1_schnell` provider's own artifact.
pub const FLUX1_SCHNELL_REPOSITORY: &str = "SceneWorks/flux1-schnell-mlx";
pub const SDXL_REPOSITORY: &str = "SceneWorks/sdxl-base-mlx";
// sc-22729. The SDXL FAMILY: five catalog models the worker routes onto ONE engine id (`sdxl`) on
// both lanes (`crates/sceneworks-worker/src/engines.rs` `MODEL_TABLE`, and
// `crates/sceneworks-core/src/jobs_store/routing/candle.rs`), each with its own independently
// pinned tiered rehost. The engine id is NOT the artifact identity: `candle-gen-sdxl`'s
// `SDXL_ROUTES` seals a per-route repository/revision and mints a per-route calibration
// fingerprint, so an anchor must bind the exact model's artifact family, never the engine's.
/// RealVisXL V5.0 — also the InstantID backbone (`image_jobs/instantid.rs` `INSTANTID_SDXL_REPO`).
pub const REALVISXL_REPOSITORY: &str = "SceneWorks/realvisxl-mlx";
/// The step-distilled RealVisXL Lightning finetune (5 steps / guidance 1.0 in the worker's row).
pub const REALVISXL_LIGHTNING_REPOSITORY: &str = "SceneWorks/realvisxl-lightning-mlx";
pub const ILLUSTRIOUS_XL_V1_REPOSITORY: &str = "SceneWorks/illustrious-xl-v1-mlx";
pub const ILLUSTRIOUS_XL_V2_REPOSITORY: &str = "SceneWorks/illustrious-xl-v2-mlx";
/// The SANA 1.6B tiered rehost (sc-22731) — the `sana_1600m` provider's MLX artifact. The three
/// packed tiers are `platforms: ["macos"]` turnkeys, so this repository serves the MLX lane ONLY;
/// the Candle lane loads [`SANA_DENSE_REPOSITORY`] instead.
pub const SANA_REPOSITORY: &str = "SceneWorks/Sana_1600M_1024px_mlx";
/// The SANA-Sprint 1.6B tiered rehost (sc-22731), the `sana_sprint_1600m` provider's MLX artifact.
pub const SANA_SPRINT_REPOSITORY: &str = "SceneWorks/Sana_Sprint_1.6B_1024px_mlx";
/// The upstream dense diffusers snapshot the CANDLE `sana_1600m` route loads
/// (`crates/sceneworks-worker/src/image_jobs/base.rs` `SANA_CANDLE_DIFFUSERS_REPO`). It has no tier
/// sub-directory and ships one variant, so it is bound through
/// [`validate_huggingface_revision_root`] and only ever at `bf16` — `candle-gen-sana`'s
/// `validate_load_spec` refuses any `LoadSpec::quantize`, and there is no packed SANA artifact
/// off-Mac to point it at.
pub const SANA_DENSE_REPOSITORY: &str = "Efficient-Large-Model/Sana_1600M_1024px_diffusers";
/// The Sprint route's upstream dense diffusers snapshot (`SANA_SPRINT_CANDLE_DIFFUSERS_REPO`).
pub const SANA_SPRINT_DENSE_REPOSITORY: &str =
    "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers";
/// The three Chroma1 tiered rehosts (sc-22731). One per route, on BOTH lanes: the Candle lane
/// packed-loads the same SceneWorks turnkey the macOS path does, and `candle-gen-chroma`'s
/// `ChromaLoadReceipt::capture` pins each route to its own repository and revision by name — so a
/// Flash plan can never be satisfied by HD weights.
pub const CHROMA1_HD_REPOSITORY: &str = "SceneWorks/chroma1-hd-mlx";
/// See [`CHROMA1_HD_REPOSITORY`].
pub const CHROMA1_BASE_REPOSITORY: &str = "SceneWorks/chroma1-base-mlx";
/// See [`CHROMA1_HD_REPOSITORY`].
pub const CHROMA1_FLASH_REPOSITORY: &str = "SceneWorks/chroma1-flash-mlx";
// sc-22734. The SenseNova-U1 FAMILY: SIX catalog models the worker routes onto TWO engine ids on
// both lanes — `sensenova_u1_8b` for the quality trio and `sensenova_u1_8b_fast` for the 8-step
// distilled trio (`crates/sceneworks-worker/src/engines.rs` `MODEL_TABLE`) — each with its own
// independently pinned tiered rehost (`q4/ q8/ bf16/`, `mlx.standardTierLayout`). The engine id is
// NOT the artifact identity here: both engines already enumerate all six public routes
// (`QUALITY_PUBLIC_ROUTES` / `FAST_PUBLIC_ROUTES`) and refuse a `LoadSpec` whose
// `resolved_route` names a repository the path does not carry
// (`validate_resolved_artifact_binding`), so an anchor must bind the exact model's artifact family
// or it would re-label the base model's peaks as an infographic finetune's.
/// The base SenseNova-U1 8B tiered rehost — the `sensenova_u1_8b` route of the quality engine.
pub const SENSENOVA_U1_8B_REPOSITORY: &str = "SceneWorks/sensenova-u1-8b-mlx";
/// The Infographic V2 finetune's own rehost. Tensor-compatible with the base checkpoint but an
/// independently resolved artifact, so it binds its own `SCENEWORKS_SENSENOVA_U1_8B_INFOGRAPHIC_V2_*`
/// family.
pub const SENSENOVA_U1_8B_INFOGRAPHIC_V2_REPOSITORY: &str =
    "SceneWorks/sensenova-u1-8b-infographic-v2-mlx";
/// The Infographic V3 finetune's own rehost.
pub const SENSENOVA_U1_8B_INFOGRAPHIC_V3_REPOSITORY: &str =
    "SceneWorks/sensenova-u1-8b-infographic-v3-mlx";
/// The 8-step distilled base variant. A SEPARATE re-host, not the base weights plus an adapter:
/// the distill LoRA is pre-merged at convert time and each tier subdir carries the
/// `distill_merged.json` marker the engine's `load_fast` reads, so nothing is attached at load.
pub const SENSENOVA_U1_8B_FAST_REPOSITORY: &str = "SceneWorks/sensenova-u1-8b-fast-mlx";
/// The distilled Infographic V2 variant's own rehost.
pub const SENSENOVA_U1_8B_INFOGRAPHIC_V2_FAST_REPOSITORY: &str =
    "SceneWorks/sensenova-u1-8b-infographic-v2-fast-mlx";
/// The distilled Infographic V3 variant's own rehost.
pub const SENSENOVA_U1_8B_INFOGRAPHIC_V3_FAST_REPOSITORY: &str =
    "SceneWorks/sensenova-u1-8b-infographic-v3-fast-mlx";
/// The Z-Image-Turbo tiered rehost. Serves the `z_image_turbo` provider AND the `z_image_edit`
/// catalog alias (the worker routes `z_image_edit` to the Turbo weights driven in `edit_image`
/// mode — `crates/sceneworks-worker/src/engines.rs`), on both adapters, through the
/// `SCENEWORKS_Z_IMAGE_*` family.
pub const Z_IMAGE_REPOSITORY: &str = "SceneWorks/z-image-turbo-mlx";
/// The undistilled Z-Image BASE tiered rehost (sc-22724) — the `z_image` provider's own artifact,
/// bound through the separate `SCENEWORKS_Z_IMAGE_BASE_*` family so a base plan can never be
/// satisfied by Turbo weights and re-label Turbo's peaks as the base model's.
pub const Z_IMAGE_BASE_REPOSITORY: &str = "SceneWorks/z-image-mlx";
/// The three SD3.5 tiered rehosts (sc-22730). Unlike the Z-Image pair these are three DISTINCT
/// engine providers (`sd3_5_large`, `sd3_5_large_turbo`, `sd3_5_medium` — the same ids on both
/// lanes, with no aliasing), each with its own artifact family, so each gets its own
/// `SCENEWORKS_SD3_5_*` env triple. Serving one route from another's weights would re-label that
/// route's peaks; the arms validate the repository literal before any weight work.
pub const SD3_5_LARGE_REPOSITORY: &str = "SceneWorks/sd3.5-large-mlx";
pub const SD3_5_LARGE_TURBO_REPOSITORY: &str = "SceneWorks/sd3.5-large-turbo-mlx";
pub const SD3_5_MEDIUM_REPOSITORY: &str = "SceneWorks/sd3.5-medium-mlx";
/// The `mlx:ltx_2_3` calibration artifact (sc-18808). Its `gemma/` co-requisite text encoder is a
/// hard load-time requirement of the pinned provider, not a fallback, so a capture resolves TWO
/// roots under this one repository: the numeric tier and `gemma`.
pub const LTX_REPOSITORY: &str = "SceneWorks/ltx-2.3-mlx";
/// The single public LTX-2.5 rehost used by both native capture adapters. Roots are nested one
/// level deeper than the 2.3 artifact (`<snapshot>/<transformerVariant>/<tier>`); each adapter
/// validates both axes before opening its registered provider.
pub const LTX25_REPOSITORY: &str = "SceneWorks/ltx-2.5-mlx";
/// Compatibility spelling used by the Candle arm; keep both adapters bound to one literal.
pub const LTX_2_5_REPOSITORY: &str = LTX25_REPOSITORY;
/// Exact public revision sealed into every LTX-2.5 capture receipt.
pub const LTX_2_5_REVISION: &str = "081658ce6886cacba20817ce0359bbefef706ff2";
/// The `mlx:minimax_h3` TIERED artifact (sc-18663). Unlike every repository above it, this rehost
/// is **not sufficient on its own**: `mlx_gen_minimax_h3::model::load` probes `vae/`, `audio_vae/`,
/// `tokenizer/` and `FL2VA/audio_vae/` under the spec's own weights root, and this rehost publishes
/// none of them — it carries only the per-tier `transformer/`, `transformer_ref/` and (for q4/q8)
/// `text_encoder/`. A capture therefore resolves TWO artifact triples, this one and
/// [`MINIMAX_UPSTREAM_REPOSITORY`], and the record's loadability fingerprint names both.
pub const MINIMAX_REPOSITORY: &str = "SceneWorks/minimax-h3-mlx";
/// The Candle-native `candle:minimax_h3` q4/q8 tiers: the same per-tier `transformer/`,
/// `transformer_ref/` and `text_encoder/` layout as [`MINIMAX_REPOSITORY`], with every packed
/// projection stored as GGML blocks. The Candle arm's dense `bf16` reference tier still binds
/// [`MINIMAX_REPOSITORY`], which is the only place `bf16/transformer_ref/` is published.
pub const MINIMAX_CANDLE_REPOSITORY: &str = "SceneWorks/minimax-h3-candle";
/// The upstream `minimax_h3` snapshot the shared partitions come from. It is a DIFFERENT repository
/// id from [`MINIMAX_REPOSITORY`] with no tier sub-directory, so it is validated through
/// [`validate_huggingface_revision_root`] rather than being forced through the rehost's
/// variant-suffixed validator.
pub const MINIMAX_UPSTREAM_REPOSITORY: &str = "MiniMaxAI/MiniMax-H3";
/// The Kolors tiered rehost (sc-22732) — the `kolors` provider's own artifact on BOTH lanes. The
/// ChatGLM3-6B text encoder is packed INSIDE each tier subdir alongside the SDXL-style U-Net and the
/// dense SDXL VAE, and the derived fast tokenizer is baked in too
/// (`crates/sceneworks-worker/src/engines.rs`, `image_jobs/base.rs`), so this one root is the whole
/// load: the arm binds no second repository. Kolors' IP-Adapter and strict-pose ControlNet stacks
/// live in their own upstream repos, but those are the two BESPOKE routes, and no anchor measures
/// them.
pub const KOLORS_REPOSITORY: &str = "SceneWorks/kolors-mlx";
/// The base Lens tiered rehost (sc-22732). The gpt-oss-20b MoE text encoder and the FLUX.2
/// autoencoder are packed per tier, so a Lens capture opens exactly one root.
pub const LENS_REPOSITORY: &str = "SceneWorks/lens-mlx";
/// The distilled Lens-Turbo tiered rehost (sc-22732) — a DIFFERENT repository at a DIFFERENT
/// revision from [`LENS_REPOSITORY`], bound through its own `SCENEWORKS_LENS_TURBO_*` family the way
/// `flux1_schnell` is split from `flux1_dev`, so a turbo plan can never be satisfied by base weights.
pub const LENS_TURBO_REPOSITORY: &str = "SceneWorks/lens-turbo-mlx";
/// The PACKED Ideogram 4 turnkey (sc-22732). It carries the `q4/` and `q8/` tiers ONLY, and it
/// serves both catalog models — `ideogram_4` and `ideogram_4_turbo` share this repo AND this
/// revision, differing by the `turbo_lora.safetensors` the turbo tier ships beside the glob.
pub const IDEOGRAM_REPOSITORY: &str = "SceneWorks/ideogram-4-mlx";
/// The Ideogram 4 bf16 tier, which lives in a SEPARATE repository at a separate revision
/// (`crates/sceneworks-worker/src/image_jobs/base.rs` `IDEOGRAM_BF16_REPO`) because the MLX-quantized
/// turnkey above is not bf16. Bound through its own `SCENEWORKS_IDEOGRAM_BF16_*` family: a bf16 plan
/// resolved against the packed family would name the wrong artifact and the wrong revision, and the
/// record's loadability fingerprint is the one claim about the snapshot nothing downstream can
/// re-derive.
pub const IDEOGRAM_BF16_REPOSITORY: &str = "SceneWorks/ideogram-4";
/// The Qwen-Image 2.1 packed re-host (sc-24112): `q8/` and `q4/` subdirs, each a complete
/// `from_snapshot`-loadable tree. It carries NO `bf16/` — the converter refuses to emit one — so the
/// dense tier is [`QWEN_IMAGE_2_1_BF16_REPOSITORY`], and both lanes load all three roots.
pub const QWEN_IMAGE_2_1_REPOSITORY: &str = "SceneWorks/qwen-image-2-1-mlx";
/// The Qwen-Image 2.1 bf16 tier: the released upstream snapshot, loaded at its snapshot ROOT (no tier
/// sub-directory), the same root the worker's `qwen_image_2_1_declared_tier_dir` resolves.
pub const QWEN_IMAGE_2_1_BF16_REPOSITORY: &str = "Qwen/Qwen-Image-2.1";
/// The distilled Qwen-Image 2.1 Turbo packed re-host (sc-25907, epic 25899): `q8/` and `q4/`
/// subdirs laid out exactly as [`QWEN_IMAGE_2_1_REPOSITORY`]'s, but a DIFFERENT repository at a
/// different revision, bound through its own `SCENEWORKS_QWEN_IMAGE_2_1_TURBO_*` family the way
/// [`LENS_TURBO_REPOSITORY`] is split from [`LENS_REPOSITORY`] — so a Turbo plan can never be
/// satisfied by base weights. Published by the epic's terminal story (sc-25909) at
/// `9095dfbbb7e3edc753fbeb6bde8b92e0cf803912`.
pub const QWEN_IMAGE_2_1_TURBO_REPOSITORY: &str = "SceneWorks/qwen-image-2-1-turbo-mlx";
/// The Qwen-Image 2.1 Turbo bf16 tier: the upstream distilled snapshot at its ROOT, as
/// [`QWEN_IMAGE_2_1_BF16_REPOSITORY`] is for base.
pub const QWEN_IMAGE_2_1_TURBO_BF16_REPOSITORY: &str = "Qwen/Qwen-Image-2.1-Turbo";
/// The ONE upstream repository all three Iris-3B task routes load from (sc-25690): the generation
/// backbone at the snapshot ROOT, the depth export in [`IRIS_3B_DEPTH_SUBDIR`] and the restoration
/// export in [`IRIS_3B_RESTORE_SUBDIR`]. Three separate fine-tunes at one revision, never re-hosted;
/// bf16 is the only tier and no root carries a tier sub-directory.
pub const IRIS_3B_REPOSITORY: &str = "speridlabs/iris-3b";
/// The depth task export's folder inside the [`IRIS_3B_REPOSITORY`] snapshot — the directory the
/// worker's `depth_jobs::resolve_depth_export` hands the engine.
pub const IRIS_3B_DEPTH_SUBDIR: &str = "depth";
/// The restoration task export's folder inside the [`IRIS_3B_REPOSITORY`] snapshot — the directory
/// the worker's `iris_restore::resolve_restore_export_dir` hands the engine.
pub const IRIS_3B_RESTORE_SUBDIR: &str = "upscaler";
/// The staged directory of the generation task's Qwen3-VL-4B-Instruct text encoder — the snapshot
/// the worker attaches as `LoadSpec::components["text_encoder"]`. Generation only: the depth and
/// restoration engines refuse a staged text encoder.
pub const IRIS_3B_TEXT_ENCODER_COMPONENT_ENV: &str = "SCENEWORKS_IRIS_3B_COMPONENT_TEXT_ENCODER";

/// One Iris-3B task route's capture binding (sc-25690): its registry id, the plan `target.mode` it
/// is admitted under, and the env family + snapshot folder its weights root is read from. The
/// SHAPE is shared by both adapter binaries; each binary's Iris module spells its own three route
/// values out (`mlx_iris.rs`, `candle_iris.rs`), because the catalog runner's env-name binding test
/// reads the names off each lane's own sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IrisRoute {
    /// The registry id, which is also the catalog model id.
    pub provider: &'static str,
    /// The plan's `target.mode`, and the provider's `MemoryRunContext::mode` key.
    pub mode: &'static str,
    pub repository_env: &'static str,
    pub revision_env: &'static str,
    pub root_env: &'static str,
    /// The folder of the snapshot the route loads, or `None` for the snapshot root itself.
    pub subdir: Option<&'static str>,
    /// The fixture prefix and diagnostics slug.
    pub slug: &'static str,
}

/// What an Iris capture must agree with BEFORE any environment variable or weight is read: the
/// route's own mode, the one dense tier, a still single-image geometry, no overlay, and the eager
/// materialization shape (no Iris loader has a deferred one — a deferred spec fails the load).
/// Returns the planned `(width, height)`.
pub fn validate_iris_plan(request: &Value, route: IrisRoute) -> Result<(u32, u32), String> {
    let label = format!("{} calibration", route.provider);
    validate_still_geometry(request, &label)?;
    validate_plain_overlay_target(request, &format!("the {} resident path", route.provider))?;
    let planned = planned(request)?;
    let mode = planned
        .pointer("/target/mode")
        .and_then(Value::as_str)
        .ok_or_else(|| "planned.target.mode must be a string".to_owned())?;
    if mode != route.mode {
        return Err(format!(
            "{} is measured in mode {:?}, not {mode:?}",
            route.provider, route.mode
        ));
    }
    let tier = planned
        .pointer("/target/tier")
        .and_then(Value::as_str)
        .ok_or_else(|| "planned.target.tier must be a string".to_owned())?;
    if tier != "bf16" {
        return Err(format!(
            "{} ships one dense bf16 artifact; no {tier:?} tier exists to measure",
            route.provider
        ));
    }
    match planned.get("loadShape").and_then(Value::as_str) {
        Some(LOAD_SHAPE_EAGER) => {}
        other => {
            return Err(format!(
                "{} loads eagerly only (planned.loadShape {other:?}): no Iris loader has a \
                 deferred materialization shape",
                route.provider
            ))
        }
    }
    target_geometry(request)
}

/// The fixture a plan row must name for an Iris capture, so a record can never be emitted against
/// another route's, lane's or geometry's capture that merely reused the string. Generation renders
/// `steps` solver steps from `seed`; depth is one deterministic estimate; restoration is one tiled
/// pass from `seed`.
pub fn iris_fixture(
    route: IrisRoute,
    lane: &str,
    width: u32,
    height: u32,
    seed: u64,
    steps: u32,
) -> String {
    match route.mode {
        "text_to_image" if lane == "candle" => format!(
            "fresh-five-rung-{}-bf16-{width}-seed{seed}-step{steps}",
            route.slug
        ),
        "text_to_image" => format!("{}-{lane}-bf16-{width}-seed{seed}-step{steps}", route.slug),
        "depth" => format!("{}-{lane}-bf16-{width}x{height}-estimate1", route.slug),
        _ => format!(
            "{}-{lane}-bf16-{width}x{height}-seed{seed}-tiled1",
            route.slug
        ),
    }
}

/// Resolve and validate an Iris route's weights root from its env family: the fixed upstream
/// repository, an exact revision, and a canonical root that IS that revision's snapshot directory
/// (generation) or the task's folder inside it. Returns `(repository, revision, root)`.
pub fn iris_weights_root(route: IrisRoute) -> Result<(String, String, PathBuf), String> {
    let repository = required_env(route.repository_env)?;
    let revision = required_env(route.revision_env)?;
    let root = PathBuf::from(required_env(route.root_env)?);
    iris_weights_root_at(route, repository, revision, root)
}

/// The env-free half of [`iris_weights_root`], so the binding is testable without weights.
pub fn iris_weights_root_at(
    route: IrisRoute,
    repository: String,
    revision: String,
    root: PathBuf,
) -> Result<(String, String, PathBuf), String> {
    validate_artifact_identity(&repository, &revision, IRIS_3B_REPOSITORY)?;
    let root = std::fs::canonicalize(&root)
        .map_err(|error| format!("canonicalize {}: {error}", route.root_env))?;
    match route.subdir {
        None => {
            validate_huggingface_revision_root(&root, &repository, &revision, IRIS_3B_REPOSITORY)?
        }
        Some(subdir) => validate_huggingface_snapshot_subpath(
            &root,
            &repository,
            &revision,
            &[subdir],
            IRIS_3B_REPOSITORY,
        )?,
    }
    Ok((repository, revision, root))
}
// ---------------------------------------------------------------------------------------------
// Supra2-IMG (sc-24217, epic 24212): the shared half of the `mlx_supra2` / `candle_supra2` arms.
// ---------------------------------------------------------------------------------------------

/// The pinned upstream repository the install converts (`gen_core_checkpoint::supra2::SUPRA2_SOURCE.repo`).
pub const SUPRA2_IMG_REPOSITORY: &str = "SupraLabs/Supra2-IMG";
/// The registry id both engines register, which is also the catalog model id.
pub const SUPRA2_IMG_PROVIDER: &str = gen_core_checkpoint::supra2::PROVIDER_ID;
/// The one tier both loaders accept: `LoadSpec::precision` `Bf16` (the f32 checkpoint's default
/// precision; every override and every quantization is refused), which is what the worker's
/// `plan_tier_key` and both engines' contract surfaces call `bf16`.
pub const SUPRA2_IMG_TIER: &str = "bf16";
/// The published request every capture renders: seed 0, 50 Euler steps, the default CFG 3.0 (the
/// request leaves guidance unset so the engine's own default applies), at the native 256x256.
pub const SUPRA2_IMG_SEED: u64 = gen_core_checkpoint::supra2::DEFAULT_SEED;
pub const SUPRA2_IMG_STEPS: u32 = gen_core_checkpoint::supra2::DEFAULT_STEPS;
/// The largest image count a SceneWorks Supra2 job renders in one call (`image_request::MAX_COUNT`;
/// `sceneworks_core::supra2::validate_request` refuses more). The anchor is measured at count 1, the
/// plan's single-image cell; this product maximum is rendered once more after it on the same loaded
/// model so the record also carries the total pipeline peak and latency of the largest real job.
pub const SUPRA2_IMG_PRODUCT_MAX_COUNT: u32 = 8;
/// The adapter action a capture runs in a CHILD process to convert the pinned checkpoint into the
/// native bundle, so the conversion is never inside the measured process's windows.
pub const SUPRA2_IMG_CONVERT_ACTION: &str = "supra2_img_convert";
/// Optional operator override for where the converted bundle lives (and is reused from). Unset, it
/// is `<temp>/sceneworks-memory-adapter/supra2_img/<source revision>`.
pub const SUPRA2_IMG_BUNDLE_ROOT_ENV: &str = "SCENEWORKS_SUPRA2_IMG_BUNDLE_ROOT";
/// The prompt every Supra2 capture renders.
pub const SUPRA2_IMG_PROMPT: &str =
    "a portrait of a person in a sunlit studio, editorial photograph";

/// The env family one lane's Supra2 arm reads. The SHAPE is shared; each arm spells its own names
/// out, because the catalog runner's env-name binding test reads them off each lane's own sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Supra2Envs {
    pub repository_env: &'static str,
    pub revision_env: &'static str,
    pub root_env: &'static str,
    pub text_encoder_env: &'static str,
    pub vae_env: &'static str,
}

/// The fixture a lane's Supra2 plan row must name.
pub fn supra2_fixture(lane: &str) -> String {
    format!(
        "supra2-img-{lane}-{SUPRA2_IMG_TIER}-{}-seed{SUPRA2_IMG_SEED}-step{SUPRA2_IMG_STEPS}",
        gen_core_checkpoint::supra2::IMAGE_SIZE
    )
}

/// The identity a lane's Supra2 plan row names. The pinned engines publish NO calibration identity
/// (`compatibility_default`: "the terminal campaign measures"), so this adapter-owned string is the
/// record's label; should a later pin publish one, the arm requires it to equal this.
pub fn supra2_calibration_fingerprint(lane: &str) -> String {
    format!("supra2-img-{lane}-resident-v1")
}

/// What a Supra2 capture must agree with BEFORE any environment variable or weight is read: the
/// provider, text-to-image, the one dense tier, the single native 256x256 still, no overlay, the
/// eager materialization shape (the loaders refuse a deferred one), the lane's own fixture and
/// identity, and the resident rung (the only rung either contract implements).
pub fn validate_supra2_plan(request: &Value, lane: &str) -> Result<(u32, u32), String> {
    let label = format!("{SUPRA2_IMG_PROVIDER} calibration");
    validate_still_geometry(request, &label)?;
    validate_plain_overlay_target(request, "the supra2_img resident path")?;
    let planned = planned(request)?;
    let text = |pointer: &str| {
        planned
            .pointer(pointer)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("planned{} must be a string", pointer.replace('/', ".")))
    };
    let provider = text("/target/provider")?;
    if provider != SUPRA2_IMG_PROVIDER {
        return Err(format!(
            "the Supra2 arm measures {SUPRA2_IMG_PROVIDER}, not {provider:?}"
        ));
    }
    let mode = text("/target/mode")?;
    if mode != "text_to_image" {
        return Err(format!(
            "{SUPRA2_IMG_PROVIDER} is text-to-image only; no {mode:?} route exists to measure"
        ));
    }
    let tier = text("/target/tier")?;
    if tier != SUPRA2_IMG_TIER {
        return Err(format!(
            "{SUPRA2_IMG_PROVIDER} loads one dense checkpoint ({SUPRA2_IMG_TIER}); no {tier:?} \
             tier exists to measure"
        ));
    }
    match planned.get("loadShape").and_then(Value::as_str) {
        Some(LOAD_SHAPE_EAGER) => {}
        other => {
            return Err(format!(
                "{SUPRA2_IMG_PROVIDER} loads eagerly only (planned.loadShape {other:?}); both \
                 loaders refuse a deferred materialization shape"
            ))
        }
    }
    match planned.pointer("/strategy/rung").and_then(Value::as_str) {
        Some("resident") => {}
        other => {
            return Err(format!(
                "{SUPRA2_IMG_PROVIDER} implements the resident rung alone; planned rung {other:?} \
                 is refused before the load"
            ))
        }
    }
    let (width, height) = target_geometry(request)?;
    let native = gen_core_checkpoint::supra2::IMAGE_SIZE;
    if (width, height) != (native, native) {
        return Err(format!(
            "{SUPRA2_IMG_PROVIDER} renders its native {native}x{native} only, not {width}x{height}"
        ));
    }
    let fixture = text("/fixture")?;
    if fixture != supra2_fixture(lane) {
        return Err(format!(
            "planned.fixture {fixture:?} is not the {lane} Supra2 capture: expected {:?}",
            supra2_fixture(lane)
        ));
    }
    let fingerprint = text("/calibrationFingerprint")?;
    if fingerprint != supra2_calibration_fingerprint(lane) {
        return Err(format!(
            "planned.calibrationFingerprint {fingerprint:?} is not the {lane} Supra2 identity {:?}",
            supra2_calibration_fingerprint(lane)
        ));
    }
    Ok((width, height))
}

/// The three validated inputs of one Supra2 capture: the pinned upstream snapshot (the convert's
/// source) and the two pinned co-requisite snapshots the engine loads as components.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Supra2Inputs {
    pub repository: String,
    pub revision: String,
    /// The canonical upstream snapshot root holding `model_final_ema.pt`.
    pub source_root: PathBuf,
    /// The canonical `google/flan-t5-base` snapshot (`LoadSpec::components["text_encoder"]`).
    pub text_encoder: PathBuf,
    /// The canonical `stabilityai/sd-vae-ft-mse` snapshot (`LoadSpec::components["vae"]`).
    pub vae: PathBuf,
}

impl Supra2Inputs {
    /// The one upstream file the convert reads.
    pub fn source_file(&self) -> PathBuf {
        self.source_root
            .join(gen_core_checkpoint::supra2::SUPRA2_SOURCE.files[0].path)
    }

    /// The record's artifact block: the upstream snapshot the bundle was converted from.
    pub fn artifact_json(&self) -> Value {
        json!({
            "repository": self.repository,
            "resolvedRevision": self.revision,
            "variant": SUPRA2_IMG_TIER,
        })
    }

    pub fn loadability_fingerprint(&self) -> String {
        format!("{}@{}:{SUPRA2_IMG_TIER}", self.repository, self.revision)
    }
}

/// Resolve and validate a lane's Supra2 inputs from its env family.
pub fn supra2_inputs(envs: Supra2Envs) -> Result<Supra2Inputs, String> {
    supra2_inputs_at(
        required_env(envs.repository_env)?,
        required_env(envs.revision_env)?,
        PathBuf::from(required_env(envs.root_env)?),
        PathBuf::from(required_env(envs.text_encoder_env)?),
        PathBuf::from(required_env(envs.vae_env)?),
    )
}

/// The env-free half of [`supra2_inputs`]: the fixed upstream repository at exactly the pinned
/// revision, its snapshot ROOT (no tier folder), and each component at exactly ITS pinned revision
/// — so a capture can never convert or load anything but the weights production installs.
pub fn supra2_inputs_at(
    repository: String,
    revision: String,
    source_root: PathBuf,
    text_encoder: PathBuf,
    vae: PathBuf,
) -> Result<Supra2Inputs, String> {
    use gen_core_checkpoint::supra2::{FLAN_T5_BASE, SD_VAE, SUPRA2_SOURCE};
    validate_artifact_identity(&repository, &revision, SUPRA2_IMG_REPOSITORY)?;
    if revision != SUPRA2_SOURCE.revision {
        return Err(format!(
            "{SUPRA2_IMG_REPOSITORY}@{revision} is not the pinned revision {} the converter \
             accepts",
            SUPRA2_SOURCE.revision
        ));
    }
    let canonical = |path: &Path, label: &str| {
        std::fs::canonicalize(path).map_err(|error| {
            format!(
                "canonicalize the Supra2 {label} {}: {error}",
                path.display()
            )
        })
    };
    let source_root = canonical(&source_root, "source snapshot")?;
    validate_huggingface_revision_root(
        &source_root,
        &repository,
        &revision,
        SUPRA2_IMG_REPOSITORY,
    )?;
    let mut components = Vec::with_capacity(2);
    for (path, pin, label) in [
        (&text_encoder, &FLAN_T5_BASE, "text encoder"),
        (&vae, &SD_VAE, "VAE"),
    ] {
        let root = canonical(path, label)?;
        validate_huggingface_revision_root(&root, pin.repo, pin.revision, pin.repo).map_err(
            |error| {
                format!(
                    "the Supra2 {label} is not {}@{}: {error}",
                    pin.repo, pin.revision
                )
            },
        )?;
        components.push(root);
    }
    let vae = components.pop().expect("two components");
    let text_encoder = components.pop().expect("two components");
    Ok(Supra2Inputs {
        repository,
        revision,
        source_root,
        text_encoder,
        vae,
    })
}

/// Where the converted bundle for `inputs` lives: the operator override, or a per-revision folder
/// under the system temp directory (outside every checkout).
pub fn supra2_bundle_dir(inputs: &Supra2Inputs) -> PathBuf {
    match std::env::var_os(SUPRA2_IMG_BUNDLE_ROOT_ENV) {
        Some(root) if !root.is_empty() => PathBuf::from(root),
        _ => std::env::temp_dir()
            .join("sceneworks-memory-adapter")
            .join(SUPRA2_IMG_PROVIDER)
            .join(&inputs.revision),
    }
}

/// A bundle the measured process may load: present, and passing the provider's own pin contract
/// with every digest re-verified.
fn supra2_bundle_is_pinned(dir: &Path) -> bool {
    gen_core_checkpoint::supra2::read_pinned_bundle(
        dir,
        gen_core_checkpoint::supra2::BundleCheck::Digests,
    )
    .is_ok()
}

/// How the bundle a capture loads came to exist — recorded in the record's diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Supra2Bundle {
    pub dir: PathBuf,
    /// `true` when this capture's child process converted it; `false` when an already-pinned bundle
    /// was reused.
    pub converted: bool,
    /// The child conversion's wall time (0 when reused).
    pub convert_millis: u64,
}

/// The converted bundle for `inputs`, converted in a CHILD adapter process when absent or not
/// pinned. The measured process never runs the conversion: it only verifies the result.
pub fn ensure_supra2_bundle(inputs: &Supra2Inputs) -> Result<Supra2Bundle, String> {
    let dir = supra2_bundle_dir(inputs);
    if supra2_bundle_is_pinned(&dir) {
        return Ok(Supra2Bundle {
            dir,
            converted: false,
            convert_millis: 0,
        });
    }
    let exe = std::env::current_exe()
        .map_err(|error| format!("locate this adapter binary to convert Supra2: {error}"))?;
    let request = json!({
        "action": SUPRA2_IMG_CONVERT_ACTION,
        "source": inputs.source_file(),
        "textEncoder": inputs.text_encoder,
        "vae": inputs.vae,
        "out": dir,
    });
    let started = std::time::Instant::now();
    let mut child = std::process::Command::new(&exe)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .map_err(|error| format!("spawn the Supra2 conversion process: {error}"))?;
    {
        use std::io::Write as _;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "the Supra2 conversion process has no stdin".to_owned())?;
        stdin
            .write_all(request.to_string().as_bytes())
            .map_err(|error| format!("send the Supra2 conversion request: {error}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|error| format!("wait for the Supra2 conversion process: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "the Supra2 conversion process failed ({}); see its stderr above",
            output.status
        ));
    }
    let convert_millis = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if !supra2_bundle_is_pinned(&dir) {
        return Err(format!(
            "the Supra2 conversion process exited 0 but {} does not pass the provider's pin contract",
            dir.display()
        ));
    }
    Ok(Supra2Bundle {
        dir,
        converted: true,
        convert_millis,
    })
}

/// The [`SUPRA2_IMG_CONVERT_ACTION`] body, run in the child: re-verify both pinned components,
/// convert the pinned checkpoint into a temp sibling of `out` (gen-core's own converter, which
/// verifies the source digest and writes the manifest last), hold the result to the provider's pin
/// contract, then move it into place — the worker's install-time convert, step for step.
pub fn supra2_convert(request: &Value) -> Result<Value, String> {
    use gen_core_checkpoint::supra2::{convert_pinned_checkpoint, FLAN_T5_BASE, SD_VAE};
    let path = |key: &str| {
        request
            .get(key)
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .ok_or_else(|| format!("{SUPRA2_IMG_CONVERT_ACTION} request.{key} must be a path"))
    };
    let (source, text_encoder, vae, out) = (
        path("source")?,
        path("textEncoder")?,
        path("vae")?,
        path("out")?,
    );
    FLAN_T5_BASE
        .verify(&text_encoder)
        .map_err(|error| format!("Flan-T5-Base text encoder failed verification: {error}"))?;
    SD_VAE
        .verify(&vae)
        .map_err(|error| format!("SD VAE ft-MSE failed verification: {error}"))?;
    let parent = out
        .parent()
        .ok_or_else(|| format!("bundle dir {} has no parent", out.display()))?;
    std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    let partial = parent.join(format!(
        ".{}.partial-{}",
        out.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("bundle"),
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&partial);
    std::fs::create_dir_all(&partial).map_err(|error| error.to_string())?;
    let converted = convert_pinned_checkpoint(&source, &partial)
        .map_err(|error| format!("Supra2-IMG checkpoint conversion failed: {error}"))
        .and_then(|_| {
            gen_core_checkpoint::supra2::read_pinned_bundle(
                &partial,
                gen_core_checkpoint::supra2::BundleCheck::Digests,
            )
            .map(|_| ())
            .map_err(|error| format!("Supra2-IMG bundle failed its pin contract: {error}"))
        });
    if let Err(error) = converted {
        let _ = std::fs::remove_dir_all(&partial);
        return Err(error);
    }
    if out.exists() {
        std::fs::remove_dir_all(&out)
            .map_err(|error| format!("replace the unpinned bundle {}: {error}", out.display()))?;
    }
    std::fs::rename(&partial, &out)
        .map_err(|error| format!("move the converted bundle into {}: {error}", out.display()))?;
    Ok(json!({ "bundle": out }))
}

#[cfg(test)]
mod supra2_tests {
    use super::*;

    fn planned(lane: &str) -> Value {
        json!({
            "planned": {
                "backend": lane,
                "loadShape": LOAD_SHAPE_EAGER,
                "calibrationFingerprint": supra2_calibration_fingerprint(lane),
                "fixture": supra2_fixture(lane),
                "strategy": { "rung": "resident", "engagedRungs": ["resident"], "parameters": {} },
                "target": {
                    "provider": "supra2_img",
                    "mode": "text_to_image",
                    "tier": "bf16",
                    "overlay": "none",
                    "geometry": { "width": 256, "height": 256, "batch": 1, "frames": 1 },
                },
            },
        })
    }

    /// The constants the arms render with are the engine's published defaults.
    #[test]
    fn the_capture_request_is_the_published_default_request() {
        assert_eq!(SUPRA2_IMG_PROVIDER, "supra2_img");
        assert_eq!((SUPRA2_IMG_SEED, SUPRA2_IMG_STEPS), (0, 50));
        assert_eq!(
            SUPRA2_IMG_REPOSITORY,
            gen_core_checkpoint::supra2::SUPRA2_SOURCE.repo,
            "the record names the repository the converter pins"
        );
        assert_eq!(
            supra2_fixture("mlx"),
            "supra2-img-mlx-bf16-256-seed0-step50"
        );
        assert_eq!(
            supra2_calibration_fingerprint("candle"),
            "supra2-img-candle-resident-v1"
        );
        const { assert!(SUPRA2_IMG_PRODUCT_MAX_COUNT <= gen_core_checkpoint::supra2::MAX_IMAGES) };
    }

    /// Every row outside the one measurable cell is refused before an env var or a weight is read.
    ///
    /// *Mutation that reds this:* drop any one check from `validate_supra2_plan`.
    #[test]
    fn a_plan_row_outside_the_supra2_envelope_is_refused_before_any_weight_work() {
        for lane in ["mlx", "candle"] {
            assert_eq!(validate_supra2_plan(&planned(lane), lane), Ok((256, 256)));
            for (pointer, value, needle) in [
                (
                    "/planned/target/provider",
                    json!("iris_3b"),
                    "measures supra2_img",
                ),
                (
                    "/planned/target/mode",
                    json!("edit_image"),
                    "text-to-image only",
                ),
                ("/planned/target/tier", json!("q4"), "one dense checkpoint"),
                (
                    "/planned/target/geometry/width",
                    json!(512),
                    "native 256x256",
                ),
                (
                    "/planned/target/geometry/batch",
                    json!(8),
                    "geometry.batch == 1",
                ),
                (
                    "/planned/target/geometry/frames",
                    json!(2),
                    "geometry.frames == 1",
                ),
                ("/planned/target/overlay", json!("lora"), "overlay"),
                (
                    "/planned/loadShape",
                    json!(LOAD_SHAPE_DEFERRED),
                    "eagerly only",
                ),
                (
                    "/planned/strategy/rung",
                    json!("staged_residency"),
                    "resident rung alone",
                ),
                ("/planned/fixture", json!("supra2-img-x"), "planned.fixture"),
                (
                    "/planned/calibrationFingerprint",
                    json!("x"),
                    "calibrationFingerprint",
                ),
            ] {
                let mut bad = planned(lane);
                *bad.pointer_mut(pointer).unwrap() = value;
                let error = validate_supra2_plan(&bad, lane).expect_err(pointer);
                assert!(error.contains(needle), "{lane} {pointer}: {error}");
            }
            // One lane's row is never the other lane's capture.
            let other = if lane == "mlx" { "candle" } else { "mlx" };
            validate_supra2_plan(&planned(other), lane).expect_err("the other lane's row");
        }
    }

    fn snapshot(scratch: &Path, repo: &str, revision: &str) -> PathBuf {
        let root = scratch
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots")
            .join(revision);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    /// The source and both components bind at exactly their pinned repositories and revisions; a
    /// swapped component, a foreign repository, another revision or a tier folder is refused.
    ///
    /// *Mutation that reds this:* drop the pinned-revision check, or validate a component against
    /// the other component's pin.
    #[test]
    fn the_inputs_bind_only_the_pinned_snapshots() {
        use gen_core_checkpoint::supra2::{FLAN_T5_BASE, SD_VAE, SUPRA2_SOURCE};
        let temporary = tempfile::tempdir().unwrap();
        let scratch = temporary.path().to_path_buf();
        let source = snapshot(&scratch, SUPRA2_SOURCE.repo, SUPRA2_SOURCE.revision);
        let te = snapshot(&scratch, FLAN_T5_BASE.repo, FLAN_T5_BASE.revision);
        let vae = snapshot(&scratch, SD_VAE.repo, SD_VAE.revision);
        let bind = |repository: &str, revision: &str, root: &Path, te: &Path, vae: &Path| {
            supra2_inputs_at(
                repository.to_owned(),
                revision.to_owned(),
                root.to_owned(),
                te.to_owned(),
                vae.to_owned(),
            )
        };
        let inputs = bind(
            SUPRA2_SOURCE.repo,
            SUPRA2_SOURCE.revision,
            &source,
            &te,
            &vae,
        )
        .unwrap();
        assert_eq!(
            inputs.source_file().file_name().unwrap(),
            "model_final_ema.pt"
        );
        assert_eq!(
            inputs.loadability_fingerprint(),
            format!("{}@{}:bf16", SUPRA2_SOURCE.repo, SUPRA2_SOURCE.revision)
        );
        bind(
            SUPRA2_SOURCE.repo,
            SUPRA2_SOURCE.revision,
            &source,
            &vae,
            &te,
        )
        .expect_err("swapped components");
        bind(
            "SceneWorks/supra2-img",
            SUPRA2_SOURCE.revision,
            &source,
            &te,
            &vae,
        )
        .expect_err("a foreign repository");
        let other = "a".repeat(40);
        let elsewhere = snapshot(&scratch, SUPRA2_SOURCE.repo, &other);
        let error = bind(SUPRA2_SOURCE.repo, &other, &elsewhere, &te, &vae)
            .expect_err("an unpinned revision");
        assert!(error.contains("pinned revision"), "{error}");
        let tiered = source.join("bf16");
        std::fs::create_dir_all(&tiered).unwrap();
        bind(
            SUPRA2_SOURCE.repo,
            SUPRA2_SOURCE.revision,
            &tiered,
            &te,
            &vae,
        )
        .expect_err("the source is the snapshot root, never a tier folder");
    }

    /// An absent or unpinned bundle is never loadable, so the arm converts (in a child) instead.
    #[test]
    fn an_empty_bundle_dir_is_not_a_pinned_bundle() {
        let temporary = tempfile::tempdir().unwrap();
        let scratch = temporary.path().to_path_buf();
        std::fs::create_dir_all(&scratch).unwrap();
        assert!(!supra2_bundle_is_pinned(&scratch));
        assert!(!supra2_bundle_is_pinned(&scratch.join("absent")));
        let error = supra2_convert(&json!({ "action": SUPRA2_IMG_CONVERT_ACTION }))
            .expect_err("a convert request names its four paths");
        assert!(error.contains("request.source"), "{error}");
    }
}

// ---------------------------------------------------------------------------------------------
// MiniMax-H3-Image (SW-7100, feature SW-F363): the shared half of the `mlx_minimax_h3_image` /
// `candle_minimax_h3_image` arms.
// ---------------------------------------------------------------------------------------------

/// The registry id both engines register (`mlx-gen-minimax-h3::h3_image::model::IMAGE_MODEL_ID`,
/// `candle-gen-minimax-h3::image_model::IMAGE_MODEL_ID`), which is also the catalog model id.
pub const MINIMAX_H3_IMAGE_PROVIDER: &str = "minimax_h3_image";
/// The upstream snapshot that is the load ROOT on every tier (`vae_diffusers/`, `tokenizer/`), and
/// whose own `transformer_diffusers/` IS the bf16 tier — the worker's `load_root`.
pub const MINIMAX_H3_IMAGE_UPSTREAM_REPOSITORY: &str = "MiniMaxAI/MiniMax-H3-Image";
/// The packed `q8/` / `q4/` DiT re-host, published at the revision the catalog pins. A capture still
/// refuses by name any tier the catalog marks `pendingArtifact`.
pub const MINIMAX_H3_IMAGE_REPOSITORY: &str = "SceneWorks/minimax-h3-image-mlx";
/// The staged DiT component (a packed tier's `transformer_diffusers/`).
pub const MINIMAX_H3_IMAGE_DIT_COMPONENT: &str = "transformer_diffusers";
/// The staged text-encoder component (MiniMax-H3's own tier directory).
pub const MINIMAX_H3_IMAGE_TEXT_ENCODER_COMPONENT: &str = "text_encoder";
/// The tiers the catalog declares.
pub const MINIMAX_H3_IMAGE_TIERS: [&str; 3] = ["bf16", "q8", "q4"];
/// The anchor geometry edge (a square still). The engine generates it on its default 4 MP canvas
/// and resizes back, exactly as a production request of this size renders.
pub const MINIMAX_H3_IMAGE_EDGE: u32 = 1024;
/// The fixed seed every MiniMax-H3-Image capture renders at.
pub const MINIMAX_H3_IMAGE_SEED: u64 = 7100;
/// The only step count the distilled sampler supports.
pub const MINIMAX_H3_IMAGE_STEPS: u32 = gen_core::h3_image::FIXED_STEPS;
/// The prompt every MiniMax-H3-Image capture renders.
pub const MINIMAX_H3_IMAGE_PROMPT: &str =
    "a portrait of a person in a sunlit studio, editorial photograph";
/// The community LoRA the `:lora` regime anchors install through `LoadSpec::adapters` (SW-F363): a
/// ComfyUI-layout file (`diffusion_model.blocks.*`, fused qkv, no alpha), 155 MB at rank 16 — the
/// inference repo's `minimax-h3-image-community-lora-tanaami` row in
/// `release/real-weight-models.toml`. Not a catalog download (a user installs a LoRA), so the
/// capture is handed its snapshot through `SCENEWORKS_MINIMAX_H3_IMAGE_LORA_*`, the env family the
/// catalog runner's `MINIMAX_H3_IMAGE_COMMUNITY_LORA` exports; a test binds the two.
pub const MINIMAX_H3_IMAGE_LORA_REPOSITORY: &str = "syntaxdiffusion/tanaami-style-h3-image-lora";
pub const MINIMAX_H3_IMAGE_LORA_REVISION: &str = "3804b381526a3e537c7961942ba4861a831b2d39";
pub const MINIMAX_H3_IMAGE_LORA_FILE: &str = "tanaami_h3_image_lora_2000.safetensors";
/// The regime suffixes a MiniMax-H3-Image plan row may carry (`<cell>:<regime>`, SW-F363), as the
/// harness writes them into `planned.target.anchorRegime`.
pub const MINIMAX_H3_IMAGE_REGIMES: [&str; 3] = ["resident", "optimized", "lora"];

/// The env family one lane's MiniMax-H3-Image arm reads. Each arm spells its own names out,
/// because the catalog runner's env-name binding test reads them off each lane's own sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinimaxH3ImageEnvs {
    pub upstream_repository_env: &'static str,
    pub upstream_revision_env: &'static str,
    pub upstream_root_env: &'static str,
    pub tier_repository_env: &'static str,
    pub tier_revision_env: &'static str,
    pub tier_root_env: &'static str,
    pub text_encoder_env: &'static str,
}

/// The fixture a lane's MiniMax-H3-Image plan row must name for `tier` — and, for a regime row
/// (SW-F363), its regime as a final segment.
pub fn minimax_h3_image_fixture(lane: &str, tier: &str, regime: Option<&str>) -> String {
    let suffix = regime
        .map(|regime| format!("-{regime}"))
        .unwrap_or_default();
    format!(
        "minimax-h3-image-{lane}-{tier}-{MINIMAX_H3_IMAGE_EDGE}-seed{MINIMAX_H3_IMAGE_SEED}-step{MINIMAX_H3_IMAGE_STEPS}{suffix}"
    )
}

/// The regime anchor a plan row is (`planned.target.anchorRegime`, SW-F363), or `None` for the
/// cell's base row. An unknown regime is refused rather than read as a base row.
pub fn minimax_h3_image_regime(request: &Value) -> Result<Option<&'static str>, String> {
    match planned(request)?.pointer("/target/anchorRegime") {
        None => Ok(None),
        Some(value) => {
            let regime = value.as_str().unwrap_or_default();
            MINIMAX_H3_IMAGE_REGIMES
                .into_iter()
                .find(|known| *known == regime)
                .map(Some)
                .ok_or_else(|| format!("planned.target.anchorRegime {value} is not a known regime"))
        }
    }
}

/// What one validated MiniMax-H3-Image plan row asks the arm to execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinimaxH3ImagePlan {
    pub width: u32,
    pub height: u32,
    pub tier: &'static str,
    /// The row's regime (`None` for the cell's base row).
    pub regime: Option<&'static str>,
    /// The materialization shape the row loads under: deferred exactly when its rung is
    /// `bounded_transformer_residency`, the rung's own prerequisite on both engines.
    pub load_shape: gen_core::LoadShape,
    /// The row installs the community LoRA ([`MINIMAX_H3_IMAGE_LORA_REPOSITORY`]).
    pub lora: bool,
}

/// What a MiniMax-H3-Image capture must agree with BEFORE any environment variable or weight is
/// read: the provider, text-to-image, a declared tier, the square still, the overlay its regime
/// installs (`lora` exactly on a `:lora` row, else none), the load shape its rung needs (deferred
/// exactly for `bounded_transformer_residency`, else eager — the worker's shape), the lane's own
/// fixture for that regime, and the identity the lane names (`expected_fingerprint`: the engine
/// constant on Candle, the adapter-owned label on MLX, whose production contract publishes none).
pub fn validate_minimax_h3_image_plan(
    request: &Value,
    lane: &str,
    expected_fingerprint: &str,
) -> Result<MinimaxH3ImagePlan, String> {
    let label = format!("{MINIMAX_H3_IMAGE_PROVIDER} calibration");
    validate_still_geometry(request, &label)?;
    let regime = minimax_h3_image_regime(request)?;
    let lora = regime == Some("lora");
    if lora {
        validate_exact_overlay_target(
            request,
            "lora",
            "the minimax_h3_image staged text-to-image path with one community LoRA",
        )?;
    } else {
        validate_plain_overlay_target(request, "the minimax_h3_image staged text-to-image path")?;
    }
    let provider = planned_str(request, "/target/provider")?;
    if provider != MINIMAX_H3_IMAGE_PROVIDER {
        return Err(format!(
            "the MiniMax-H3-Image arm measures {MINIMAX_H3_IMAGE_PROVIDER}, not {provider:?}"
        ));
    }
    let mode = planned_str(request, "/target/mode")?;
    if mode != "text_to_image" {
        return Err(format!(
            "{MINIMAX_H3_IMAGE_PROVIDER} is text-to-image only in the catalog; no {mode:?} route is \
             shipped to measure"
        ));
    }
    let planned_tier = planned_str(request, "/target/tier")?;
    let tier = MINIMAX_H3_IMAGE_TIERS
        .into_iter()
        .find(|tier| *tier == planned_tier)
        .ok_or_else(|| {
            format!("{MINIMAX_H3_IMAGE_PROVIDER} declares no {planned_tier:?} tier to measure")
        })?;
    let windowed = planned_rung(request)? == "bounded_transformer_residency";
    let load_shape = match (
        planned(request)?.get("loadShape").and_then(Value::as_str),
        windowed,
    ) {
        (Some(LOAD_SHAPE_EAGER), false) => gen_core::LoadShape::EagerMaterialization,
        (Some(LOAD_SHAPE_DEFERRED), true) => gen_core::LoadShape::DeferredMaterialization,
        (other, false) => {
            return Err(format!(
                "{MINIMAX_H3_IMAGE_PROVIDER} anchors below rung 4 are eager (planned.loadShape \
                 {other:?}); the worker loads this route with eager materialization"
            ))
        }
        (other, true) => {
            return Err(format!(
                "a {MINIMAX_H3_IMAGE_PROVIDER} bounded_transformer_residency anchor is deferred \
                 (planned.loadShape {other:?}); the rung's prerequisite is a deferred load"
            ))
        }
    };
    let (width, height) = target_geometry(request)?;
    if (width, height) != (MINIMAX_H3_IMAGE_EDGE, MINIMAX_H3_IMAGE_EDGE) {
        return Err(format!(
            "the {MINIMAX_H3_IMAGE_PROVIDER} anchor is {MINIMAX_H3_IMAGE_EDGE}x{MINIMAX_H3_IMAGE_EDGE}, \
             not {width}x{height}"
        ));
    }
    let fixture = planned_str(request, "/fixture")?;
    let expected_fixture = minimax_h3_image_fixture(lane, tier, regime);
    if fixture != expected_fixture {
        return Err(format!(
            "planned.fixture {fixture:?} is not the {lane} {tier} MiniMax-H3-Image capture: \
             expected {expected_fixture:?}"
        ));
    }
    let fingerprint = planned_str(request, "/calibrationFingerprint")?;
    if fingerprint != expected_fingerprint {
        return Err(format!(
            "planned.calibrationFingerprint {fingerprint:?} is not the {lane} MiniMax-H3-Image \
             identity {expected_fingerprint:?}"
        ));
    }
    Ok(MinimaxH3ImagePlan {
        width,
        height,
        tier,
        regime,
        load_shape,
        lora,
    })
}

/// The one pinned community LoRA a `:lora` row installs, from the
/// `SCENEWORKS_MINIMAX_H3_IMAGE_LORA_*` family: the pinned file in the pinned snapshot, as a single
/// LoRA at scale 1.0 — the shape a user-installed LoRA reaches the worker's `LoadSpec` in.
pub fn minimax_h3_image_lora_adapter() -> Result<gen_core::AdapterSpec, String> {
    minimax_h3_image_lora_adapter_at(
        &required_env("SCENEWORKS_MINIMAX_H3_IMAGE_LORA_REPOSITORY")?,
        &required_env("SCENEWORKS_MINIMAX_H3_IMAGE_LORA_REVISION")?,
        Path::new(&required_env("SCENEWORKS_MINIMAX_H3_IMAGE_LORA_ROOT")?),
    )
}

/// The env-free half of [`minimax_h3_image_lora_adapter`].
pub fn minimax_h3_image_lora_adapter_at(
    repository: &str,
    revision: &str,
    root: &Path,
) -> Result<gen_core::AdapterSpec, String> {
    validate_artifact_identity(repository, revision, MINIMAX_H3_IMAGE_LORA_REPOSITORY)?;
    if revision != MINIMAX_H3_IMAGE_LORA_REVISION {
        return Err(format!(
            "the {MINIMAX_H3_IMAGE_PROVIDER} community LoRA is {repository}@{revision}, not the \
             pinned {MINIMAX_H3_IMAGE_LORA_REPOSITORY}@{MINIMAX_H3_IMAGE_LORA_REVISION}"
        ));
    }
    let root = std::fs::canonicalize(root).map_err(|error| {
        format!(
            "canonicalize SCENEWORKS_MINIMAX_H3_IMAGE_LORA_ROOT {}: {error}",
            root.display()
        )
    })?;
    validate_huggingface_revision_root(
        &root,
        repository,
        revision,
        MINIMAX_H3_IMAGE_LORA_REPOSITORY,
    )?;
    let path = root.join(MINIMAX_H3_IMAGE_LORA_FILE);
    if !path.is_file() {
        return Err(format!(
            "the {MINIMAX_H3_IMAGE_PROVIDER} community LoRA is not at {}",
            path.display()
        ));
    }
    Ok(gen_core::AdapterSpec::new(
        path,
        1.0,
        gen_core::AdapterKind::Lora,
    ))
}

/// One exact parameter tuple as a sweep: every numeric parameter is an axis of one tested value,
/// and a non-numeric one (rung 4's `transformerWindowComponent`) stays in the case without being
/// promoted to an axis — the shape `mlx_minimax_family::minimax_complete_sweep` established. An
/// empty tuple is the one empty case [`reference_sweep`] writes.
pub fn exact_tuple_sweep(request: &Value, result: &str) -> Result<Value, String> {
    let parameters = strategy_parameters(request)?;
    let axes = parameters
        .iter()
        .filter_map(|(name, value)| value.as_u64().map(|value| (name, value)))
        .map(|(name, value)| json!({ "parameter": name, "testedValues": [value] }))
        .collect::<Vec<_>>();
    Ok(json!({
        "axes": axes,
        "cases": [{ "parameters": parameters, "result": result }],
        "rangeVerified": false,
    }))
}

/// Settle the overlay scenario of a fragment whose render DID install `expected_overlay`: the
/// declared target must be exactly that overlay, so an overlay-free plan can never pick up a
/// `passed` overlay verdict. `reason` states what participated in the measured renders.
pub fn settle_exact_overlay_scenario(
    request: &Value,
    fragment: &mut Value,
    expected_overlay: &str,
    execution_path: &str,
    reason: &str,
) -> Result<(), String> {
    validate_exact_overlay_target(request, expected_overlay, execution_path)?;
    let scenarios = fragment
        .get_mut("scenarios")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "provider fragment.scenarios must be an array".to_owned())?;
    let overlay_index = scenarios
        .iter()
        .position(|scenario| scenario.get("name").and_then(Value::as_str) == Some("overlay"))
        .ok_or_else(|| "provider fragment is missing the required overlay scenario".to_owned())?;
    scenarios[overlay_index] = json!({ "name": "overlay", "result": "passed", "reason": reason });
    Ok(())
}

/// The shipped catalog entry, narrowed to this host's platform rows exactly as the worker narrows
/// it, so the repositories and revisions a capture binds are the catalog's (never constants here).
pub fn minimax_h3_image_catalog_entry() -> Result<Value, String> {
    let manifest = sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc")
        .map_err(|error| format!("read the builtin model manifest: {error}"))?;
    let mut entry = manifest
        .get("models")
        .and_then(Value::as_array)
        .and_then(|models| {
            models.iter().find(|model| {
                model.get("id").and_then(Value::as_str) == Some(MINIMAX_H3_IMAGE_PROVIDER)
            })
        })
        .cloned()
        .ok_or_else(|| format!("the builtin manifest declares no {MINIMAX_H3_IMAGE_PROVIDER}"))?;
    sceneworks_core::model_artifacts::artifact_selection::retain_downloads_for_os(
        &mut entry,
        std::env::consts::OS,
    );
    Ok(entry)
}

fn minimax_h3_image_row_identity(row: &Value) -> Result<(&str, &str), String> {
    Ok((
        row.get("repo")
            .and_then(Value::as_str)
            .ok_or_else(|| "a minimax_h3_image catalog row declares no repo".to_owned())?,
        row.get("revision")
            .and_then(Value::as_str)
            .ok_or_else(|| "a minimax_h3_image catalog row declares no revision".to_owned())?,
    ))
}

fn minimax_h3_image_co_requisite<'a>(
    entry: &'a Value,
    component: &str,
    tier: Option<&str>,
) -> Option<&'a Value> {
    entry
        .get("downloads")
        .and_then(Value::as_array)?
        .iter()
        .find(|row| {
            row.get("coRequisite").and_then(Value::as_bool) == Some(true)
                && row.get("componentId").and_then(Value::as_str) == Some(component)
                && tier.is_none_or(|tier| {
                    row.get("variant")
                        .and_then(Value::as_str)
                        .is_some_and(|variant| variant.eq_ignore_ascii_case(tier))
                })
        })
}

/// One artifact triple an operator hands the arm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinimaxH3ImageArtifact {
    pub repository: String,
    pub revision: String,
    pub root: PathBuf,
}

/// The validated inputs of one MiniMax-H3-Image capture — exactly the directories the worker's
/// `image_jobs::minimax_h3_image::attach_components` stages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinimaxH3ImageInputs {
    pub tier: &'static str,
    /// The canonical upstream snapshot root (the load root).
    pub upstream: MinimaxH3ImageArtifact,
    /// The packed tier's identity and its canonical `transformer_diffusers/` directory; `None` for
    /// bf16, whose DiT is the upstream root's own.
    pub dit: Option<(MinimaxH3ImageArtifact, PathBuf)>,
    /// The canonical MiniMax-H3 text-encoder directory for this tier.
    pub text_encoder: PathBuf,
}

impl MinimaxH3ImageInputs {
    /// The record's artifact block: the artifact that carries this tier's DiT.
    pub fn artifact_json(&self) -> Value {
        let artifact = self.dit.as_ref().map_or(&self.upstream, |(dit, _)| dit);
        json!({
            "repository": artifact.repository,
            "resolvedRevision": artifact.revision,
            "variant": self.tier,
        })
    }

    /// [`Self::artifact_json`] for a capture that ALSO installed the community LoRA (a `:lora`
    /// row, SW-F363): the record names the overlay's repository, revision and file beside the base
    /// artifact, so the evidence says which LoRA its overlay bytes are.
    pub fn artifact_json_with_lora(&self, lora: bool) -> Value {
        let mut artifact = self.artifact_json();
        if lora {
            artifact["overlay"] = json!({
                "repository": MINIMAX_H3_IMAGE_LORA_REPOSITORY,
                "resolvedRevision": MINIMAX_H3_IMAGE_LORA_REVISION,
                "file": MINIMAX_H3_IMAGE_LORA_FILE,
            });
        }
        artifact
    }

    pub fn loadability_fingerprint(&self) -> String {
        let artifact = self.dit.as_ref().map_or(&self.upstream, |(dit, _)| dit);
        format!(
            "{}@{}:{}+{}@{}",
            artifact.repository,
            artifact.revision,
            self.tier,
            self.upstream.repository,
            self.upstream.revision
        )
    }
}

/// Resolve and validate a lane's MiniMax-H3-Image inputs for `tier` from its env family. The tier
/// env family is read only for a packed tier: bf16 loads the upstream root's own DiT.
pub fn minimax_h3_image_inputs(
    envs: MinimaxH3ImageEnvs,
    tier: &'static str,
) -> Result<MinimaxH3ImageInputs, String> {
    let entry = minimax_h3_image_catalog_entry()?;
    // Refused by name BEFORE any env read when the catalog has not published a packed tier.
    if tier != "bf16" {
        minimax_h3_image_published_tier_row(&entry, tier)?;
    }
    let upstream = MinimaxH3ImageArtifact {
        repository: required_env(envs.upstream_repository_env)?,
        revision: required_env(envs.upstream_revision_env)?,
        root: PathBuf::from(required_env(envs.upstream_root_env)?),
    };
    let packed = if tier == "bf16" {
        None
    } else {
        Some(MinimaxH3ImageArtifact {
            repository: required_env(envs.tier_repository_env)?,
            revision: required_env(envs.tier_revision_env)?,
            root: PathBuf::from(required_env(envs.tier_root_env)?),
        })
    };
    let text_encoder = PathBuf::from(required_env(envs.text_encoder_env)?);
    minimax_h3_image_inputs_at(&entry, tier, upstream, packed, text_encoder)
}

/// The installable primary row for a packed `tier`, or a refusal naming why there is none.
fn minimax_h3_image_published_tier_row(entry: &Value, tier: &str) -> Result<Value, String> {
    use sceneworks_core::model_artifacts::artifact_selection::{
        is_pending_artifact_download, model_download_for_variant,
    };
    match model_download_for_variant(entry, tier) {
        Some(row) if is_pending_artifact_download(&row) => Err(format!(
            "{MINIMAX_H3_IMAGE_PROVIDER} tier {tier} is a pendingArtifact download (not published \
             yet), so there is no artifact to measure"
        )),
        Some(row) => Ok(row),
        None => Err(format!(
            "{MINIMAX_H3_IMAGE_PROVIDER} declares no {tier} download on this platform"
        )),
    }
}

/// The env-free half of [`minimax_h3_image_inputs`]: every root at exactly the repository and
/// revision the catalog pins for it, canonicalized, with the files the worker checks present.
pub fn minimax_h3_image_inputs_at(
    entry: &Value,
    tier: &'static str,
    upstream: MinimaxH3ImageArtifact,
    packed: Option<MinimaxH3ImageArtifact>,
    text_encoder: PathBuf,
) -> Result<MinimaxH3ImageInputs, String> {
    let canonical = |path: &Path, label: &str| {
        std::fs::canonicalize(path).map_err(|error| {
            format!(
                "canonicalize the {MINIMAX_H3_IMAGE_PROVIDER} {label} {}: {error}",
                path.display()
            )
        })
    };
    let require_file = |root: &Path, file: &str, label: &str| {
        if root.join(file).is_file() {
            Ok(())
        } else {
            Err(format!(
                "the {MINIMAX_H3_IMAGE_PROVIDER} {label} {} has no {file}",
                root.display()
            ))
        }
    };
    let pinned_revision = |row: &Value, artifact: &MinimaxH3ImageArtifact, label: &str| {
        let (repo, revision) = minimax_h3_image_row_identity(row)?;
        validate_artifact_identity(&artifact.repository, &artifact.revision, repo)?;
        if artifact.revision != revision {
            return Err(format!(
                "the {MINIMAX_H3_IMAGE_PROVIDER} {label} is {}@{}, not the catalog pin {repo}@{revision}",
                artifact.repository, artifact.revision
            ));
        }
        Ok(())
    };

    // The load root: the tier-agnostic `image_vae` co-requisite's snapshot.
    let root_row = minimax_h3_image_co_requisite(entry, "image_vae", None).ok_or_else(|| {
        format!("{MINIMAX_H3_IMAGE_PROVIDER} declares no `image_vae` co-requisite")
    })?;
    pinned_revision(root_row, &upstream, "upstream snapshot")?;
    validate_artifact_identity(
        &upstream.repository,
        &upstream.revision,
        MINIMAX_H3_IMAGE_UPSTREAM_REPOSITORY,
    )?;
    let upstream_root = canonical(&upstream.root, "upstream snapshot")?;
    validate_huggingface_revision_root(
        &upstream_root,
        &upstream.repository,
        &upstream.revision,
        MINIMAX_H3_IMAGE_UPSTREAM_REPOSITORY,
    )?;
    require_file(
        &upstream_root,
        "vae_diffusers/config.json",
        "upstream snapshot",
    )?;
    require_file(
        &upstream_root,
        "tokenizer/tokenizer.json",
        "upstream snapshot",
    )?;
    let upstream = MinimaxH3ImageArtifact {
        root: upstream_root,
        ..upstream
    };

    let dit = match (tier, packed) {
        ("bf16", None) => {
            require_file(
                &upstream.root,
                "transformer_diffusers/config.json",
                "bf16 tier root",
            )?;
            None
        }
        ("bf16", Some(_)) => {
            return Err(format!(
                "{MINIMAX_H3_IMAGE_PROVIDER} bf16 loads the upstream root's own DiT; a packed tier \
                 root must not be staged for it"
            ))
        }
        (tier, None) => {
            return Err(format!(
                "{MINIMAX_H3_IMAGE_PROVIDER} {tier} needs its packed tier root"
            ))
        }
        (tier, Some(packed)) => {
            let row = minimax_h3_image_published_tier_row(entry, tier)?;
            pinned_revision(&row, &packed, "packed tier root")?;
            validate_artifact_identity(
                &packed.repository,
                &packed.revision,
                MINIMAX_H3_IMAGE_REPOSITORY,
            )?;
            let root = canonical(&packed.root, "packed tier root")?;
            validate_huggingface_snapshot_root(
                &root,
                &packed.repository,
                &packed.revision,
                tier,
                MINIMAX_H3_IMAGE_REPOSITORY,
            )?;
            let dit_dir = root.join(MINIMAX_H3_IMAGE_DIT_COMPONENT);
            require_file(&dit_dir, "config.json", "packed DiT")?;
            Some((MinimaxH3ImageArtifact { root, ..packed }, dit_dir))
        }
    };

    // MiniMax-H3's text encoder at the SAME tier, from its tier-scoped co-requisite row.
    let te_row =
        minimax_h3_image_co_requisite(entry, MINIMAX_H3_IMAGE_TEXT_ENCODER_COMPONENT, Some(tier))
            .ok_or_else(|| {
            format!("{MINIMAX_H3_IMAGE_PROVIDER} declares no {tier} `text_encoder` co-requisite")
        })?;
    let (te_repo, te_revision) = minimax_h3_image_row_identity(te_row)?;
    let te_subdir = te_row
        .get("subdir")
        .and_then(Value::as_str)
        .unwrap_or(MINIMAX_H3_IMAGE_TEXT_ENCODER_COMPONENT);
    let text_encoder = canonical(&text_encoder, "text encoder")?;
    validate_huggingface_snapshot_subpath(
        &text_encoder,
        te_repo,
        te_revision,
        &te_subdir.split('/').collect::<Vec<_>>(),
        te_repo,
    )
    .map_err(|error| {
        format!("the {MINIMAX_H3_IMAGE_PROVIDER} {tier} text encoder is not {te_repo}@{te_revision}/{te_subdir}: {error}")
    })?;
    require_file(&text_encoder, "config.json", "text encoder")?;

    Ok(MinimaxH3ImageInputs {
        tier,
        upstream,
        dit,
        text_encoder,
    })
}

/// The spec the worker builds (`attach_components` over its resident base spec): the upstream root
/// as `weights`, the tier's quant, MiniMax-H3's text encoder, and — packed tiers only — the tier's
/// DiT, under the row's load shape (eager, or deferred for rung 4) with the row's adapter stack
/// (empty, or the one community LoRA of a `:lora` row).
pub fn minimax_h3_image_load_spec(
    inputs: &MinimaxH3ImageInputs,
    load_shape: gen_core::LoadShape,
    adapters: Vec<gen_core::AdapterSpec>,
) -> gen_core::LoadSpec {
    let mut spec =
        gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(inputs.upstream.root.clone()))
            .with_offload_policy(gen_core::OffloadPolicy::Resident)
            .with_load_shape(load_shape)
            .with_adapters(adapters)
            .with_component(
                MINIMAX_H3_IMAGE_TEXT_ENCODER_COMPONENT,
                gen_core::WeightsSource::Dir(inputs.text_encoder.clone()),
            );
    match inputs.tier {
        "q8" => spec = spec.with_quant(gen_core::Quant::Q8),
        "q4" => spec = spec.with_quant(gen_core::Quant::Q4),
        _ => {}
    }
    if let Some((_, dit)) = &inputs.dit {
        spec = spec.with_component(
            MINIMAX_H3_IMAGE_DIT_COMPONENT,
            gen_core::WeightsSource::Dir(dit.clone()),
        );
    }
    spec
}

/// The one planned request every MiniMax-H3-Image capture renders: the anchor still, six steps,
/// the no-op guidance 1.0, no negative prompt, no references.
pub fn minimax_h3_image_capture_request() -> gen_core::GenerationRequest {
    gen_core::GenerationRequest {
        prompt: MINIMAX_H3_IMAGE_PROMPT.to_owned(),
        width: MINIMAX_H3_IMAGE_EDGE,
        height: MINIMAX_H3_IMAGE_EDGE,
        count: 1,
        seed: Some(MINIMAX_H3_IMAGE_SEED),
        steps: Some(MINIMAX_H3_IMAGE_STEPS),
        guidance: Some(gen_core::h3_image::FIXED_GUIDANCE),
        ..Default::default()
    }
}

#[cfg(test)]
mod minimax_h3_image_tests {
    use super::*;

    fn planned(lane: &str, tier: &str, fingerprint: &str) -> Value {
        json!({
            "planned": {
                "backend": lane,
                "loadShape": LOAD_SHAPE_EAGER,
                "calibrationFingerprint": fingerprint,
                "fixture": minimax_h3_image_fixture(lane, tier, None),
                "strategy": { "rung": "resident", "engagedRungs": ["resident"], "parameters": {} },
                "target": {
                    "provider": MINIMAX_H3_IMAGE_PROVIDER,
                    "mode": "text_to_image",
                    "tier": tier,
                    "overlay": "none",
                    "geometry": { "width": 1024, "height": 1024, "batch": 1, "frames": 1 },
                },
            },
        })
    }

    /// The constants are the engine's and the catalog's own.
    #[test]
    fn the_fixture_and_request_are_the_engines_fixed_contract() {
        assert_eq!(
            minimax_h3_image_fixture("mlx", "bf16", None),
            "minimax-h3-image-mlx-bf16-1024-seed7100-step6"
        );
        assert_eq!(
            minimax_h3_image_fixture("candle", "q4", Some("optimized")),
            "minimax-h3-image-candle-q4-1024-seed7100-step6-optimized"
        );
        let request = minimax_h3_image_capture_request();
        gen_core::h3_image::validate_request(
            request.width,
            request.height,
            None,
            request.steps.unwrap(),
            request.guidance,
            request.negative_prompt.is_some(),
            0,
        )
        .expect("the capture request passes the engine's own request contract");
        let entry = minimax_h3_image_catalog_entry().unwrap();
        assert_eq!(entry["defaults"]["steps"], json!(MINIMAX_H3_IMAGE_STEPS));
    }

    /// *Mutation that reds this:* drop any one check from `validate_minimax_h3_image_plan`.
    #[test]
    fn a_plan_row_outside_the_arm_is_refused_before_any_weight_work() {
        for lane in ["mlx", "candle"] {
            for tier in MINIMAX_H3_IMAGE_TIERS {
                assert_eq!(
                    validate_minimax_h3_image_plan(&planned(lane, tier, "id"), lane, "id"),
                    Ok(MinimaxH3ImagePlan {
                        width: 1024,
                        height: 1024,
                        tier,
                        regime: None,
                        load_shape: gen_core::LoadShape::EagerMaterialization,
                        lora: false,
                    })
                );
            }
            for (pointer, value, needle) in [
                (
                    "/planned/target/provider",
                    json!("minimax_h3"),
                    "measures minimax_h3_image",
                ),
                (
                    "/planned/target/mode",
                    json!("edit_image"),
                    "text-to-image only",
                ),
                ("/planned/target/tier", json!("fp8r"), "no \"fp8r\" tier"),
                ("/planned/target/overlay", json!("lora"), "overlay"),
                (
                    "/planned/target/geometry/width",
                    json!(2048),
                    "not 2048x1024",
                ),
                ("/planned/target/geometry/frames", json!(2), "frames"),
                (
                    "/planned/loadShape",
                    json!("deferred_materialization"),
                    "eager",
                ),
                (
                    "/planned/fixture",
                    json!("minimax-h3-image-x"),
                    "planned.fixture",
                ),
                (
                    "/planned/calibrationFingerprint",
                    json!("other"),
                    "calibrationFingerprint",
                ),
            ] {
                let mut bad = planned(lane, "bf16", "id");
                *bad.pointer_mut(pointer).unwrap() = value;
                let error = validate_minimax_h3_image_plan(&bad, lane, "id").expect_err(pointer);
                assert!(error.contains(needle), "{pointer}: {error}");
            }
            let other = if lane == "mlx" { "candle" } else { "mlx" };
            validate_minimax_h3_image_plan(&planned(other, "bf16", "id"), lane, "id")
                .expect_err("the other lane's fixture");
        }
    }

    /// SW-F363. The regime rows: an optimized row loads deferred exactly because its rung is rung
    /// 4, a lora row installs the LoRA exactly because it is the lora regime, and each names its
    /// own fixture.
    ///
    /// *Mutation that reds this:* accept a deferred load below rung 4, an eager load at rung 4, a
    /// LoRA overlay on a non-lora row, a lora row without the overlay, or a base-row fixture on a
    /// regime row.
    #[test]
    fn a_regime_row_is_held_to_its_load_shape_overlay_and_fixture() {
        let regime_row = |regime: &str| {
            let mut row = planned("mlx", "q4", "id");
            row["planned"]["target"]["anchorRegime"] = json!(regime);
            row["planned"]["fixture"] = json!(minimax_h3_image_fixture("mlx", "q4", Some(regime)));
            row
        };
        let mut optimized = regime_row("optimized");
        optimized["planned"]["loadShape"] = json!(LOAD_SHAPE_DEFERRED);
        optimized["planned"]["strategy"]["rung"] = json!("bounded_transformer_residency");
        let plan = validate_minimax_h3_image_plan(&optimized, "mlx", "id").unwrap();
        assert_eq!(plan.regime, Some("optimized"));
        assert_eq!(
            plan.load_shape,
            gen_core::LoadShape::DeferredMaterialization
        );
        assert!(!plan.lora);
        let mut eager_rung4 = optimized.clone();
        eager_rung4["planned"]["loadShape"] = json!(LOAD_SHAPE_EAGER);
        assert!(validate_minimax_h3_image_plan(&eager_rung4, "mlx", "id")
            .unwrap_err()
            .contains("deferred"));
        let mut base_fixture = optimized.clone();
        base_fixture["planned"]["fixture"] = json!(minimax_h3_image_fixture("mlx", "q4", None));
        assert!(validate_minimax_h3_image_plan(&base_fixture, "mlx", "id").is_err());

        let mut lora = regime_row("lora");
        lora["planned"]["target"]["overlay"] = json!("lora");
        let plan = validate_minimax_h3_image_plan(&lora, "mlx", "id").unwrap();
        assert!(plan.lora);
        assert_eq!(plan.load_shape, gen_core::LoadShape::EagerMaterialization);
        let mut lora_without_overlay = lora.clone();
        lora_without_overlay["planned"]["target"]["overlay"] = json!("none");
        assert!(validate_minimax_h3_image_plan(&lora_without_overlay, "mlx", "id").is_err());
        let mut overlay_without_regime = planned("mlx", "q4", "id");
        overlay_without_regime["planned"]["target"]["overlay"] = json!("lora");
        assert!(validate_minimax_h3_image_plan(&overlay_without_regime, "mlx", "id").is_err());
        let mut unknown = regime_row("staged");
        unknown["planned"]["fixture"] = json!("x");
        assert!(validate_minimax_h3_image_plan(&unknown, "mlx", "id")
            .unwrap_err()
            .contains("anchorRegime"));
    }

    /// SW-F363. The LoRA binds only the pinned file in the pinned snapshot, and installs as one
    /// LoRA at scale 1.0 on the spec the arm loads.
    #[test]
    fn the_community_lora_binds_its_pin_and_rides_the_load_spec() {
        let temporary = tempfile::tempdir().unwrap();
        let root = snapshot(
            temporary.path(),
            MINIMAX_H3_IMAGE_LORA_REPOSITORY,
            MINIMAX_H3_IMAGE_LORA_REVISION,
        );
        let missing = minimax_h3_image_lora_adapter_at(
            MINIMAX_H3_IMAGE_LORA_REPOSITORY,
            MINIMAX_H3_IMAGE_LORA_REVISION,
            &root,
        )
        .expect_err("no LoRA file yet");
        assert!(missing.contains(MINIMAX_H3_IMAGE_LORA_FILE), "{missing}");
        touch(root.join(MINIMAX_H3_IMAGE_LORA_FILE));
        let adapter = minimax_h3_image_lora_adapter_at(
            MINIMAX_H3_IMAGE_LORA_REPOSITORY,
            MINIMAX_H3_IMAGE_LORA_REVISION,
            &root,
        )
        .unwrap();
        assert_eq!(adapter.scale, 1.0);
        assert_eq!(adapter.kind, gen_core::AdapterKind::Lora);
        assert!(adapter.path.ends_with(MINIMAX_H3_IMAGE_LORA_FILE));
        assert!(minimax_h3_image_lora_adapter_at(
            MINIMAX_H3_IMAGE_LORA_REPOSITORY,
            &"1".repeat(40),
            &root,
        )
        .is_err());
        assert!(minimax_h3_image_lora_adapter_at(
            "someone/else",
            MINIMAX_H3_IMAGE_LORA_REVISION,
            &root
        )
        .is_err());
    }

    /// SW-F363. A rung-4 tuple's component name rides the case without becoming an axis.
    #[test]
    fn an_exact_tuple_sweep_promotes_only_numeric_parameters() {
        let request = json!({ "planned": { "strategy": { "parameters": {
            "decodeTileEdge": 256, "transformerWindowComponent": "both"
        } } } });
        let sweep = exact_tuple_sweep(&request, "passed").unwrap();
        assert_eq!(
            sweep["axes"],
            json!([{ "parameter": "decodeTileEdge", "testedValues": [256] }])
        );
        assert_eq!(
            sweep["cases"][0]["parameters"]["transformerWindowComponent"],
            "both"
        );
    }

    fn snapshot(base: &Path, repo: &str, revision: &str) -> PathBuf {
        let dir = base
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots")
            .join(revision);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn touch(path: PathBuf) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"{}").unwrap();
    }

    /// bf16 binds the catalog's pinned upstream root and the same-tier H3 text encoder, stages no
    /// DiT component and no quant — the worker's `attach_components` spec. A packed tier is refused
    /// by name while the catalog row is a `pendingArtifact`, and accepted once it is published.
    #[test]
    fn the_inputs_bind_the_catalog_pins_and_the_spec_is_the_workers() {
        let temporary = tempfile::tempdir().unwrap();
        let entry = minimax_h3_image_catalog_entry().unwrap();
        let root_row = minimax_h3_image_co_requisite(&entry, "image_vae", None).unwrap();
        let (repo, revision) = minimax_h3_image_row_identity(root_row).unwrap();
        let (repo, revision) = (repo.to_owned(), revision.to_owned());
        assert_eq!(repo, MINIMAX_H3_IMAGE_UPSTREAM_REPOSITORY);
        let root = snapshot(temporary.path(), &repo, &revision);
        for file in [
            "transformer_diffusers/config.json",
            "vae_diffusers/config.json",
            "tokenizer/tokenizer.json",
        ] {
            touch(root.join(file));
        }
        let te_dir = |entry: &Value, tier: &str| {
            let row = minimax_h3_image_co_requisite(entry, "text_encoder", Some(tier)).unwrap();
            let (repo, revision) = minimax_h3_image_row_identity(row).unwrap();
            let dir =
                snapshot(temporary.path(), repo, revision).join(row["subdir"].as_str().unwrap());
            touch(dir.join("config.json"));
            dir
        };
        let upstream = MinimaxH3ImageArtifact {
            repository: repo.clone(),
            revision: revision.clone(),
            root: root.clone(),
        };
        let bf16_te = te_dir(&entry, "bf16");
        let inputs =
            minimax_h3_image_inputs_at(&entry, "bf16", upstream.clone(), None, bf16_te.clone())
                .unwrap();
        let spec =
            minimax_h3_image_load_spec(&inputs, gen_core::LoadShape::EagerMaterialization, vec![]);
        assert_eq!(
            spec.weights,
            gen_core::WeightsSource::Dir(std::fs::canonicalize(&root).unwrap())
        );
        assert_eq!(spec.quantize, None);
        assert_eq!(
            spec.components.get(MINIMAX_H3_IMAGE_TEXT_ENCODER_COMPONENT),
            Some(&gen_core::WeightsSource::Dir(
                std::fs::canonicalize(&bf16_te).unwrap()
            ))
        );
        assert!(!spec.components.contains_key(MINIMAX_H3_IMAGE_DIT_COMPONENT));
        assert_eq!(spec.offload_policy, gen_core::OffloadPolicy::Resident);
        assert_eq!(spec.load_shape, gen_core::LoadShape::EagerMaterialization);

        // A wrong revision for the upstream root is refused by the catalog pin.
        let mut stale = upstream.clone();
        stale.revision = "1".repeat(40);
        assert!(minimax_h3_image_inputs_at(&entry, "bf16", stale, None, bf16_te).is_err());

        // A tier the catalog marks `pendingArtifact` is refused by name.
        let packed_rev = entry["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["variant"] == "q8" && row.get("coRequisite").is_none())
            .and_then(|row| row["revision"].as_str())
            .unwrap()
            .to_owned();
        let packed = MinimaxH3ImageArtifact {
            repository: MINIMAX_H3_IMAGE_REPOSITORY.to_owned(),
            revision: packed_rev.clone(),
            root: snapshot(temporary.path(), MINIMAX_H3_IMAGE_REPOSITORY, &packed_rev).join("q8"),
        };
        touch(packed.root.join("transformer_diffusers/config.json"));
        let q8_te = te_dir(&entry, "q8");
        let mut pending_entry = entry.clone();
        for row in pending_entry["downloads"].as_array_mut().unwrap() {
            if row["variant"] == "q8" && row.get("coRequisite").is_none() {
                row["pendingArtifact"] = json!(true);
            }
        }
        let pending = minimax_h3_image_inputs_at(
            &pending_entry,
            "q8",
            upstream.clone(),
            Some(packed.clone()),
            q8_te.clone(),
        )
        .expect_err("a pendingArtifact tier");
        assert!(pending.contains("pendingArtifact"), "{pending}");

        // Published (as shipped), the packed tier stages its DiT, the same-tier text encoder and
        // its quant.
        let inputs =
            minimax_h3_image_inputs_at(&entry, "q8", upstream, Some(packed.clone()), q8_te)
                .unwrap();
        let spec = minimax_h3_image_load_spec(
            &inputs,
            gen_core::LoadShape::DeferredMaterialization,
            vec![gen_core::AdapterSpec::new(
                PathBuf::from("lora.safetensors"),
                1.0,
                gen_core::AdapterKind::Lora,
            )],
        );
        assert_eq!(spec.quantize, Some(gen_core::Quant::Q8));
        assert_eq!(
            spec.load_shape,
            gen_core::LoadShape::DeferredMaterialization
        );
        assert_eq!(spec.adapters.len(), 1);
        assert_eq!(
            spec.components.get(MINIMAX_H3_IMAGE_DIT_COMPONENT),
            Some(&gen_core::WeightsSource::Dir(
                std::fs::canonicalize(packed.root.join("transformer_diffusers")).unwrap()
            ))
        );
        assert_eq!(
            inputs.artifact_json()["repository"],
            MINIMAX_H3_IMAGE_REPOSITORY
        );
        // SW-F363: a `:lora` capture names its LoRA in the record's artifact; a base one does not.
        assert_eq!(
            inputs.artifact_json_with_lora(false),
            inputs.artifact_json()
        );
        assert_eq!(
            inputs.artifact_json_with_lora(true)["overlay"],
            json!({
                "repository": MINIMAX_H3_IMAGE_LORA_REPOSITORY,
                "resolvedRevision": MINIMAX_H3_IMAGE_LORA_REVISION,
                "file": MINIMAX_H3_IMAGE_LORA_FILE,
            })
        );
    }
}

/// The six Mage-Flow variant rehosts (sc-22733). Unlike every other image family in this file, a
/// Mage variant repository ships the DiT ALONE: `<snapshot>/<tier>/transformer/`. The text encoder
/// and the VAE are bit-identical across all six variants and are hosted ONCE in
/// [`MAGE_COMPONENTS_REPOSITORY`], which the manifest declares as a per-tier co-requisite of every
/// Mage entry (`config/manifests/builtin.models.jsonc`). Both engines resolve that split through
/// `LoadSpec::components` (`mlx-gen-mage` `model::resolve_component_dirs`, `candle-gen-mage`
/// `resolved_component_dirs`), so a Mage capture binds TWO artifact triples: the variant's own tier
/// root and the shared components snapshot.
///
/// One constant per variant rather than a derived string: the anchor key, the engine provider id and
/// the artifact are three separate namespaces, and a capture that resolved the repository by
/// transforming the provider id would silently follow any future rename.
pub const MAGE_FLOW_REPOSITORY: &str = "SceneWorks/Mage-Flow";
pub const MAGE_FLOW_BASE_REPOSITORY: &str = "SceneWorks/Mage-Flow-Base";
pub const MAGE_FLOW_TURBO_REPOSITORY: &str = "SceneWorks/Mage-Flow-Turbo";
pub const MAGE_FLOW_EDIT_REPOSITORY: &str = "SceneWorks/Mage-Flow-Edit";
pub const MAGE_FLOW_EDIT_BASE_REPOSITORY: &str = "SceneWorks/Mage-Flow-Edit-Base";
pub const MAGE_FLOW_EDIT_TURBO_REPOSITORY: &str = "SceneWorks/Mage-Flow-Edit-Turbo";
/// The shared Mage text-encoder + VAE rehost. Named `-mlx` upstream but consumed by BOTH lanes: the
/// manifest ships exactly these co-requisite downloads for every Mage entry regardless of backend,
/// and `candle-gen-mage` reads the same `text_encoder`/`vae` component ids.
pub const MAGE_COMPONENTS_REPOSITORY: &str = "SceneWorks/Mage-Flow-Components-mlx";
/// The two component ids both Mage engines advertise, in descriptor order (`mlx-gen-mage`
/// `model::REQUIRED_COMPONENTS`, `candle-gen-mage` `REQUIRED_COMPONENTS`).
pub const MAGE_COMPONENT_TEXT_ENCODER: &str = "text_encoder";
pub const MAGE_COMPONENT_VAE: &str = "vae";
/// The Wan 2.2 artifacts (sc-22736). The first family whose artifact is per (lane, TIER) rather
/// than per lane, so each route names THREE repositories: the MLX rehost the macOS lane opens for
/// every tier, the Candle rehost the Windows/Linux lane opens for `q4` and `q8`, and the upstream
/// dense Diffusers checkpoint that lane's `bf16` leg opens instead — the manifest ships that one
/// with the weights at the snapshot ROOT and no pinned revision.
///
/// One constant per (route, lane, layout) rather than one shared `WAN22`: the three routes are
/// three different checkpoints, and a capture satisfied by a sibling's weights would re-label its
/// peaks. `measure-memory-catalog.test.mjs` derives the same set from `PROVIDER_FAMILIES` and
/// asserts each appears here, so editing either side alone is a red test rather than a runner that
/// stages a root the adapter refuses by name mid-campaign.
///
/// SW-7285: the Candle lane's packed tiers are the GGML successors (`<stem>-candle-ggml`) the
/// catalog installs off-Mac; the superseded MLX-affine `<stem>-candle` re-hosts are no longer a
/// measurement target.
pub const WAN22_TI2V_5B_MLX_REPOSITORY: &str = "SceneWorks/wan2.2-ti2v-5b-mlx";
pub const WAN22_TI2V_5B_CANDLE_REPOSITORY: &str = "SceneWorks/wan2.2-ti2v-5b-candle-ggml";
pub const WAN22_TI2V_5B_DENSE_REPOSITORY: &str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
pub const WAN22_T2V_A14B_MLX_REPOSITORY: &str = "SceneWorks/wan2.2-t2v-a14b-mlx";
pub const WAN22_T2V_A14B_CANDLE_REPOSITORY: &str = "SceneWorks/wan2.2-t2v-a14b-candle-ggml";
pub const WAN22_T2V_A14B_DENSE_REPOSITORY: &str = "Wan-AI/Wan2.2-T2V-A14B-Diffusers";
pub const WAN22_I2V_A14B_MLX_REPOSITORY: &str = "SceneWorks/wan2.2-i2v-a14b-mlx";
pub const WAN22_I2V_A14B_CANDLE_REPOSITORY: &str = "SceneWorks/wan2.2-i2v-a14b-candle-ggml";
pub const WAN22_I2V_A14B_DENSE_REPOSITORY: &str = "Wan-AI/Wan2.2-I2V-A14B-Diffusers";
/// SCAIL-2 (sc-22736) is the opposite shape: ONE repository, all three tiers, and BOTH engine
/// lanes open it — which is exactly why the two lanes' calibration identities carry a backend
/// token. Named `-mlx` upstream and consumed by Candle too, like the Mage components rehost above.
pub const SCAIL2_REPOSITORY: &str = "SceneWorks/scail2-mlx";
/// The Bernini MLX artifact (sc-22737). ONE tiered rehost serves BOTH shipped catalog entries —
/// `bernini` (the Wan2.2-A14B video renderer) and `bernini_image` (the still route over the same
/// block stack) — because they are not two providers: `crates/sceneworks-worker/src/engines.rs`
/// maps `bernini_image` onto the engine id `bernini`, and `video_jobs/bernini.rs`'s
/// `bernini_engine_id` maps the video entry onto the same one. The tier sub-directories
/// (`q4/`, `q8/`, `bf16/`) live inside this snapshot, so a capture's `_ROOT` is the tier dir.
pub const BERNINI_REPOSITORY: &str = "SceneWorks/bernini-mlx";
/// The Bernini CANDLE artifact (sc-22737). A DIFFERENT repository from [`BERNINI_REPOSITORY`], and
/// the one manifest download either Bernini entry ships for `platforms: ["windows", "linux"]`. It
/// is UNTIERED at the download level and carries the same three tier sub-directories inside it,
/// which is why `memory_route_registry.rs` declares `BF16_Q4_Q8` for `candle:bernini` while the
/// off-Mac download row names no `variant` at all.
pub const BERNINI_CANDLE_REPOSITORY: &str = "SceneWorks/bernini";
pub const COMPARISON_OUTPUT_BIAS_PARAMETER: &str = "comparisonOutputBias";
/// Persisted-JSON spellings of `gen_core::LoadShape`. Every emitted fragment must state the
/// materialization shape its run actually used; the harness rejects a fragment that omits it, and
/// never backfills the field from the plan (sc-16482) — a receipt may only testify to its own run.
pub const LOAD_SHAPE_EAGER: &str = "eager_materialization";
pub const LOAD_SHAPE_DEFERRED: &str = "deferred_materialization";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Ltx25TransformerVariant {
    Distilled,
    Dev,
}

impl Ltx25TransformerVariant {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Distilled => "distilled",
            Self::Dev => "dev",
        }
    }

    pub const fn steps(self) -> u32 {
        match self {
            Self::Distilled => 8,
            Self::Dev => 30,
        }
    }

    pub const fn requires_official_refinement_lora(self) -> bool {
        matches!(self, Self::Dev)
    }

    pub fn validate_load_shape(self, load_shape: &str) -> Result<(), String> {
        match (self, load_shape) {
            (Self::Dev, LOAD_SHAPE_EAGER)
            | (Self::Distilled, LOAD_SHAPE_EAGER | LOAD_SHAPE_DEFERRED) => Ok(()),
            (Self::Dev, LOAD_SHAPE_DEFERRED) => Err(
                "LTX-2.5 dev capture requires eager_materialization because the official stage-two refinement LoRA makes transformer streaming ineligible"
                    .to_owned(),
            ),
            (_, other) => Err(format!("unsupported LTX-2.5 Candle loadShape {other:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Ltx25Decoder {
    Conv,
    DiffVae,
}

impl Ltx25Decoder {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Conv => "conv",
            Self::DiffVae => "diffvae",
        }
    }
}

/// Exact plan axes consumed by the real LTX-2.5 Candle capture arm. Keeping this parser in the
/// weight-free library makes the fail-closed request contract testable on a CPU-only host.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Ltx25CandleTarget {
    pub tier: String,
    pub transformer_variant: Ltx25TransformerVariant,
    pub decoder: Ltx25Decoder,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub seed: u64,
}

pub fn ltx25_candle_target(request: &Value) -> Result<Ltx25CandleTarget, String> {
    let planned = planned(request)?;
    let target = planned
        .get("target")
        .and_then(Value::as_object)
        .ok_or_else(|| "planned.target must be an object".to_owned())?;
    let string = |field: &str| {
        target
            .get(field)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("planned.target.{field} must be a string"))
    };
    if string("provider")? != "ltx_2_5_distilled" {
        return Err("LTX-2.5 Candle capture requires provider \"ltx_2_5_distilled\"".to_owned());
    }
    if string("modelId")? != "ltx_2_5" {
        return Err("LTX-2.5 Candle capture requires modelId \"ltx_2_5\"".to_owned());
    }
    if string("mode")? != "text_to_video" {
        return Err("LTX-2.5 Candle capture requires mode \"text_to_video\"".to_owned());
    }
    if string("overlay")? != "none" {
        return Err(
            "LTX-2.5 Candle base campaign requires target.overlay \"none\"; the official dev refinement is part of the base recipe"
                .to_owned(),
        );
    }
    let tier = match string("tier")? {
        // q8 is a first-class Candle tier, symmetric with the MLX arm: the promoted candle
        // descriptor advertises Q4+Q8, so an ordinary q8 row is executable Candle evidence.
        tier @ ("bf16" | "q4" | "q8") => tier.to_owned(),
        tier => return Err(format!("unsupported LTX-2.5 Candle numeric tier {tier:?}")),
    };
    let transformer_variant = match string("transformerVariant")? {
        "distilled" => Ltx25TransformerVariant::Distilled,
        "dev" => Ltx25TransformerVariant::Dev,
        variant => {
            return Err(format!(
                "unsupported LTX-2.5 transformerVariant {variant:?}"
            ))
        }
    };
    let decoder = match string("decoder")? {
        "conv" => Ltx25Decoder::Conv,
        "diffvae" => Ltx25Decoder::DiffVae,
        decoder => return Err(format!("unsupported LTX-2.5 decoder {decoder:?}")),
    };
    let geometry = target
        .get("geometry")
        .and_then(Value::as_object)
        .ok_or_else(|| "planned.target.geometry must be an object".to_owned())?;
    let axis = |field: &str| {
        geometry
            .get(field)
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| format!("planned.target.geometry.{field} must fit u32"))
    };
    let width = axis("width")?;
    let height = axis("height")?;
    let frames = axis("frames")?;
    let batch = axis("batch")?;
    if batch != 1 {
        return Err(format!(
            "LTX-2.5 Candle capture requires geometry.batch == 1, got {batch}"
        ));
    }
    if width < 64 || height < 64 || width > 1280 || height > 1280 {
        return Err(format!(
            "LTX-2.5 Candle capture requires width/height in 64..=1280, got {width}x{height}"
        ));
    }
    if width % 64 != 0 || height % 64 != 0 {
        return Err(format!(
            "LTX-2.5 Candle capture requires width/height divisible by 64, got {width}x{height}"
        ));
    }
    if frames == 0 || frames % 8 != 1 {
        return Err(format!(
            "LTX-2.5 Candle capture requires geometry.frames == 1 + 8k, got {frames}"
        ));
    }
    let fixture = planned
        .get("fixture")
        .and_then(Value::as_str)
        .ok_or_else(|| "planned.fixture must be a string".to_owned())?;
    let prefix = format!("ltx-2-5-candle-{tier}-{width}x{height}-f{frames}-fps");
    let remainder = fixture
        .strip_prefix(&prefix)
        .ok_or_else(|| format!("planned.fixture {fixture:?} must start with {prefix:?}"))?;
    let (fps, seed) = remainder
        .split_once("-seed")
        .ok_or_else(|| format!("planned.fixture {fixture:?} must end with -seed<seed>"))?;
    let fps = fps
        .parse::<u32>()
        .map_err(|error| format!("parse LTX-2.5 fixture fps {fps:?}: {error}"))?;
    if ![24, 25, 30].contains(&fps) {
        return Err(format!(
            "planned.fixture fps {fps} is outside the LTX-2.5 manifest values [24, 25, 30]"
        ));
    }
    let seed = seed
        .parse::<u64>()
        .map_err(|error| format!("parse LTX-2.5 fixture seed {seed:?}: {error}"))?;
    Ok(Ltx25CandleTarget {
        tier,
        transformer_variant,
        decoder,
        width,
        height,
        frames,
        fps,
        seed,
    })
}

/// The LTX-2.5 capture identity for `tier` (SW-7285): the MLX bundle at exactly
/// [`LTX_2_5_REVISION`] at any tier, or — for a packed `q4`/`q8` tier on a Windows/Linux host — the
/// catalog's Candle twin (`SceneWorks/ltx-2.5-candle`) at exactly ITS catalog revision. Each
/// approved repository is bound to its own immutable pin ([`validate_pinned_tier_identity`]).
pub fn validate_ltx25_artifact_identity(
    repository: &str,
    revision: &str,
    tier: &str,
) -> Result<(), String> {
    validate_pinned_tier_identity(
        "LTX-2.5",
        "ltx_2_5",
        repository,
        revision,
        tier,
        LTX_2_5_REPOSITORY,
        LTX_2_5_REVISION,
    )
}

/// Bind a capture artifact to the immutable pin OF THE REPOSITORY IT NAMES (SW-7285): the MLX
/// re-host `mlx_repository` at exactly `mlx_revision` at any tier, or — only where this host installs
/// it, a packed `q4`/`q8` tier off-Mac ([`host_tier_repository`]) — the catalog's Candle twin at the
/// exact revision of the builtin `model_id` row that installs that tier
/// ([`sceneworks_core::model_artifacts::platform_tiers::builtin_tier_repo_revision`]). A twin at
/// the MLX revision, the MLX bundle at the twin's, and a twin handed for bf16 all refuse.
pub fn validate_pinned_tier_identity(
    label: &str,
    model_id: &str,
    repository: &str,
    revision: &str,
    tier: &str,
    mlx_repository: &str,
    mlx_revision: &str,
) -> Result<(), String> {
    validate_pinned_tier_identity_on(
        label,
        model_id,
        repository,
        revision,
        tier,
        mlx_repository,
        mlx_revision,
        std::env::consts::OS,
    )
}

/// [`validate_pinned_tier_identity`] for an explicit host OS (testable on every host).
#[allow(clippy::too_many_arguments)]
pub fn validate_pinned_tier_identity_on(
    label: &str,
    model_id: &str,
    repository: &str,
    revision: &str,
    tier: &str,
    mlx_repository: &str,
    mlx_revision: &str,
    os: &str,
) -> Result<(), String> {
    validate_exact_revision(revision)?;
    let (bound, pinned) = if repository == mlx_repository {
        (mlx_repository.to_owned(), mlx_revision.to_owned())
    } else {
        let host = host_tier_repository_on(mlx_repository, tier, os);
        if repository != host || host == mlx_repository {
            return Err(format!(
                "{label} artifact repository for the {tier} tier on {os} must be                  {mlx_repository}{}, not {repository}",
                if host == mlx_repository {
                    String::new()
                } else {
                    format!(" or its Candle twin {host}")
                }
            ));
        }
        let (catalog_repository, catalog_revision) =
            sceneworks_core::model_artifacts::platform_tiers::builtin_tier_repo_revision(
                model_id,
                tier,
                os,
                mlx_repository,
                mlx_revision,
            );
        if catalog_repository != host {
            return Err(format!(
                "{label}: the builtin {model_id} catalog has no {tier} row for {host} on {os}"
            ));
        }
        (host, catalog_revision)
    };
    if revision != pinned {
        return Err(format!(
            "{label} calibration requires {bound} at exact public revision {pinned}, got {revision}"
        ));
    }
    Ok(())
}

fn validate_exact_revision(revision: &str) -> Result<(), String> {
    if revision.len() != 40
        || !revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err("artifact revision must be an exact lowercase 40-hex commit".to_owned());
    }
    Ok(())
}

pub fn validate_lowercase_sha256(value: &str, label: &str) -> Result<(), String> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(format!("{label} must be 64 lowercase hex characters"));
    }
    Ok(())
}

/// Keep the probe's cumulative load+generate peak rather than reconstructing an overall value from
/// independently sampled phase windows.
pub fn validated_cumulative_peak(
    cumulative_peak_bytes: u64,
    phase_peak_bytes: [u64; 3],
) -> Result<u64, String> {
    let phase_maximum = phase_peak_bytes.into_iter().max().unwrap_or(0);
    if cumulative_peak_bytes == 0 || cumulative_peak_bytes < phase_maximum {
        return Err(format!(
            "cumulative run peak {cumulative_peak_bytes} must be nonzero and at least the largest phase peak {phase_maximum}"
        ));
    }
    Ok(cumulative_peak_bytes)
}

/// Validate the exact decoded frame geometry and RGB payload before a capture may report that the
/// selected artifact loaded successfully.
pub fn validate_ltx25_rgb_frames(
    expected_count: usize,
    expected_width: u32,
    expected_height: u32,
    frames: &[(u32, u32, usize)],
) -> Result<(), String> {
    if expected_count == 0 || frames.len() != expected_count {
        return Err(format!(
            "LTX-2.5 returned {} frames, expected {expected_count}",
            frames.len()
        ));
    }
    let expected_pixels = usize::try_from(expected_width)
        .ok()
        .and_then(|width| {
            usize::try_from(expected_height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| "LTX-2.5 expected RGB payload length overflowed usize".to_owned())?;
    if expected_pixels == 0 {
        return Err("LTX-2.5 expected frame geometry must be nonempty".to_owned());
    }
    for (index, &(width, height, pixels)) in frames.iter().enumerate() {
        if (width, height) != (expected_width, expected_height) {
            return Err(format!(
                "LTX-2.5 frame {index} is {width}x{height}, expected {expected_width}x{expected_height}"
            ));
        }
        if pixels != expected_pixels {
            return Err(format!(
                "LTX-2.5 frame {index} RGB payload has {pixels} bytes, expected {expected_pixels}"
            ));
        }
    }
    Ok(())
}

/// The frame count a VAE-decoding video engine actually RENDERS for a `requested`-frame clip.
///
/// Both inputs are read by the caller from the engine's own `gen_core::tiling::VaeTiling` constant
/// (`mlx_gen_wan::WAN_Z16_VAE_TILING`, `mlx_gen_scail2::VAE_TILING`, …), so nothing here restates a
/// per-model number. The rule itself is gen-core's own decoded-depth contract
/// (`crates/contracts/gen-core/src/tiling.rs`, `TilingConfig::plan`'s `out_f`): a request first
/// becomes `t_lat = (requested − 1) / temporal_scale + 1` latent frames — the wan family's
/// `pipeline::latent_shape` and the z16 encoder's `1 + (T − 1)/4` chunking — and the decoder then
/// emits `1 + (t_lat − 1)·scale` when its temporal decode is **causal**, or the full `t_lat·scale`
/// when it is **not**.
///
/// sc-22738: this is why an MLX SCAIL-2 or Wan-A14B 77-frame request comes back as **80** frames —
/// `VaeTiling::WAN` is non-causal (`mlx-gen-wan`'s own
/// `conservative_video_decode_memory_profile_for_vae` prices the same over-delivery), and the
/// worker's production path neither snaps the request away from it (`wan_frame_count(77) == 77`)
/// nor rejects the longer clip. The causal z48 TI2V-5B and the causal candle z16 return exactly the
/// requested count. Each lane's arm binds this rule back to the engines' own symbols in its tests.
pub fn vae_decoded_frame_count(
    requested: u32,
    temporal_scale: i32,
    causal_temporal: bool,
) -> Result<u32, String> {
    if requested == 0 {
        return Err("a video request must ask for at least one frame".to_owned());
    }
    let scale = u32::try_from(temporal_scale)
        .ok()
        .filter(|scale| *scale > 0)
        .ok_or_else(|| format!("a VAE temporal scale must be positive, got {temporal_scale}"))?;
    let latent_frames = (requested - 1) / scale + 1;
    let decoded = if causal_temporal {
        (latent_frames - 1)
            .checked_mul(scale)
            .and_then(|frames| frames.checked_add(1))
    } else {
        latent_frames.checked_mul(scale)
    };
    decoded.ok_or_else(|| {
        format!("the decoded frame count for {requested} frames at scale {scale} overflowed u32")
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReferencePhase {
    Conditioning,
    Denoise,
    Decode,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReferenceBoundary {
    RendererLoad,
    FirstDenoiseStep,
    Decoding,
}

/// Return the next measurable Candle reference phase for provider progress paths that differ by
/// strategy. Resident exposes only Step/Decoding; staged exposes Renderer/Decoding; higher rungs
/// expose two Renderer boundaries. All three sequences must converge on the same phase lifecycle.
pub fn next_reference_phase(
    phase: ReferencePhase,
    boundary: ReferenceBoundary,
) -> Option<ReferencePhase> {
    match (phase, boundary) {
        (
            ReferencePhase::Conditioning,
            ReferenceBoundary::RendererLoad | ReferenceBoundary::FirstDenoiseStep,
        ) => Some(ReferencePhase::Denoise),
        (
            ReferencePhase::Denoise,
            ReferenceBoundary::RendererLoad | ReferenceBoundary::Decoding,
        ) => Some(ReferencePhase::Decode),
        _ => None,
    }
}

pub fn request_from_stdin() -> Result<Value, String> {
    let mut input = String::new();
    io::stdin()
        .read_to_string(&mut input)
        .map_err(|error| format!("read provider request: {error}"))?;
    serde_json::from_str(&input).map_err(|error| format!("parse provider request JSON: {error}"))
}

/// Every scalar quality metric a record can carry, in the order the harness names them.
const QUALITY_METRICS: [&str; 6] = [
    "maximumError",
    "meanError",
    "rootMeanSquareError",
    "maximumErrorThreshold",
    "meanErrorThreshold",
    "rootMeanSquareErrorThreshold",
];

/// The metrics `memory-calibration-harness.mjs` requires for a given record status —
/// `validateComplete` reads four, `validateRuntimeComplete` reads all six. Every other status
/// (`gated`, `declared`, the bounded-carrier statuses) carries no scalar quality metrics at all,
/// so nothing is required of it here.
fn required_quality_metrics(status: &str) -> &'static [&'static str] {
    /// `validateComplete`'s four: the RMS pair is read only by the runtime-complete validator, so
    /// requiring it of a `complete` record would refuse records the harness accepts today.
    const COMPLETE: [&str; 4] = [
        "maximumError",
        "meanError",
        "maximumErrorThreshold",
        "meanErrorThreshold",
    ];
    match status {
        "runtime_complete" => &QUALITY_METRICS,
        "complete" => &COMPLETE,
        _ => &[],
    }
}

/// Refuse a record whose quality metrics are absent or non-finite BEFORE it is filed (E4/E5).
///
/// This exists because an adapter arm has exactly two ways to publish an unusable metric and both
/// of them are silent at the source. A metric the arm never emits is simply missing, and — because
/// `serde_json`'s `From<f64>` maps every non-finite float to `Value::Null` — a NaN or an infinity
/// computed from an invalid comparison is written as `null` rather than failing to serialize. The
/// harness sees the same thing in both cases and refuses the record with a message that cannot tell
/// them apart, hundreds of GPU-seconds after the render that produced it (sc-22738: the SD3.5 arm
/// emitted no `rootMeanSquareError` at all and three anchors were refused after a successful
/// render). Checking here — at the ONE point every adapter binary files a record through — turns
/// both into a refusal naming the metric and the status that requires it.
///
/// Only presence and finiteness are checked. Whether a metric is inside its threshold is the arm's
/// own comparison, which it makes against its own named constants before building the fragment.
pub fn validate_quality_metrics(response: &Value) -> Result<(), String> {
    let Some(quality) = response.get("quality").and_then(Value::as_object) else {
        return Ok(());
    };
    let status = response
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or_default();
    // sc-22738: a receipt declaring `warmPasses: 0` ran no comparison render, so it carries no
    // comparison figure to require — the harness, the schema and `sceneworks-core` read the same
    // declaration and accept `result: not_run` in its place. Any figure it DOES carry is still
    // held to finiteness below.
    let required = if quality.get("warmPasses").and_then(Value::as_u64) == Some(0) {
        &[][..]
    } else {
        required_quality_metrics(status)
    };
    for metric in QUALITY_METRICS {
        let Some(value) = quality.get(metric) else {
            if required.contains(&metric) {
                return Err(format!(
                    "a {status} record must carry quality.{metric}; the harness reads it and \
                     refuses the record without it"
                ));
            }
            continue;
        };
        // `null` here is the serialized form of a non-finite f64, not an authored null: `json!`
        // cannot represent NaN or an infinity any other way.
        let number = value.as_f64().ok_or_else(|| {
            format!(
                "quality.{metric} must be a nonnegative finite number, got {value} \
                 (a non-finite comparison result serializes to null)"
            )
        })?;
        if !number.is_finite() || number < 0.0 {
            return Err(format!(
                "quality.{metric} must be a nonnegative finite number, got {number}"
            ));
        }
    }
    Ok(())
}

pub fn write_response(response: &Value) -> Result<(), String> {
    validate_quality_metrics(response)?;
    serde_json::to_writer(io::stdout(), response)
        .map_err(|error| format!("write provider response JSON: {error}"))
}

pub fn action(request: &Value) -> Result<&str, String> {
    request
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| "provider request.action must be a string".to_owned())
}

pub fn planned(request: &Value) -> Result<&Value, String> {
    request
        .get("planned")
        .ok_or_else(|| "run request is missing planned".to_owned())
}

pub fn strategy_parameters(request: &Value) -> Result<&Map<String, Value>, String> {
    planned(request)?
        .pointer("/strategy/parameters")
        .and_then(Value::as_object)
        .ok_or_else(|| "planned.strategy.parameters must be an object".to_owned())
}

pub fn parameter(request: &Value, name: &str) -> Result<u32, String> {
    let value = strategy_parameters(request)?
        .get(name)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("planned.strategy.parameters.{name} must be an integer"))?;
    u32::try_from(value).map_err(|_| format!("planned.strategy.parameters.{name} exceeds u32"))
}

pub fn optional_parameter(request: &Value, name: &str) -> Result<Option<u32>, String> {
    strategy_parameters(request)?
        .get(name)
        .map(|value| {
            value
                .as_u64()
                .ok_or_else(|| format!("planned.strategy.parameters.{name} must be an integer"))
                .and_then(|value| {
                    u32::try_from(value)
                        .map_err(|_| format!("planned.strategy.parameters.{name} exceeds u32"))
                })
        })
        .transpose()
}

pub fn planned_rung(request: &Value) -> Result<&str, String> {
    planned_str(request, "/strategy/rung")
}

pub fn reference_sweep(request: &Value, result: &str) -> Result<Value, String> {
    let parameters = strategy_parameters(request)?;
    let numeric = parameters
        .iter()
        .map(|(name, value)| {
            value
                .as_u64()
                .ok_or_else(|| {
                    format!("fresh-reference strategy parameter {name} must be an unsigned integer")
                })
                .map(|value| (name, value))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (axes, cases) = if numeric.is_empty() {
        (
            Vec::<Value>::new(),
            vec![json!({ "parameters": {}, "result": result })],
        )
    } else {
        (
            numeric
                .iter()
                .map(|(name, value)| json!({ "parameter": name, "testedValues": [value] }))
                .collect(),
            vec![json!({ "parameters": parameters, "result": result })],
        )
    };
    Ok(json!({
        "axes": axes,
        "cases": cases,
        "rangeVerified": false,
    }))
}

pub fn comparison_output_bias(
    parameters: &Map<String, Value>,
    expected_failure: bool,
) -> Result<Option<f64>, String> {
    let bias = parameters
        .get(COMPARISON_OUTPUT_BIAS_PARAMETER)
        .map(|value| {
            value.as_f64().ok_or_else(|| {
                format!(
                    "planned.strategy.parameters.{COMPARISON_OUTPUT_BIAS_PARAMETER} must be a number"
                )
            })
        })
        .transpose()?;
    match (expected_failure, bias) {
        (false, None) => Ok(None),
        (false, Some(_)) => Err(format!(
            "{COMPARISON_OUTPUT_BIAS_PARAMETER} is reserved for an expected-failure case"
        )),
        (true, None) => Err(format!(
            "expected-failure case must declare {COMPARISON_OUTPUT_BIAS_PARAMETER}"
        )),
        (true, Some(value)) if value.is_finite() && value > 0.0 => Ok(Some(value)),
        (true, Some(_)) => Err(format!(
            "planned.strategy.parameters.{COMPARISON_OUTPUT_BIAS_PARAMETER} must be finite and greater than zero"
        )),
    }
}

pub fn max_mean_abs(
    left: &[f32],
    right: &[f32],
    comparison_output_bias: Option<f64>,
) -> Result<(f64, f64), String> {
    if left.len() != right.len() || left.is_empty() {
        return Err(format!(
            "decode output length mismatch: baseline={} tiled={}",
            left.len(),
            right.len()
        ));
    }
    if comparison_output_bias.is_some_and(|bias| !bias.is_finite() || bias <= 0.0) {
        return Err("comparison output bias must be finite and greater than zero".to_owned());
    }
    let mut maximum = 0.0_f64;
    let mut sum = 0.0_f64;
    for (index, (left, right)) in left.iter().zip(right).enumerate() {
        if !left.is_finite() || !right.is_finite() {
            return Err(format!(
                "decode output contains a non-finite sample at index {index}"
            ));
        }
        let baseline = f64::from(*left);
        let tiled = f64::from(*right);
        let compared = comparison_output_bias.map_or(tiled, |bias| {
            if tiled >= baseline {
                tiled + bias
            } else {
                tiled - bias
            }
        });
        let difference = (baseline - compared).abs();
        if !compared.is_finite() || !difference.is_finite() {
            return Err(format!(
                "decode comparison produced a non-finite result at index {index}"
            ));
        }
        maximum = maximum.max(difference);
        sum += difference;
        if !sum.is_finite() {
            return Err("decode comparison mean accumulator became non-finite".to_owned());
        }
    }
    let mean = sum / left.len() as f64;
    if !maximum.is_finite() || !mean.is_finite() {
        return Err("decode comparison metrics must be finite".to_owned());
    }
    Ok((maximum, mean))
}

pub fn validate_comparison_shapes(left: &[i32], right: &[i32]) -> Result<(), String> {
    if left != right {
        return Err(format!(
            "decode output shape mismatch: baseline={left:?} tiled={right:?}"
        ));
    }
    Ok(())
}

pub fn expected_failure(request: &Value) -> bool {
    planned(request)
        .ok()
        .and_then(|planned| planned.get("expectedResult").and_then(Value::as_str))
        == Some("failed")
}

pub fn target_geometry(request: &Value) -> Result<(u32, u32), String> {
    let geometry = planned(request)?
        .pointer("/target/geometry")
        .and_then(Value::as_object)
        .ok_or_else(|| "planned.target.geometry must be an object".to_owned())?;
    let dimension = |name: &str| {
        geometry
            .get(name)
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| format!("planned.target.geometry.{name} must fit u32"))
    };
    Ok((dimension("width")?, dimension("height")?))
}

/// Refuse a non-still geometry before an IMAGE provider arm does environment or weight work.
///
/// The frames axis is a **per-arm** contract, not a global one (sc-18808). Every arm in this crate
/// used to be an image arm, so `frames == 1` read like an apparatus-wide invariant; it never was
/// one, and the first video arm (`mlx:ltx_2_3`) legitimately renders `1 + 8k` frames. Hoisting the
/// refusal here rather than deleting it keeps the image arms strict while letting exactly one arm
/// declare a different envelope, in one place a reader can see both halves of.
///
/// It is hoisted for a second, sharper reason. Only two of the six image arms — Krea base and SDXL —
/// actually validated the axis; the other four read only `width`/`height` through
/// [`target_geometry`] and then hardcoded `frames: 1` into their admission context. A plan row
/// declaring `frames: 2` therefore rendered ONE frame and produced a record whose geometry envelope
/// claimed a single frame it had not been asked for — a silent, well-formed lie about what was
/// measured, which is the exact defect class this apparatus exists to make impossible. The two
/// original messages are reproduced verbatim through `calibration_label` so the pinned negative
/// tests keep asserting the same wording.
pub fn validate_still_geometry(request: &Value, calibration_label: &str) -> Result<(), String> {
    let geometry = planned(request)?
        .pointer("/target/geometry")
        .and_then(Value::as_object)
        .ok_or_else(|| "planned.target.geometry must be an object".to_owned())?;
    for (axis, expected) in [("batch", 1_u64), ("frames", 1_u64)] {
        let actual = geometry
            .get(axis)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("planned.target.geometry.{axis} must be an integer"))?;
        if actual != expected {
            return Err(format!(
                "{calibration_label} requires geometry.{axis} == {expected}, got {actual}"
            ));
        }
    }
    Ok(())
}

// ==== capture lane: how many renders one capture runs (sc-22738, 2026-09-08) ====================

/// The lane a plan row is captured under — the SAME derivation `scripts/measure-memory-catalog.mjs`
/// budgets a probe by (`videoLane`, #2784): a video anchor renders more than one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureLane {
    Image,
    Video,
}

/// Warm passes an IMAGE capture runs after its measured render: a clean warm control and a warm
/// repeat, which feed the determinism envelope (`quality`), the clean-warm allocator bounds
/// (`lifecycleClean*` / `lifecycleWarmRepeat*`) and the `warm_repeat` scenario. Unchanged.
pub const IMAGE_WARM_PASSES: u32 = 2;

/// Warm passes a VIDEO capture runs after its measured render: NONE (sc-22738, decided 2026-09-08).
///
/// The anchor's peaks come from the FIRST render — `extract-memory-anchors.mjs` and
/// `sceneworks-core::memory_anchor` read only the three phase peaks, the overall allocator
/// envelope and `outputFps` off a record — while the two warm passes existed for the
/// residency-retention and allocator-envelope checks and cost 2x the render on video. Witnessed:
/// `scail2_14b:bf16:mlx` ~8,500 s per three-render capture (8,709 s, 2026-09-06);
/// `wan_2_2_t2v_14b:bf16:mlx` 13,411 s; `wan_2_2_t2v_14b:q4:mlx` exceeded a 16,200 s budget without
/// finishing (the packed tier dequantizes per step, so it is SLOWER than dense). A video capture is
/// therefore one measured render, and its receipt says so instead of writing zeros: the
/// `warm_repeat` scenario is `not_run`, `quality` carries `warmPasses: 0` with `result: not_run` and
/// no comparison figures, and no `lifecycleClean*` / `lifecycleWarmRepeat*` measurement is emitted.
pub const VIDEO_WARM_PASSES: u32 = 0;

/// Why a single-render video receipt runs no warm pass — the `warm_repeat` scenario's reason and
/// the head of every video arm's lifecycle blocker, so the record states it once in its own words.
pub const VIDEO_WARM_PASSES_NOT_RUN: &str = "sc-22738 (2026-09-08): a video capture is ONE \
    measured render; the clean warm control and warm repeat are not run on the video lane. The \
    anchor's phase peaks come from the first render, and the two warm passes cost 2x the render on \
    video (witnessed: scail2_14b:bf16:mlx 8,709 s per three-render capture, wan_2_2_t2v_14b:bf16:mlx \
    13,411 s, wan_2_2_t2v_14b:q4:mlx unfinished at 16,200 s). Output determinism, the warm-peak \
    bound and post-cleanup retention are therefore NOT MEASURED for this record; nothing here is a \
    zero";

/// One capture's render plan, derived from the plan row's lane and nothing else: a lane property,
/// never a per-model choice. Every arm asks this before it renders, and a receipt's `warmPasses`
/// declaration is read back from it rather than restated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturePolicy {
    pub lane: CaptureLane,
    /// Warm passes after the measured render: [`IMAGE_WARM_PASSES`] or [`VIDEO_WARM_PASSES`].
    pub warm_passes: u32,
}

impl CapturePolicy {
    pub const fn for_lane(lane: CaptureLane) -> Self {
        Self {
            lane,
            warm_passes: match lane {
                CaptureLane::Image => IMAGE_WARM_PASSES,
                CaptureLane::Video => VIDEO_WARM_PASSES,
            },
        }
    }

    /// Total `generate` calls one capture makes: the measured render plus the lane's warm passes.
    pub const fn renders(self) -> u32 {
        1 + self.warm_passes
    }

    /// A video arm's declaration that its plan row IS on the video lane and that this capture runs
    /// the video lane's warm passes — the one place a video arm's single render is decided.
    pub fn require_video(self, arm_label: &str) -> Result<Self, String> {
        if self.lane != CaptureLane::Video {
            return Err(format!(
                "{arm_label} is a video arm; the plan declares a single-frame geometry, which is \
                 the image lane"
            ));
        }
        Ok(self)
    }

    /// The `quality` block of a receipt whose warm passes were NOT run: the contract and the
    /// thresholds the comparison WOULD be judged by travel so the record is self-describing, the
    /// result is `not_run`, and no comparison figure is written (`warmPasses: 0` is the schema's
    /// permission for a `runtime_complete` record to carry exactly this shape).
    pub fn not_run_quality(
        self,
        contract: &str,
        thresholds: (f64, f64, f64),
    ) -> Result<Value, String> {
        if self.warm_passes != 0 {
            return Err(format!(
                "a {:?} capture runs {} warm passes and measures its quality; only a zero-warm-pass \
                 capture may file quality as not_run",
                self.lane, self.warm_passes
            ));
        }
        let (maximum, mean, rms) = thresholds;
        Ok(json!({
            "contract": format!("{contract}; NOT MEASURED: {VIDEO_WARM_PASSES_NOT_RUN}"),
            "result": "not_run",
            "warmPasses": self.warm_passes,
            "maximumErrorThreshold": maximum,
            "meanErrorThreshold": mean,
            "rootMeanSquareErrorThreshold": rms,
        }))
    }

    /// The `warm_repeat` scenario of a receipt whose warm passes were NOT run.
    pub fn not_run_warm_repeat_scenario(self) -> Result<Value, String> {
        if self.warm_passes != 0 {
            return Err(format!(
                "a {:?} capture runs {} warm passes; its warm_repeat scenario is measured, not \
                 not_run",
                self.lane, self.warm_passes
            ));
        }
        Ok(
            json!({ "name": "warm_repeat", "result": "not_run", "reason": VIDEO_WARM_PASSES_NOT_RUN }),
        )
    }
}

/// The lane of a plan row (`planned.target.geometry.frames > 1` is video), as
/// `measure-memory-catalog.mjs` derives the budget lane.
pub fn capture_lane(request: &Value) -> Result<CaptureLane, String> {
    let frames = planned(request)?
        .pointer("/target/geometry/frames")
        .and_then(Value::as_u64)
        .ok_or_else(|| "planned.target.geometry.frames must be an integer".to_owned())?;
    if frames == 0 {
        return Err("planned.target.geometry.frames must be positive".to_owned());
    }
    Ok(if frames > 1 {
        CaptureLane::Video
    } else {
        CaptureLane::Image
    })
}

/// The capture policy of a plan row: see [`CapturePolicy`].
pub fn capture_policy(request: &Value) -> Result<CapturePolicy, String> {
    Ok(CapturePolicy::for_lane(capture_lane(request)?))
}

/// Which render of a capture a `generate` call is: the measured one, or the n-th warm pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderRole {
    Measured,
    /// Warm pass `n` (1-based), only ever issued when the lane's `warm_passes >= n`.
    Warm(u32),
}

/// Drive the renders one capture makes under `policy`: the measured render, then exactly
/// `policy.warm_passes` warm passes, in order. Returns the measured output and the warm outputs.
/// A video policy calls `render` ONCE; an image policy calls it three times.
pub fn drive_renders<T, E>(
    policy: CapturePolicy,
    mut render: impl FnMut(RenderRole) -> Result<T, E>,
) -> Result<(T, Vec<T>), E> {
    let measured = render(RenderRole::Measured)?;
    let mut warm = Vec::with_capacity(policy.warm_passes as usize);
    for pass in 1..=policy.warm_passes {
        warm.push(render(RenderRole::Warm(pass))?);
    }
    Ok((measured, warm))
}

/// The overlay this calibration target declares (`planned.target.overlay`) — `"none"`, `"lora"`,
/// `"control"`, `"identity"` (sc-16069).
///
/// An adapter MUST derive its `overlay` scenario verdict from this rather than hardcoding one. The
/// candle adapter used to emit `not_applicable` with the fixed reason "ordinary Krea Turbo
/// text-to-image calibration has no overlay" on every run, which is a statement about the adapter's
/// one code path, not about the target it was handed — so a target that declared an overlay would
/// still have produced a `not_applicable` record that reads as considered coverage. Reading the target
/// makes the verdict true by construction, and lets an adapter refuse a target it cannot execute
/// instead of quietly excusing it.
pub fn target_overlay(request: &Value) -> Result<String, String> {
    planned(request)?
        .pointer("/target/overlay")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| "planned.target.overlay must be a string".to_owned())
}

/// Reject a material overlay before a provider path that only loads its base model does work.
///
/// Keeping this check in the shared protocol crate prevents either backend from turning a static
/// description of its usual workload into false `not_applicable` coverage for a requested overlay.
pub fn validate_plain_overlay_target(request: &Value, execution_path: &str) -> Result<(), String> {
    let overlay = target_overlay(request)?;
    if overlay == "none" {
        return Ok(());
    }
    Err(format!(
        "calibration target declares overlay {overlay:?}, but {execution_path} only executes the \
         base target; refusing rather than recording false overlay coverage"
    ))
}

/// Require the exact material overlay a provider path actually loaded and exercised.
pub fn validate_exact_overlay_target(
    request: &Value,
    expected_overlay: &str,
    execution_path: &str,
) -> Result<(), String> {
    let overlay = target_overlay(request)?;
    if overlay == expected_overlay {
        return Ok(());
    }
    Err(format!(
        "calibration target declares overlay {overlay:?}, but {execution_path} executes exactly \
         {expected_overlay:?}; refusing to record the exercised overlay under a different target"
    ))
}

/// Settle the required overlay scenario for a provider path that intentionally executes no overlay.
///
/// The target is validated before the fragment is mutated, so a `lora`, `identity`, or `control`
/// request fails closed and can never acquire a `not_applicable` verdict.
pub fn settle_plain_overlay_scenario(
    request: &Value,
    fragment: &mut Value,
    execution_path: &str,
) -> Result<(), String> {
    validate_plain_overlay_target(request, execution_path)?;
    let scenarios = fragment
        .get_mut("scenarios")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "provider fragment.scenarios must be an array".to_owned())?;
    let overlay_index = scenarios
        .iter()
        .position(|scenario| scenario.get("name").and_then(Value::as_str) == Some("overlay"))
        .ok_or_else(|| "provider fragment is missing the required overlay scenario".to_owned())?;
    scenarios[overlay_index] = json!({
        "name": "overlay",
        "result": "not_applicable",
        "reason": format!(
            "the calibration target declares overlay \"none\"; {execution_path} executes no overlay, so this record has no second resident network to measure"
        ),
    });
    Ok(())
}

/// The reference image an `edit_image` anchor conditions on: a deterministic RGB gradient at the
/// request geometry (`width * height * 3` interleaved bytes), which is exactly the shape the worker
/// hands the engine — it fits the user's source to the request geometry before conditioning
/// (`fit_engine_image` in `image_jobs/base.rs`). A reference is what makes an edit capture measure
/// the edit path (VAE-encode of the source, the reduced denoise tail) rather than text-to-image
/// wearing a different mode label; the pixel CONTENT does not move memory, so a synthetic one
/// keeps the capture hermetic and reproducible.
pub fn synthetic_reference_rgb(width: u32, height: u32) -> Vec<u8> {
    let (w, h) = (width.max(1) as u64, height.max(1) as u64);
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            pixels.push((x * 255 / w.max(2).saturating_sub(1).max(1)).min(255) as u8);
            pixels.push((y * 255 / h.max(2).saturating_sub(1).max(1)).min(255) as u8);
            pixels.push((((x + y) * 255) / (w + h).saturating_sub(2).max(1)).min(255) as u8);
        }
    }
    pixels
}

// ------------------------------------------------------------------------------------------
// InstantID identity stack (sc-22729)
// ------------------------------------------------------------------------------------------

/// The env var BOTH InstantID worker lanes honour for a pre-staged converted bundle
/// (`crates/sceneworks-worker/src/image_jobs/instantid.rs` `ensure_instantid_weights`). The
/// IP-Adapter and the SCRFD/ArcFace face stack are fetched on first use from a pinned repo rather
/// than declared as manifest downloads, so an anchor binds the operator's staged copy through the
/// same seam the worker reads — never by re-deriving the fetch.
pub const INSTANTID_IDENTITY_BUNDLE_ENV: &str = "SCENEWORKS_INSTANTID_WEIGHTS";
/// The IdentityNet `ControlNetModel` directory (`SCENEWORKS_INSTANTID_CONTROLNET` in the worker).
pub const INSTANTID_CONTROLNET_ENV: &str = "SCENEWORKS_INSTANTID_CONTROLNET";
pub const INSTANTID_IP_ADAPTER_FILE: &str = "ip-adapter.safetensors";
pub const INSTANTID_SCRFD_FILE: &str = "scrfd_10g.safetensors";
pub const INSTANTID_ARCFACE_FILE: &str = "arcface_iresnet100.safetensors";
/// Every file the staged bundle must carry. Duplicated from the worker's own private constants;
/// `instantid_bundle_filenames_match_the_worker` reads that source and proves the two agree.
pub const INSTANTID_IDENTITY_BUNDLE_FILES: [&str; 3] = [
    INSTANTID_IP_ADAPTER_FILE,
    INSTANTID_SCRFD_FILE,
    INSTANTID_ARCFACE_FILE,
];
/// The IdentityNet weight file inside the ControlNet directory.
pub const INSTANTID_CONTROLNET_WEIGHT_FILE: &str = "diffusion_pytorch_model.safetensors";

/// The resolved InstantID identity stack one capture loads.
///
/// `face_dir` is the bundle root itself, exactly as the worker stages it: the candle lane passes
/// `scrfd_path.parent()` and the MLX lane joins the two face files out of the same directory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InstantIdIdentityBundle {
    pub root: std::path::PathBuf,
    pub ip_adapter: std::path::PathBuf,
    pub scrfd: std::path::PathBuf,
    pub arcface: std::path::PathBuf,
    pub face_dir: std::path::PathBuf,
}

/// Resolve the bundle under `root`, refusing up front and naming EVERY missing file rather than
/// failing later inside the loader with one file's error.
pub fn instantid_identity_bundle_at(
    root: std::path::PathBuf,
) -> Result<InstantIdIdentityBundle, String> {
    let missing = INSTANTID_IDENTITY_BUNDLE_FILES
        .iter()
        .filter(|file| !root.join(file).is_file())
        .copied()
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(format!(
            "the InstantID identity bundle at {} is missing {} (expected {})",
            root.display(),
            missing.join(", "),
            INSTANTID_IDENTITY_BUNDLE_FILES.join(", ")
        ));
    }
    Ok(InstantIdIdentityBundle {
        ip_adapter: root.join(INSTANTID_IP_ADAPTER_FILE),
        scrfd: root.join(INSTANTID_SCRFD_FILE),
        arcface: root.join(INSTANTID_ARCFACE_FILE),
        face_dir: root.clone(),
        root,
    })
}

/// The bundle named by [`INSTANTID_IDENTITY_BUNDLE_ENV`], canonicalized.
pub fn instantid_identity_bundle() -> Result<InstantIdIdentityBundle, String> {
    let root = std::fs::canonicalize(std::path::PathBuf::from(required_env(
        INSTANTID_IDENTITY_BUNDLE_ENV,
    )?))
    .map_err(|error| format!("canonicalize {INSTANTID_IDENTITY_BUNDLE_ENV}: {error}"))?;
    instantid_identity_bundle_at(root)
}

/// The IdentityNet ControlNet directory named by [`INSTANTID_CONTROLNET_ENV`], canonicalized and
/// proven to carry the weight file the loader opens.
pub fn instantid_controlnet_dir() -> Result<std::path::PathBuf, String> {
    let root = std::fs::canonicalize(std::path::PathBuf::from(required_env(
        INSTANTID_CONTROLNET_ENV,
    )?))
    .map_err(|error| format!("canonicalize {INSTANTID_CONTROLNET_ENV}: {error}"))?;
    if !root.join(INSTANTID_CONTROLNET_WEIGHT_FILE).is_file() {
        return Err(format!(
            "the InstantID IdentityNet directory at {} carries no {INSTANTID_CONTROLNET_WEIGHT_FILE}",
            root.display()
        ));
    }
    Ok(root)
}

pub fn required_env(name: &str) -> Result<String, String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| format!("required environment variable {name} is not set"))
}

/// The env var both PuLID-FLUX worker lanes read for a pre-staged identity bundle, under TWO
/// semantics. The Candle lane (`image_jobs/pulid_candle.rs` `ensure_pulid_candle_weights`) takes
/// it as a complete bundle: a directory holding all five files, used as-is, and ignored if any
/// file is missing. The MLX lane (`image_jobs/pulid.rs` `ensure_pulid_weights`) takes it as the
/// directory to FILL — missing files are downloaded into it — and it is outranked by a fully-set
/// `PULID_FLUX_WEIGHTS` / `PULID_EVA_WEIGHTS` / `PULID_FACE_WEIGHTS_DIR` preset
/// (`pulid_weights_env_preset`). The identity stack is fetched on first use rather than declared
/// as a manifest download, so an anchor binds the operator's staged copy through this same seam,
/// and it uses the strict Candle reading on both lanes: every file present, nothing downloaded.
pub const PULID_IDENTITY_BUNDLE_ENV: &str = "SCENEWORKS_PULID_WEIGHTS";
/// The five loose files both lanes require in ONE directory, which doubles as the provider's
/// `face_dir`: the adapter checkpoint, the EVA tower, and the three face models both engines read
/// out of `face_dir` by name. `measure-memory-catalog.mjs` `PROVIDER_FAMILIES.pulid_flux.bundle`
/// carries the same list in the same order, and its test parses this file to prove it.
pub const PULID_ADAPTER_FILE: &str = "pulid_flux_v0.9.1.safetensors";
pub const PULID_EVA_FILE: &str = "eva02_clip_l_336.safetensors";
pub const PULID_SCRFD_FILE: &str = "scrfd_10g.safetensors";
pub const PULID_ARCFACE_FILE: &str = "arcface_iresnet100.safetensors";
pub const PULID_BISENET_FILE: &str = "bisenet_parsing.safetensors";
/// Every file the bundle must carry.
pub const PULID_IDENTITY_BUNDLE_FILES: [&str; 5] = [
    PULID_ADAPTER_FILE,
    PULID_EVA_FILE,
    PULID_SCRFD_FILE,
    PULID_ARCFACE_FILE,
    PULID_BISENET_FILE,
];

/// The PuLID identity stack an anchor binds: `(adapter, eva, face_dir)`.
///
/// Both lanes take exactly these three handles — MLX through `LoadSpec::identity`
/// (`IdentityWeights { encoder, eva, face_dir }`), Candle through `PulidFluxPaths`
/// `{ pulid_weights, eva_weights, face_dir }` — and both engines then read the three face models
/// out of `face_dir` BY NAME. So a bundle missing any one of the five is refused HERE, naming the
/// files, rather than surfacing as an opaque loader error several gigabytes into a capture.
///
/// The record names the stack by CONTENT — the SHA-256 of each of the five files and one composite
/// over them — never by the host path it was staged at: two hosts staging the same upstream files
/// measured the same identity stack, and the same host restaging different files did not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PulidIdentityBundle {
    pub root: PathBuf,
    pub adapter: PathBuf,
    pub eva: PathBuf,
    pub face_dir: PathBuf,
    /// `(file name, lowercase SHA-256 of its bytes)` for every file in
    /// [`PULID_IDENTITY_BUNDLE_FILES`], in that order.
    pub file_sha256: Vec<(&'static str, String)>,
    /// SHA-256 over the `<file>:<sha256>\n` lines of `file_sha256`, in order — the one token a
    /// loadability fingerprint carries for the whole stack.
    pub composite_sha256: String,
}

impl PulidIdentityBundle {
    /// The record's `artifact.identityBundle`: `{ "<file>": "<sha256>", ... }` plus the composite.
    pub fn artifact_json(&self) -> Value {
        let mut files = Map::new();
        for (file, sha256) in &self.file_sha256 {
            files.insert((*file).to_owned(), Value::String(sha256.clone()));
        }
        json!({
            "files": files,
            "compositeSha256": self.composite_sha256,
        })
    }
}

fn sha256_hex_of_file(path: &Path) -> Result<String, String> {
    let file = std::fs::File::open(path)
        .map_err(|error| format!("open {} for hashing: {error}", path.display()))?;
    sceneworks_core::hashing::sha256_reader_retry(file)
        .map(|(digest, _)| digest)
        .map_err(|error| format!("hash {}: {error}", path.display()))
}

/// The env-free half of [`pulid_identity_bundle`], so the file contract is unit-testable. Hashes
/// the five files, so a bundle that is present but unreadable is refused here too.
pub fn pulid_identity_bundle_at(root: PathBuf) -> Result<PulidIdentityBundle, String> {
    let missing: Vec<&str> = PULID_IDENTITY_BUNDLE_FILES
        .iter()
        .copied()
        .filter(|file| !root.join(file).is_file())
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "{PULID_IDENTITY_BUNDLE_ENV} bundle {} is missing {}; the PuLID identity stack is one \
             directory holding all five files (it IS the provider's face_dir)",
            root.display(),
            missing.join(", ")
        ));
    }
    let mut file_sha256 = Vec::with_capacity(PULID_IDENTITY_BUNDLE_FILES.len());
    let mut composite = {
        use sha2::Digest;
        sha2::Sha256::new()
    };
    for file in PULID_IDENTITY_BUNDLE_FILES {
        let sha256 = sha256_hex_of_file(&root.join(file))?;
        {
            use sha2::Digest;
            composite.update(format!("{file}:{sha256}\n").as_bytes());
        }
        file_sha256.push((file, sha256));
    }
    let composite_sha256 = {
        use sha2::Digest;
        format!("{:x}", composite.finalize())
    };
    Ok(PulidIdentityBundle {
        adapter: root.join(PULID_ADAPTER_FILE),
        eva: root.join(PULID_EVA_FILE),
        face_dir: root.clone(),
        root,
        file_sha256,
        composite_sha256,
    })
}

/// Resolve the staged bundle from [`PULID_IDENTITY_BUNDLE_ENV`], canonicalized so the record's
/// fingerprint names a real path rather than whatever spelling the operator exported.
pub fn pulid_identity_bundle() -> Result<PulidIdentityBundle, String> {
    let root = std::fs::canonicalize(PathBuf::from(required_env(PULID_IDENTITY_BUNDLE_ENV)?))
        .map_err(|error| format!("canonicalize {PULID_IDENTITY_BUNDLE_ENV}: {error}"))?;
    pulid_identity_bundle_at(root)
}

/// The `(MLX re-host, Candle twin)` repository pairs the shipped catalog platform-splits (SW-7285),
/// read once from the builtin entries ([`sceneworks_core::model_artifacts::platform_tiers`]).
fn catalog_candle_twins() -> &'static std::collections::BTreeSet<(String, String)> {
    static TWINS: std::sync::OnceLock<std::collections::BTreeSet<(String, String)>> =
        std::sync::OnceLock::new();
    TWINS.get_or_init(|| {
        sceneworks_core::registry::builtin_model_specs()
            .filter_map(|spec| {
                let downloads = spec.product.fields.get("downloads")?;
                Some(
                    sceneworks_core::model_artifacts::platform_tiers::candle_twin_repo_pairs(
                        &json!({ "downloads": downloads }),
                    ),
                )
            })
            .flatten()
            .collect()
    })
}

/// Whether `repository` is the catalog-declared Candle-native twin of the MLX re-host
/// `mlx_repository` (SW-7285). Host-independent: callers decide whether this host binds it.
pub fn is_catalog_candle_twin(repository: &str, mlx_repository: &str) -> bool {
    catalog_candle_twins().contains(&(mlx_repository.to_owned(), repository.to_owned()))
}

/// The repository a capture of `tier` binds on THIS host where the family's MLX re-host is
/// `mlx_repository` (SW-7285): the catalog's Candle twin for a packed `q4`/`q8` tier on a
/// Windows/Linux host — the row the API installs there — else `mlx_repository` unchanged (macOS,
/// bf16, and every family without a twin). The ONE switch every Candle arm's snapshot validation
/// goes through, so a family gaining a twin needs no per-arm constant.
pub fn host_tier_repository(mlx_repository: &str, tier: &str) -> String {
    host_tier_repository_on(mlx_repository, tier, std::env::consts::OS)
}

/// [`host_tier_repository`] for an explicit host OS (testable on every host).
pub fn host_tier_repository_on(mlx_repository: &str, tier: &str, os: &str) -> String {
    let packed = sceneworks_core::model_artifacts::platform_tiers::PLATFORM_SPLIT_TIERS
        .contains(&tier.trim().to_ascii_lowercase().as_str());
    if !packed || os == "macos" {
        return mlx_repository.to_owned();
    }
    catalog_candle_twins()
        .iter()
        .find(|(mlx, _)| mlx == mlx_repository)
        .map_or_else(|| mlx_repository.to_owned(), |(_, candle)| candle.clone())
}

/// The repository whose snapshot a `tier` root must sit in, given that [`validate_artifact_identity`]
/// already accepted `repository` for `expected_repository` (SW-7285): `expected_repository` itself,
/// or — only for a packed tier on a non-macOS host — its catalog Candle twin, which is what the
/// measurement runner hands a Candle arm once the family ships one. A twin handed for a tier it does
/// not serve (bf16) is refused. An arm that must bind the twin EXCLUSIVELY (MiniMax-H3) passes
/// [`host_tier_repository`] as its expected repository instead.
fn twin_bound_repository(
    repository: &str,
    expected_repository: &str,
    tier: &str,
) -> Result<String, String> {
    if repository == expected_repository {
        return Ok(expected_repository.to_owned());
    }
    let host = host_tier_repository(expected_repository, tier);
    if repository != host {
        return Err(format!(
            "artifact repository for the {tier} tier on this host must be {expected_repository} or \
             its Candle twin {host}, not {repository}"
        ));
    }
    Ok(host)
}

/// Validate a calibration artifact's repository and revision. `repository` must be
/// `expected_repository` or — on a non-macOS host — the catalog-declared Candle twin of it
/// ([`is_catalog_candle_twin`]); which of the two a TIER binds is enforced by the snapshot-root
/// validators through [`host_tier_repository`].
pub fn validate_artifact_identity(
    repository: &str,
    revision: &str,
    expected_repository: &str,
) -> Result<(), String> {
    let host_twin =
        std::env::consts::OS != "macos" && is_catalog_candle_twin(repository, expected_repository);
    if repository != expected_repository && !host_twin {
        // The OFFENDING repository is named as well as the expected one: a sibling-member root
        // handed to the wrong arm is the failure this check exists for, and an operator (or a
        // test) cannot tell that refusal apart from any other without seeing what was passed.
        return Err(format!(
            "artifact repository must be the fixed {expected_repository} calibration artifact, \
             not {repository}"
        ));
    }
    validate_exact_revision(revision)
}

pub fn validate_huggingface_snapshot_root(
    canonical_root: &Path,
    repository: &str,
    revision: &str,
    variant: &str,
    expected_repository: &str,
) -> Result<(), String> {
    validate_snapshot_suffix(
        canonical_root,
        repository,
        revision,
        Some(variant),
        expected_repository,
    )
}

/// The variant-free twin of [`validate_huggingface_snapshot_root`]: the canonical root must be the
/// snapshot directory ITSELF, `.../models--<owner>--<name>/snapshots/<revision>`.
///
/// Added for `mlx:minimax_h3` (sc-18663), whose shared partitions live directly under an upstream
/// snapshot that has no tier sub-directory. Forcing that root through the variant validator would
/// mean inventing a variant component the publisher does not have, so the suffix that is actually
/// checked is the one the artifact actually carries.
pub fn validate_huggingface_revision_root(
    canonical_root: &Path,
    repository: &str,
    revision: &str,
    expected_repository: &str,
) -> Result<(), String> {
    validate_snapshot_suffix(
        canonical_root,
        repository,
        revision,
        None,
        expected_repository,
    )
}

/// Validate a canonical Hugging Face root with more than one repository-relative selector, such as
/// LTX-2.5's `<transformer-variant>/<numeric-tier>` layout.
pub fn validate_huggingface_snapshot_subpath(
    canonical_root: &Path,
    repository: &str,
    revision: &str,
    subpath: &[&str],
    expected_repository: &str,
) -> Result<(), String> {
    validate_artifact_identity(repository, revision, expected_repository)?;
    if subpath.is_empty()
        || subpath.iter().any(|component| {
            component.is_empty() || component.contains('/') || component.contains('\\')
        })
    {
        return Err("artifact snapshot subpath must contain plain non-empty components".to_owned());
    }
    // SW-7285: the tier is the subpath's last selector (`<transformer-variant>/<tier>`).
    let expected_repository = twin_bound_repository(
        repository,
        expected_repository,
        subpath.last().copied().unwrap_or_default(),
    )?;
    let repository_component = format!("models--{}", expected_repository.replace('/', "--"));
    let mut expected = vec![repository_component.as_str(), "snapshots", revision];
    expected.extend(subpath.iter().copied());
    let components = canonical_root
        .components()
        .filter_map(|component| component.as_os_str().to_str())
        .collect::<Vec<_>>();
    if !components.ends_with(&expected) {
        return Err(format!(
            "artifact root must end with /{repository_component}/snapshots/{revision}/{}",
            subpath.join("/")
        ));
    }
    Ok(())
}

fn validate_snapshot_suffix(
    canonical_root: &Path,
    repository: &str,
    revision: &str,
    variant: Option<&str>,
    expected_repository: &str,
) -> Result<(), String> {
    validate_artifact_identity(repository, revision, expected_repository)?;
    let expected_repository = match variant {
        Some(tier) => twin_bound_repository(repository, expected_repository, tier)?,
        None => expected_repository.to_owned(),
    };
    let repository_component = format!("models--{}", expected_repository.replace('/', "--"));
    let mut expected = vec![repository_component.as_str(), "snapshots", revision];
    expected.extend(variant);
    let components = canonical_root
        .components()
        .filter_map(|component| component.as_os_str().to_str())
        .collect::<Vec<_>>();
    if !components.ends_with(&expected) {
        let suffix = variant
            .map(|variant| format!("/{variant}"))
            .unwrap_or_default();
        return Err(format!(
            "artifact root must end with /{repository_component}/snapshots/{revision}{suffix}"
        ));
    }
    Ok(())
}

pub fn not_run_scenarios(blocker: &str) -> Value {
    Value::Array(
        [
            "exact_fit",
            "unknown_budget",
            "stale_evidence",
            "warm_repeat",
            "cancel",
            "error",
            "loadability",
            "overlay",
        ]
        .into_iter()
        .map(|name| json!({ "name": name, "result": "not_run", "reason": blocker }))
        .collect(),
    )
}

pub fn diagnostics(
    adapter: &str,
    execution: &str,
    blockers: impl IntoIterator<Item = String>,
    measurements: impl IntoIterator<Item = (&'static str, &'static str, u64)>,
) -> Value {
    json!({
        "adapter": adapter,
        "execution": execution,
        "blockers": blockers.into_iter().collect::<Vec<_>>(),
        "measurements": measurements
            .into_iter()
            .map(|(name, unit, value)| json!({ "name": name, "unit": unit, "value": value }))
            .collect::<Vec<_>>(),
    })
}

pub use sceneworks_core::time::utc_now as captured_at;

pub struct PlainGatedFragment<'a> {
    pub artifact: Value,
    pub sweep: Value,
    pub blocker: &'a str,
    pub quality: Value,
    pub negative_mutation: Value,
    pub loadability: Value,
    pub diagnostics: Value,
}

/// Build a gated fragment for a base-only provider path without ever leaving `overlay` as
/// `not_run`. Material overlay targets fail closed before a fragment is returned.
pub fn plain_gated_fragment(
    request: &Value,
    execution_path: &str,
    parts: PlainGatedFragment<'_>,
) -> Result<Value, String> {
    validate_plain_overlay_target(request, execution_path)?;
    let mut fragment = gated_fragment_body(parts);
    settle_plain_overlay_scenario(request, &mut fragment, execution_path)?;
    Ok(fragment)
}

/// The same gated fragment for a provider path that DID load and exercise a material overlay
/// (sc-22728: the Qwen edit Lightning distill is one built-in LoRA folded into the MMDiT at load).
/// The declared target is required to be exactly that overlay, so an overlay-free plan can never
/// pick up a `passed` overlay verdict, and a differently-overlaid one can never be recorded here.
/// `overlay_reason` states what actually participated in the measured renders.
pub fn overlay_gated_fragment(
    request: &Value,
    expected_overlay: &str,
    execution_path: &str,
    overlay_reason: &str,
    parts: PlainGatedFragment<'_>,
) -> Result<Value, String> {
    validate_exact_overlay_target(request, expected_overlay, execution_path)?;
    let mut fragment = gated_fragment_body(parts);
    let scenarios = fragment
        .get_mut("scenarios")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "provider fragment.scenarios must be an array".to_owned())?;
    let overlay_index = scenarios
        .iter()
        .position(|scenario| scenario.get("name").and_then(Value::as_str) == Some("overlay"))
        .ok_or_else(|| "provider fragment is missing the required overlay scenario".to_owned())?;
    scenarios[overlay_index] = json!({
        "name": "overlay",
        "result": "passed",
        "reason": overlay_reason,
    });
    Ok(fragment)
}

fn gated_fragment_body(parts: PlainGatedFragment<'_>) -> Value {
    json!({
        "status": "gated",
        "artifact": parts.artifact,
        "sweep": parts.sweep,
        "scenarios": not_run_scenarios(parts.blocker),
        "predictedPeakBytes": null,
        "observedMemory": null,
        "quality": parts.quality,
        "negativeMutation": parts.negative_mutation,
        "loadability": parts.loadability,
        "diagnostics": parts.diagnostics,
        "capturedAt": captured_at(),
    })
}

pub fn fail(message: impl AsRef<str>) -> ! {
    // The failure line FIRST, informational notes after it — which is how eighteen sc-22738 Mage
    // refusals came to be reported as a GPU-view coherence statistic rather than as the lifecycle
    // refusal that actually stopped them: a per-render note printed the moment the render returned
    // sat where the outcome belonged.
    //
    // The runner reads the OTHER end (`measure-memory-catalog.mjs#failureReason` quotes the last
    // non-banner line), so this ordering alone would have put the same tally back in every summary
    // row. `failureReason` therefore skips the `note:` prefix `flush_deferred_notes` writes below;
    // that prefix is the contract between the two, and renaming it here without teaching the
    // runner reinstates the defect (sc-22738).
    eprintln!("memory-strategy provider adapter: {}", message.as_ref());
    flush_deferred_notes();
    std::process::exit(1);
}

/// Informational, non-failing render notes, held until the process is done (sc-22738).
///
/// See [`fail`] for why they are not printed where they are produced. Notes are flushed by [`fail`]
/// and by [`flush_deferred_notes`], which the adapter binaries call on the success path.
static DEFERRED_NOTES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Record one informational note for emission after the process's outcome is known.
pub fn defer_note(note: impl Into<String>) {
    if let Ok(mut notes) = DEFERRED_NOTES.lock() {
        notes.push(note.into());
    }
}

/// Emit every deferred note, prefixed so it reads as informational, and clear the buffer.
pub fn flush_deferred_notes() {
    let notes = match DEFERRED_NOTES.lock() {
        Ok(mut notes) => std::mem::take(&mut *notes),
        Err(_) => Vec::new(),
    };
    for note in notes {
        eprintln!("memory-strategy provider adapter: note: {note}");
    }
}

/// The allocator counters an MLX phase window is opened against, abstracted so the ORDER in which
/// the window opens can be proven on a host with no Apple hardware (sc-22667, epic 22657 D3).
///
/// The production implementation is the `mlx_rs::memory` free functions; the tests drive a fake.
pub trait ResidencyCounters {
    /// Release the allocator's retained free buffers (`mlx_rs::memory::clear_cache`).
    fn clear_cache(&mut self);
    /// Restart the active high-water mark (`mlx_rs::memory::reset_peak_memory`).
    fn reset_peak(&mut self);
    /// Bytes held by live arrays right now (`get_active_memory`).
    fn active(&self) -> u64;
    /// Bytes the allocator retains for reuse right now (`get_cache_memory`).
    fn cache(&self) -> u64;
    /// The active high-water mark since the last reset (`get_peak_memory`).
    fn peak(&self) -> u64;
}

/// What the counters read the instant a resident phase window opened: the resident set the window's
/// every phase peak will then include, and the two readings the record carries beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentWindowOpening {
    /// Live bytes after the resident set was materialized and the cache released — the weights, and
    /// nothing else. Recorded as `preRungActiveAfterClear`.
    pub resident_active: u64,
    /// Retained cache after the release, expected ~0. Recorded as `preRungCacheAfterClear`.
    pub resident_cache: u64,
    /// The high-water mark immediately after the reset, before the first allocation of the window.
    /// Recorded as `peakAfterReset`.
    pub peak_after_reset: u64,
}

/// Open a phase window whose peaks INCLUDE the model's resident set, the way the candle adapter's
/// device deltas do (weights on device before the window, every phase measured above the idle
/// baseline).
///
/// ROOT CAUSE THIS EXISTS FOR (sc-22667 D3). The MLX providers with request-scoped residency
/// (Z-Image, Qwen-Image, FLUX.2) materialize each component the first time a request reaches its
/// phase, even under `LoadShape::EagerMaterialization` — "eager" names retention across requests,
/// not materialization at load. A window opened on a freshly loaded generator therefore measured a
/// COLD first request: the conditioning phase saw only the text encoder it was materializing
/// (packaged z_image_turbo q4 MLX record: `preRungActiveAfterClear` 0, conditioning active peak
/// 2.27 GB against a 5.83 GB post-request resident set), the denoise phase saw the text encoder plus
/// the transformer it was materializing, and only the decode phase saw the whole set. Every packaged
/// MLX image anchor reported a conditioning level below the resident set its eager regime claims,
/// so the core derivation law (`sceneworks-core::memory_anchor`) refused to decompose any of them —
/// a residue below zero is not a working set — and the MLX lane priced nothing from its anchors.
///
/// The fix is an ORDER: `materialize_resident_set` runs FIRST (one unmeasured request on the same
/// loaded generator, which materializes and retains every component), THEN the cache is released,
/// THEN the peak is reset and the window opens. Every phase peak of the measured request then sits
/// above the same resident set, which is the quantity the law subtracts. The opening refuses a
/// resident set the active counter did not see at all (zero live bytes after materialization): that
/// is the exact false reading this fix removes, and recording it again would re-create the defect
/// under a new capture date.
pub fn open_resident_phase_window<C: ResidencyCounters>(
    counters: &mut C,
    materialize_resident_set: impl FnOnce() -> Result<(), String>,
) -> Result<ResidentWindowOpening, String> {
    materialize_resident_set()?;
    counters.clear_cache();
    counters.reset_peak();
    let opening = ResidentWindowOpening {
        resident_active: counters.active(),
        resident_cache: counters.cache(),
        peak_after_reset: counters.peak(),
    };
    if opening.resident_active == 0 {
        return Err(
            "the MLX active counter reports zero live bytes after the resident set was \
             materialized; a phase window opened here would measure activations without their \
             weights, which the anchor derivation law cannot decompose"
                .to_owned(),
        );
    }
    Ok(opening)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A counter fake that logs every call, so a test can assert the ORDER the window opens in,
    /// and whose shared state the materializing closure raises the way a first request does.
    #[derive(Default)]
    struct FakeState {
        log: Vec<&'static str>,
        active: u64,
        cache: u64,
        peak: u64,
    }

    #[derive(Clone, Default)]
    struct FakeCounters(std::rc::Rc<std::cell::RefCell<FakeState>>);

    impl ResidencyCounters for FakeCounters {
        fn clear_cache(&mut self) {
            let mut state = self.0.borrow_mut();
            state.log.push("clear_cache");
            state.cache = 0;
        }
        fn reset_peak(&mut self) {
            let mut state = self.0.borrow_mut();
            state.log.push("reset_peak");
            // MLX's reset zeroes the mark; the next allocation raises it to at least `active`.
            state.peak = 0;
        }
        fn active(&self) -> u64 {
            self.0.borrow().active
        }
        fn cache(&self) -> u64 {
            self.0.borrow().cache
        }
        fn peak(&self) -> u64 {
            self.0.borrow().peak
        }
    }

    #[test]
    fn a_resident_phase_window_materializes_the_weights_before_it_rebaselines() {
        let mut counters = FakeCounters::default();
        let shared = counters.clone();
        // The materializing request is what a loaded request-scoped generator does on its first
        // render: the resident set appears in `active`, and the request leaves cache behind.
        let opening = open_resident_phase_window(&mut counters, || {
            let mut state = shared.0.borrow_mut();
            state.log.push("materialize");
            state.active = 5_833_351_792;
            state.cache = 4_846_009_704;
            state.peak = 9_910_632_828;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            counters.0.borrow().log,
            ["materialize", "clear_cache", "reset_peak"],
            "the rebaseline must follow the materialization, never precede it"
        );
        assert_eq!(
            opening,
            ResidentWindowOpening {
                resident_active: 5_833_351_792,
                resident_cache: 0,
                peak_after_reset: 0,
            }
        );
    }

    #[test]
    fn a_resident_phase_window_refuses_a_resident_set_the_counters_did_not_see() {
        let mut counters = FakeCounters::default();
        let error = open_resident_phase_window(&mut counters, || Ok(())).unwrap_err();
        assert!(error.contains("zero live bytes"), "{error}");
        assert_eq!(counters.0.borrow().log, ["clear_cache", "reset_peak"]);
    }

    #[test]
    fn a_resident_phase_window_does_not_rebaseline_when_materialization_fails() {
        let mut counters = FakeCounters::default();
        let error = open_resident_phase_window(&mut counters, || Err("render failed".to_owned()))
            .unwrap_err();
        assert_eq!(error, "render failed");
        assert!(
            counters.0.borrow().log.is_empty(),
            "no counter was touched: {:?}",
            counters.0.borrow().log
        );
    }

    fn ltx25_request() -> Value {
        json!({
            "planned": {
                "target": {
                    "provider": "ltx_2_5_distilled",
                    "modelId": "ltx_2_5",
                    "tier": "q4",
                    "mode": "text_to_video",
                    "overlay": "none",
                    "transformerVariant": "distilled",
                    "decoder": "conv",
                    "geometry": { "width": 768, "height": 512, "batch": 1, "frames": 145 }
                },
                "fixture": "ltx-2-5-candle-q4-768x512-f145-fps24-seed18755"
            }
        })
    }

    #[test]
    fn ltx25_candle_target_binds_every_planned_axis() {
        let target = ltx25_candle_target(&ltx25_request()).unwrap();
        assert_eq!(target.tier, "q4");
        assert_eq!(
            target.transformer_variant,
            Ltx25TransformerVariant::Distilled
        );
        assert_eq!(target.decoder, Ltx25Decoder::Conv);
        assert_eq!(
            (target.width, target.height, target.frames),
            (768, 512, 145)
        );
        assert_eq!((target.fps, target.seed), (24, 18_755));

        let mut dev = ltx25_request();
        dev["planned"]["target"]["tier"] = json!("bf16");
        dev["planned"]["target"]["transformerVariant"] = json!("dev");
        dev["planned"]["target"]["decoder"] = json!("diffvae");
        dev["planned"]["target"]["geometry"] =
            json!({ "width": 512, "height": 512, "batch": 1, "frames": 17 });
        dev["planned"]["fixture"] = json!("ltx-2-5-candle-bf16-512x512-f17-fps25-seed18777");
        let target = ltx25_candle_target(&dev).unwrap();
        assert_eq!(target.tier, "bf16");
        assert_eq!(target.transformer_variant, Ltx25TransformerVariant::Dev);
        assert_eq!(target.decoder, Ltx25Decoder::DiffVae);
        assert_eq!((target.width, target.height, target.frames), (512, 512, 17));
    }

    #[test]
    fn ltx25_candle_admits_q8_as_a_first_class_tier_and_still_fails_closed_off_ladder() {
        let mut request = ltx25_request();
        request["planned"]["target"]["tier"] = json!("q8");
        request["planned"]["fixture"] = json!("ltx-2-5-candle-q8-768x512-f145-fps24-seed18755");
        let target = ltx25_candle_target(&request).unwrap();
        assert_eq!(target.tier, "q8");
        assert_eq!(
            target.transformer_variant,
            Ltx25TransformerVariant::Distilled
        );

        // The ladder is still exactly q4/q8/bf16 — a non-published tier stays fail-closed.
        let mut off_ladder = ltx25_request();
        off_ladder["planned"]["target"]["tier"] = json!("q6");
        off_ladder["planned"]["fixture"] = json!("ltx-2-5-candle-q6-768x512-f145-fps24-seed18755");
        assert!(ltx25_candle_target(&off_ladder)
            .unwrap_err()
            .contains("unsupported LTX-2.5 Candle numeric tier"));
    }

    #[test]
    fn ltx25_dev_recipe_requires_the_official_lora_and_eager_load_shape() {
        assert!(!Ltx25TransformerVariant::Distilled.requires_official_refinement_lora());
        assert!(Ltx25TransformerVariant::Dev.requires_official_refinement_lora());
        assert!(Ltx25TransformerVariant::Distilled
            .validate_load_shape(LOAD_SHAPE_DEFERRED)
            .is_ok());
        assert!(Ltx25TransformerVariant::Dev
            .validate_load_shape(LOAD_SHAPE_EAGER)
            .is_ok());
        let error = Ltx25TransformerVariant::Dev
            .validate_load_shape(LOAD_SHAPE_DEFERRED)
            .unwrap_err();
        assert!(error.contains("official stage-two refinement LoRA"));
        assert!(error.contains("eager_materialization"));
    }

    #[test]
    fn ltx25_candle_target_fails_closed_on_identity_and_geometry_drift() {
        for (pointer, replacement, expected) in [
            ("/planned/target/provider", json!("ltx_2_5"), "provider"),
            (
                "/planned/target/modelId",
                json!("ltx_2_5_distilled"),
                "modelId",
            ),
            ("/planned/target/mode", json!("image_to_video"), "mode"),
            ("/planned/target/overlay", json!("lora"), "overlay"),
            (
                "/planned/target/transformerVariant",
                json!("turbo"),
                "transformerVariant",
            ),
            ("/planned/target/decoder", json!("auto"), "decoder"),
            ("/planned/target/geometry/batch", json!(2), "batch"),
            (
                "/planned/target/geometry/width",
                json!(770),
                "divisible by 64",
            ),
            ("/planned/target/geometry/frames", json!(144), "1 + 8k"),
        ] {
            let mut request = ltx25_request();
            *request.pointer_mut(pointer).unwrap() = replacement;
            let error = ltx25_candle_target(&request).unwrap_err();
            assert!(error.contains(expected), "{pointer}: {error}");
        }
        let mut mismatched_fixture = ltx25_request();
        mismatched_fixture["planned"]["target"]["tier"] = json!("bf16");
        assert!(ltx25_candle_target(&mismatched_fixture)
            .unwrap_err()
            .contains("must start with"));
    }

    #[test]
    fn ltx25_nested_snapshot_root_binds_variant_and_tier() {
        let revision = LTX_2_5_REVISION;
        let root = Path::new("/cache/models--SceneWorks--ltx-2.5-mlx/snapshots")
            .join(revision)
            .join("dev")
            .join("q8");
        validate_huggingface_snapshot_subpath(
            &root,
            LTX_2_5_REPOSITORY,
            revision,
            &["dev", "q8"],
            LTX_2_5_REPOSITORY,
        )
        .unwrap();
        assert!(validate_huggingface_snapshot_subpath(
            &root,
            LTX_2_5_REPOSITORY,
            revision,
            &["distilled", "q8"],
            LTX_2_5_REPOSITORY,
        )
        .is_err());
        assert!(validate_huggingface_snapshot_subpath(
            &root,
            LTX_2_5_REPOSITORY,
            revision,
            &["dev/q8"],
            LTX_2_5_REPOSITORY,
        )
        .is_err());
    }

    /// PR #3542 review: each approved LTX-2.5 repository binds ITS OWN immutable pin — the MLX
    /// bundle at `081658ce…` at any tier, the Candle twin at its catalog revision at q4/q8 only and
    /// only where this host installs it.
    #[test]
    fn ltx25_identity_binds_each_repository_to_its_own_pin() {
        const TWIN: &str = "SceneWorks/ltx-2.5-candle";
        const TWIN_REVISION: &str = "7ff1e7230bb555f37c55cd55a343e51289e3897e";
        let check = |repository: &str, revision: &str, tier: &str, os: &str| {
            validate_pinned_tier_identity_on(
                "LTX-2.5",
                "ltx_2_5",
                repository,
                revision,
                tier,
                LTX_2_5_REPOSITORY,
                LTX_2_5_REVISION,
                os,
            )
        };
        for os in ["windows", "linux"] {
            for tier in ["q4", "q8"] {
                check(TWIN, TWIN_REVISION, tier, os).unwrap();
                let error = check(TWIN, LTX_2_5_REVISION, tier, os).unwrap_err();
                assert!(error.contains(TWIN_REVISION), "{error}");
                let error = check(LTX_2_5_REPOSITORY, TWIN_REVISION, tier, os).unwrap_err();
                assert!(error.contains(LTX_2_5_REVISION), "{error}");
            }
            // The twin serves no bf16 tier.
            assert!(check(TWIN, TWIN_REVISION, "bf16", os).is_err());
        }
        for os in ["macos", "windows", "linux"] {
            for tier in ["q4", "q8", "bf16"] {
                check(LTX_2_5_REPOSITORY, LTX_2_5_REVISION, tier, os).unwrap();
            }
        }
        // macOS installs the MLX rows: the twin is refused there at every tier.
        for tier in ["q4", "q8", "bf16"] {
            assert!(check(TWIN, TWIN_REVISION, tier, "macos").is_err());
        }
        assert!(check("SceneWorks/ltx-2.3-candle", TWIN_REVISION, "q4", "linux").is_err());
        assert!(check(TWIN, "main", "q4", "linux").is_err());
    }

    #[test]
    fn ltx25_identity_requires_the_exact_public_revision_and_inventory_digest() {
        validate_ltx25_artifact_identity(LTX_2_5_REPOSITORY, LTX_2_5_REVISION, "q4").unwrap();
        let error = validate_ltx25_artifact_identity(LTX_2_5_REPOSITORY, &"a".repeat(40), "q4")
            .unwrap_err();
        assert!(error.contains(LTX_2_5_REVISION));
        validate_lowercase_sha256(&"b".repeat(64), "inventory").unwrap();
        for invalid in ["b".repeat(63), "B".repeat(64), "g".repeat(64)] {
            assert!(validate_lowercase_sha256(&invalid, "inventory").is_err());
        }
    }

    #[test]
    fn cumulative_peak_is_not_reconstructed_from_phase_maxima() {
        assert_eq!(
            validated_cumulative_peak(900, [500, 600, 700]).unwrap(),
            900
        );
        assert!(validated_cumulative_peak(699, [500, 600, 700]).is_err());
        assert!(validated_cumulative_peak(0, [0, 0, 0]).is_err());
    }

    #[test]
    fn ltx25_output_frames_require_exact_geometry_and_rgb_payloads() {
        let rgb = 768 * 512 * 3;
        validate_ltx25_rgb_frames(2, 768, 512, &[(768, 512, rgb), (768, 512, rgb)]).unwrap();
        assert!(validate_ltx25_rgb_frames(1, 768, 512, &[]).is_err());
        assert!(validate_ltx25_rgb_frames(2, 768, 512, &[(768, 512, rgb)]).is_err());
        assert!(validate_ltx25_rgb_frames(1, 768, 512, &[(512, 768, rgb)]).is_err());
        assert!(validate_ltx25_rgb_frames(1, 768, 512, &[(768, 512, 0)]).is_err());
        assert!(validate_ltx25_rgb_frames(1, 768, 512, &[(768, 512, rgb - 1)]).is_err());
    }

    #[test]
    fn unix_epoch_formats_as_rfc3339() {
        assert_eq!(
            sceneworks_core::time::format_unix_seconds(0),
            "1970-01-01T00:00:00Z"
        );
        assert_eq!(
            sceneworks_core::time::format_unix_seconds(20_662 * 86_400),
            "2026-07-28T00:00:00Z"
        );
        assert!(captured_at().ends_with('Z'));
    }

    #[test]
    fn parameter_rejects_missing_or_non_integer_values() {
        let request = json!({
            "planned": { "strategy": { "parameters": { "decodeTileEdge": 512 } } }
        });
        assert_eq!(parameter(&request, "decodeTileEdge").unwrap(), 512);
        assert!(parameter(&request, "decodeOverlap").is_err());
    }

    #[test]
    fn plain_adapter_settles_a_none_overlay_truthfully() {
        let request = json!({ "planned": { "target": { "overlay": "none" } } });
        let mut fragment = json!({
            "scenarios": [
                { "name": "loadability", "result": "passed" },
                { "name": "overlay", "result": "not_run", "reason": "unsettled" }
            ]
        });

        settle_plain_overlay_scenario(&request, &mut fragment, "the Qwen VAE-only path").unwrap();

        assert_eq!(fragment["scenarios"][1]["result"], "not_applicable");
        let reason = fragment["scenarios"][1]["reason"].as_str().unwrap();
        assert!(reason.contains("target declares overlay \"none\""));
        assert!(reason.contains("Qwen VAE-only path"));
    }

    #[test]
    fn plain_adapter_fails_closed_for_every_material_overlay() {
        for overlay in ["lora", "identity", "control", "control:1"] {
            let request = json!({ "planned": { "target": { "overlay": overlay } } });
            let mut fragment = json!({
                "scenarios": [
                    { "name": "overlay", "result": "not_run", "reason": "unsettled" }
                ]
            });
            let before = fragment.clone();

            let error =
                settle_plain_overlay_scenario(&request, &mut fragment, "the Qwen VAE-only path")
                    .unwrap_err();

            assert!(error.contains(overlay));
            assert!(error.contains("refusing"));
            assert_eq!(fragment, before, "a refusal must not become false coverage");
        }
    }

    /// sc-22728: the overlay-carrying gated fragment records `passed` for exactly the overlay the
    /// target declares and refuses every other declaration — including `"none"`, so a plan with no
    /// overlay can never collect a `passed` overlay verdict from a path that loaded one.
    #[test]
    fn an_overlay_gated_fragment_settles_only_the_overlay_its_target_declares() {
        let parts = || PlainGatedFragment {
            artifact: json!({}),
            sweep: json!({}),
            blocker: "gated",
            quality: json!({ "result": "not_run" }),
            negative_mutation: Value::Null,
            loadability: json!({ "result": "passed" }),
            diagnostics: json!({}),
        };
        let request = json!({ "planned": { "target": { "overlay": "lora" } } });
        let fragment = overlay_gated_fragment(
            &request,
            "lora",
            "the edit path",
            "the distill ran",
            parts(),
        )
        .unwrap();
        let overlay = fragment["scenarios"]
            .as_array()
            .unwrap()
            .iter()
            .find(|scenario| scenario["name"] == "overlay")
            .unwrap()
            .clone();
        assert_eq!(overlay["result"], "passed");
        assert_eq!(overlay["reason"], "the distill ran");
        assert_eq!(fragment["status"], "gated");
        for declared in ["none", "identity", "control:1"] {
            let request = json!({ "planned": { "target": { "overlay": declared } } });
            let error = overlay_gated_fragment(
                &request,
                "lora",
                "the edit path",
                "the distill ran",
                parts(),
            )
            .unwrap_err();
            assert!(error.contains(declared), "{error}");
            assert!(error.contains("refusing"), "{error}");
        }
        // And the plain builder still refuses a material overlay, so the two are not interchangeable.
        assert!(plain_gated_fragment(
            &json!({ "planned": { "target": { "overlay": "lora" } } }),
            "the edit path",
            parts(),
        )
        .is_err());
    }

    #[test]
    fn fresh_reference_sweep_preserves_parameters_without_fabricating_empty_rungs() {
        let bounded = json!({
            "planned": {
                "strategy": {
                    "rung": "bounded_decode",
                    "parameters": { "decodeTileEdge": 512, "decodeOverlap": 64 }
                }
            }
        });
        let bounded_sweep = reference_sweep(&bounded, "passed").unwrap();
        assert_eq!(
            bounded_sweep.pointer("/cases/0/parameters"),
            bounded.pointer("/planned/strategy/parameters")
        );
        assert_eq!(
            optional_parameter(&bounded, "decodeTileEdge").unwrap(),
            Some(512)
        );
        assert_eq!(
            optional_parameter(&bounded, "attentionChunkSize").unwrap(),
            None
        );

        let resident = json!({
            "planned": { "strategy": { "rung": "resident", "parameters": {} } }
        });
        let resident_sweep = reference_sweep(&resident, "passed").unwrap();
        assert_eq!(resident_sweep.pointer("/axes"), Some(&json!([])));
        assert_eq!(
            resident_sweep.pointer("/cases/0/parameters"),
            Some(&json!({}))
        );
        assert_eq!(
            resident_sweep.pointer("/rangeVerified"),
            Some(&json!(false))
        );
    }

    #[test]
    fn candle_reference_progress_sequences_cover_all_five_rungs() {
        fn phases(boundaries: &[ReferenceBoundary]) -> Vec<ReferencePhase> {
            let mut phase = ReferencePhase::Conditioning;
            let mut visited = vec![phase];
            for &boundary in boundaries {
                if let Some(next) = next_reference_phase(phase, boundary) {
                    phase = next;
                    visited.push(phase);
                }
            }
            visited
        }

        let complete = vec![
            ReferencePhase::Conditioning,
            ReferencePhase::Denoise,
            ReferencePhase::Decode,
        ];
        assert_eq!(
            phases(&[
                ReferenceBoundary::FirstDenoiseStep,
                ReferenceBoundary::Decoding,
            ]),
            complete,
            "resident has no provider loading boundary"
        );
        assert_eq!(
            phases(&[ReferenceBoundary::RendererLoad, ReferenceBoundary::Decoding,]),
            complete,
            "staged residency exposes one Renderer boundary"
        );
        for rung in ["bounded_decode", "bounded_attention", "bounded_transformer"] {
            assert_eq!(
                phases(&[
                    ReferenceBoundary::RendererLoad,
                    ReferenceBoundary::RendererLoad,
                    ReferenceBoundary::Decoding,
                ]),
                complete,
                "{rung} uses the three-stage provider path"
            );
        }
    }

    #[test]
    fn exact_overlay_guard_rejects_every_other_record_identity() {
        for overlay in ["none", "lora", "identity", "control", "control:2"] {
            let request = json!({ "planned": { "target": { "overlay": overlay } } });
            let error = validate_exact_overlay_target(
                &request,
                "control:1",
                "the MLX Krea pose-control path",
            )
            .unwrap_err();
            assert!(error.contains(overlay));
            assert!(error.contains("control:1"));
            assert!(error.contains("refusing"));
        }
        let matching = json!({ "planned": { "target": { "overlay": "control:1" } } });
        assert!(validate_exact_overlay_target(
            &matching,
            "control:1",
            "the MLX Krea pose-control path"
        )
        .is_ok());
    }

    #[test]
    fn plain_gated_fragment_cannot_leave_overlay_not_run() {
        let request = json!({ "planned": { "target": { "overlay": "none" } } });
        let fragment = plain_gated_fragment(
            &request,
            "the Qwen VAE-only path",
            PlainGatedFragment {
                artifact: json!({}),
                sweep: json!({}),
                blocker: "another incomplete scenario",
                quality: Value::Null,
                negative_mutation: Value::Null,
                loadability: Value::Null,
                diagnostics: json!({}),
            },
        )
        .unwrap();
        let overlay = fragment["scenarios"]
            .as_array()
            .unwrap()
            .iter()
            .find(|scenario| scenario["name"] == "overlay")
            .unwrap();
        assert_eq!(overlay["result"], "not_applicable");
        assert_ne!(overlay["result"], "not_run");
    }

    /// A runtime-complete quality block carrying every metric the harness reads.
    fn runtime_complete_quality() -> Value {
        json!({
            "contract": "identical inputs",
            "identicalInputs": true,
            "result": "passed",
            "maximumError": 0.01,
            "meanError": 0.001,
            "rootMeanSquareError": 0.002,
            "maximumErrorThreshold": 3e-2,
            "meanErrorThreshold": 3e-3,
            "rootMeanSquareErrorThreshold": 3e-2,
        })
    }

    fn record(status: &str, quality: Value) -> Value {
        json!({ "status": status, "quality": quality })
    }

    #[test]
    fn a_complete_quality_block_is_filed() {
        validate_quality_metrics(&record("runtime_complete", runtime_complete_quality())).unwrap();
    }

    /// sc-22738's defect exactly: the arm emitted no `rootMeanSquareError`, the fragment serialized
    /// happily, and three SD3.5 anchors were refused at the harness AFTER a successful render.
    #[test]
    fn a_runtime_complete_record_missing_the_rms_metric_is_refused() {
        let mut quality = runtime_complete_quality();
        quality
            .as_object_mut()
            .unwrap()
            .remove("rootMeanSquareError");
        let error = validate_quality_metrics(&record("runtime_complete", quality)).unwrap_err();
        assert!(error.contains("quality.rootMeanSquareError"), "{error}");
        assert!(error.contains("runtime_complete"), "{error}");
    }

    #[test]
    fn a_runtime_complete_record_missing_the_rms_threshold_is_refused() {
        let mut quality = runtime_complete_quality();
        quality
            .as_object_mut()
            .unwrap()
            .remove("rootMeanSquareErrorThreshold");
        let error = validate_quality_metrics(&record("runtime_complete", quality)).unwrap_err();
        assert!(
            error.contains("quality.rootMeanSquareErrorThreshold"),
            "{error}"
        );
    }

    /// `json!` cannot represent NaN or an infinity, so an invalid comparison reaches the record as
    /// `null` rather than as a serialization failure. That null is what has to be refused.
    #[test]
    fn a_non_finite_metric_is_refused_as_the_null_it_serializes_to() {
        for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut quality = runtime_complete_quality();
            quality["rootMeanSquareError"] = json!(non_finite);
            assert_eq!(
                quality["rootMeanSquareError"],
                Value::Null,
                "a non-finite f64 must serialize to null, which is what the guard sees"
            );
            let error = validate_quality_metrics(&record("runtime_complete", quality)).unwrap_err();
            assert!(error.contains("nonnegative finite number"), "{error}");
        }
    }

    #[test]
    fn a_negative_metric_is_refused() {
        let mut quality = runtime_complete_quality();
        quality["meanError"] = json!(-1e-9);
        let error = validate_quality_metrics(&record("runtime_complete", quality)).unwrap_err();
        assert!(error.contains("quality.meanError"), "{error}");
    }

    /// `validateComplete` reads four metrics and never the RMS pair, so requiring it of a
    /// `complete` record would refuse records the harness accepts today.
    #[test]
    fn a_complete_record_may_omit_the_rms_pair() {
        let mut quality = runtime_complete_quality();
        let object = quality.as_object_mut().unwrap();
        object.remove("rootMeanSquareError");
        object.remove("rootMeanSquareErrorThreshold");
        validate_quality_metrics(&record("complete", quality.clone())).unwrap();
        let mut missing_mean = quality;
        missing_mean.as_object_mut().unwrap().remove("meanError");
        let error = validate_quality_metrics(&record("complete", missing_mean)).unwrap_err();
        assert!(error.contains("quality.meanError"), "{error}");
    }

    /// A gated record's quality block carries no scalar metrics at all.
    #[test]
    fn a_gated_record_carries_no_required_metrics() {
        validate_quality_metrics(&record("gated", json!({ "result": "not_run" }))).unwrap();
    }

    /// A probe response has no quality block; the guard must not invent one.
    #[test]
    fn a_response_without_a_quality_block_is_filed() {
        validate_quality_metrics(&json!({ "backends": ["mlx"] })).unwrap();
    }

    #[test]
    fn identical_output_comparison_is_unmodified_without_a_negative_bias() {
        let left = [0.25_f32, -0.5, 1.0];
        let right = [0.25_f32, -0.49, 0.98];
        let (maximum, mean) = max_mean_abs(&left, &right, None).unwrap();
        assert!((maximum - 0.02).abs() < 1e-6);
        assert!((mean - 0.01).abs() < 1e-6);
    }

    #[test]
    fn deterministic_output_bias_forces_a_measured_parity_breach() {
        let left = [0.25_f32, -0.5, 1.0];
        let right = [0.25_f32, -0.49, 0.98];
        let (maximum, mean) = max_mean_abs(&left, &right, Some(0.05)).unwrap();
        assert!(maximum > 0.03);
        assert!(mean > 0.003);
        assert!((maximum - 0.07).abs() < 1e-6);
        assert!((mean - 0.06).abs() < 1e-6);
    }

    #[test]
    fn comparison_rejects_non_finite_samples() {
        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(max_mean_abs(&[non_finite], &[0.0], None)
                .unwrap_err()
                .contains("non-finite sample"));
            assert!(max_mean_abs(&[0.0], &[non_finite], Some(0.05))
                .unwrap_err()
                .contains("non-finite sample"));
        }
    }

    #[test]
    fn comparison_rejects_a_non_finite_computed_accumulator() {
        let error = max_mean_abs(&[0.0, 0.0], &[0.0, 0.0], Some(f64::MAX)).unwrap_err();
        assert!(error.contains("mean accumulator became non-finite"));
    }

    #[test]
    fn comparison_shapes_must_match_exactly_before_flattening() {
        assert!(validate_comparison_shapes(&[1, 4, 4, 3], &[1, 4, 4, 3]).is_ok());
        let error = validate_comparison_shapes(&[1, 4, 4, 3], &[1, 8, 2, 3]).unwrap_err();
        assert!(error.contains("shape mismatch"));
    }

    #[test]
    fn comparison_bias_is_required_only_for_expected_failures() {
        let positive = json!({ "decodeTileEdge": 256, "decodeOverlap": 32 })
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(comparison_output_bias(&positive, false).unwrap(), None);
        assert!(comparison_output_bias(&positive, true).is_err());

        let negative = json!({
            "decodeTileEdge": 256,
            "decodeOverlap": 32,
            "comparisonOutputBias": 0.05
        })
        .as_object()
        .unwrap()
        .clone();
        assert_eq!(comparison_output_bias(&negative, true).unwrap(), Some(0.05));
        assert!(comparison_output_bias(&negative, false).is_err());
    }

    #[test]
    fn still_geometry_guard_refuses_every_non_still_axis_and_reproduces_the_pinned_wording() {
        let still = json!({
            "planned": { "target": { "geometry": { "width": 768, "height": 768, "batch": 1, "frames": 1 } } }
        });
        assert!(validate_still_geometry(&still, "MLX Krea base calibration").is_ok());

        for (axis, value) in [
            ("frames", 2_u64),
            ("batch", 2),
            ("frames", 97),
            ("batch", 0),
        ] {
            let mut request = still.clone();
            request["planned"]["target"]["geometry"][axis] = json!(value);
            let error = validate_still_geometry(&request, "MLX SDXL base calibration")
                .expect_err("an image arm must refuse a non-still geometry");
            assert_eq!(
                error,
                format!("MLX SDXL base calibration requires geometry.{axis} == 1, got {value}")
            );
        }

        // A missing or non-integer axis fails closed rather than defaulting to the still value.
        for axis in ["frames", "batch"] {
            let mut request = still.clone();
            request["planned"]["target"]["geometry"][axis] = json!("1");
            assert!(
                validate_still_geometry(&request, "MLX Qwen base calibration")
                    .unwrap_err()
                    .contains(&format!(
                        "planned.target.geometry.{axis} must be an integer"
                    ))
            );
        }
    }

    #[test]
    fn qwen_identity_rejects_wrong_repository_revision_and_root() {
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let root = Path::new(
            "/cache/models--SceneWorks--qwen-image-mlx/snapshots/0123456789abcdef0123456789abcdef01234567/bf16",
        );
        assert!(validate_huggingface_snapshot_root(
            root,
            QWEN_REPOSITORY,
            revision,
            "bf16",
            QWEN_REPOSITORY
        )
        .is_ok());
        assert!(validate_huggingface_snapshot_root(
            root,
            "Qwen/Qwen-Image",
            revision,
            "bf16",
            QWEN_REPOSITORY
        )
        .is_err());
        assert!(validate_huggingface_snapshot_root(
            root,
            QWEN_REPOSITORY,
            "0123456789ABCDEF0123456789abcdef01234567",
            "bf16",
            QWEN_REPOSITORY
        )
        .is_err());
        assert!(validate_huggingface_snapshot_root(
            root,
            QWEN_REPOSITORY,
            "0123456789abcdef0123456789abcdef0123456g",
            "bf16",
            QWEN_REPOSITORY
        )
        .is_err());
        assert!(validate_huggingface_snapshot_root(
            root,
            QWEN_REPOSITORY,
            "0123456789abcdef",
            "bf16",
            QWEN_REPOSITORY
        )
        .is_err());
        assert!(validate_huggingface_snapshot_root(
            Path::new(
                "/cache/models--SceneWorks--qwen-image-mlx/snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/bf16",
            ),
            QWEN_REPOSITORY,
            revision,
            "bf16",
            QWEN_REPOSITORY
        )
        .is_err());
    }

    #[test]
    fn krea_identity_rejects_wrong_repository_revision_and_root() {
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let root = Path::new(
            "/cache/models--SceneWorks--krea-2-turbo-mlx/snapshots/0123456789abcdef0123456789abcdef01234567/q4",
        );
        assert!(validate_huggingface_snapshot_root(
            root,
            KREA_REPOSITORY,
            revision,
            "q4",
            KREA_REPOSITORY
        )
        .is_ok());
        assert!(validate_huggingface_snapshot_root(
            root,
            "SceneWorks/krea-2-turbo-candle",
            revision,
            "q4",
            KREA_REPOSITORY
        )
        .is_err());
        assert!(validate_huggingface_snapshot_root(
            root,
            KREA_REPOSITORY,
            "0123456789abcdef0123456789abcdef0123456g",
            "q4",
            KREA_REPOSITORY
        )
        .is_err());
        assert!(validate_huggingface_snapshot_root(
            root,
            KREA_REPOSITORY,
            "0123456789ABCDEF0123456789abcdef01234567",
            "q4",
            KREA_REPOSITORY
        )
        .is_err());
        assert!(validate_huggingface_snapshot_root(
            root,
            KREA_REPOSITORY,
            "0123456789abcdef",
            "q4",
            KREA_REPOSITORY
        )
        .is_err());
        assert!(validate_huggingface_snapshot_root(
            Path::new(
                "/cache/models--SceneWorks--krea-2-turbo-mlx/snapshots/0123456789abcdef0123456789abcdef01234567/bf16",
            ),
            KREA_REPOSITORY,
            revision,
            "q4",
            KREA_REPOSITORY
        )
        .is_err());
    }

    #[test]
    fn sdxl_identity_rejects_wrong_repository_revision_and_root() {
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let root = Path::new(
            "/cache/models--SceneWorks--sdxl-base-mlx/snapshots/0123456789abcdef0123456789abcdef01234567/q8",
        );
        assert!(validate_huggingface_snapshot_root(
            root,
            SDXL_REPOSITORY,
            revision,
            "q8",
            SDXL_REPOSITORY
        )
        .is_ok());
        assert!(validate_huggingface_snapshot_root(
            root,
            "stabilityai/stable-diffusion-xl-base-1.0",
            revision,
            "q8",
            SDXL_REPOSITORY
        )
        .is_err());
        assert!(validate_huggingface_snapshot_root(
            Path::new(
                "/cache/models--SceneWorks--sdxl-base-mlx/snapshots/0123456789abcdef0123456789abcdef01234567/q4",
            ),
            SDXL_REPOSITORY,
            revision,
            "q8",
            SDXL_REPOSITORY
        )
        .is_err());
    }

    /// sc-22734. Each of the SIX SenseNova rehosts is its own artifact identity: a root under one
    /// member's repository can never satisfy another member's plan, and a wrong tier suffix can
    /// never satisfy this one. Six independently pinned rehosts behind two engine ids is exactly
    /// the shape where binding the ENGINE would let one member's peaks be recorded as another's.
    #[test]
    fn every_sensenova_member_identity_rejects_a_sibling_repository_and_a_wrong_tier() {
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let family = [
            SENSENOVA_U1_8B_REPOSITORY,
            SENSENOVA_U1_8B_INFOGRAPHIC_V2_REPOSITORY,
            SENSENOVA_U1_8B_INFOGRAPHIC_V3_REPOSITORY,
            SENSENOVA_U1_8B_FAST_REPOSITORY,
            SENSENOVA_U1_8B_INFOGRAPHIC_V2_FAST_REPOSITORY,
            SENSENOVA_U1_8B_INFOGRAPHIC_V3_FAST_REPOSITORY,
        ];
        let mut unique = family.to_vec();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(
            unique.len(),
            family.len(),
            "two SenseNova members share a rehost, so one member's anchor could bind the other's"
        );
        for repository in family {
            let root = PathBuf::from(format!(
                "/cache/models--{}/snapshots/{revision}/q8",
                repository.replace('/', "--")
            ));
            assert!(
                validate_huggingface_snapshot_root(&root, repository, revision, "q8", repository)
                    .is_ok(),
                "{repository}"
            );
            // The upstream ungated snapshot is not the tiered rehost the anchor measures.
            assert!(
                validate_huggingface_snapshot_root(
                    &root,
                    "sensenova/SenseNova-U1-8B-MoT",
                    revision,
                    "q8",
                    repository
                )
                .is_err(),
                "{repository}"
            );
            // A q8 root cannot satisfy a q4 plan.
            assert!(
                validate_huggingface_snapshot_root(&root, repository, revision, "q4", repository)
                    .is_err(),
                "{repository}"
            );
            // And no SIBLING member's root can satisfy this member's plan.
            for sibling in family.iter().filter(|other| **other != repository) {
                let sibling_root = PathBuf::from(format!(
                    "/cache/models--{}/snapshots/{revision}/q8",
                    sibling.replace('/', "--")
                ));
                assert!(
                    validate_huggingface_snapshot_root(
                        &sibling_root,
                        repository,
                        revision,
                        "q8",
                        repository
                    )
                    .is_err(),
                    "{sibling} must not satisfy a {repository} plan"
                );
            }
        }
    }

    /// The `mlx:minimax_h3` capture resolves TWO artifact triples, and the two are validated by
    /// DIFFERENT shapes: the rehost carries a tier sub-directory, the upstream snapshot does not.
    /// Each validator must refuse the other's root, or a capture could stage the shared partitions
    /// out of the tier tree (or the DiT out of the upstream tree) and still pass identity.
    #[test]
    fn minimax_identity_separates_the_tiered_rehost_from_the_upstream_snapshot() {
        let rehost_revision = "137ce668c55a20bc0935fd1cf2a3de8448abb7f4";
        let upstream_revision = "939557dc319dd91227e30195a763f272ba7f8765";
        let tier_root = Path::new(
            "/cache/models--SceneWorks--minimax-h3-mlx/snapshots/137ce668c55a20bc0935fd1cf2a3de8448abb7f4/q4",
        );
        let upstream_root = Path::new(
            "/cache/models--MiniMaxAI--MiniMax-H3/snapshots/939557dc319dd91227e30195a763f272ba7f8765",
        );

        assert!(validate_huggingface_snapshot_root(
            tier_root,
            MINIMAX_REPOSITORY,
            rehost_revision,
            "q4",
            MINIMAX_REPOSITORY
        )
        .is_ok());
        assert!(validate_huggingface_revision_root(
            upstream_root,
            MINIMAX_UPSTREAM_REPOSITORY,
            upstream_revision,
            MINIMAX_UPSTREAM_REPOSITORY
        )
        .is_ok());

        // The upstream snapshot is not a tier root, and the tier root is not a snapshot root.
        assert!(validate_huggingface_revision_root(
            tier_root,
            MINIMAX_REPOSITORY,
            rehost_revision,
            MINIMAX_REPOSITORY
        )
        .is_err());
        assert!(validate_huggingface_snapshot_root(
            upstream_root,
            MINIMAX_UPSTREAM_REPOSITORY,
            upstream_revision,
            "bf16",
            MINIMAX_UPSTREAM_REPOSITORY
        )
        .is_err());

        // Neither repository may stand in for the other, and the tier component is exact.
        assert!(validate_huggingface_revision_root(
            upstream_root,
            MINIMAX_REPOSITORY,
            upstream_revision,
            MINIMAX_REPOSITORY
        )
        .is_err());
        assert!(validate_huggingface_snapshot_root(
            tier_root,
            MINIMAX_REPOSITORY,
            rehost_revision,
            "q8",
            MINIMAX_REPOSITORY
        )
        .is_err());
        // A component-staging path is one level too deep for either validator.
        assert!(validate_huggingface_revision_root(
            &upstream_root.join("text_encoder"),
            MINIMAX_UPSTREAM_REPOSITORY,
            upstream_revision,
            MINIMAX_UPSTREAM_REPOSITORY
        )
        .is_err());
    }

    /// sc-22729: the InstantID bundle filenames are declared in TWO places — here, and privately
    /// in the worker's `image_jobs/instantid.rs`. The worker's constants are `pub(crate)`/private
    /// so they cannot be imported; this reads the worker source instead, so a rename there reds
    /// this crate rather than silently making an anchor bind a file the worker never stages.
    #[test]
    fn instantid_bundle_filenames_match_the_worker() {
        let worker = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../sceneworks-worker/src/image_jobs/instantid.rs");
        let source = std::fs::read_to_string(&worker)
            .unwrap_or_else(|error| panic!("read {}: {error}", worker.display()));
        for file in INSTANTID_IDENTITY_BUNDLE_FILES
            .iter()
            .chain([&INSTANTID_CONTROLNET_WEIGHT_FILE])
        {
            assert!(
                source.contains(&format!("\"{file}\"")),
                "{file} is not a literal in {}",
                worker.display()
            );
        }
        for env in [INSTANTID_IDENTITY_BUNDLE_ENV, INSTANTID_CONTROLNET_ENV] {
            assert!(
                source.contains(env),
                "{env} is not read by {}",
                worker.display()
            );
        }
        // The InstantID backbone IS the plain `realvisxl` rehost, so an anchor for either model
        // resolves the same tiered artifact family.
        assert!(source.contains(&format!("\"{REALVISXL_REPOSITORY}\"")));
    }

    /// sc-22729: the bundle refuses up front and names every missing file, so an operator staging
    /// the identity stack is told the whole gap once instead of one file per attempt.
    #[test]
    fn instantid_identity_bundle_names_every_missing_file() {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().to_path_buf();
        std::fs::create_dir_all(&root).unwrap();
        let error = instantid_identity_bundle_at(root.clone()).unwrap_err();
        for file in INSTANTID_IDENTITY_BUNDLE_FILES {
            assert!(error.contains(file), "{file} unnamed in {error}");
        }
        std::fs::write(root.join(INSTANTID_IP_ADAPTER_FILE), b"x").unwrap();
        let error = instantid_identity_bundle_at(root.clone()).unwrap_err();
        assert!(!error.contains(INSTANTID_IP_ADAPTER_FILE) || error.contains("expected"));
        for file in [INSTANTID_SCRFD_FILE, INSTANTID_ARCFACE_FILE] {
            std::fs::write(root.join(file), b"x").unwrap();
        }
        let bundle = instantid_identity_bundle_at(root.clone()).unwrap();
        assert_eq!(
            bundle.face_dir, root,
            "the bundle dir IS the face stack dir"
        );
        assert_eq!(bundle.ip_adapter, root.join(INSTANTID_IP_ADAPTER_FILE));
        assert_eq!(bundle.scrfd, root.join(INSTANTID_SCRFD_FILE));
        assert_eq!(bundle.arcface, root.join(INSTANTID_ARCFACE_FILE));
    }

    /// sc-22724: the edit reference is one interleaved RGB frame at the request geometry, and it
    /// is deterministic — two captures of the same anchor condition on the same bytes.
    #[test]
    fn synthetic_reference_is_one_rgb_frame_at_the_request_geometry() {
        let pixels = synthetic_reference_rgb(64, 48);
        assert_eq!(pixels.len(), 64 * 48 * 3);
        assert_eq!(pixels, synthetic_reference_rgb(64, 48));
        assert_ne!(
            pixels[..3],
            pixels[pixels.len() - 3..],
            "a gradient, not a flat field"
        );
        assert_eq!(synthetic_reference_rgb(1, 1).len(), 3);
        assert_eq!(
            synthetic_reference_rgb(0, 0).len(),
            3,
            "a degenerate geometry still yields one pixel"
        );
    }

    // ==== capture lane (sc-22738) ==============================================================

    fn plan_with_frames(frames: u64) -> Value {
        json!({
            "planned": {
                "target": { "geometry": { "width": 832, "height": 480, "batch": 1, "frames": frames } }
            }
        })
    }

    /// The lane is the plan's, derived exactly as `measure-memory-catalog.mjs` derives the budget
    /// lane: more than one frame is video. Mutation that fails this: deriving the lane from the
    /// provider id, or reading `frames >= 1` as video.
    #[test]
    fn the_capture_lane_is_the_plans_frame_count_and_nothing_else() {
        assert_eq!(
            capture_lane(&plan_with_frames(1)).unwrap(),
            CaptureLane::Image
        );
        assert_eq!(
            capture_lane(&plan_with_frames(2)).unwrap(),
            CaptureLane::Video
        );
        assert_eq!(
            capture_lane(&plan_with_frames(77)).unwrap(),
            CaptureLane::Video
        );
        assert!(capture_lane(&plan_with_frames(0)).is_err());
        assert!(capture_lane(&json!({ "planned": { "target": {} } })).is_err());
    }

    /// The decision itself: a video capture is ONE render, an image capture is three. Restoring the
    /// warm passes on the video lane (`VIDEO_WARM_PASSES = 2`) turns this red; so does touching
    /// the image lane's two.
    #[test]
    fn a_video_capture_is_one_render_and_an_image_capture_is_three() {
        assert_eq!(VIDEO_WARM_PASSES, 0);
        assert_eq!(IMAGE_WARM_PASSES, 2);
        let video = capture_policy(&plan_with_frames(49)).unwrap();
        let image = capture_policy(&plan_with_frames(1)).unwrap();
        assert_eq!(video.renders(), 1);
        assert_eq!(image.renders(), 3);
        assert_eq!(video.require_video("MLX Wan2.2/SCAIL-2").unwrap(), video);
        assert!(image
            .require_video("MLX Wan2.2/SCAIL-2")
            .unwrap_err()
            .contains("video arm"));
    }

    /// The driver issues exactly the lane's `generate` calls, in order: measured first, then the
    /// warm passes. A stub render counts them, so the number and order are asserted rather than
    /// inferred — one call for a video plan, three for an image plan.
    #[test]
    fn the_render_driver_issues_one_generate_for_video_and_three_for_image() {
        for (frames, expected) in [
            (49, vec![RenderRole::Measured]),
            (
                1,
                vec![
                    RenderRole::Measured,
                    RenderRole::Warm(1),
                    RenderRole::Warm(2),
                ],
            ),
        ] {
            let policy = capture_policy(&plan_with_frames(frames)).unwrap();
            let mut calls = Vec::new();
            let (measured, warm) = drive_renders::<_, String>(policy, |role| {
                calls.push(role);
                Ok(calls.len())
            })
            .unwrap();
            assert_eq!(calls, expected, "{frames} frame(s)");
            assert_eq!(measured, 1);
            assert_eq!(warm.len(), policy.warm_passes as usize);
            assert_eq!(calls.len() as u32, policy.renders());
        }
        // A failing measured render stops the capture before any warm pass is attempted.
        let image = capture_policy(&plan_with_frames(1)).unwrap();
        let mut calls = 0;
        let error = drive_renders::<(), _>(image, |_| {
            calls += 1;
            Err("render failed".to_owned())
        })
        .unwrap_err();
        assert_eq!((calls, error.as_str()), (1, "render failed"));
    }

    /// The receipt of a zero-warm-pass capture states what was not measured and writes no zero:
    /// `warm_repeat` is `not_run` with the lane's reason, `quality` is `not_run` with `warmPasses: 0`
    /// and the thresholds, and NO comparison figure or `identicalInputs` claim is present. An image
    /// policy may not file its quality this way — it measured one.
    #[test]
    fn a_single_render_receipt_declares_its_unrun_warm_passes_instead_of_writing_zeros() {
        let video = capture_policy(&plan_with_frames(25)).unwrap();
        let scenario = video.not_run_warm_repeat_scenario().unwrap();
        assert_eq!(scenario["name"], "warm_repeat");
        assert_eq!(scenario["result"], "not_run");
        assert_eq!(scenario["reason"], VIDEO_WARM_PASSES_NOT_RUN);
        assert!(VIDEO_WARM_PASSES_NOT_RUN.contains("8,709 s"));
        assert!(VIDEO_WARM_PASSES_NOT_RUN.contains("13,411 s"));
        assert!(VIDEO_WARM_PASSES_NOT_RUN.contains("16,200 s"));

        let quality = video
            .not_run_quality("identical inputs; cold versus warm", (0.05, 0.01, 0.02))
            .unwrap();
        assert_eq!(quality["result"], "not_run");
        assert_eq!(quality["warmPasses"], 0);
        assert_eq!(quality["maximumErrorThreshold"], 0.05);
        assert_eq!(quality["meanErrorThreshold"], 0.01);
        assert_eq!(quality["rootMeanSquareErrorThreshold"], 0.02);
        assert!(quality["contract"]
            .as_str()
            .unwrap()
            .starts_with("identical inputs; cold versus warm; NOT MEASURED:"));
        for absent in [
            "maximumError",
            "meanError",
            "rootMeanSquareError",
            "identicalInputs",
            "audio",
        ] {
            assert!(
                quality.get(absent).is_none(),
                "{absent} must not be written"
            );
        }
        // Files through the same response validator every adapter binary writes through.
        validate_quality_metrics(&json!({ "status": "runtime_complete", "quality": quality }))
            .unwrap();
        // A measured-quality runtime_complete record still needs every figure.
        assert!(validate_quality_metrics(&json!({
            "status": "runtime_complete",
            "quality": { "result": "passed", "maximumErrorThreshold": 0.05 }
        }))
        .is_err());

        let image = capture_policy(&plan_with_frames(1)).unwrap();
        assert!(image
            .not_run_quality("identical inputs", (0.05, 0.01, 0.02))
            .unwrap_err()
            .contains("runs 2 warm passes"));
        assert!(image.not_run_warm_repeat_scenario().is_err());
    }
}

#[cfg(test)]
mod platform_split_tier_tests {
    use super::*;

    /// SW-7285: a Candle arm binds the catalog's Candle twin for a packed tier off-Mac, the MLX
    /// re-host everywhere else, and an untwinned family's constant unchanged.
    #[test]
    fn host_tier_repository_follows_the_catalog_twin_rows() {
        // Every family the catalog platform-splits (MiniMax-H3, then the SW-7285 image/video
        // families) binds its `-candle` twin for q4/q8 off-Mac.
        let twinned = [
            (MINIMAX_REPOSITORY, MINIMAX_CANDLE_REPOSITORY),
            (QWEN_REPOSITORY, "SceneWorks/qwen-image-candle"),
            (
                QWEN_EDIT_REPOSITORY,
                "SceneWorks/qwen-image-edit-2511-candle",
            ),
            (FLUX2_REPOSITORY, "SceneWorks/flux2-dev-candle"),
            (
                FLUX2_KLEIN_KV_REPOSITORY,
                "SceneWorks/flux2-klein-9b-kv-candle",
            ),
            (KREA_REPOSITORY, "SceneWorks/krea-2-turbo-candle"),
            (KREA_RAW_REPOSITORY, "SceneWorks/krea-2-raw-candle"),
            (FLUX1_DEV_REPOSITORY, "SceneWorks/flux1-dev-candle"),
            (FLUX1_SCHNELL_REPOSITORY, "SceneWorks/flux1-schnell-candle"),
            (SD3_5_LARGE_REPOSITORY, "SceneWorks/sd3.5-large-candle"),
            (
                SD3_5_LARGE_TURBO_REPOSITORY,
                "SceneWorks/sd3.5-large-turbo-candle",
            ),
            (SD3_5_MEDIUM_REPOSITORY, "SceneWorks/sd3.5-medium-candle"),
            (SCAIL2_REPOSITORY, "SceneWorks/scail2-candle"),
            // Wave 2.
            (
                QWEN_IMAGE_2_1_REPOSITORY,
                "SceneWorks/qwen-image-2-1-candle",
            ),
            (
                QWEN_IMAGE_2_1_TURBO_REPOSITORY,
                "SceneWorks/qwen-image-2-1-turbo-candle",
            ),
            (LTX_REPOSITORY, "SceneWorks/ltx-2.3-candle"),
            (LTX25_REPOSITORY, "SceneWorks/ltx-2.5-candle"),
            (IDEOGRAM_REPOSITORY, "SceneWorks/ideogram-4-candle"),
            // Wan 2.2's GGML successors of its MLX-affine `-candle` re-hosts.
            (
                WAN22_TI2V_5B_MLX_REPOSITORY,
                WAN22_TI2V_5B_CANDLE_REPOSITORY,
            ),
            (
                WAN22_T2V_A14B_MLX_REPOSITORY,
                WAN22_T2V_A14B_CANDLE_REPOSITORY,
            ),
            (
                WAN22_I2V_A14B_MLX_REPOSITORY,
                WAN22_I2V_A14B_CANDLE_REPOSITORY,
            ),
            // Wave 3.
            (FLUX2_KLEIN_REPOSITORY, "SceneWorks/flux2-klein-9b-candle"),
            (CHROMA1_HD_REPOSITORY, "SceneWorks/chroma1-hd-candle"),
            (CHROMA1_BASE_REPOSITORY, "SceneWorks/chroma1-base-candle"),
            (CHROMA1_FLASH_REPOSITORY, "SceneWorks/chroma1-flash-candle"),
            (
                SENSENOVA_U1_8B_REPOSITORY,
                "SceneWorks/sensenova-u1-8b-candle",
            ),
            (
                SENSENOVA_U1_8B_FAST_REPOSITORY,
                "SceneWorks/sensenova-u1-8b-fast-candle",
            ),
            (
                SENSENOVA_U1_8B_INFOGRAPHIC_V2_REPOSITORY,
                "SceneWorks/sensenova-u1-8b-infographic-v2-candle",
            ),
            (
                SENSENOVA_U1_8B_INFOGRAPHIC_V2_FAST_REPOSITORY,
                "SceneWorks/sensenova-u1-8b-infographic-v2-fast-candle",
            ),
            (
                SENSENOVA_U1_8B_INFOGRAPHIC_V3_REPOSITORY,
                "SceneWorks/sensenova-u1-8b-infographic-v3-candle",
            ),
            (
                SENSENOVA_U1_8B_INFOGRAPHIC_V3_FAST_REPOSITORY,
                "SceneWorks/sensenova-u1-8b-infographic-v3-fast-candle",
            ),
        ];
        assert!(WAN22_TI2V_5B_CANDLE_REPOSITORY.ends_with("-candle-ggml"));
        for (mlx, candle) in twinned {
            assert!(is_catalog_candle_twin(candle, mlx), "{mlx}");
            for os in ["windows", "linux"] {
                for tier in ["q4", "q8"] {
                    assert_eq!(
                        host_tier_repository_on(mlx, tier, os),
                        candle,
                        "{mlx} {tier}"
                    );
                }
                assert_eq!(host_tier_repository_on(mlx, "bf16", os), mlx, "{mlx} bf16");
            }
            for tier in ["q4", "q8", "bf16"] {
                assert_eq!(host_tier_repository_on(mlx, tier, "macos"), mlx, "{mlx}");
            }
        }
        // An untwinned family keeps its constant on every host and tier.
        for os in ["macos", "windows", "linux"] {
            for tier in ["q4", "q8", "bf16"] {
                assert_eq!(
                    host_tier_repository_on(Z_IMAGE_REPOSITORY, tier, os),
                    Z_IMAGE_REPOSITORY
                );
            }
        }
        assert!(!is_catalog_candle_twin(QWEN_REPOSITORY, MINIMAX_REPOSITORY));
        assert!(!is_catalog_candle_twin(
            "SceneWorks/qwen-image-candle",
            QWEN_EDIT_REPOSITORY
        ));
    }

    /// A tier root may sit in the expected MLX re-host or — for a packed tier off-Mac — in its
    /// catalog Candle twin, never in the twin for a tier it does not serve.
    #[test]
    fn a_packed_tier_root_may_bind_the_catalog_twin_off_mac_only() {
        let revision = "0ea7911bc8d456a264f20dd1b5821ade49ec8d24";
        let root = |repo: &str, tier: &str| {
            PathBuf::from(format!(
                "/cache/models--{}/snapshots/{revision}/{tier}",
                repo.replace('/', "--")
            ))
        };
        let validate = |repo: &str, tier: &str| {
            validate_huggingface_snapshot_root(
                &root(repo, tier),
                repo,
                revision,
                tier,
                MINIMAX_REPOSITORY,
            )
        };
        assert!(validate(MINIMAX_REPOSITORY, "q4").is_ok());
        assert!(validate(MINIMAX_REPOSITORY, "bf16").is_ok());
        assert!(validate(MINIMAX_CANDLE_REPOSITORY, "bf16").is_err());
        assert_eq!(
            validate(MINIMAX_CANDLE_REPOSITORY, "q4").is_ok(),
            std::env::consts::OS != "macos"
        );
        assert!(validate(QWEN_REPOSITORY, "q4").is_err());
    }
}
