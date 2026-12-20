#[allow(unused_imports)]
use super::prelude::*;
#[cfg(native_lane)]
use super::wan::{generate_video_using, resolved_video_f32, resolved_video_u32, VideoGenInput};
#[cfg(native_lane)]
pub(crate) use crate::ref_mod_conditioning::{
    load_minimax_h3_ref_mods, minimax_h3_ref_mod_composition,
};

/// Catalog-only optional component staging shared by both native H3 routes. Never fetches.
#[cfg(native_lane)]
pub(super) fn resolve_veda_predictor_offline(settings: &Settings) -> Option<WeightsSource> {
    let identity = sceneworks_core::managed_file::builtin_identities()
        .ok()?
        .iter()
        .find(|identity| {
            identity.repo == "Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview"
        })?;
    let manifest = json!({ "downloads": [{
        "repo": identity.repo, "revision": identity.revision, "files": [identity.file],
        "expectedSha256": identity.sha256, "expectedSizeBytes": identity.bytes,
        "coRequisite": true, "componentId": "veda_predictor"
    }] });
    crate::model_jobs::resolve_optional_component(&manifest, "veda_predictor", settings)
}

/// Opt-in validation observes the allocator's continuous high-water counters, including errors.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn record_cuda_proof_pool(job_id: &str, stage: &str) -> WorkerResult<()> {
    crate::inference_runtime::cuda::record_h3_proof_pool(job_id, stage)
}

// ---------------------------------------------------------------------------
// MiniMax-H3 / Hailuo 3.0 (epic 17137, sc-19508): a joint audio+video family that emits video AND
// synchronized stereo audio in ONE denoise pass. At the permanent inference pin
// `28f0563baa03640ade1635356d2d54fe8a477f1a`, MLX and off-Mac Candle both dispatch the live family:
// Candle user routing covers the base t2va/fl2va partition and the Ref2VA partition.
//
// Four facts shape this whole block, and every one of them DEVIATES from the Mochi/Krea template it
// otherwise mirrors:
//
//  1. **ONE engine id, TWO catalog entries.** `mlx-gen-minimax-h3` registers a single
//     `MODEL_ID = "minimax_h3"`. `minimax_h3` and `minimax_h3_ref` are not two providers — they are
//     two DiT *partition directories* of one provider (`MINIMAX_H3_PARTITIONS`, sc-19078).
//     sc-19508's own description said "the `transformer_ref` provider"; there is no such provider,
//     and writing a second engine id would have produced an unknown-model load error.
//
//  2. **The checkpoint is STATED, never derived (SW-6060).** The two checkpoints ship the SAME
//     `config.json` and the SAME 638 tensor names — only the values differ — so a request rendered
//     on the wrong one RUNS, produces plausible video, and is wrong. SceneWorks therefore always
//     sends `H3Extension::checkpoint` from the catalog entry ([`minimax_h3_catalog_checkpoint`]:
//     `minimax_h3` → `Base`, `minimax_h3_ref` → `Reference`), and the engine's shared resolver
//     (`gen_core_h3::h3_task::resolve_task`) honours it or refuses — never replaces it. Keyframes,
//     guide clips (continuation), native references and RefMods compose in one packed sequence on
//     either checkpoint; only native references on `Base` are refused. Which compositions each
//     entry admits is the shared rule `sceneworks_core::options::h3_composition`, checked by
//     [`minimax_h3_validate_partition`] before any media is decoded, and the recorded task is
//     resolved by [`minimax_h3_task`] through the engine's own resolver.
//
//  3. **The load probes BOTH partitions**, so each entry DOWNLOADS both (sc-19573).
//     `mlx-gen-minimax-h3::load` requires `{dit}/config.json` AND its sibling
//     `{dit}/../transformer_ref/config.json`, because ref2va is a first-class task of the engine
//     rather than an optional extra. Until sc-19573 the manifest shipped the two partitions as the
//     PRIMARY downloads of two separate catalog entries, so installing either alone produced an
//     install that could not load at all. Each entry now declares the sibling partition as a
//     per-tier `coRequisite`, which is what a co-requisite means — a pre-download weights floor. The
//     +18.78 GB (q4) that buys is not optional and never was; the pre-sc-19573 catalog comment
//     arguing it should stay optional was reasoning from the premise that one partition could load
//     on its own, which the engine has never allowed. [`resolve_minimax_h3_load`] still names which
//     half is missing, because a torn download remains reachable.
//
//  4. **No guidance, no negative prompt.** The checkpoint is guidance-distilled: there is no
//     unconditional branch anywhere in it. The manifest declares
//     `video.supportsGuidance = false` / `supportsNegativePrompt = false` and the engine REJECTS
//     both fields, so this arm passes `None` for each rather than forwarding a knob the engine
//     would refuse.
//
// Installed layout — the DiT partitions and (since sc-19120) the text encoder are the TIERED
// components, and they live in a DIFFERENT repo from the rest of the shared floor:
//
//     <tier root>/{q4,q8}/{transformer,transformer_ref,text_encoder}/ <- SceneWorks/minimax-h3-mlx
//                                       (off-Mac: SceneWorks/minimax-h3-candle, GGML blocks)
//     <tier root>/bf16/{transformer,transformer_ref}/                 <- SceneWorks/minimax-h3-mlx
//     <base root>/{tokenizer,vae,audio_vae,FL2VA/audio_vae}/          <- MiniMaxAI/MiniMax-H3 (coReq)
//     <base root>/text_encoder/                                       <- MiniMaxAI (bf16 tier ONLY)
//
// so `spec.weights` is the BASE root and the tier's `transformer/` is staged as the
// [`MINIMAX_H3_DIT_COMPONENT`]. Handing the loader the tier root instead would fail on
// `tokenizer/`, and handing it the base root alone would load the unquantized upstream DiT.
//
// The TEXT ENCODER is the one shared component whose root moves with the tier (sc-19120): q4 and q8
// read the packed encoder beside the DiT tiers, bf16 reads the dense upstream one. That is why the
// probe list and the root resolution live together in
// `sceneworks_core::mlx_tier_completeness` — see [`minimax_h3_text_encoder_dir`].
// ---------------------------------------------------------------------------

/// Adapter id recorded on a real MLX MiniMax-H3 asset.
#[cfg(target_os = "macos")]
pub(super) const MINIMAX_H3_ADAPTER: &str = "mlx_minimax_h3";
/// Adapter id recorded by the live off-Mac Candle MiniMax-H3 provider. The base and Ref2VA Candle
/// routes are user-routed for their supported native modes; this id names the adapter on those jobs.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) const CANDLE_MINIMAX_H3_ADAPTER: &str = "candle_minimax_h3";

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
const CANDLE_MINIMAX_H3_REPO: &str = "MiniMaxAI/MiniMax-H3";
/// The Candle-native q4/q8 tiers: the same `{q4,q8}/{transformer,transformer_ref,text_encoder}`
/// layout as the MLX rehost, with every packed projection stored as GGML blocks (Q4_1 / Q8_0) so the
/// load uses them as-is. Reading the MLX tiers here instead made the first render repack every
/// projection (~130 GB) into the saved-quantization cache.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) const CANDLE_MINIMAX_H3_TIER_REPO: &str = "SceneWorks/minimax-h3-candle";
/// The MLX rehost still serves the off-Mac **bf16** `transformer_ref` (`minimax_h3_ref`'s dense
/// Ref2VA partition); there is no packed form to convert, and upstream ships no such directory.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
const CANDLE_MINIMAX_H3_BF16_TIER_REPO: &str = "SceneWorks/minimax-h3-mlx";

/// The ONE registry id both catalog entries load. See fact 1 above — the partition split is a
/// directory, not a provider.
#[cfg(native_lane)]
pub(super) const MINIMAX_H3_ENGINE_ID: &str = "minimax_h3";

/// The staged-component key `mlx-gen-minimax-h3::model::DIT_COMPONENT` reads the tiered DiT from.
/// Named `"transformer"` even when the request will denoise on `transformer_ref/`: the provider
/// resolves the reference partition as this directory's SIBLING, so the base partition is always
/// what is staged.
#[cfg(native_lane)]
pub(super) const MINIMAX_H3_DIT_COMPONENT: &str = "transformer";

// The staged-component key `mlx-gen-minimax-h3::resolve_text_encoder_dir` reads the PACKED, per-tier
// text encoder from (sc-19120) is `mlx_tier_completeness::MINIMAX_H3_TEXT_ENCODER_DIR` — the same
// constant `minimax_h3_text_encoder_dir` builds the root out of, so the key staged and the directory
// probed cannot disagree. Absent ⇒ the provider falls back to `<spec.weights>/text_encoder`, the
// dense upstream bf16 Qwen3-VL-32B.

/// The SceneWorks rehost carrying the pre-quantized DiT tiers (both partitions, all three tiers).
#[cfg(target_os = "macos")]
pub(super) const MINIMAX_H3_TIER_REPO: &str = "SceneWorks/minimax-h3-mlx";

/// The upstream snapshot carrying every SHARED component — the dense Qwen3-VL-32B text encoder, the
/// tokenizer, the video VAE, the audio VAE and the `FL2VA/` audio-VAE constructor documents. These
/// arrive as `coRequisite` downloads and are NOT tiered.
#[cfg(target_os = "macos")]
pub(super) const MINIMAX_H3_BASE_REPO: &str = "MiniMaxAI/MiniMax-H3";

/// Operator override for the tier root (the dir holding `q4/`/`q8/`/`bf16/`).
#[cfg(target_os = "macos")]
pub(super) const MINIMAX_H3_TIER_DIR_ENV: &str = "SCENEWORKS_MLX_MINIMAX_H3_TIER_DIR";

/// Operator override for the shared/base snapshot root (the dir holding `text_encoder/`).
#[cfg(target_os = "macos")]
pub(super) const MINIMAX_H3_BASE_DIR_ENV: &str = "SCENEWORKS_MLX_MINIMAX_H3_BASE_DIR";

/// The explicit engine checkpoint for a catalog MiniMax-H3 entry (SW-6060): `minimax_h3` is the
/// base `transformer/`, `minimax_h3_ref` the reference `transformer_ref/`. The arms call it with
/// the request's SEMANTIC model, which for an imported checkpoint is its declared partition's
/// catalog id (`imported_minimax_h3_partition_request`), so an imported Ref2VA request is stated
/// `Reference` too. Any other id stays `None`.
#[cfg(native_lane)]
pub(super) fn minimax_h3_catalog_checkpoint(model: &str) -> Option<gen_core::H3Checkpoint> {
    match model {
        "minimax_h3" => Some(gen_core::H3Checkpoint::Base),
        "minimax_h3_ref" => Some(gen_core::H3Checkpoint::Reference),
        _ => None,
    }
}

/// SceneWorks MiniMax-H3 model id → the gen-core registry id, or `None` outside the family.
///
/// BOTH catalog ids resolve to the SAME engine id on purpose (fact 1). The checkpoint each owns is
/// stated on the request ([`minimax_h3_catalog_checkpoint`]), not carried by a second registry id.
///
/// Keyed off `sceneworks_core::video_request::is_minimax_h3_model` rather than a retyped id list so
/// this cannot drift from the predicate every other MiniMax-H3 gate in the app already uses.
#[cfg(native_lane)]
pub(super) fn minimax_h3_engine_id(model: &str) -> Option<&'static str> {
    sceneworks_core::video_request::is_minimax_h3_model(model).then_some(MINIMAX_H3_ENGINE_ID)
}

/// Whether the linked inference bundle actually REGISTERS the MiniMax-H3 engine.
///
/// This is the sc-19508 replacement for sc-17159's hard-coded "not in the pinned inference
/// revision" string. The engine is reached through `media().load(id, spec)` — a **runtime lookup
/// keyed on a string** — so nothing in this module needs the provider to be importable at compile
/// time. What it does need is for the id to be PRESENT in the registry, which is exactly what this
/// reads; the permanent pin `28f0563baa03640ade1635356d2d54fe8a477f1a` carries that descriptor.
///
/// Deriving it beats asserting it: a mismatched or incomplete linked provider still fails closed,
/// while the current permanent pin carries the descriptor and reaches the live arm without a
/// code-side revision switch. A hard-coded revision string would go stale instead.
///
/// The same `media_descriptor(...).is_none()` idiom already gates the not-in-this-bundle branches
/// of `mlx_fit_gate`, so this is the established way to ask the question.
#[cfg(target_os = "macos")]
pub(super) fn minimax_h3_engine_is_registered() -> bool {
    crate::inference_runtime::media_descriptor(MINIMAX_H3_ENGINE_ID).is_some()
}

/// The tier search order — the requested tier first, then the always-SMALLER fallbacks so a
/// partially-installed model still loads. Mirrors [`mochi_tier_order`] including the video lane's
/// q4-first default (sc-10859): absent `advanced.mlxQuantize` ⇒ q4.
///
/// The default matters more here than anywhere else in the app. The dense bf16 DiT is 66 GB and the
/// text encoder alone measures 53 GB, so a silent bf16 default would put a default job over the
/// budget of every Mac this family targets.
#[cfg(target_os = "macos")]
pub(super) fn minimax_h3_tier_order(request: &VideoRequest) -> &'static [&'static str] {
    match resolve_mlx_dense_quant(request) {
        None => &["bf16", "q8", "q4"],
        Some(Quant::Q8) => &["q8", "q4"],
        _ => &["q4", "q8"],
    }
}

/// Whether `dir` is a loadable MiniMax-H3 TIER dir — **both** partitions present.
///
/// Deliberately stricter than either half of `mlx_tier_completeness`. Those two predicates are
/// independent BY DESIGN (a user can legitimately own a complete `minimax_h3_ref` tier and no
/// `transformer/` at all, and the Model Manager must report each entry honestly), but the ENGINE's
/// `load` probes `transformer/config.json` AND `transformer_ref/config.json` on every load
/// regardless of task, because ref2va is a first-class task rather than an optional extra. A tier
/// with one partition therefore reports "installed" in the Model Manager and cannot load — see
/// [`resolve_minimax_h3_load`], which names the missing half rather than letting the engine fail on
/// a path the user never chose.
///
/// Built ON the two shipped predicates rather than re-globbing the shard layout, so the
/// sharded-index rules sc-19078 established stay in one place.
#[cfg(target_os = "macos")]
pub(super) fn minimax_h3_tier_dir_is_complete(dir: &Path) -> bool {
    sceneworks_core::mlx_tier_completeness::minimax_h3_tier_complete(dir)
        && sceneworks_core::mlx_tier_completeness::minimax_h3_ref_tier_complete(dir)
}

// sc-19558 x sc-19573 — THE SHARED PROBE LIST LIVES IN `sceneworks_core::mlx_tier_completeness`,
// AND IT PROBES FILES.
//
// This module used to carry its own list (`MINIMAX_H3_SHARED_PROBES` /
// `MINIMAX_H3_UPSTREAM_TEXT_ENCODER_PROBE`) alongside a `has_packed_text_encoder` flag. sc-19573
// moved the list to core so the manifest's download-coverage guard and the runtime floor read ONE
// list; sc-19558 established that the list has to name FILES, because an interrupted co-requisite
// download leaves the directory present and empty and a dir-level floor certifies it as complete.
// Both survive: core keeps the tier-aware root resolution and gains the file-level probes plus
// `minimax_h3_missing_shared_probes`, which is what lets the refusal below name what is absent.
//
// The `has_packed_text_encoder` flag is gone because `minimax_h3_text_encoder_dir` subsumes it: the
// text encoder's ROOT moves with the tier rather than its necessity, so there is nothing left to
// make conditional.
/// Everything a MiniMax-H3 load needs, resolved as ONE unit — the two roots are in different repos
/// and neither is usable alone, so producing them separately is how they drift.
#[cfg(target_os = "macos")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct MiniMaxH3Load {
    /// The upstream snapshot root → `spec.weights`. Carries every shared component.
    pub(super) root: PathBuf,
    /// `<tier>/transformer` → the staged [`MINIMAX_H3_DIT_COMPONENT`]. Always the BASE partition,
    /// even for a ref2va job: the provider resolves `transformer_ref/` as this dir's sibling.
    pub(super) dit_dir: PathBuf,
    /// The PACKED per-tier text encoder (sc-19120), or `None` at bf16 where the dense upstream
    /// `<root>/text_encoder` is what the provider falls back to.
    ///
    /// `Some` rides `LoadSpec::components["text_encoder"]` (via
    /// [`VideoGenInput::text_encoder_component_dir`]), which is the seam the engine actually reads:
    /// `mlx-gen-minimax-h3::resolve_text_encoder_dir` matches `spec.components.get("text_encoder")`
    /// and otherwise falls back to `<weights>/text_encoder`. `LoadSpec::text_encoder` — the LTX
    /// external-Gemma field — has ZERO references in that engine crate, so staging there would be a
    /// silent no-op: on q4/q8 the fallback resolves a path those tiers correctly lack and the load
    /// hard-errors inside the engine on the missing `text_encoder/config.json`.
    ///
    /// Without this staging the 18.7 GB (q4) / 33.7 GB (q8) packed encoder sc-19120 added to the
    /// manifest is downloaded and never opened, and the render loads the 53 GB dense upstream
    /// conditioner instead — the declared-but-unreachable shape rather than a saving.
    pub(super) text_encoder_dir: Option<PathBuf>,
    /// The tier's baked-in quant, ASSERTED against the staged dir by the provider rather than
    /// applied — nothing quantizes at load. `None` for the dense bf16 tier.
    pub(super) quant: Option<Quant>,
    /// The tier that will actually run, for the asset record.
    pub(super) tier: &'static str,
}

/// The `Quant` a tier name asserts. bf16 is dense ⇒ `None`.
#[cfg(target_os = "macos")]
fn minimax_h3_tier_quant(tier: &str) -> Option<Quant> {
    match tier {
        "q4" => Some(Quant::Q4),
        "q8" => Some(Quant::Q8),
        _ => None,
    }
}

/// Resolve the two roots a MiniMax-H3 load needs, or fail with the actionable reason.
///
/// Resolve-or-error, never a fallback to "hand it the root": every published DiT file lives under a
/// `<tier>/<partition>/` prefix, so a root fallback could only fail deeper inside the loader with a
/// less actionable message. This is the resolver sc-19508 substitutes for sc-17159's unconditional
/// refusal — the guard does not disappear, it becomes a real weights check.
#[cfg(target_os = "macos")]
pub(super) fn resolve_minimax_h3_load(
    settings: &Settings,
    request: &VideoRequest,
) -> WorkerResult<MiniMaxH3Load> {
    let order = minimax_h3_tier_order(request);
    let tier_root = match std::env::var(MINIMAX_H3_TIER_DIR_ENV) {
        Ok(dir) => PathBuf::from(dir.trim()),
        Err(_) => huggingface_snapshot_dir(&settings.data_dir, MINIMAX_H3_TIER_REPO).ok_or_else(
            || {
                WorkerError::InvalidPayload(format!(
                    "{}: MiniMax-H3 is not downloaded (no {MINIMAX_H3_TIER_REPO} snapshot under \
                     {}). Install it from the Model Manager, or set ${MINIMAX_H3_TIER_DIR_ENV} to a \
                     tier root.",
                    request.model,
                    settings.data_dir.display()
                ))
            },
        )?,
    };
    let base_root = match std::env::var(MINIMAX_H3_BASE_DIR_ENV) {
        Ok(dir) => PathBuf::from(dir.trim()),
        Err(_) => {
            huggingface_snapshot_dir(&settings.data_dir, MINIMAX_H3_BASE_REPO).ok_or_else(|| {
                WorkerError::InvalidPayload(format!(
                    "{}: the shared MiniMax-H3 components are not installed (no \
                     {MINIMAX_H3_BASE_REPO} snapshot under {}). They install alongside whichever \
                     tier you pick — re-download MiniMax-H3 in the Model Manager, or set \
                     ${MINIMAX_H3_BASE_DIR_ENV}.",
                    request.model,
                    settings.data_dir.display()
                ))
            })?
        }
    };
    let Some(tier) = order.iter().copied().find(|tier| {
        let dir = tier_root.join(tier);
        minimax_h3_tier_dir_is_complete(&dir)
    }) else {
        // Say WHICH half is missing. The two partitions are separate downloads owned by separate
        // catalog entries, so "no complete tier" alone would send a user who installed one of them
        // back to re-download the one they already have.
        let half_installed = order.iter().copied().find(|tier| {
            let dir = tier_root.join(tier);
            sceneworks_core::mlx_tier_completeness::minimax_h3_tier_complete(&dir)
                || sceneworks_core::mlx_tier_completeness::minimax_h3_ref_tier_complete(&dir)
        });
        if let Some(tier) = half_installed {
            return Err(WorkerError::InvalidPayload(format!(
                "{}: the {tier} tier under {} carries only one of the two MiniMax-H3 DiT \
                 partitions. The engine loads `transformer/` and `transformer_ref/` together — \
                 they are separate downloads (MiniMax-H3 and MiniMax-H3 Reference in the Model \
                 Manager), and both are required before either can render.",
                request.model,
                tier_root.display()
            )));
        }
        return Err(WorkerError::InvalidPayload(format!(
            "{}: no complete MiniMax-H3 tier found under {} (looked for {order:?}). Download the \
             tier you selected in the Model Manager — a partially-downloaded tier is skipped, so \
             re-running the download repairs it.",
            request.model,
            tier_root.display()
        )));
    };
    // The shared floor is checked AFTER the tier (sc-19573), because one of its paths — the text
    // encoder — is only addressable once the tier is known (sc-19120 packs it per tier; see
    // `minimax_h3_text_encoder_dir`). Checking it first is what made every q4/q8 install fail with a
    // shared-floor error naming `text_encoder/` under the upstream snapshot, a path those tiers are
    // correct not to have.
    let text_encoder_dir = sceneworks_core::mlx_tier_completeness::minimax_h3_text_encoder_dir(
        &tier_root, &base_root, tier,
    );
    // ENUMERATED, not restated (sc-19558). The probes are FILES, so the check can say which one is
    // absent — and it must, because the pre-sc-19558 message listed everything the floor expects
    // whether one path was missing or all eight, which sends a user to re-download components they
    // already have. Single-sourced from `mlx_tier_completeness` either way: that is what keeps this
    // message honest when the engine's probe list changes.
    let missing = sceneworks_core::mlx_tier_completeness::minimax_h3_missing_shared_probes(
        &base_root,
        &text_encoder_dir,
    );
    if !missing.is_empty() {
        // JOINED INTO PROSE rather than interpolated with `{:?}`, which put Rust debug literals in
        // front of a user in the Model Manager.
        let missing = missing
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(WorkerError::InvalidPayload(format!(
            "{}: the shared MiniMax-H3 text encoder / tokenizer / VAEs are incomplete for the \
             {tier} tier — missing {missing}. These are separate co-requisite downloads from the \
             quality tiers — re-download MiniMax-H3 in the Model Manager.",
            request.model,
        )));
    }
    Ok(MiniMaxH3Load {
        root: base_root,
        dit_dir: tier_root.join(tier).join(MINIMAX_H3_DIT_COMPONENT),
        // `None` at bf16 leaves the provider on its own `<root>/text_encoder` fallback, which is
        // where the dense upstream component actually is — passing it explicitly would be the same
        // path spelled twice. Not `.filter(is_complete)`: the floor above already refused a torn
        // packed encoder BY NAME, so there is nothing left to silently fall back from (sc-19558 —
        // falling back would put a q4 render on the 53 GB dense conditioner, which is the sc-19506
        // defect wearing a different hat).
        text_encoder_dir: (tier != "bf16").then_some(text_encoder_dir),
        quant: minimax_h3_tier_quant(tier),
        tier,
    })
}

// `minimax_h3_packed_te_is_complete` used to live here (sc-19506): `config.json` + a safetensors
// index, the pair `resolve_text_encoder_dir` → `map_shards` actually reads, so a directory holding
// only `config.json` — the sc-19517 failure shape — is rejected rather than half-loaded at the
// provider. It is now `mlx_tier_completeness::MINIMAX_H3_TEXT_ENCODER_PROBED_FILES`, checked by the
// shared floor above for WHICHEVER root the tier resolves to (packed at q4/q8, dense upstream at
// bf16) rather than only for the packed one. That is the strictly larger check: the dense encoder
// was previously never probed beyond `is_dir()`.

/// Refuse a request whose COMPOSITION the entry's checkpoint cannot render — before any media is
/// decoded or weight read.
///
/// The rule is the shared `sceneworks_core::options::h3_composition::minimax_h3_composition_error` — the
/// one the API's portable validator, both scheduler claim predicates and the MCP tool run — judged
/// on this request at the frame count it renders. It mirrors the engine's own resolver
/// (`gen_core_h3::h3_task::resolve_task` with the entry's explicit checkpoint): keyframes, guide
/// clips, native references and RefMods compose on either checkpoint, native references are
/// refused on `minimax_h3` (`Base`), an audio-only native set is refused (a RefMod does not stand
/// in for the visual reference), and a continuation guide must be a length the engine keeps whole
/// and leave frames to generate. A text-only or zero-strength-RefMod-only `minimax_h3_ref` request
/// is a plain render on the reference checkpoint (zero-strength comparisons, SW-6060).
///
/// Not a duplicate of the API's `reference_limit_error` (sc-17160): that bounds HOW MANY references
/// each entry accepts. This bounds the COMPOSITION, and it is the layer a job replayed from an older
/// row or produced by any future non-HTTP path passes through. Imported checkpoints arrive here
/// with their declared partition's catalog id (`imported_minimax_h3_partition_request`), and their
/// claim keeps the audited shapes, so the same rule judges them.
#[cfg(native_lane)]
pub(super) fn minimax_h3_validate_partition(request: &VideoRequest) -> WorkerResult<()> {
    match sceneworks_core::options::h3_composition::minimax_h3_composition_error(
        &request.minimax_h3_composition(),
    ) {
        Some(message) => Err(WorkerError::InvalidPayload(message)),
        None => Ok(()),
    }
}

/// An IMPORTED checkpoint's request (its declared partition's catalog id in `semantics`) is held
/// to the audited shapes of that partition — the same rule its scheduler claim runs
/// (`sceneworks_options::h3_composition::minimax_h3_imported_composition_error`). In particular a
/// reference partition needs a CONTRIBUTING reference, so a zero-strength-only RefMod set is
/// refused before any load instead of rendering a text-only request on the imported weights.
#[cfg(native_lane)]
pub(super) fn minimax_h3_validate_imported_partition(semantics: &VideoRequest) -> WorkerResult<()> {
    match sceneworks_core::options::h3_composition::minimax_h3_imported_composition_error(
        &semantics.minimax_h3_composition(),
    ) {
        Some(message) => Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:unsupported-operation] {}: {message}",
            semantics.model
        ))),
        None => Ok(()),
    }
}

/// Whether the linked MiniMax-H3 engine can serve this request NOW: a MiniMax-H3 id, an engine
/// actually present in the linked bundle, a conditioning shape that matches the entry's partition,
/// and a resolvable tier + shared-component pair.
///
/// Every one of the four is folded in here rather than checked in the dispatch arm so a request
/// that fails any of them lands on [`VideoRoute::Stub`], where `ensure_video_engine_weights`
/// re-runs the same checks and surfaces the precise reason — instead of a procedural fake clip.
#[cfg(target_os = "macos")]
pub(super) fn minimax_h3_available(request: &VideoRequest, settings: &Settings) -> bool {
    minimax_h3_engine_id(&request.model).is_some()
        && minimax_h3_engine_is_registered()
        && minimax_h3_validate_partition(request).is_ok()
        && resolve_minimax_h3_load(settings, request).is_ok()
}

/// The fail-loud gate for the MiniMax-H3 family, called from
/// [`super::wan::ensure_video_engine_weights`].
///
/// **This is what sc-17159's unconditional refusal became.** That arm said, in a hard-coded string,
/// "the MiniMax-H3 MLX engine is not in the pinned inference revision yet (sc-18650)". It could not
/// say anything else, because at that commit there was no arm to fall through to. Now there is, so
/// the refusal is derived in three layers, each naming its own cause:
///
/// 1. the engine is not in the linked bundle — READ from the registry, not asserted;
/// 2. the conditioning shape does not match the entry's DiT partition;
/// 3. the weights are unprovisioned or torn.
///
/// The order is deliberate. At the permanent pin
/// (`28f0563baa03640ade1635356d2d54fe8a477f1a`) the descriptor is present, so a normal request
/// reaches the conditioning and load checks; a mismatched provider or unprovisioned install still
/// stops with the precise fail-loud error required by sc-19508.
#[cfg(target_os = "macos")]
pub(super) fn ensure_minimax_h3_renderable(
    request: &VideoRequest,
    settings: &Settings,
) -> WorkerResult<()> {
    if minimax_h3_engine_id(&request.model).is_none() {
        return Ok(());
    }
    if !minimax_h3_engine_is_registered() {
        return Err(WorkerError::Engine(format!(
            "{} cannot render in this build: the MiniMax-H3 MLX engine is not in the pinned \
             inference revision yet (sc-18650). No output was produced.",
            request.model
        )));
    }
    minimax_h3_validate_partition(request)?;
    resolve_minimax_h3_load(settings, request)?;
    Ok(())
}

/// Build the adapter specs for a MiniMax-H3 generation (sc-18726).
///
/// MiniMax-H3 is a single **dense** DiT — no MoE experts, no Lightning distill pair to prepend — so
/// this is the shared [`super::resolve_dense_adapters`] the Wan-VACE and SCAIL-2 arms use, with the
/// same `MAX_JOB_LORAS` cap and the same confinement of the resolved path.
///
/// 🔴 Until this existed the arm passed `adapters: Vec::new()` unconditionally, so a selected
/// MiniMax-H3 LoRA — turbo or otherwise — was accepted by the API's family gate, round-tripped
/// through the payload, shown as selected in the picker, and then **silently dropped** on the way to
/// the engine. That is the whole reason the recipe below is not enough on its own: switching the
/// schedule to 4 steps without the distilled residual actually loading renders the base checkpoint
/// at 4 steps, which sc-18729 measured as visibly undercooked (motion 1.117 against 5.612).
///
/// The engine (`mlx-gen-minimax-h3`, `supports_lora: true`) resolves each file's rank from the factor
/// shapes and its alpha from the file — per-target `.alpha`, then PEFT metadata, then the bare
/// top-level `__metadata__["alpha"]` string, then `DEFAULT_LORA_ALPHA = 8`, never the rank. Nothing
/// about that fold belongs on this side: `defaultWeight` is the runtime `lora_scale` MULTIPLIER and
/// the catalog leaves it at 1.0 so the file's own alpha/rank fold lands unmodified.
#[cfg(native_lane)]
pub(super) fn resolve_minimax_h3_adapters(
    settings: &Settings,
    request: &VideoRequest,
) -> WorkerResult<PreparedVideoAdapters> {
    super::resolve_dense_adapters(settings, request, MAX_JOB_LORAS)
}

/// Convert the shared validated wire controls without changing either native route's request.
#[cfg(native_lane)]
pub(super) fn requested_h3_veda(
    request: &VideoRequest,
    steps: Option<u32>,
) -> WorkerResult<Option<gen_core::VedaRequest>> {
    use sceneworks_core::video_request::H3VedaBudget;
    let parsed = request
        .options()
        .h3_veda_settings(&request.model, steps.unwrap_or(50))
        .map_err(WorkerError::InvalidPayload)?;
    let budget = |value| match value {
        H3VedaBudget::Percent(p) => gen_core::VedaBudget::SparsityPercent(p),
        H3VedaBudget::KeyTiles(n) => gen_core::VedaBudget::KeyTiles(n),
    };
    Ok(parsed.filter(|v| v.enabled).map(|v| gen_core::VedaRequest {
        enabled: v.enabled,
        generated: budget(v.generated),
        reference: budget(v.reference),
        full_attention_layers: v.full_attention_layers,
        full_attention_steps: v.full_attention_steps,
    }))
}

/// The MiniMax-H3 sampling recipe `(steps, video scheduler shift)` for this request, plus the turbo
/// variant that produced it (`None` ⇒ the base regime).
///
/// The twin of [`super::wan::scail2_sampling`], and it diverges from it in exactly the three ways
/// sc-18726 identified:
///
/// 1. **The recipe is per VARIANT, read from the catalog.** SCAIL-2 has one lightning recipe and can
///    sniff it from the file format; MiniMax-H3's four published adapters carry three different
///    `(NFE, video shift)` pairs in a byte-identical format, so the discriminator is the catalog id
///    and the values live in `builtin.loras.jsonc` (`sampling`). Resolution goes through
///    [`sceneworks_core::minimax_h3_turbo::resolve_turbo_recipe`] — the ONE resolver both entry
///    points (the studio's turbo control and the generic LoRA picker) reach, because both do the
///    same thing: put a catalog id in `request.loras`.
///
/// 2. **Guidance is not part of the recipe.** SCAIL-2's lightning invariants include CFG-off, because
///    SCAIL-2 has CFG to turn off. This checkpoint is guidance-distilled — there is no unconditional
///    branch in it, the manifest declares `video.supportsGuidance: false`, and the engine REJECTS a
///    guidance scale — so the turbo LoRA changes the schedule and nothing else.
///
/// 3. **The audio shift is recorded, not forwarded.** See
///    [`sceneworks_core::minimax_h3_turbo`]: the engine holds audio at its own `AUDIO_SIGMA_SHIFT`,
///    every published variant trains at 3.0, and the core guard goes red if a catalog variant ever
///    declares otherwise.
///
/// An explicit `advanced.steps` wins over the variant's own count, exactly as `scail2_sampling`
/// lets it — upstream's spec table lists the 8-step file as "8 / 4", so a caller who knows the
/// checkpoint can run it shorter. An explicit `advanced.schedulerShift` likewise wins over the
/// variant's trained video shift; when omitted, the recipe supplies its trained default.
#[cfg(native_lane)]
pub(super) fn minimax_h3_sampling(
    request: &VideoRequest,
) -> WorkerResult<(
    Option<u32>,
    Option<f32>,
    Option<&'static sceneworks_core::minimax_h3_turbo::TurboRecipe>,
)> {
    let recipe =
        sceneworks_core::minimax_h3_turbo::resolve_turbo_recipe(&request.model, &request.loras)
            .map_err(WorkerError::InvalidPayload)?;
    let Some(recipe) = recipe else {
        // Base regime — byte-identical to what this arm did before sc-18726: `None` ⇒ the engine's
        // own DEFAULT_STEPS (50) and VIDEO_SIGMA_SHIFT (12.0), with the pre-existing `advanced`
        // overrides still honored.
        return Ok((
            resolved_video_u32(request, "steps"),
            resolved_video_f32(request, "schedulerShift"),
            None,
        ));
    };
    Ok((
        request
            .options()
            .steps
            .as_ref()
            .filter(|bound| {
                matches!(
                    bound.origin,
                    sceneworks_core::resolved_options::Origin::Authored { .. }
                )
            })
            .and_then(|bound| u32::try_from(bound.value).ok())
            .or(Some(recipe.steps)),
        request
            .options()
            .scheduler_shift
            .as_ref()
            .filter(|bound| {
                matches!(
                    bound.origin,
                    sceneworks_core::resolved_options::Origin::Authored { .. }
                )
            })
            .map(|bound| bound.value as f32)
            .or(Some(recipe.video_shift)),
        Some(recipe),
    ))
}

/// The `rawSettings` recorded on a real MiniMax-H3 asset.
///
/// `minimaxH3Tier` names the tier that actually LOADED, not the one the request asked for — the
/// `mochiTier` / `kreaRealtimeTier` convention (sc-15258). They diverge whenever a requested tier
/// is not installed and the order falls back.
///
/// `minimaxH3Task` records which of the three tasks — and therefore which of the two 18.78 GB DiT
/// partitions — actually denoised. It is the one field that makes a wrong-checkpoint render
/// visible after the fact: the output of a t2va job on `transformer_ref/` is plausible video, so
/// the asset record is the only place the truth can live.
///
/// The `effective*` block is the sc-18726 half — the `wan_raw_settings` / `scail2_raw_settings`
/// convention, and the only place the schedule a render ACTUALLY ran is inspectable. `minimaxH3Turbo`
/// names the variant (or `"off"`), `effectiveSteps` is the model-evaluation count that reached the
/// engine, `effectiveSchedulerShift` the video shift, and `effectiveAudioSchedulerShift` the audio
/// one.
///
/// `effectiveAudioSchedulerShift` is recorded from the DECLARED recipe (or, in the base regime, from
/// the engine constant it is pinned to) rather than from a request field, because there is no request
/// field: the engine holds audio at `AUDIO_SIGMA_SHIFT` on every path. Writing the number anyway is
/// how the asset states the WHOLE schedule instead of the video half of it, and
/// `sceneworks_core::minimax_h3_turbo` carries the guard that the declared and rendered values cannot
/// silently diverge.
///
/// `effectiveSteps` / `effectiveSchedulerShift` record `null` when the arm passed `None` — "the
/// engine picked its own default" is a fact about the render, and mirroring the engine's 50 / 12.0
/// here would create a second place for those constants to drift. `scail2_raw_settings` omits its
/// `effective*` keys off-recipe for the same reason it never has to answer that question; this arm
/// answers it explicitly so `minimaxH3Turbo: "off"` and a null step count read as one statement.
///
/// `minimaxH3ReferenceClips` / `minimaxH3ReferenceClipSoundtracks` are read off the CONDITIONING
/// that was actually assembled, for the same reason `task` is (sc-18650). Whether a video
/// reference's own soundtrack was conditioned on is a real fork in the request — it consumes an
/// `<Audio j>` label and adds audio rows on the shared rotary clock — and it is decided from the
/// source file rather than from anything the caller sent, so it is invisible in both the payload
/// and the output. A clip supplied silently without audio and a silent clip are the same render and
/// should read as the same record; a clip whose soundtrack WAS used is a different one.
#[cfg(native_lane)]
pub(super) fn minimax_h3_raw_settings(
    request: &VideoRequest,
    tier: &str,
    task: &str,
    conditioning: &[Conditioning],
    steps: Option<u32>,
    scheduler_shift: Option<f32>,
    turbo: Option<&sceneworks_core::minimax_h3_turbo::TurboRecipe>,
) -> Value {
    let mut raw = request.advanced.clone();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("model".to_owned(), Value::String(request.model.clone()));
    // sc-26691. The RESOLVED reference resize policy, written whether or not the caller named one:
    // a request that named none rendered under the engine's `match`, and recording that is what
    // keeps an asset made today distinguishable from a pre-sc-26691 one (which has no key and was
    // rendered under the forced short edge, i.e. `diffusers`). The arms refused a malformed value
    // before this point, so the fallback below is never the recorded answer to a bad request.
    let resize_mode = request
        .options()
        .reference_image_resize_mode()
        .unwrap_or(sceneworks_core::video_request::ReferenceImageResizeMode::Match);
    raw.insert(
        sceneworks_core::video_request::REFERENCE_IMAGE_RESIZE_MODE_KEY.to_owned(),
        Value::String(resize_mode.as_str().to_owned()),
    );
    raw.insert("fps".to_owned(), json!(request.fps));
    raw.insert("minimaxH3Tier".to_owned(), Value::String(tier.to_owned()));
    raw.insert("minimaxH3Task".to_owned(), Value::String(task.to_owned()));
    let clips = conditioning
        .iter()
        .filter(|c| matches!(c, Conditioning::ReferenceVideo { .. }))
        .count();
    let clip_soundtracks = conditioning
        .iter()
        .filter(|c| matches!(c, Conditioning::ReferenceVideo { audio: Some(_), .. }))
        .count();
    raw.insert("minimaxH3ReferenceClips".to_owned(), json!(clips));
    raw.insert(
        "minimaxH3ReferenceClipSoundtracks".to_owned(),
        json!(clip_soundtracks),
    );
    raw.insert(
        "minimaxH3Turbo".to_owned(),
        Value::String(
            turbo
                .map(|recipe| recipe.lora_id.clone())
                .unwrap_or_else(|| "off".to_owned()),
        ),
    );
    raw.insert("effectiveSteps".to_owned(), json!(steps));
    raw.insert("effectiveSchedulerShift".to_owned(), json!(scheduler_shift));
    raw.insert(
        "effectiveAudioSchedulerShift".to_owned(),
        json!(turbo
            .map(|recipe| recipe.audio_shift)
            .unwrap_or(sceneworks_core::minimax_h3_turbo::ENGINE_AUDIO_SIGMA_SHIFT)),
    );
    Value::Object(raw)
}

/// Record what the engine composed (SW-6060): the checkpoint it denoised on (`base` /
/// `reference`) and whether the request stated it, the prompt presentation, the effective RefMod
/// and guide counts, and a continuation's source clip, guide length, soundtrack and the frames the
/// engine trimmed from the output — so history, sidecars and replay say which checkpoint ran and
/// why the clip is shorter than the requested duration.
#[cfg(native_lane)]
pub(super) fn record_minimax_h3_composition(
    raw: &mut Value,
    resolution: &gen_core_h3::h3_task::H3TaskResolution,
    continuation: Option<&MinimaxH3ContinuationRecord>,
) {
    let Value::Object(raw) = raw else {
        return;
    };
    raw.insert(
        "minimaxH3Checkpoint".to_owned(),
        Value::String(minimax_h3_checkpoint_name(resolution.checkpoint).to_owned()),
    );
    raw.insert(
        "minimaxH3CheckpointExplicit".to_owned(),
        Value::Bool(resolution.explicit),
    );
    raw.insert(
        "minimaxH3Presentation".to_owned(),
        Value::String(
            match resolution.presentation {
                gen_core_h3::h3_task::H3Presentation::Text => "text",
                gen_core_h3::h3_task::H3Presentation::GroundedKeyframes => "keyframes",
                gen_core_h3::h3_task::H3Presentation::References => "references",
            }
            .to_owned(),
        ),
    );
    raw.insert(
        "minimaxH3EffectiveRefMods".to_owned(),
        json!(resolution.shape.refmods),
    );
    raw.insert(
        "minimaxH3GuideClips".to_owned(),
        json!(resolution.shape.guides),
    );
    if let Some(record) = continuation {
        raw.insert(
            "minimaxH3Continuation".to_owned(),
            json!({
                "sourceClipAssetId": record.source_clip_asset_id,
                "guideFrames": record.guide_frames,
                "soundtrack": record.soundtrack,
                "trimOverlap": record.trim_overlap,
                "trimmedHeadFrames": record.trimmed_head_frames,
                "trimmedTailFrames": record.trimmed_tail_frames,
            }),
        );
    }
}

/// `advanced.referenceImageResizeMode` mapped onto the engine's own enum (sc-26691), or `None` when
/// the request named none (gen-core then resolves `match`). Parsed and REFUSED here, like the short
/// edge beside it, so a typo costs a payload parse rather than a 53 GB text-encoder load.
#[cfg(native_lane)]
pub(super) fn minimax_h3_reference_image_resize_mode(
    options: &sceneworks_core::video_request::VideoOptions,
) -> WorkerResult<Option<gen_core::ReferenceImageResizeMode>> {
    use sceneworks_core::video_request::ReferenceImageResizeMode as Requested;
    if !options
        .reference_image_resize_mode
        .as_ref()
        .is_some_and(|mode| {
            matches!(
                mode.origin,
                sceneworks_core::resolved_options::Origin::Authored { .. }
            )
        })
    {
        return Ok(None);
    }
    let requested = options
        .reference_image_resize_mode()
        .map_err(WorkerError::InvalidPayload)?;
    Ok(Some(match requested {
        Requested::Match => gen_core::ReferenceImageResizeMode::Match,
        Requested::Max => gen_core::ReferenceImageResizeMode::Max,
        Requested::Diffusers => gen_core::ReferenceImageResizeMode::Diffusers,
    }))
}

// ---------------------------------------------------------------------------
// Reference CLIPS (sc-18650): `sourceClipAssetIds` -> `Conditioning::ReferenceVideo`.
//
// Five engine facts decide every line of the block below. All five are read off the pinned
// `mlx-gen-minimax-h3` (`crates/media/mlx-gen/mlx-gen-minimax-h3/src/reference.rs` and
// `model.rs::generate_ref2va`), not inferred from the shape of the payload:
//
//  1. **A reference does NOT bind the generated geometry.** `normalize_reference_clip` puts each
//     clip on the canvas ITS OWN aspect ratio resolves to (short edge 768, area cap 768·1344,
//     stride-32 snap) — never on the request's canvas. So this decode must NOT reuse the
//     `scale=W:H:force_original_aspect_ratio=decrease,pad=…` letterbox recipe the Wan-VACE control
//     video (`vace::load_source_video_frames`) and the LTX in-context clips
//     (`ltx::extract_clip_frames`) use: those pad to the OUTPUT dimensions, and padding a reference
//     bakes letterbox bars into media the model reads as content. Aspect is preserved and nothing
//     is padded; the engine finishes the fit.
//
//  2. **The engine resamples onto 24 fps by holding whole frames** — `ffmpeg`'s `fps` filter, which
//     the engine's own docs name as the mechanism the released model was conditioned through — and
//     that resample is the IDENTITY when the clip already carries 24 fps. So the decode asks ffmpeg
//     for `fps=24` and declares 24, rather than declaring a probed source rate and letting the
//     engine redo it. Three things follow, and each is why this direction was chosen:
//       * **VFR sources are correct.** ffmpeg resamples off real timestamps; the engine's
//         whole-frame hold assumes a constant rate, so a VFR clip declared at its *average* rate
//         would be conditioned on at the wrong speed with nothing to raise about it — the exact
//         failure `VideoReference::fps` exists to prevent.
//       * **No rate probe is needed at all**, so there is no sidecar `file.fps` to be stale or
//         absent (the seedvr2 upscale path defaults that field to 24 when missing — harmless for an
//         output rate, load-bearing for an input one).
//       * **The extracted frame count is bounded by the render**, not by the source: a 60 fps
//         10-minute clip yields the same `frames` PNGs a 24 fps 6-second one does. Declaring the
//         source rate instead would decode 36 000 frames for the engine to throw away.
//     The `fps` this arm declares stays TRUE data, not a default: it is the rate the frames handed
//     over actually carry, because this decode is what put them on it.
//
//  3. **The engine truncates the resampled clip to the generated frame count** and then encodes the
//     soundtrack whole. So the decode caps frames at the request's own `17n + 5` count AND caps the
//     soundtrack at the matching span — otherwise a 30 s soundtrack would be conditioned against
//     6 s of picture.
//
//  4. **The conditioner reads the clip at 2 fps in groups of 2**, so a clip that normalizes to
//     fewer than [`MINIMAX_H3_MIN_REFERENCE_CLIP_FRAMES`] frames is rejected — by the engine, but
//     only inside `encode_prompt_ref2va`, i.e. AFTER the 66.7 GB conditioner is mapped. It is
//     knowable from the decoded frames alone, so it is refused here instead.
//
//  5. **The engine ships no audio resampler.** `Ref2VaReferences::new` rejects any soundtrack that
//     is not already at the audio VAE's 32 kHz, at the engine boundary — "the caller resamples".
//     This is the caller.
// ---------------------------------------------------------------------------

/// The rate a reference clip is handed to the engine at — MiniMax-H3's own 24 fps, which is also
/// the only output rate it generates at.
///
/// Read off the SHARED `MINIMAX_H3_FPS` rather than retyped: the engine resamples every reference
/// onto `crate::denoise::MINIMAX_H3_FPS`, and the two being the same number is not a coincidence to
/// be maintained in two places.
#[cfg(native_lane)]
pub(super) const MINIMAX_H3_REFERENCE_CLIP_FPS: u32 =
    sceneworks_core::video_request::MINIMAX_H3_FPS;

/// The short edge the engine lays every reference clip's canvas on
/// (`mlx-gen-minimax-h3::pipeline::CANVAS_SHORT_EDGE`).
///
/// Mirrored here only as a DOWNWARD bound on what is decoded: the extraction never scales a clip
/// UP to it (the engine's `resolve_canvas_size` does its own upscale, and doing it twice only
/// costs), and never pads. Its whole job is to keep a 4K source from being materialized at 25 MB a
/// frame for a canvas that is about to throw 90% of it away.
#[cfg(native_lane)]
pub(super) const MINIMAX_H3_CANVAS_SHORT_EDGE: u32 = 768;

/// The audio VAE's rate (`mlx-gen-minimax-h3::audio_config::AUDIO_SAMPLE_RATE`). The engine has no
/// resampler and rejects anything else at its boundary, so the extraction targets it exactly.
///
/// An ALIAS of the ungated [`super::reference_audio::REFERENCE_AUDIO_SAMPLE_RATE`], not a second
/// literal: a video reference's own soundtrack (extracted here) and a standalone audio reference
/// (extracted by `super::reference_audio`, which cannot see this backend-gated module) are checked
/// against the SAME engine constant, so they can never drift apart.
#[cfg(native_lane)]
pub(super) const MINIMAX_H3_AUDIO_SAMPLE_RATE: u32 =
    super::reference_audio::REFERENCE_AUDIO_SAMPLE_RATE;

/// Channels a reference soundtrack is extracted at — stereo, the shape the joint model both emits
/// and was conditioned on.
///
/// **A constraint, not a choice (sc-24070).** The `ref2va` packed layout reserves soundtrack rows
/// for exactly this many channels regardless of what the reference carries, so any other width is
/// refused deep inside the denoise loop. An ALIAS of the ungated
/// [`super::reference_audio::REFERENCE_AUDIO_CHANNELS`], which records the measurement, for the
/// same anti-drift reason [`MINIMAX_H3_AUDIO_SAMPLE_RATE`] is one.
#[cfg(native_lane)]
pub(super) const MINIMAX_H3_REFERENCE_AUDIO_CHANNELS: u32 =
    super::reference_audio::REFERENCE_AUDIO_CHANNELS as u32;

/// Fewest 24 fps frames a reference clip may normalize to — **13**.
///
/// DERIVED, not picked. The conditioner samples the normalized clip at `VIDEO_SAMPLE_FPS = 2` and
/// merges the sampled frames in groups of `VISION_TEMPORAL_PATCH = 2`, so the stride is
/// `24 / 2 = 12` and a clip must reach the second sampled frame: `round(1 · 12) + 1 = 13` frames,
/// 0.5417 s. `sample_video_condition_frames` computes the identical bound and refuses below it,
/// because a merged group repeating a single frame is not a shape the released model ever saw.
///
/// It is re-derived here from its three inputs rather than written as a literal so a fine-tune that
/// moved either rate would move this with it.
#[cfg(native_lane)]
pub(super) const MINIMAX_H3_MIN_REFERENCE_CLIP_FRAMES: usize = {
    // `VIDEO_SAMPLE_FPS = 2.0`, `VISION_TEMPORAL_PATCH = 2`.
    let sample_fps = 2usize;
    let temporal_patch = 2usize;
    let stride = MINIMAX_H3_REFERENCE_CLIP_FPS as usize / sample_fps;
    (temporal_patch - 1) * stride + 1
};

/// The area budget the engine fits every canvas inside
/// (`mlx-gen-minimax-h3::pipeline::CANVAS_MAX_PIXELS`, `768 · 1344 = 1_032_192`).
///
/// The SHORT edge alone does not bound the picture: at 16:9 a 768-short-edge canvas is 768 x 1365,
/// already over budget, and the engine's `resolve_canvas_size` scales BOTH edges by
/// `sqrt(max_pixels / area)` once the area exceeds this. Mirrored here for the same reason
/// [`MINIMAX_H3_CANVAS_SHORT_EDGE`] is — as a downward bound on what is materialized, so a
/// cinemascope source is not decoded to a PNG sequence the engine is about to shrink anyway.
/// Tied to the pinned engine's own const by
/// `minimax_h3_reference_clip_filter_never_pads_or_upscales`.
#[cfg(native_lane)]
pub(super) const MINIMAX_H3_CANVAS_MAX_PIXELS: u32 = MINIMAX_H3_CANVAS_SHORT_EDGE * 1344;

/// The widest aspect ratio, either way up, that MiniMax-H3 reads a reference at —
/// `keyframe::MAX_ASPECT_RATIO`, i.e. 1:4 to 4:1. Checked per decoded clip so a panoramic source is
/// refused from the asset instead of from inside `Ref2VaReferences::new` after the decode has
/// already been paid for.
#[cfg(native_lane)]
pub(super) const MINIMAX_H3_MAX_REFERENCE_ASPECT: f64 = 4.0;

/// The `-vf` chain a reference clip is extracted through.
///
/// `fps` FIRST, then `scale` — the resample is the cheaper filter and running it first means the
/// scaler only ever touches frames that survive. The scale expression is deliberately NOT one of
/// the `force_original_aspect_ratio` forms used elsewhere in this crate:
///
/// * it caps the SHORT edge (whichever that is) at `short_edge`, where
///   `force_original_aspect_ratio=decrease` caps the LONG one — which would hand the engine a clip
///   below its canvas for it to upscale back, losing detail for nothing;
/// * it ALSO caps the area at `max_pixels`, because the short edge alone does not bound the
///   picture. Both bounds are the engine's, and they are combined the way its own
///   `resolve_canvas_size` combines them: lay the short edge at `short_edge`, then, if the implied
///   area is over budget, scale by `sqrt(max_pixels / area)`. Solved for the constrained axis that
///   is `min(short, sqrt(max_pixels · short_side / long_side))` — the same number, spelled as one
///   expression. Past 1.75:1 (`max_pixels / short_edge²`) the area term is the binding one, so a
///   2.39:1 source is no longer materialized ~36% over the canvas the engine will refit it to;
/// * it never scales UP (`min(…)`), because the engine's own canvas resolver upscales a small
///   source anyway and doing it here first would only interpose a second resampler;
/// * it pads NOTHING. See fact 1: a reference does not bind the canvas, so letterbox bars added
///   here would be conditioned on as picture.
///
/// `-1` (not `-2`) on the free axis: the output is a PNG sequence with no chroma subsampling to
/// satisfy, so the aspect ratio is preserved to the nearest whole pixel rather than the nearest
/// even one. The engine snaps to a 32 multiple regardless — which is also why the `sqrt` result is
/// left unsnapped here: this is a materialization bound, not a canvas decision.
#[cfg(native_lane)]
pub(super) fn minimax_h3_reference_clip_filter(
    fps: u32,
    short_edge: u32,
    max_pixels: u32,
) -> String {
    // Landscape constrains the height, portrait the width; the free axis rides `-1`.
    let landscape_h = format!("min(min(ih,{short_edge}),sqrt({max_pixels}*ih/iw))");
    let portrait_w = format!("min(min(iw,{short_edge}),sqrt({max_pixels}*iw/ih))");
    format!(
        "fps={fps},scale='if(gte(iw,ih),-1,{portrait_w})':'if(gte(iw,ih),{landscape_h},-1)',format=rgb24"
    )
}

/// Whether the ffmpeg run whose stderr this is read an INPUT that carries an audio stream.
///
/// Parsed off the extraction's own stderr rather than from a separate probe pass: ffmpeg always
/// prints the full input stream listing, so the answer is free once the frames have been pulled and
/// there is no second spawn (and no `ffprobe`, which the desktop bundle does not ship — see
/// `media_jobs::probe_source_frame_count`).
///
/// Scoped to the INPUT section on purpose. `Stream #…: Audio:` also appears under `Output #…` when
/// a command writes audio, and a parser that read the whole buffer would answer a different
/// question the moment this chain grows an audio output.
#[cfg(all(test, native_lane))]
pub(super) fn minimax_h3_clip_input_has_audio(stderr: &str) -> bool {
    let mut input = MinimaxH3InputStreams::default();
    for line in stderr.lines() {
        input.read_line(line);
    }
    input.audio
}

#[cfg(native_lane)]
use crate::media_jobs::FfmpegInputStreams as MinimaxH3InputStreams;

/// Refuse a decoded reference clip whose SHAPE the engine cannot condition on — from the frames
/// alone, before a single weight is read.
///
/// Both rules are the engine's own, and both would otherwise fire late: the frame floor from inside
/// `encode_prompt_ref2va` with the 66.7 GB conditioner already mapped, the aspect bound from
/// `Ref2VaReferences::new` after every clip in the request has been decoded. Neither is a NEW gate —
/// they are the same two refusals, moved to the first layer that can see the evidence, and worded
/// for someone holding the asset rather than the checkpoint.
///
/// What is deliberately NOT refused here: a clip LONGER than the render. The engine truncates it,
/// that truncation is defined behaviour, and the extraction below has already stopped pulling
/// frames at the render's own count — so "too long" is not an error shape, it is the normal one.
#[cfg(native_lane)]
pub(super) fn minimax_h3_validate_reference_clip(
    model: &str,
    asset_id: &str,
    frames: &[Image],
) -> WorkerResult<()> {
    let Some(first) = frames.first() else {
        return Err(WorkerError::InvalidPayload(format!(
            "{model}: source clip {asset_id} produced no decodable frames, so there is nothing to \
             condition on. No output was produced."
        )));
    };
    if frames.len() < MINIMAX_H3_MIN_REFERENCE_CLIP_FRAMES {
        let seconds =
            MINIMAX_H3_MIN_REFERENCE_CLIP_FRAMES as f64 / f64::from(MINIMAX_H3_REFERENCE_CLIP_FPS);
        return Err(WorkerError::InvalidPayload(format!(
            "{model}: source clip {asset_id} is {} frames long at {} fps, but a reference clip is \
             read by the conditioner in merged pairs and must run at least \
             {MINIMAX_H3_MIN_REFERENCE_CLIP_FRAMES} frames ({seconds:.2} s). Supply a longer clip, \
             or send a still from it as a reference image instead. No output was produced.",
            frames.len(),
            MINIMAX_H3_REFERENCE_CLIP_FPS,
        )));
    }
    if first.width == 0 || first.height == 0 {
        return Err(WorkerError::InvalidPayload(format!(
            "{model}: source clip {asset_id} decoded to {}x{} frames. No output was produced.",
            first.width, first.height
        )));
    }
    let (w, h) = (f64::from(first.width), f64::from(first.height));
    if w > MINIMAX_H3_MAX_REFERENCE_ASPECT * h || h > MINIMAX_H3_MAX_REFERENCE_ASPECT * w {
        return Err(WorkerError::InvalidPayload(format!(
            "{model}: source clip {asset_id} is {}x{}, outside the 1:4 to 4:1 range MiniMax-H3 \
             reads a reference at. Crop it to a less extreme aspect ratio. No output was produced.",
            first.width, first.height
        )));
    }
    Ok(())
}

/// Trim one `sourceClipAssetIds` entry, refusing a blank one before it becomes a path component.
///
/// **Defense-in-depth behind the parser, not a reachable payload refusal.** `VideoRequest`'s
/// `string_list` already trims every entry and DROPS the blank ones, so an HTTP payload cannot
/// carry a blank id this far — `sceneworks-core::video_request`'s list parser pins that. It is kept because this arm is also reachable from
/// producers that never touch that parser (a job row replayed from an older schema, a hand-built
/// `VideoRequest`), where an empty id would otherwise resolve to the project directory itself
/// rather than to a clip. Split out of [`resolve_minimax_h3_clip_conditioning`] so the refusal is
/// callable — and therefore testable — without an `ApiClient`, a `Settings` and a `JobSnapshot`.
#[cfg(native_lane)]
pub(super) fn minimax_h3_clip_asset_id<'a>(
    model: &str,
    asset_id: &'a str,
) -> WorkerResult<&'a str> {
    let asset_id = asset_id.trim();
    if asset_id.is_empty() {
        return Err(WorkerError::InvalidPayload(format!(
            "{model}: sourceClipAssetIds must not contain blank ids."
        )));
    }
    Ok(asset_id)
}

/// Decode `request.source_clip_asset_ids` into ordered [`Conditioning::ReferenceVideo`] entries.
///
/// One ffmpeg pass per clip for the picture, plus one more ONLY when that pass's stderr says the
/// source actually carries audio. Both go through the shared [`run_ffmpeg`]/
/// [`crate::media_jobs::run_ffmpeg_capture_stderr`] runners, so the job keeps heart-beating and
/// stays cancellable while a long clip is walked — the same lifecycle every other clip reader in
/// this crate gets, rather than a private `Command`.
///
/// # The soundtrack is carried, not dropped
///
/// A video reference's own soundtrack rides `VideoReference::audio` and is conditioned on as THAT
/// reference's own — rotary-aligned with its video rows, sharing their origin, consuming an
/// `<Audio j>` label but NOT one of the three standalone audio-reference slots. Dropping it would
/// silently substitute "condition on motion alone" for the request the caller made, on media they
/// supplied; re-sending it as a separate `ReferenceAudio` would substitute a standalone reference
/// with its own rotary slot. Neither is the same request. It is recorded in `rawSettings` because
/// it is otherwise invisible in the output.
///
/// `frames` is the render's own `17n + 5` count, so a clip is never decoded past the point the
/// engine would truncate it, and the soundtrack is cut to the matching span.
#[cfg(native_lane)]
pub(super) async fn resolve_minimax_h3_clip_conditioning(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    frames: u32,
) -> WorkerResult<Vec<Conditioning>> {
    let mut conditioning = Vec::with_capacity(request.source_clip_asset_ids.len());
    for (index, asset_id) in request.source_clip_asset_ids.iter().enumerate() {
        let asset_id = minimax_h3_clip_asset_id(&request.model, asset_id)?;
        let clip_path = super::ltx::resolve_clip_media_path(
            settings,
            &request.project_id,
            asset_id,
            project_path,
        )?;
        let work_dir = minimax_h3_decode_scratch_dir(&job.id, Some(index))?;
        let decoded = minimax_h3_decode_reference_clip(
            api,
            settings,
            job,
            request,
            asset_id,
            &clip_path,
            work_dir.path(),
            frames,
        )
        .await;
        let _ = tokio::task::spawn_blocking(move || work_dir.close()).await;
        conditioning.push(decoded?);
    }
    Ok(conditioning)
}

/// Scratch space is unique per decode, even when two workers resolve the same job ID.
/// The guard owns cleanup on success, cancellation, error, or unwind.
#[cfg(native_lane)]
pub(super) fn minimax_h3_decode_scratch_dir(
    job_id: &str,
    reference_index: Option<usize>,
) -> std::io::Result<tempfile::TempDir> {
    let job_id = safe_download_dir(job_id);
    let prefix = match reference_index {
        Some(index) => format!("sw-minimax-h3-ref-{job_id}-{index}-"),
        None => format!("sw-minimax-h3-guide-{job_id}-"),
    };
    tempfile::Builder::new().prefix(&prefix).tempdir()
}

/// One clip: extract, load, validate, and pair with its soundtrack. Split out of
/// [`resolve_minimax_h3_clip_conditioning`] only so the caller can drop the scratch directory on
/// EVERY exit — including the refusals, which are the paths most likely to leave a multi-hundred-MB
/// PNG sequence behind.
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
async fn minimax_h3_decode_reference_clip(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    asset_id: &str,
    clip_path: &Path,
    work_dir: &Path,
    frames: u32,
) -> WorkerResult<Conditioning> {
    let pattern = work_dir.join("ref_%05d.png");
    let ctx = FfmpegContext::new(api, settings, &job.id, CANCEL_MESSAGE);
    let capture = crate::media_jobs::run_ffmpeg_with_stderr(
        vec![
            "ffmpeg".to_owned(),
            "-nostdin".to_owned(),
            "-y".to_owned(),
            "-i".to_owned(),
            clip_path.display().to_string(),
            "-map".to_owned(),
            "0:v:0".to_owned(),
            "-vf".to_owned(),
            minimax_h3_reference_clip_filter(
                MINIMAX_H3_REFERENCE_CLIP_FPS,
                MINIMAX_H3_CANVAS_SHORT_EDGE,
                MINIMAX_H3_CANVAS_MAX_PIXELS,
            ),
            // Never more picture than the engine would keep (fact 3).
            "-frames:v".to_owned(),
            frames.to_string(),
            "-start_number".to_owned(),
            "0".to_owned(),
            pattern.display().to_string(),
        ],
        Some(ctx),
        |pipe| {
            sceneworks_core::media_process::read_stderr_lines(
                pipe,
                MinimaxH3InputStreams::default(),
                MinimaxH3InputStreams::read_line,
            )
        },
    )
    .await?;

    let decoded = minimax_h3_load_reference_frames(work_dir.to_path_buf()).await?;
    minimax_h3_validate_reference_clip(&request.model, asset_id, &decoded)?;

    let audio = if capture.data.audio {
        let wav = work_dir.join("ref_audio.wav");
        let ctx = FfmpegContext::new(api, settings, &job.id, CANCEL_MESSAGE);
        run_ffmpeg(
            vec![
                "ffmpeg".to_owned(),
                "-nostdin".to_owned(),
                "-y".to_owned(),
                "-i".to_owned(),
                clip_path.display().to_string(),
                "-map".to_owned(),
                "0:a:0".to_owned(),
                "-vn".to_owned(),
                // The engine ships no resampler and refuses anything but its VAE's rate (fact 5).
                "-ar".to_owned(),
                MINIMAX_H3_AUDIO_SAMPLE_RATE.to_string(),
                "-ac".to_owned(),
                MINIMAX_H3_REFERENCE_AUDIO_CHANNELS.to_string(),
                // `read_wav_pcm16` reads PCM s16 only.
                "-c:a".to_owned(),
                "pcm_s16le".to_owned(),
                // Cut to the span of the picture that was actually kept — the engine encodes the
                // whole track, so an untrimmed soundtrack would be conditioned against a clip it is
                // five times longer than (fact 3). The shared `picture_bound_seconds` is the same
                // frames -> seconds bound the seedvr2 mux uses.
                "-t".to_owned(),
                picture_bound_seconds(decoded.len(), MINIMAX_H3_REFERENCE_CLIP_FPS),
                wav.display().to_string(),
            ],
            Some(ctx),
        )
        .await?;
        Some(crate::audio_jobs::read_wav_pcm16(&wav)?)
    } else {
        None
    };

    Ok(Conditioning::ReferenceVideo {
        frames: decoded,
        // TRUE data, not a default: `-vf fps=…` above put the frames on exactly this rate, so the
        // engine's resample is the identity rather than a second opinion (fact 2).
        fps: MINIMAX_H3_REFERENCE_CLIP_FPS as f32,
        audio,
    })
}

/// Load an extracted `ref_%05d.png` sequence into engine [`Image`]s, in frame order, off the async
/// runtime.
///
/// **`paths.sort()` is what makes the order the clip's order**, and the zero-padded `%05d` pattern
/// is what makes the lexical sort the numeric one. Frame order is the one property of a motion
/// reference that is completely invisible in the rendered output when it is wrong — a shuffled
/// reference still renders a plausible clip — which is why it is asserted directly by
/// `minimax_h3_reference_clip_frames_keep_source_order`.
#[cfg(native_lane)]
pub(super) async fn minimax_h3_load_reference_frames(
    work_dir: PathBuf,
) -> WorkerResult<Vec<Image>> {
    crate::load_progress::spawn_blocking(move || -> WorkerResult<Vec<Image>> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&work_dir)?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("png"))
            .collect();
        paths.sort();
        let mut frames = Vec::with_capacity(paths.len());
        for path in paths {
            let decoded = crate::image_decode::decode_image_any(&path)
                .map_err(|error| {
                    WorkerError::InvalidPayload(format!(
                        "reference clip frame {}: {error}",
                        path.display()
                    ))
                })?
                .to_rgb8();
            frames.push(Image {
                width: decoded.width(),
                height: decoded.height(),
                pixels: decoded.into_raw(),
            });
        }
        Ok(frames)
    })
    .await
    .map_err(|error| task_join_error("reference clip frame decode task", error))?
}

/// The engine task a resolved conditioning list denoises as on `checkpoint` — resolved by the
/// engine's OWN resolver (`gen_core_h3::h3_task::conditioning_task`, which both engines'
/// `generate` call), from the SAME input the engine resolves it from: the conditioning itself and
/// the explicit catalog checkpoint (`None` only for an imported checkpoint, which the engine
/// derives). A zero-strength RefMod injects nothing and so does not count.
///
/// Reading the conditioning rather than the request is what makes the record honest: if the
/// assembly ever dropped a reference, keyframe or guide, the recorded task and checkpoint would
/// change with it instead of continuing to claim what the payload asked for. A composition the
/// engine would refuse (native references on `Base`) is refused here, before any weight is read.
#[cfg(native_lane)]
pub(super) fn minimax_h3_task(
    conditioning: &[Conditioning],
    composition: Option<&gen_core::refmod::RefModComposition>,
    checkpoint: Option<gen_core::H3Checkpoint>,
) -> WorkerResult<gen_core_h3::h3_task::H3TaskResolution> {
    gen_core_h3::h3_task::conditioning_task(conditioning, composition, checkpoint)
        .map_err(|error| WorkerError::InvalidPayload(error.to_string()))
}

/// The recorded name of a resolved task (`t2va` / `fl2va` / `ref2va`).
#[cfg(native_lane)]
pub(super) fn minimax_h3_task_name(task: gen_core_h3::h3_task::H3Task) -> &'static str {
    match task {
        gen_core_h3::h3_task::H3Task::T2va => "t2va",
        gen_core_h3::h3_task::H3Task::Fl2va => "fl2va",
        gen_core_h3::h3_task::H3Task::Ref2va => "ref2va",
    }
}

/// The recorded name of a checkpoint (`base` / `reference`) — the same spelling
/// `sceneworks_core::options::h3_composition::minimax_h3_catalog_checkpoint_name` uses.
#[cfg(native_lane)]
pub(super) fn minimax_h3_checkpoint_name(checkpoint: gen_core::H3Checkpoint) -> &'static str {
    match checkpoint {
        gen_core::H3Checkpoint::Base => "base",
        gen_core::H3Checkpoint::Reference => "reference",
    }
}

/// What a clip continuation (SW-6060) resolved to, for the record: the source clip, how many of its
/// frames guide the render, whether its soundtrack rode along, and the frames trimmed from the
/// output's head (video and audio together, by the engine).
#[cfg(native_lane)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct MinimaxH3ContinuationRecord {
    pub(super) source_clip_asset_id: String,
    pub(super) guide_frames: usize,
    pub(super) soundtrack: bool,
    pub(super) trim_overlap: bool,
    pub(super) trimmed_head_frames: usize,
    pub(super) trimmed_tail_frames: usize,
}

/// Check every guide clip in `conditioning` against the engine's own guide arithmetic
/// (`gen_core_h3::h3_task::plan_guides` + `output_trim`, which both engines run) at the render's
/// frame count, so a guide the engine would refuse — out of range, longer than the clip, a trim
/// that leaves nothing, an audio-only guide asked to trim, a soundtrack at the wrong rate — is a
/// typed payload error before any weight is read. Returns the resolved output trim.
#[cfg(native_lane)]
pub(super) fn validate_minimax_h3_guides(
    conditioning: &[Conditioning],
    frames: u32,
) -> Result<gen_core_h3::h3_task::OutputTrim, String> {
    let num_frames = usize::try_from(frames).unwrap_or(usize::MAX);
    let guides = gen_core_h3::h3_task::request_guides(conditioning);
    let plans = gen_core_h3::h3_task::plan_guides(&guides, num_frames)
        .map_err(|error| format!("MiniMax-H3 continuation: {error}"))?;
    gen_core_h3::h3_task::output_trim(&plans, num_frames)
        .map_err(|error| format!("MiniMax-H3 continuation: {error}"))
}

/// The guide clip a continuation conditions on (SW-6060): the source clip's last `anchor_frames`
/// frames (resampled to H3's 24 fps and bounded like a reference clip) and the soundtrack over
/// the same span (32 kHz stereo, the audio VAE's own rate — the engine has no resampler), anchored
/// at frame 0 — upstream `MiniMaxH3AddGuide`, the shape the engine documents for "continuing a
/// clip". `trim_overlap` asks the engine to drop those guided frames and their audio from the
/// output, so the asset is the continuation alone and follows the source without a repeat.
///
/// Pure (decoded media in, conditioning out) so the anchor and frame selection are testable
/// without ffmpeg. Fewer frames than requested is REFUSED, never cropped: the engine would keep a
/// shorter `17k + 5` prefix and silently weaken the motion context the caller chose.
#[cfg(native_lane)]
pub(super) fn minimax_h3_guide_clip(
    model: &str,
    source_clip_asset_id: &str,
    mut frames: Vec<Image>,
    audio: Option<gen_core::AudioTrack>,
    continuation: sceneworks_core::options::h3_composition::MinimaxH3Continuation,
) -> WorkerResult<Conditioning> {
    let anchor = usize::try_from(continuation.anchor_frames).unwrap_or(usize::MAX);
    if frames.len() < anchor {
        return Err(WorkerError::InvalidPayload(format!(
            "{model}: source clip {source_clip_asset_id} has {} frames at 24 fps, fewer than the \
             {anchor} the continuation guide keeps. Lower advanced.motionAnchorFrames or continue a \
             longer clip.",
            frames.len()
        )));
    }
    let tail = frames.split_off(frames.len() - anchor);
    Ok(Conditioning::GuideClip {
        frames: tail,
        audio: audio.filter(|track| !track.samples.is_empty()),
        frame_idx: 0,
        trim_overlap: continuation.trim_overlap,
    })
}

/// Decode `request.source_clip_asset_id`'s tail into the continuation guide clip, or `None` when
/// the request is not a continuation. See [`minimax_h3_decode_guide_clip`] for the passes; all of
/// them go through the shared lifecycle-owning ffmpeg runners (heartbeat, cancellation, deadline)
/// and one scratch directory that is removed on every exit, refusals included.
#[cfg(native_lane)]
pub(super) async fn resolve_minimax_h3_continuation(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
) -> WorkerResult<Option<Conditioning>> {
    if request.mode != "extend_clip" {
        return Ok(None);
    }
    let continuation = request
        .minimax_h3_continuation()
        .map_err(|error| WorkerError::InvalidPayload(format!("{}: {error}", request.model)))?;
    let asset_id = request.source_clip_asset_id.as_deref().ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "{}: extend_clip needs sourceClipAssetId (the clip to continue).",
            request.model
        ))
    })?;
    let asset_id = minimax_h3_clip_asset_id(&request.model, asset_id)?;
    let clip_path =
        super::ltx::resolve_clip_media_path(settings, &request.project_id, asset_id, project_path)?;
    let work_dir = minimax_h3_decode_scratch_dir(&job.id, None)?;
    let decoded = minimax_h3_decode_guide_clip(
        api,
        settings,
        job,
        &request.model,
        asset_id,
        &clip_path,
        work_dir.path(),
        continuation,
    )
    .await;
    let _ = tokio::task::spawn_blocking(move || work_dir.close()).await;
    let guide = decoded?;
    // SW-6060 review: the engine cover-crops a guide onto the canvas, so a source whose aspect
    // differs from the render would silently reframe at the seam. Refused here, from the decoded
    // frames, before any weight is read.
    if let Conditioning::GuideClip { frames, .. } = &guide {
        if let Some(first) = frames.first() {
            if let Some(message) =
                sceneworks_core::options::h3_composition::minimax_h3_guide_aspect_error(
                    &request.model,
                    first.width,
                    first.height,
                    request.width,
                    request.height,
                )
            {
                return Err(WorkerError::InvalidPayload(message));
            }
        }
    }
    Ok(Some(guide))
}

/// The end of a clip's VIDEO stream, in seconds on the input's own timeline (the one `-ss` seeks
/// on), from a stream-copied `framecrc` listing of its packets: `max(pts + duration)` across
/// packets, in the listing's `#tb` time base. A packet with no duration is given the median
/// spacing of the packet timestamps. `None` when no packet carries a usable timestamp.
///
/// Read from the video stream itself, never from the container's duration: a container written
/// without one (a streamed Matroska/WebM) has none to seek from, and one whose AUDIO outlasts its
/// video reports the audio's end, which would put the guide in a stretch with no picture.
#[cfg(native_lane)]
pub(super) fn minimax_h3_video_end_seconds(framecrc: &str) -> Option<f64> {
    let mut time_base: Option<(f64, f64)> = None;
    let mut packets: Vec<(i64, i64)> = Vec::new();
    for line in framecrc.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("#tb ") {
            // `#tb 0: 1/12800`
            let fraction = rest.split(':').nth(1)?.trim();
            let (num, den) = fraction.split_once('/')?;
            time_base = Some((num.trim().parse().ok()?, den.trim().parse().ok()?));
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < 4 {
            continue;
        }
        let (Ok(pts), Ok(duration)) = (fields[2].parse::<i64>(), fields[3].parse::<i64>()) else {
            continue;
        };
        if pts == i64::MIN {
            continue;
        }
        packets.push((pts, duration));
    }
    let (num, den) = time_base?;
    if den == 0.0 || packets.is_empty() {
        return None;
    }
    let mut stamps: Vec<i64> = packets.iter().map(|(pts, _)| *pts).collect();
    stamps.sort_unstable();
    stamps.dedup();
    let mut gaps: Vec<i64> = stamps
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|g| *g > 0)
        .collect();
    gaps.sort_unstable();
    let median_gap = gaps.get(gaps.len() / 2).copied();
    let end = packets
        .iter()
        .filter_map(|(pts, duration)| {
            let duration = if *duration > 0 {
                Some(*duration)
            } else {
                median_gap
            }?;
            pts.checked_add(duration)
        })
        .max()?;
    let seconds = end as f64 * num / den;
    (seconds.is_finite() && seconds > 0.0).then_some(seconds)
}

/// Decode a continuation's guide: the last `anchor_frames` frames of the source clip at H3's 24 fps
/// and the soundtrack over EXACTLY the time those frames cover.
///
/// 1. **Where the picture ends** — a stream-copy `framecrc` pass over the video packets (no
///    decode, so a long clip costs only its packet listing): [`minimax_h3_video_end_seconds`].
///    Refused with an actionable error when no video timestamp can be read.
/// 2. **The picture tail** — an input seek to one second before the guide span, then the
///    reference-clip filter (`fps=24`, the canvas-bounded scale). Only that stretch is decoded and
///    written; the last `anchor_frames` frames are kept, so the guide ends on the clip's last frame
///    whatever the source rate (CFR, NTSC 30000/1001, VFR).
/// 3. **The soundtrack**, only when the source has an audio stream — the SAME time range the guide
///    frames cover, `[video_end - anchor/24, video_end)`, seeked on the input timeline, resampled
///    to the audio VAE's 32 kHz stereo, padded at the start (`first_pts=0`, an audio stream that
///    begins late) and at the end (`apad`, audio that stops early) and cut to the span, so every
///    guide has exactly `anchor/24 · 32000` samples per channel aligned to its pictures. Audio
///    that outlasts the video is never reached.
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn minimax_h3_decode_guide_clip(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    model: &str,
    asset_id: &str,
    clip_path: &Path,
    work_dir: &Path,
    continuation: sceneworks_core::options::h3_composition::MinimaxH3Continuation,
) -> WorkerResult<Conditioning> {
    let fps = f64::from(MINIMAX_H3_REFERENCE_CLIP_FPS);
    let span_seconds = f64::from(continuation.anchor_frames) / fps;
    let clip = clip_path.display().to_string();

    let packets = work_dir.join("video_packets.crc");
    let ctx = FfmpegContext::new(api, settings, &job.id, CANCEL_MESSAGE);
    run_ffmpeg(
        vec![
            "ffmpeg".to_owned(),
            "-nostdin".to_owned(),
            "-y".to_owned(),
            "-i".to_owned(),
            clip.clone(),
            "-map".to_owned(),
            "0:v:0".to_owned(),
            "-c".to_owned(),
            "copy".to_owned(),
            "-f".to_owned(),
            "framecrc".to_owned(),
            packets.display().to_string(),
        ],
        Some(ctx),
    )
    .await?;
    let listing = tokio::fs::read_to_string(&packets).await?;
    let video_end = minimax_h3_video_end_seconds(&listing).ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "{model}: cannot tell where the picture of source clip {asset_id} ends (its video \
             stream carries no readable timestamps), so its last frames cannot be found. Re-export \
             or remux the clip (for example to MP4) and continue that."
        ))
    })?;

    let pattern = work_dir.join("guide_%05d.png");
    let seek = (video_end - span_seconds - 1.0).max(0.0);
    let ctx = FfmpegContext::new(api, settings, &job.id, CANCEL_MESSAGE);
    let capture = crate::media_jobs::run_ffmpeg_with_stderr(
        vec![
            "ffmpeg".to_owned(),
            "-nostdin".to_owned(),
            "-y".to_owned(),
            "-ss".to_owned(),
            format!("{seek:.6}"),
            "-i".to_owned(),
            clip.clone(),
            "-map".to_owned(),
            "0:v:0".to_owned(),
            "-vf".to_owned(),
            minimax_h3_reference_clip_filter(
                MINIMAX_H3_REFERENCE_CLIP_FPS,
                MINIMAX_H3_CANVAS_SHORT_EDGE,
                MINIMAX_H3_CANVAS_MAX_PIXELS,
            ),
            "-start_number".to_owned(),
            "0".to_owned(),
            pattern.display().to_string(),
        ],
        Some(ctx),
        |pipe| {
            sceneworks_core::media_process::read_stderr_lines(
                pipe,
                MinimaxH3InputStreams::default(),
                MinimaxH3InputStreams::read_line,
            )
        },
    )
    .await?;
    let frames = minimax_h3_load_reference_frames(work_dir.to_path_buf()).await?;

    let audio = if capture.data.audio {
        let wav = work_dir.join("guide_audio.wav");
        let audio_start = (video_end - span_seconds).max(0.0);
        let ctx = FfmpegContext::new(api, settings, &job.id, CANCEL_MESSAGE);
        run_ffmpeg(
            vec![
                "ffmpeg".to_owned(),
                "-nostdin".to_owned(),
                "-y".to_owned(),
                "-ss".to_owned(),
                format!("{audio_start:.6}"),
                "-i".to_owned(),
                clip,
                "-map".to_owned(),
                "0:a:0".to_owned(),
                "-vn".to_owned(),
                "-af".to_owned(),
                format!(
                    "aresample={MINIMAX_H3_AUDIO_SAMPLE_RATE}:first_pts=0,apad,\
                     atrim=end_sample={}",
                    minimax_h3_guide_audio_samples(continuation.anchor_frames)
                ),
                "-ac".to_owned(),
                MINIMAX_H3_REFERENCE_AUDIO_CHANNELS.to_string(),
                "-c:a".to_owned(),
                "pcm_s16le".to_owned(),
                wav.display().to_string(),
            ],
            Some(ctx),
        )
        .await?;
        Some(crate::audio_jobs::read_wav_pcm16(&wav)?)
    } else {
        None
    };
    minimax_h3_guide_clip(model, asset_id, frames, audio, continuation)
}

/// The samples per channel a guide's soundtrack carries: exactly the time its frames cover at the
/// audio VAE's rate (`anchor / 24 · 32000`, rounded).
#[cfg(native_lane)]
pub(super) fn minimax_h3_guide_audio_samples(anchor_frames: u32) -> u64 {
    (u64::from(anchor_frames) * u64::from(MINIMAX_H3_AUDIO_SAMPLE_RATE)
        + u64::from(MINIMAX_H3_REFERENCE_CLIP_FPS) / 2)
        / u64::from(MINIMAX_H3_REFERENCE_CLIP_FPS)
}

/// Build the MiniMax-H3 conditioning from the (already loaded) media — the PURE shape decision.
///
/// Kept pure (loaded media in, conditioning out) so the two things that are invisible in the output
/// when wrong — the keyframe ANCHOR INDEX and the reference ORDER — are unit-testable without a
/// GPU, weights, or on-disk assets.
///
/// **Anchor indices.** `frame_idx: 0` is the first frame; the last frame is the EXPLICIT
/// `frames - 1` (sc-26691). Both engines now resolve indices through ONE shared contract,
/// `gen_core_h3::h3_keyframe::resolve_keyframe_slots` (inference #1405): `0` is First,
/// `num_frames - 1` or `-1` is Last, and anything else is a typed `KeyframeIndexError`. Before
/// that the Candle engine clamped `-1` to the FIRST frame (`frame_idx.max(0)`) and every CUDA
/// `first_last_frame` job failed with "both keyframes anchor First". `frames - 1` is kept anyway: it
/// is the spelling every engine revision has read as Last, and [`validate_minimax_h3_keyframes`]
/// checks it against the shared contract before the job loads anything. It cannot drift from the
/// engine's own count: `frames` is exactly the value this arm hands the engine as `VideoGenInput::frames`,
/// which the shared funnel forwards as `GenerationRequest::frames = Some(frames)` and both engines'
/// `resolve_request_frames` take verbatim. `strength: 1.0` fully pins the frame,
/// which is the only meaning first/last-frame conditioning has here (the engine pins anchor rows at
/// its own conditioning timestep and does not read this value).
///
/// **Reference order is semantic, not incidental.** The engine labels references `<Picture i>` /
/// `<Video k>` / `<Audio j>` in list order and advances one shared rotary clock across them, so
/// re-ordering the list changes the render. Images, then clips, then audio — and that grouping is
/// THIS function's choice, not the engine's. It is the only order the payload can express
/// (`referenceAssetIds`, `sourceClipAssetIds` and `referenceAudioAssetIds` are three separate lists
/// with no interleaving), so the worker has to pick one; the engine's `request_references`
/// (`mlx-gen-minimax-h3/src/model.rs:637` at pin `f17c82544`) then walks the conditioning LIST in
/// the order it arrives, matching each entry on its variant and pushing it straight onto one
/// `Vec<Ref2VaReference>`. It does NOT re-group by kind — there is no images-then-clips-then-audio
/// pass on that side to agree with. So whatever order this builds is the order that is labelled and
/// rotary-clocked, which is exactly why the grouping is stated here rather than left incidental.
/// The caller's order WITHIN each list is preserved exactly.
#[cfg(native_lane)]
pub(super) fn minimax_h3_conditioning(
    frames: u32,
    first_frame: Option<Image>,
    last_frame: Option<Image>,
    reference_images: Vec<Image>,
    reference_clips: Vec<Conditioning>,
    reference_audio: Vec<Conditioning>,
) -> Vec<Conditioning> {
    let mut conditioning = Vec::new();
    if let Some(image) = first_frame {
        conditioning.push(Conditioning::Keyframe {
            image,
            frame_idx: 0,
            strength: 1.0,
        });
    }
    if let Some(image) = last_frame {
        conditioning.push(Conditioning::Keyframe {
            image,
            frame_idx: minimax_h3_last_frame_index(frames),
            strength: 1.0,
        });
    }
    for image in reference_images {
        conditioning.push(Conditioning::Reference {
            image,
            strength: None,
        });
    }
    conditioning.extend(reference_clips);
    conditioning.extend(reference_audio);
    conditioning
}

/// The explicit index of the LAST output frame for a `frames`-long render — see
/// [`minimax_h3_conditioning`] for why this is never `-1`. Saturates rather than wrapping: a
/// zero/oversized count is refused by the engine's own geometry check, and must not turn into an
/// index that silently means something else.
#[cfg(native_lane)]
pub(super) fn minimax_h3_last_frame_index(frames: u32) -> i32 {
    i32::try_from(frames.saturating_sub(1)).unwrap_or(i32::MAX)
}

/// Check the keyframe anchors in `conditioning` against the SAME contract both engines resolve them
/// with (`gen_core_h3::h3_keyframe::resolve_keyframe_slots`), so an index the engine would refuse
/// is a typed payload error before any model load rather than a mid-load engine failure.
/// Non-keyframe conditioning is ignored.
#[cfg(native_lane)]
pub(super) fn validate_minimax_h3_keyframes(
    conditioning: &[Conditioning],
    frames: u32,
) -> Result<gen_core_h3::h3_keyframe::KeyframeSlots, String> {
    let frame_idxs = conditioning.iter().filter_map(|c| match c {
        Conditioning::Keyframe { frame_idx, .. } => Some(*frame_idx),
        _ => None,
    });
    let num_frames = usize::try_from(frames).unwrap_or(usize::MAX);
    gen_core_h3::h3_keyframe::resolve_keyframe_slots(frame_idxs, num_frames)
        .map_err(|error| format!("MiniMax-H3 keyframe: {error}"))
}

/// Resolve a MiniMax-H3 request's supplied media into the engine conditioning.
///
/// `sourceAssetId` → the FIRST keyframe, `lastFrameAssetId` → the LAST — fl2va takes 0, 1 or 2 of
/// them, so `image_to_video` (first only), a last-frame-only payload, and `first_last_frame` (both)
/// are one code path rather than three modes. `referenceAssetIds` → ordered image references,
/// `sourceClipAssetIds` → ordered video references, `referenceAudioAssetIds` → ordered audio
/// references, which together are the Ref2VA set.
///
/// The audio references go through the SHARED `resolve_reference_audio_conditioning` (sc-17160) —
/// the same function `run_video_generate_job` already calls to prove they resolve before the job is
/// marked Running. That call discards its value with a comment naming this arm as the consumer;
/// this is that consumer, and it deliberately re-uses the function rather than re-implementing the
/// project-scoped lookup and the `safe_project_path` guard.
///
/// Async since sc-18650: the clip AND audio references decode through ffmpeg (the audio ones to
/// satisfy `Ref2VaReferences::check_audio`'s rate gate, fact 5 above), and the shared runner that
/// owns the heartbeat and the cancel poll is async. Only the still-image half stays synchronous.
#[cfg(all(native_lane, test))]
pub(super) async fn resolve_minimax_h3_conditioning(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    frames: u32,
) -> WorkerResult<Vec<Conditioning>> {
    resolve_minimax_h3_conditioning_for_span(
        api,
        settings,
        job,
        request,
        project_path,
        frames,
        None,
    )
    .await
}

#[cfg(native_lane)]
async fn resolve_minimax_h3_conditioning_for_span(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    frames: u32,
    logical_span: Option<u32>,
) -> WorkerResult<Vec<Conditioning>> {
    let load = |asset_id: &str| {
        load_reference_image(
            &settings.data_dir,
            &request.project_id,
            asset_id,
            project_path,
        )
    };
    let load_frame = |asset_id: &str| {
        crate::image_jobs::fit_engine_image(
            load(asset_id)?,
            request.width,
            request.height,
            &request.fit_mode,
        )
    };
    let first_frame = request
        .source_asset_id
        .as_deref()
        .map(load_frame)
        .transpose()?;
    let last_frame = request
        .last_frame_asset_id
        .as_deref()
        .map(load_frame)
        .transpose()?;
    let mut reference_images = Vec::with_capacity(request.reference_asset_ids.len());
    for asset_id in &request.reference_asset_ids {
        reference_images.push(load(asset_id)?);
    }
    // SW-6056: saved RefMods are local reads and validation only, so a missing or corrupt one is
    // refused before any clip or soundtrack is decoded.
    let ref_mods = load_minimax_h3_ref_mods(&settings.data_dir, Some(project_path), request)?;
    // The still references are cheap, local reads and the audio references are one short ffmpeg
    // transcode each; a clip is a whole PNG sequence. So the clips are resolved LAST — a payload
    // that names a missing reference image or an undecodable soundtrack is refused before a single
    // frame is extracted.
    let reference_audio =
        super::resolve_reference_audio_conditioning(api, settings, job, request, project_path)
            .await?;
    let reference_clips =
        resolve_minimax_h3_clip_conditioning(api, settings, job, request, project_path, frames)
            .await?;
    // SW-6060: a continuation's guide clip (the source clip's tail and soundtrack).
    let guide = if logical_span.is_some()
        || request
            .h3_continuity(frames)
            .map_err(WorkerError::InvalidPayload)?
            .is_some()
    {
        None
    } else {
        resolve_minimax_h3_continuation(api, settings, job, request, project_path).await?
    };
    let mut conditioning = minimax_h3_conditioning(
        logical_span.unwrap_or(frames),
        first_frame,
        last_frame,
        reference_images,
        reference_clips,
        reference_audio,
    );
    compose_minimax_h3_conditioning(&mut conditioning, guide, ref_mods);
    if logical_span.is_none() {
        validate_minimax_h3_keyframes(&conditioning, frames)
            .map_err(WorkerError::InvalidPayload)?;
        validate_minimax_h3_guides(&conditioning, frames).map_err(WorkerError::InvalidPayload)?;
    }
    Ok(conditioning)
}

/// Place a continuation guide and the RefMods in the packed order the engine composes them in
/// (upstream `PackedLayout`): `keyframe/guide condition rows | native references | RefMods`. The
/// guide goes right after the keyframes; saved RefMods follow every native reference (SW-6056).
#[cfg(native_lane)]
pub(super) fn compose_minimax_h3_conditioning(
    conditioning: &mut Vec<Conditioning>,
    guide: Option<Conditioning>,
    ref_mods: Vec<Conditioning>,
) {
    if let Some(guide) = guide {
        let after_keyframes = conditioning
            .iter()
            .take_while(|c| matches!(c, Conditioning::Keyframe { .. }))
            .count();
        conditioning.insert(after_keyframes, guide);
    }
    conditioning.extend(ref_mods);
}

/// The continuation record for a request's resolved conditioning, or `None` when it carries no
/// guide clip.
#[cfg(native_lane)]
pub(super) fn minimax_h3_continuation_record(
    request: &VideoRequest,
    conditioning: &[Conditioning],
    frames: u32,
) -> WorkerResult<Option<MinimaxH3ContinuationRecord>> {
    let Some((guide_frames, soundtrack, trim_overlap)) =
        conditioning.iter().find_map(|c| match c {
            Conditioning::GuideClip {
                frames,
                audio,
                trim_overlap,
                ..
            } => Some((frames.len(), audio.is_some(), *trim_overlap)),
            _ => None,
        })
    else {
        return Ok(None);
    };
    let trim =
        validate_minimax_h3_guides(conditioning, frames).map_err(WorkerError::InvalidPayload)?;
    Ok(Some(MinimaxH3ContinuationRecord {
        source_clip_asset_id: request.source_clip_asset_id.clone().unwrap_or_default(),
        guide_frames,
        soundtrack,
        trim_overlap,
        trimmed_head_frames: trim.head,
        trimmed_tail_frames: trim.tail,
    }))
}

#[cfg(native_lane)]
struct PreparedH3Video {
    input: VideoGenInput,
    carry: Option<super::h3_continuity::PreparedH3Take>,
    raw_settings: Value,
}

#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_h3_windows(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &'static str,
    backend: &str,
    options: &sceneworks_core::video_request::VideoWindowOptions,
    execution: super::long_video::WindowExecution,
) -> WorkerResult<(super::long_video::WindowOutput, Value, &'static str)> {
    if imported_minimax_h3_checkpoint_id(request).is_some() {
        return Err(WorkerError::InvalidPayload(
            "Continuous video requires a catalog MiniMax-H3 checkpoint.".into(),
        ));
    }
    let PreparedH3Video {
        mut input,
        raw_settings,
        ..
    } = prepare_minimax_h3_video(
        api,
        settings,
        job,
        request,
        project_path,
        engine_id,
        backend,
        Some(options),
    )
    .await?;
    input.h3_protection = sceneworks_core::video_request::h3_video_window_protection(options);
    input.seed = options.seed;
    let generated = super::wan::generate_video_with_windows_using(
        api,
        settings,
        job,
        backend,
        (request.options(), &request.portable_aux),
        input,
        Some(execution),
        crate::inference_runtime::load,
    )
    .await?;
    let super::wan::VideoLaneOutput::Windows(output) = generated else {
        return Err(WorkerError::Engine(
            "Continuous video provider returned a short clip.".into(),
        ));
    };
    #[cfg(target_os = "macos")]
    let adapter = MINIMAX_H3_ADAPTER;
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let adapter = CANDLE_MINIMAX_H3_ADAPTER;
    Ok((*output, raw_settings, adapter))
}

/// Real MLX MiniMax-H3 generation (epic 17137 / sc-19508): build the [`VideoGenInput`] and run the
/// shared [`generate_video`](super::wan::generate_video) heartbeat funnel.
///
/// Returns the decoded clip — video AND its synchronized stereo soundtrack, which the funnel
/// already carries through `DecodedVideo::audio` from `GenerationOutput::Video { audio, .. }` —
/// plus the `rawSettings` to record. The arm owns the raw settings because the tier that actually
/// LOADED and the task that actually DENOISED are only knowable inside it.
#[cfg(target_os = "macos")]
pub(super) async fn generate_minimax_h3(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &'static str,
    backend: &str,
) -> WorkerResult<(DecodedVideo, Value)> {
    generate_minimax_h3_using(
        api,
        settings,
        job,
        request,
        project_path,
        engine_id,
        backend,
        crate::inference_runtime::load,
    )
    .await
}

/// [`generate_minimax_h3`] with the engine loader supplied by the caller (the
/// `generate_mochi_using` seam, sc-12318).
///
/// With the loader threaded in, a test drives this whole arm against a stub `Generator` and asserts
/// on the `GenerationRequest` that actually reached the engine — the conditioning, the coerced
/// frame count, the fps, the seed, and the ABSENCE of the guidance/negative-prompt fields the
/// checkpoint rejects — with no weights or GPU. The seam remains valuable for request-shape
/// coverage even though the permanent pin registers the MiniMax-H3 provider.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_minimax_h3_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &'static str,
    backend: &str,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
) -> WorkerResult<(DecodedVideo, Value)> {
    let PreparedH3Video {
        input,
        carry,
        raw_settings,
    } = prepare_minimax_h3_video(
        api,
        settings,
        job,
        request,
        project_path,
        engine_id,
        backend,
        None,
    )
    .await?;
    let decoded = generate_video_using(
        api,
        settings,
        job,
        backend,
        (request.options(), &request.portable_aux),
        input,
        load_generator,
    )
    .await
    .map_err(|error| super::h3_continuity::explain_native_refusal(carry.as_ref(), error))?;
    super::h3_continuity::finish_capture(carry, decoded, raw_settings)
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
async fn prepare_minimax_h3_video(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &'static str,
    backend: &str,
    window_options: Option<&sceneworks_core::video_request::VideoWindowOptions>,
) -> WorkerResult<PreparedH3Video> {
    // An IMPORTED dense DiT (sc-26680) resolves and re-verifies its plan FIRST — a drifted plan, a
    // stale binding or a builtin id refuses before any media is decoded — and then runs this same
    // arm with the explicitly declared task's SEMANTICS (`semantics`) while every identity-bearing
    // record keeps the imported request (`request`).
    if imported_minimax_h3_checkpoint_id(request).is_some() {
        tracing::info!(event = "h3_import_load_start", jobId = %job.id, provider = engine_id,
            backend, native_backend = if cfg!(target_os = "macos") { "mlx" } else { "cuda" },
            phase = "source-acquisition-through-provider-handle",
            "Beginning imported H3 acquisition; deferred task components may materialize during generation");
    }
    if imported_minimax_h3_checkpoint_id(request).is_some() && !minimax_h3_engine_is_registered() {
        return Err(WorkerError::Engine(format!(
            "{} cannot render in this build: the MiniMax-H3 MLX engine is not in the linked inference revision. No output was produced.", request.model
        )));
    }
    let imported = prepare_imported_minimax_h3_dit(api, settings, job, request, backend).await?;
    let partition = imported
        .as_ref()
        .map(|_| imported_minimax_h3_partition_request(request))
        .transpose()?;
    let semantics = partition.as_ref().unwrap_or(request);
    // Shape before media: a request aimed at the wrong DiT partition must be refused before it
    // costs an asset decode, and long before it costs a 53 GB text-encoder load.
    minimax_h3_validate_partition(semantics)?;
    if imported.is_some() {
        minimax_h3_validate_imported_partition(semantics)?;
    }
    let (steps, scheduler_shift, turbo) = minimax_h3_sampling(semantics)?;
    let veda = requested_h3_veda(semantics, steps)?;
    // Resolved ONCE and passed to both the conditioning resolve and the engine input: a reference
    // clip is truncated to the generated frame count, so the two must be the same number. Deriving
    // it twice from `request` would be one edit away from conditioning a 145-frame render on a
    // 209-frame reference.
    let frames = window_options.map_or_else(
        || video_frame_count(&semantics.model, semantics.raw_frame_count()),
        |options| options.largest_window_frames(),
    );
    let mut carry = if window_options.is_some() {
        None
    } else {
        super::h3_continuity::PreparedH3Take::resolve(settings, job, request, project_path, frames)
            .await?
    };
    let conditioning = resolve_minimax_h3_conditioning_for_span(
        api,
        settings,
        job,
        semantics,
        project_path,
        frames,
        window_options.map(|options| options.total_frames),
    )
    .await?;
    let (load, shared_tier) = match imported.as_ref() {
        Some(dit) => resolve_imported_minimax_h3_load(settings, request, dit)?,
        None => {
            let load = resolve_minimax_h3_load(settings, request)?;
            let tier = load.tier;
            (load, tier)
        }
    };
    // SW-6060: the task and checkpoint the engine will resolve, from the conditioning and the
    // entry's explicit checkpoint — refused here, before any weight is read, if the engine would.
    // SW-6059: the request-level RefMod composition, parsed from this job's payload and handed to
    // the engine unchanged; the task resolver counts RefMod blocks under it.
    let ref_mod_composition = minimax_h3_ref_mod_composition(semantics)?;
    let resolution = minimax_h3_task(
        &conditioning,
        ref_mod_composition.as_ref(),
        minimax_h3_catalog_checkpoint(&semantics.model),
    )?;
    let task = minimax_h3_task_name(resolution.task);
    let continuation = minimax_h3_continuation_record(semantics, &conditioning, frames)?;
    // The turbo recipe (sc-18726) is resolved BEFORE the adapters so a contradictory pair of
    // accelerators is refused by name rather than after a LoRA file has been opened and classified.
    // sc-23402. Parsed (and RANGE-REFUSED) here rather than left to the engine's own `validate` so a
    // typo costs a payload parse instead of a 53 GB text-encoder load. The engine still refuses it
    // independently — this is the earlier of two gates, not a replacement for it.
    let reference_image_short_edge = request
        .options()
        .requested_reference_image_short_edge()
        .map_err(WorkerError::InvalidPayload)?;
    let reference_image_resize_mode = minimax_h3_reference_image_resize_mode(request.options())?;
    let adapters = resolve_minimax_h3_adapters(settings, semantics)?;
    let mut raw_settings = minimax_h3_raw_settings(
        request,
        load.tier,
        task,
        &conditioning,
        steps,
        scheduler_shift,
        turbo,
    );
    if let Some(dit) = imported.as_ref() {
        record_imported_minimax_h3_identity(&mut raw_settings, dit, shared_tier);
    }
    record_minimax_h3_composition(&mut raw_settings, &resolution, continuation.as_ref());
    let input = VideoGenInput {
        imported_h3_identity: imported.as_ref().map(imported_h3_load_identity),
        imported_h3_authority: imported.as_ref().map(|dit| dit.load_authority.clone()),
        veda,
        sampler: None,
        scheduler: None,
        engine_id,
        // `spec.weights` is the UPSTREAM root (shared components); the tier's DiT rides
        // `components["transformer"]`. See fact 4 in the module header.
        model_dir: load.root,
        dit_component_dir: Some(load.dit_dir),
        // The packed q4/q8 encoder (sc-19120), staged as `components["text_encoder"]` — the only
        // seam `mlx-gen-minimax-h3::resolve_text_encoder_dir` reads. `None` at bf16 ⇒ the engine's
        // own `<root>/text_encoder` fallback, which is where the dense upstream component is.
        //
        // NOT `text_encoder_dir`: that field lands in `LoadSpec::text_encoder`, which this engine
        // never reads, so a q4/q8 job would fall back to a `<root>/text_encoder` those tiers do not
        // have and hard-error inside the engine.
        text_encoder_component_dir: load.text_encoder_dir,
        quant: load.quant,
        // sc-18726. Was an unconditional `Vec::new()`: every selected MiniMax-H3 LoRA was dropped
        // between the payload and the engine, so the turbo adapters sc-18725 catalogued could be
        // picked and never loaded. See [`resolve_minimax_h3_adapters`].
        adapters,
        conditioning,
        prompt: request.prompt.clone(),
        // Guidance-distilled: the checkpoint has no unconditional branch and the engine REJECTS
        // both fields. The manifest declares both axes false so the Video Studio hides the
        // controls; passing `None` here is the worker half of that same claim.
        negative_prompt: None,
        guidance: None,
        width: request.width,
        height: request.height,
        // The `17n + 5` lattice (sc-17158), dispatched BY MODEL through the shared ladder. NOT the
        // Wan `4k + 1` stride: the two lattices are not nested, so the Wan coercion would hand the
        // engine an off-lattice count it hard-rejects (the engine never refits).
        frames,
        fps: request.fps,
        // MODEL EVALUATIONS, not sigma grid points — the engine appends the terminal σ = 0 itself
        // (`JointSchedule::with_shifts(evaluations + 1, ..)`), so this number is passed through with
        // no ±1 anywhere on this side. `None` ⇒ the engine's own DEFAULT_STEPS (50); a selected turbo
        // variant supplies its own 4 or 8 ([`minimax_h3_sampling`]).
        steps,
        // The video sigma shift (sc-18729). `None` ⇒ the engine's own VIDEO_SIGMA_SHIFT; the turbo
        // 4-step recipe wants a lower one, so it is a real per-request axis rather than a constant.
        scheduler_shift,
        seed: resolve_video_seed(request) as u64,
        reference_image_short_edge,
        reference_image_resize_mode,
        h3_checkpoint: minimax_h3_catalog_checkpoint(&semantics.model),
        h3_ref_mod_composition: ref_mod_composition,
        h3_continuity: carry.as_mut().and_then(|carry| carry.native_request.take()),
        h3_protection: carry.as_mut().and_then(|carry| carry.protection.take()),
        ..VideoGenInput::default()
    };
    Ok(PreparedH3Video {
        input,
        carry,
        raw_settings,
    })
}

/// The exact tier selected by the product's shared `mlxQuantize` request field. MiniMax-H3's
/// manifest default is q4; non-positive values explicitly select the dense upstream bf16 route.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn candle_minimax_h3_tier(request: &VideoRequest) -> (&'static str, Option<Quant>) {
    match crate::payload::tier_for_bits(request.resolved_quant_bits(), "q4") {
        "bf16" => ("bf16", None),
        "q4" => ("q4", Some(Quant::Q4)),
        _ => ("q8", Some(Quant::Q8)),
    }
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn candle_minimax_h3_snapshot_dir(settings: &Settings, repo: &str) -> WorkerResult<PathBuf> {
    huggingface_snapshot_dir(&settings.data_dir, repo).ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "candle MiniMax-H3 weights snapshot not found for {repo}"
        ))
    })
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn candle_minimax_h3_component_dir(root: &Path, component: &str) -> WorkerResult<PathBuf> {
    let dir = root.join(component);
    if dir.is_dir() && dir.join("config.json").is_file() {
        Ok(dir)
    } else {
        Err(WorkerError::InvalidPayload(format!(
            "candle MiniMax-H3 installed snapshot is incomplete: missing {component}/config.json under {}",
            root.display()
        )))
    }
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CandleMiniMaxH3Load {
    pub(super) root: PathBuf,
    pub(super) dit_dir: Option<PathBuf>,
    pub(super) text_encoder_dir: Option<PathBuf>,
    /// The EXPLICIT frozen companion directory an import acquired but the direct DiT path does
    /// not expose as a sibling. Prepared-file acquisition pins it so the frozen component
    /// closure verifies; the engine itself is untouched (fl2va tasks never read it).
    pub(super) companion_dir: Option<PathBuf>,
    pub(super) quant: Option<Quant>,
    pub(super) tier: &'static str,
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn resolve_candle_minimax_h3_load(
    settings: &Settings,
    request: &VideoRequest,
) -> WorkerResult<CandleMiniMaxH3Load> {
    let (tier, quant) = candle_minimax_h3_tier(request);
    let root = candle_minimax_h3_snapshot_dir(settings, CANDLE_MINIMAX_H3_REPO)?;
    let is_reference = request.model == "minimax_h3_ref";
    let tier_repo = if quant.is_some() {
        CANDLE_MINIMAX_H3_TIER_REPO
    } else {
        CANDLE_MINIMAX_H3_BF16_TIER_REPO
    };
    let tier_root = (quant.is_some() || is_reference)
        .then(|| candle_minimax_h3_snapshot_dir(settings, tier_repo))
        .transpose()?
        .map(|root| root.join(tier));
    let dit_dir = match (tier_root.as_deref(), is_reference, quant.is_some()) {
        (Some(tier_root), true, _) => {
            // The provider's `transformer` component is always the base partition. Ref2VA derives
            // `transformer_ref` as its sibling, so validate both halves but stage only the base.
            let transformer = candle_minimax_h3_component_dir(tier_root, "transformer")?;
            candle_minimax_h3_component_dir(tier_root, "transformer_ref")?;
            Some(transformer)
        }
        (Some(tier_root), false, true) => {
            Some(candle_minimax_h3_component_dir(tier_root, "transformer")?)
        }
        _ => None,
    };
    let text_encoder_dir = if quant.is_some() {
        Some(candle_minimax_h3_component_dir(
            tier_root.as_deref().expect("packed tier root"),
            "text_encoder",
        )?)
    } else {
        candle_minimax_h3_component_dir(&root, "text_encoder")?;
        None
    };
    Ok(CandleMiniMaxH3Load {
        root,
        dit_dir,
        text_encoder_dir,
        companion_dir: None,
        quant,
        tier,
    })
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) async fn generate_candle_minimax_h3(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &'static str,
    backend: &str,
) -> WorkerResult<(DecodedVideo, Value)> {
    generate_candle_minimax_h3_using(
        api,
        settings,
        job,
        request,
        project_path,
        engine_id,
        backend,
        crate::inference_runtime::load,
    )
    .await
}

/// [`generate_candle_minimax_h3`] with an injected loader. Both cold and warm requests use the
/// same queued live-budget admission before tensor materialization.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_candle_minimax_h3_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &'static str,
    backend: &str,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
) -> WorkerResult<(DecodedVideo, Value)> {
    let PreparedH3Video {
        input,
        carry,
        raw_settings,
    } = prepare_minimax_h3_video(
        api,
        settings,
        job,
        request,
        project_path,
        engine_id,
        backend,
        None,
    )
    .await?;
    let decoded = generate_video_using(
        api,
        settings,
        job,
        backend,
        (request.options(), &request.portable_aux),
        input,
        load_generator,
    )
    .await
    .map_err(|error| super::h3_continuity::explain_native_refusal(carry.as_ref(), error))?;
    super::h3_continuity::finish_capture(carry, decoded, raw_settings)
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[allow(clippy::too_many_arguments)]
async fn prepare_minimax_h3_video(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &'static str,
    backend: &str,
    window_options: Option<&sceneworks_core::video_request::VideoWindowOptions>,
) -> WorkerResult<PreparedH3Video> {
    // Imported weights resolve first; declared task semantics do not replace checkpoint identity.
    if imported_minimax_h3_checkpoint_id(request).is_some() {
        tracing::info!(event = "h3_import_load_start", jobId = %job.id, provider = engine_id,
            backend, native_backend = if cfg!(target_os = "macos") { "mlx" } else { "cuda" },
            phase = "source-acquisition-through-provider-handle",
            "Beginning imported H3 acquisition; deferred task components may materialize during generation");
    }
    let imported = prepare_imported_minimax_h3_dit(api, settings, job, request, backend).await?;
    let partition = imported
        .as_ref()
        .map(|_| imported_minimax_h3_partition_request(request))
        .transpose()?;
    let semantics = partition.as_ref().unwrap_or(request);
    minimax_h3_validate_partition(semantics)?;
    if imported.is_some() {
        minimax_h3_validate_imported_partition(semantics)?;
    }
    let (steps, scheduler_shift, turbo) = minimax_h3_sampling(semantics)?;
    let veda = requested_h3_veda(semantics, steps)?;
    let frames = window_options.map_or_else(
        || video_frame_count(&semantics.model, semantics.raw_frame_count()),
        |options| options.largest_window_frames(),
    );
    let mut carry = if window_options.is_some() {
        None
    } else {
        super::h3_continuity::PreparedH3Take::resolve(settings, job, request, project_path, frames)
            .await?
    };
    let conditioning = resolve_minimax_h3_conditioning_for_span(
        api,
        settings,
        job,
        semantics,
        project_path,
        frames,
        window_options.map(|options| options.total_frames),
    )
    .await?;
    // sc-23402. Parsed (and RANGE-REFUSED) here rather than left to the engine's own `validate` so a
    // typo costs a payload parse instead of a 53 GB text-encoder load. The engine still refuses it
    // independently — this is the earlier of two gates, not a replacement for it.
    let reference_image_short_edge = request
        .options()
        .requested_reference_image_short_edge()
        .map_err(WorkerError::InvalidPayload)?;
    let reference_image_resize_mode = minimax_h3_reference_image_resize_mode(request.options())?;
    let adapters = resolve_minimax_h3_adapters(settings, semantics)?;
    let (load, shared_tier) = match imported.as_ref() {
        Some(dit) => resolve_candle_imported_minimax_h3_load(settings, request, dit)?,
        None => {
            let load = resolve_candle_minimax_h3_load(settings, request)?;
            let tier = load.tier;
            (load, tier)
        }
    };
    // Both stock and imported H3 provider handles contain only source metadata and a device
    // context. The shared request selector runs before conditioning/DiT/VAE tensors materialize.
    // The historical 124-frame catalog peak cannot price a different request or streamed plan.
    // SW-6060: the task and checkpoint the engine will resolve, from the conditioning and the
    // entry's explicit checkpoint — refused here, before any weight is read, if the engine would.
    // SW-6059: the request-level RefMod composition, parsed from this job's payload and handed to
    // the engine unchanged; the task resolver counts RefMod blocks under it.
    let ref_mod_composition = minimax_h3_ref_mod_composition(semantics)?;
    let resolution = minimax_h3_task(
        &conditioning,
        ref_mod_composition.as_ref(),
        minimax_h3_catalog_checkpoint(&semantics.model),
    )?;
    let task = minimax_h3_task_name(resolution.task);
    let continuation = minimax_h3_continuation_record(semantics, &conditioning, frames)?;
    let mut raw_settings = minimax_h3_raw_settings(
        request,
        load.tier,
        task,
        &conditioning,
        steps,
        scheduler_shift,
        turbo,
    );
    if let Value::Object(raw) = &mut raw_settings {
        raw.insert(
            "repo".to_owned(),
            Value::String(CANDLE_MINIMAX_H3_REPO.to_owned()),
        );
    }
    if let Some(dit) = imported.as_ref() {
        record_imported_minimax_h3_identity(&mut raw_settings, dit, shared_tier);
    }
    record_minimax_h3_composition(&mut raw_settings, &resolution, continuation.as_ref());
    let input = VideoGenInput {
        imported_h3_identity: imported.as_ref().map(imported_h3_load_identity),
        imported_h3_authority: imported.as_ref().map(|dit| dit.load_authority.clone()),
        veda,
        sampler: None,
        scheduler: None,
        engine_id,
        model_dir: load.root,
        quant: load.quant,
        dit_component_dir: load.dit_dir,
        text_encoder_component_dir: load.text_encoder_dir,
        // The explicit frozen companion for direct-path imports; prepared-file acquisition pins
        // it so the frozen component closure verifies before provider execution.
        imported_h3_companion_dir: load.companion_dir,
        adapters,
        conditioning,
        prompt: request.prompt.clone(),
        negative_prompt: None,
        guidance: None,
        width: request.width,
        height: request.height,
        frames,
        fps: request.fps,
        steps,
        scheduler_shift,
        seed: resolve_video_seed(request) as u64,
        reference_image_short_edge,
        reference_image_resize_mode,
        h3_checkpoint: minimax_h3_catalog_checkpoint(&semantics.model),
        h3_ref_mod_composition: ref_mod_composition,
        h3_continuity: carry.as_mut().and_then(|carry| carry.native_request.take()),
        h3_protection: carry.as_mut().and_then(|carry| carry.protection.take()),
        offload_policy: OffloadPolicy::Sequential,
        ..VideoGenInput::default()
    };
    Ok(PreparedH3Video {
        input,
        carry,
        raw_settings,
    })
}

// ---------------------------------------------------------------------------
// Imported MiniMax-H3 DiT (sc-26680/sc-26682, epic 26679).
//
// The assembly records explicit FL2VA, Ref2VA, or hybrid compatibility, independently of tensor
// shape. One provider registry id serves both task partitions. Stage imported bytes at every
// supported task path and bind the opposite resident DiT only as a recorded load-time companion.
// Request, job, and asset identity always remain the imported model's, never the semantic stock id.
// ---------------------------------------------------------------------------

/// The plan identity of an imported MiniMax-H3 entry, or `None` for every other request.
///
/// Family + plan id, deliberately NOT the stamped assembly: an H3 entry that carries a plan but no
/// valid binding must reach [`resolve_imported_minimax_h3_dit_with_check`] and be refused BY NAME, rather than
/// fall through to a lane that would stub or load the builtin weights.
#[cfg(native_lane)]
pub(super) fn imported_minimax_h3_checkpoint_id(request: &VideoRequest) -> Option<&str> {
    let entry = &request.model_manifest_entry;
    if entry.get("family").and_then(Value::as_str)
        != Some(sceneworks_core::minimax_h3_import::MINIMAX_H3_IMPORT_FAMILY)
    {
        return None;
    }
    sceneworks_core::jobs_store::checkpoint_plan_checkpoint_id(entry)
}

/// The imported DiT a request renders with, resolved through the plan store and re-verified.
#[cfg(native_lane)]
pub(super) struct ImportedMiniMaxH3Dit {
    pub(super) checkpoint_id: String,
    pub(super) plan_id: String,
    pub(super) semantic_digest: Option<String>,
    /// The plan's verified transformer component directory — what the provider's `transformer`
    /// component is staged as.
    pub(super) transformer_dir: PathBuf,
    /// The validated binding, recorded verbatim on the asset.
    pub(super) assembly: Value,
    pub(super) partition: sceneworks_core::minimax_h3_import::MiniMaxH3Partition,
    /// Complete source table/basis binding; never inferred from filenames or mutable settings.
    pub(super) pruning: Option<sceneworks_core::minimax_h3_codec::H3PruningBinding>,
    component_bindings: Value,
    pub(super) load_authority: sceneworks_core::minimax_h3_load::H3SourceAuthority,
    normalization_cache_outcome: &'static str,
    /// Every plan layer in the directory, pinned for the life of the render so the bytes the store
    /// just re-proved cannot be retargeted between this resolve and the provider's load (sc-18306).
    _pins: Vec<gen_core::PinnedWeightsFile>,
}

/// Content hashes already acquired at the verified source boundary, not an assertion that the
/// backend executed those tensors. The shared handoff reports its separately prepared load files.
#[cfg(native_lane)]
fn imported_h3_load_identity(dit: &ImportedMiniMaxH3Dit) -> Value {
    json!({
        "checkpointId": dit.checkpoint_id,
        "planId": dit.plan_id,
        "semanticDigest": dit.semantic_digest,
        "assembly": dit.assembly,
        "sourceFiles": dit._pins.iter().map(|pin| json!({
            "path": pin.loader_path(),
            "sha256": sceneworks_core::hashing::hex(&pin.content_or_identity_digest()),
        })).collect::<Vec<_>>(),
    })
}

/// Bracket all header/payload reads; mutation errors win before derivative publication.
#[cfg(native_lane)]
pub(super) fn with_imported_h3_source_seals<T>(
    pins: &[gen_core::PinnedWeightsFile],
    read: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let verify = || {
        pins.iter()
            .try_for_each(|pin| pin.verify_unchanged().map_err(|e| e.to_string()))
    };
    verify()?;
    let result = read();
    verify()?;
    result
}

#[cfg(native_lane)]
pub(super) const H3_PREPARATION_CANCELED: &str =
    sceneworks_core::minimax_h3_load::H3_PREPARATION_CANCELED_MARKER;

#[cfg(native_lane)]
pub(super) fn h3_preparation_checkpoint(cancel: &gen_core::CancelFlag) -> std::io::Result<()> {
    if cancel.is_cancelled() {
        Err(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            H3_PREPARATION_CANCELED,
        ))
    } else {
        Ok(())
    }
}

/// CPU preparation is cooperative, not an abortable GPU operation. The blocking closure owns
/// every source/derivative lease; even an abandoned async owner cannot release a reader's leases.
/// Supervised via the shared [`crate::stream_supervision::StreamSupervisor`] (`SW-7062` / `LANE-4`)
/// with bounded teardown (`CANCEL_JOIN_GRACE` + `abort()` + `CANCEL_JOIN_ABANDON`) when cancel or
/// shutdown arrives while preparation is blocked in filesystem I/O.
#[cfg(native_lane)]
pub(super) async fn supervise_h3_preparation<R, P, F>(
    cancel: gen_core::CancelFlag,
    task: tokio::task::JoinHandle<WorkerResult<R>>,
    poll_period: Duration,
    poll: P,
) -> WorkerResult<R>
where
    R: Send + 'static,
    P: FnMut() -> F + Send,
    F: std::future::Future<Output = WorkerResult<bool>> + Send,
{
    supervise_h3_preparation_with_deadlines(
        cancel,
        task,
        poll_period,
        crate::progress::CANCEL_JOIN_GRACE,
        crate::progress::CANCEL_JOIN_ABANDON,
        poll,
    )
    .await
}

#[cfg(native_lane)]
pub(super) async fn supervise_h3_preparation_with_deadlines<R, P, F>(
    cancel: gen_core::CancelFlag,
    task: tokio::task::JoinHandle<WorkerResult<R>>,
    poll_period: Duration,
    join_grace: Duration,
    join_abandon: Duration,
    poll: P,
) -> WorkerResult<R>
where
    R: Send + 'static,
    P: FnMut() -> F + Send,
    F: std::future::Future<Output = WorkerResult<bool>> + Send,
{
    struct H3PrepControl<P> {
        poll: P,
        first_tick: bool,
        canceled_by_poll: bool,
    }

    impl<P, F> crate::stream_supervision::StreamControl for H3PrepControl<P>
    where
        P: FnMut() -> F + Send,
        F: std::future::Future<Output = WorkerResult<bool>> + Send,
    {
        fn heartbeat(
            &mut self,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = WorkerResult<()>> + Send + '_>>
        {
            Box::pin(async move {
                if self.first_tick {
                    self.first_tick = false;
                    return Ok(());
                }
                if (self.poll)().await? {
                    self.canceled_by_poll = true;
                }
                Ok(())
            })
        }

        fn cancel_requested(
            &mut self,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = bool> + Send + '_>> {
            let requested = self.canceled_by_poll;
            Box::pin(async move { requested })
        }
    }

    let mut supervisor =
        crate::stream_supervision::StreamSupervisor::new(cancel, task, poll_period, None)
            .with_error_join_deadlines(join_grace, join_abandon);
    let mut control = H3PrepControl {
        poll,
        first_tick: true,
        canceled_by_poll: false,
    };
    let handling: WorkerResult<()> = async {
        loop {
            match supervisor
                .next_with_control::<(), _>(None, &mut control)
                .await?
            {
                crate::stream_supervision::StreamSignal::Finished => break,
                crate::stream_supervision::StreamSignal::CancelRequested => {
                    return Err(WorkerError::Canceled(H3_PREPARATION_CANCELED.into()));
                }
                crate::stream_supervision::StreamSignal::ProgressTick
                | crate::stream_supervision::StreamSignal::Event(()) => {}
            }
        }
        Ok(())
    }
    .await;
    let crate::stream_supervision::StreamFinishOutcome {
        joined, handling, ..
    } = supervisor.finish_with_output(handling).await;
    if let Err(error) = handling {
        if let Some(Ok(Err(fatal @ WorkerError::ProcessPoisoned(_)))) = joined {
            return Err(fatal);
        }
        return Err(error);
    }
    joined
        .expect("happy path awaits H3 checkpoint preparation task to completion")
        .map_err(|error| task_join_error("H3 checkpoint preparation", error))?
}

#[cfg(native_lane)]
async fn prepare_imported_minimax_h3_dit(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    backend: &str,
) -> WorkerResult<Option<ImportedMiniMaxH3Dit>> {
    if imported_minimax_h3_checkpoint_id(request).is_none() {
        return Ok(None);
    }
    let source_request = request.clone();
    let source_settings = settings.clone();
    let cancel = gen_core::CancelFlag::new();
    let task_cancel = cancel.clone();
    let preparation_span = tracing::info_span!("h3_import_preparation", jobId = %job.id,
        checkpointId = imported_minimax_h3_checkpoint_id(request).unwrap_or_default(),
        phase = "source-and-normalization");
    let task = crate::load_progress::spawn_blocking(move || {
        let _entered = preparation_span.enter();
        let checkpoint = || h3_preparation_checkpoint(&task_cancel);
        resolve_imported_minimax_h3_dit_with_check(&source_request, &source_settings, &checkpoint)
            .and_then(|dit| {
                prestage_imported_minimax_h3_task_paths(
                    &source_settings,
                    &source_request,
                    dit,
                    &checkpoint,
                )
            })
            .map_err(|error| {
                if task_cancel.is_cancelled() && error.to_string().contains(H3_PREPARATION_CANCELED)
                {
                    WorkerError::Canceled(H3_PREPARATION_CANCELED.into())
                } else {
                    error
                }
            })
    });
    let result = supervise_h3_preparation(cancel.clone(), task, Duration::from_secs(2), || async {
        if shutdown_requested() {
            return Ok(true);
        }
        // Heartbeats during CPU preparation are best-effort, like `cancel_requested_peek`: the
        // supervisor keeps awaiting the blocking task either way, so a transient API failure
        // never becomes a drop-and-run — it only risks the server-side stale sweep, which the
        // completed render's own writes supersede. Cancel polling stays the authoritative signal.
        if let Err(error) = heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await {
            tracing::warn!(event = "h3_preparation_heartbeat_failed", jobId = %job.id,
                error = %error, "preparation heartbeat failed; supervision continues");
        }
        if cancel_requested_peek(api, &job.id).await {
            cancel.cancel();
            let _ = update_job(
                api,
                &job.id,
                video_progress(
                    JobStatus::Running,
                    ProgressStage::Preparing,
                    0.0,
                    "Canceling checkpoint preparation…",
                    None,
                    backend,
                ),
            )
            .await;
            Ok(true)
        } else {
            Ok(false)
        }
    })
    .await;
    match result {
        Ok(dit) => {
            tracing::info!(event = "h3_import_source_prepared", jobId = %job.id,
                identity = %imported_h3_load_identity(&dit),
                normalization_cache_outcome = dit.normalization_cache_outcome,
                derivative_cache_key = ?dit.load_authority.derivative_cache_key(),
                "Imported source acquisition and any normalization completed; not a resident-weight cache or executed-tensor receipt");
            Ok(Some(dit))
        }
        Err(WorkerError::Canceled(message)) => {
            crate::mark_job_canceled(api, &job.id, &message).await?;
            Err(WorkerError::Canceled(message))
        }
        Err(error) => Err(error),
    }
}

/// Resolve and re-verify an imported MiniMax-H3 entry's DiT, or refuse with a typed
/// `[checkpoint-plan:*]` reason. Never "not mine": a plan-backed H3 entry that is refused here has
/// no other lane, and falling through would stub or render the builtin weights.
#[cfg(all(native_lane, test))]
pub(super) fn resolve_imported_minimax_h3_dit(
    request: &VideoRequest,
    settings: &Settings,
) -> WorkerResult<ImportedMiniMaxH3Dit> {
    resolve_imported_minimax_h3_dit_with_check(request, settings, &|| Ok(()))
}

/// The blocking body of [`prepare_imported_minimax_h3_dit`] without its async supervision: resolve,
/// then settle the task-path staging the load will reuse. Tests drive the load through this so
/// they see the same prepared seals production does.
#[cfg(all(test, not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn prepare_imported_minimax_h3_dit_blocking(
    request: &VideoRequest,
    settings: &Settings,
) -> WorkerResult<ImportedMiniMaxH3Dit> {
    let checkpoint = || -> std::io::Result<()> { Ok(()) };
    resolve_imported_minimax_h3_dit_with_check(request, settings, &checkpoint).and_then(|dit| {
        prestage_imported_minimax_h3_task_paths(settings, request, dit, &checkpoint)
    })
}

#[cfg(native_lane)]
fn resolve_imported_minimax_h3_dit_with_check(
    request: &VideoRequest,
    settings: &Settings,
    check: &dyn Fn() -> std::io::Result<()>,
) -> WorkerResult<ImportedMiniMaxH3Dit> {
    check().map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
    let checkpoint_id = imported_minimax_h3_checkpoint_id(request)
        .unwrap_or_default()
        .to_owned();
    let refuse = |code: &str, reason: String| {
        WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:{code}] checkpoint {checkpoint_id:?}: {reason}"
        ))
    };
    // A builtin id names the shipped weights. Rendering the imported DiT under it would record one
    // checkpoint as another; rendering the builtin under it would drop the import. Neither.
    if matches!(
        request.model.as_str(),
        sceneworks_core::minimax_h3_import::MINIMAX_H3_BASE_PARTITION_MODEL
            | sceneworks_core::minimax_h3_import::MINIMAX_H3_REFERENCE_PARTITION_MODEL
    ) {
        return Err(refuse(
            "no-video-lane",
            format!(
                "an imported MiniMax-H3 checkpoint cannot render under the builtin id {:?}",
                request.model
            ),
        ));
    }
    let entry = &request.model_manifest_entry;
    // A portable binding carries the API's trusted semantic plan and exact layer bytes in a
    // private attempt lease. Its original checkpoint id may embed a root id from another host,
    // so resolving it against this worker's plan store would reject identical registered bytes.
    // Unbound jobs retain the local store lease and its existing source-drift checks.
    let (resolved, source_lease, plan_store) = if let Some(verified) =
        &settings.verified_plan_layers
    {
        (
            verified
                .resolve_checkpoint(&checkpoint_id, check)
                .map_err(|e| WorkerError::InvalidPayload(e.to_string()))?,
            None,
            None,
        )
    } else {
        let store =
            sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&settings.data_dir);
        let source_lease = store
            .lease_source(&checkpoint_id)
            .map_err(|e| refuse("source-in-use", e.to_string()))?;
        let resolved = store
            .resolve_with_check(&checkpoint_id, check)
            .map_err(|e| WorkerError::InvalidPayload(e.to_string()))?;
        (resolved, Some(source_lease), Some(store))
    };
    // The stamped plan id belongs to the API host's physical import. The portable guard already
    // bound this server-owned entry to the semantic plan and exact layer bytes, and the worker's
    // reconstructed plan deliberately has a local synthetic id. Omit only that physical id from
    // the existing H3 verifier; it still checks the semantic digest, immutable declaration,
    // assembly/partition, and pruning against the verified plan and source inventory.
    let mut portable_entry = entry.clone();
    if settings.verified_plan_layers.is_some() {
        if let Some(Value::Object(import_plan)) = portable_entry.get_mut("importPlan") {
            import_plan.remove("planId");
        }
    }
    let assembly =
        sceneworks_core::minimax_h3_import::verify_entry_assembly(&portable_entry, &resolved.plan)
            .map_err(|reason| refuse("ambiguous-component", reason))?;
    let pins = resolved
        .layers
        .iter()
        .map(|layer| {
            // Native-main late consumer delta: the plan layer pins through the typed checked
            // pin, so a cancelled acquisition stops inside a bounded read and the native layer's
            // actual acquisition work reaches the active preparation span verbatim.
            let checked = || match check() {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {
                    Err(gen_core::Error::Canceled)
                }
                Err(error) => Err(gen_core::Error::Io(error)),
            };
            let observe = |progress: &gen_core::runtime::ArtifactSealProgress| {
                sceneworks_core::minimax_h3_load::observe_artifact_seal_progress(progress)
            };
            // The import already hashed this layer and the store still trusts its stamp: carry
            // that proof into the seal rather than reading the whole source a second time. The
            // attestation is redeemed only while the file is still the entry it was bound to;
            // otherwise this is the ordinary reading pin.
            let attestation = plan_store
                .as_ref()
                .and_then(|store| store.attest_resolved_layer(&resolved, layer));
            let pin = match &attestation {
                Some(attestation) => gen_core::PinnedWeightsFile::pin_attested_with_progress(
                    &layer.path,
                    attestation,
                    checked,
                    observe,
                ),
                None => {
                    gen_core::PinnedWeightsFile::pin_with_progress(&layer.path, checked, observe)
                }
            }
            .map_err(|e| match e {
                gen_core::Error::Canceled => {
                    refuse("source-acquisition", H3_PREPARATION_CANCELED.to_owned())
                }
                other => refuse("source-drift", other.to_string()),
            })?;
            let expected = layer
                .layer
                .source
                .content_digest()
                .map_err(|e| refuse("source-drift", e.to_string()))?;
            let pin_sha = pin
                .require_content_sha256()
                .map_err(|e| refuse("source-drift", e.to_string()))?;
            if expected.len() != 64
                || !(0..32).all(|i| {
                    u8::from_str_radix(&expected[2 * i..2 * i + 2], 16).ok() == Some(pin_sha[i])
                })
            {
                return Err(refuse(
                    "source-drift",
                    format!(
                        "source digest changed before pinning {}",
                        layer.path.display()
                    ),
                ));
            }
            Ok(pin)
        })
        .collect::<WorkerResult<Vec<_>>>()?;
    let bound_config = sceneworks_core::minimax_h3_import::bound_config(&resolved.plan.context)
        .map_err(|reason| refuse("invalid-bound-config", reason))?;
    let inventory = with_imported_h3_source_seals(&pins, || {
        sceneworks_core::minimax_h3_codec::H3SourceInventory::from_resolved_with_config_and_check(
            &resolved,
            bound_config,
            check,
        )
    })
    .map_err(|reason| refuse("invalid-tensor-inventory", reason))?;
    sceneworks_core::minimax_h3_import::verify_imported_pruning(&assembly, &inventory)
        .map_err(|reason| refuse("pruning-incompatible", reason))?;
    let mut produced_attestations = None;
    let (directory, derivative, normalization_cache_outcome) = if inventory.requires_normalization {
        use sceneworks_core::checkpoint_derivative::{
            CheckpointDerivativeOutcomeV1, CheckpointDerivativeStore,
        };
        let cache = CheckpointDerivativeStore::open(&settings.data_dir)
            .map_err(|e| refuse("normalization", e.to_string()))?;
        let normalization = inventory.derivative_request();
        // A derivative produced here was hashed as it was written; its attestations let the load
        // seals below redeem that digest instead of re-reading the files (sc-26691).
        let (cache_outcome, attested) = cache
            .ensure_resolved_attested_with_check(&resolved, &normalization, check, |outputs| {
                with_imported_h3_source_seals(&pins, || {
                    inventory.produce_with_check(outputs, check)
                })
            })
            .map_err(|e| refuse("normalization", e.to_string()))?;
        produced_attestations = Some(attested);
        let cache_outcome =
            match cache_outcome {
                CheckpointDerivativeOutcomeV1::Contended => return Err(refuse(
                    "normalization-busy",
                    "this H3 source is being normalized by another load; retry after it completes"
                        .into(),
                )),
                CheckpointDerivativeOutcomeV1::Produced(_) => "produced",
                CheckpointDerivativeOutcomeV1::AlreadyPresent(_) => "hit",
            };
        let lease = cache
            .acquire_with_check(&resolved, &normalization, check)
            .map_err(|e| refuse("normalization", e.to_string()))?
            .ok_or_else(|| {
                refuse(
                    "normalization",
                    "normalized H3 artifact disappeared before leasing".into(),
                )
            })?;
        let key = cache
            .cache_key(&resolved, &normalization)
            .map_err(|e| refuse("normalization", e.to_string()))?;
        let directory = cache
            .cache()
            .bundle_path(&key)
            .map_err(|e| refuse("normalization", e.to_string()))?;
        (directory, Some(lease), cache_outcome)
    } else {
        let layer = resolved
            .layers
            .iter()
            .find(|layer| layer.layer.layer_id == assembly.transformer_layer_id)
            .ok_or_else(|| {
                refuse(
                    "missing-component",
                    "bound transformer layer is absent".into(),
                )
            })?;
        (
            layer
                .path
                .parent()
                .ok_or_else(|| {
                    refuse(
                        "missing-component",
                        "transformer has no component directory".into(),
                    )
                })?
                .to_path_buf(),
            None,
            "not_required",
        )
    };
    check().map_err(|error| refuse("source-acquisition", error.to_string()))?;
    with_imported_h3_source_seals(&pins, || {
        verify_imported_h3_pruning_directory_with_check(
            &directory,
            assembly.pruning.as_ref(),
            check,
        )
    })
    .map_err(|reason| refuse("pruning-incompatible", reason))?;
    // Refuse newly added/unplanned siblings: native providers map every visible safetensors in the
    // directory, so a verified shard set alone cannot authorize a foreign file beside it.
    let planned: std::collections::BTreeSet<_> = if inventory.requires_normalization {
        inventory.derivative_request().outputs.into_iter().collect()
    } else {
        resolved
            .layers
            .iter()
            .filter_map(|l| l.path.file_name().map(|n| n.to_string_lossy().into_owned()))
            .collect()
    };
    for entry in
        std::fs::read_dir(&directory).map_err(|e| refuse("missing-component", e.to_string()))?
    {
        let entry = entry.map_err(|e| refuse("missing-component", e.to_string()))?;
        let path = entry.path();
        if path
            .extension()
            .is_some_and(|e| e == "safetensors" || e == "gguf")
            && !planned.contains(&entry.file_name().to_string_lossy().into_owned())
        {
            return Err(refuse(
                "unconsumed-layer",
                format!("unplanned H3 backbone file {}", path.display()),
            ));
        }
    }
    let mut load_seals = pins.clone();
    if let Some(lease) = &derivative {
        // Bind normalized files to the hashes proven by acquire_complete, rather than treating
        // a fresh pin of whatever now occupies a published derivative as new authority.
        for member in &lease.artifact().closure.members {
            for file in &member.files {
                let relative = member.destination.join(&file.relative_path);
                let path = directory.join(&relative);
                let checked = || match check() {
                    Ok(()) => Ok(()),
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {
                        Err(gen_core::Error::Canceled)
                    }
                    Err(error) => Err(gen_core::Error::Io(error)),
                };
                let observe = |progress: &gen_core::runtime::ArtifactSealProgress| {
                    sceneworks_core::minimax_h3_load::observe_artifact_seal_progress(progress)
                };
                // The attestation is redeemed only while gen-core's own fresh capture of the file's
                // identity matches the one taken when the writer closed; otherwise this is a pin.
                let attestation = produced_attestations
                    .as_ref()
                    .and_then(|attested| attested.get(&relative))
                    .and_then(|attested| attested.seal_attestation().cloned());
                let pin = match &attestation {
                    Some(attestation) => gen_core::PinnedWeightsFile::pin_attested_with_progress(
                        &path,
                        attestation,
                        checked,
                        observe,
                    ),
                    None => gen_core::PinnedWeightsFile::pin_with_progress(&path, checked, observe),
                }
                .map_err(|e| match e {
                    gen_core::Error::Canceled => {
                        refuse("source-acquisition", H3_PREPARATION_CANCELED.to_owned())
                    }
                    other => refuse("source-drift", other.to_string()),
                })?;
                let actual = format!(
                    "sha256:{}",
                    pin.require_content_sha256_hex()
                        .map_err(|e| refuse("source-drift", e.to_string()))?
                );
                if file.sha256.as_deref() != Some(actual.as_str()) {
                    return Err(refuse(
                        "source-drift",
                        format!(
                            "normalized H3 file changed after acquisition: {}",
                            path.display()
                        ),
                    ));
                }
                load_seals.push(pin);
            }
        }
    }
    let load_authority = sceneworks_core::minimax_h3_load::H3SourceAuthority::new(
        load_seals,
        directory.clone(),
        planned,
    )
    .map_err(|e| refuse("source-drift", e))?;
    let load_authority = if let Some(verified) = &settings.verified_plan_layers {
        load_authority.with_portable_lease(verified.lease(), derivative)
    } else {
        load_authority.with_leases(
            source_lease.expect("unbound H3 import holds its local source lease"),
            derivative,
        )
    };
    check().map_err(|error| refuse("source-acquisition", error.to_string()))?;
    Ok(ImportedMiniMaxH3Dit {
        load_authority,
        normalization_cache_outcome,
        semantic_digest: resolved.plan.semantic_digest().ok(),
        // Report the server-owned import id, not the synthetic worker reconstruction id. The
        // semantic digest remains the cross-host byte/plan identity used for admission.
        plan_id: if settings.verified_plan_layers.is_some() {
            entry
                .get("importPlan")
                .and_then(Value::as_object)
                .and_then(|plan| plan.get("planId"))
                .and_then(Value::as_str)
                .unwrap_or(&resolved.plan.plan_id)
                .to_owned()
        } else {
            resolved.plan.plan_id.clone()
        },
        checkpoint_id,
        transformer_dir: directory,
        partition: assembly.partition,
        pruning: assembly.pruning.clone(),
        assembly: assembly.to_json(),
        component_bindings: json!({"tier":entry.get("importComponentTier"),"downloads":entry.get("downloads")}),
        _pins: pins,
    })
}

/// Verify the leased canonical component against the source-bound table and complete reduced basis.
#[cfg(native_lane)]
#[cfg(all(native_lane, test))]
pub(super) fn verify_imported_h3_pruning_directory(
    directory: &Path,
    expected: Option<&sceneworks_core::minimax_h3_codec::H3PruningBinding>,
) -> Result<(), String> {
    verify_imported_h3_pruning_directory_with_check(directory, expected, &|| Ok(()))
}

#[cfg(native_lane)]
fn verify_imported_h3_pruning_directory_with_check(
    directory: &Path,
    expected: Option<&sceneworks_core::minimax_h3_codec::H3PruningBinding>,
    check: &dyn Fn() -> std::io::Result<()>,
) -> Result<(), String> {
    check().map_err(|error| error.to_string())?;
    let Some(expected) = expected else {
        return Ok(());
    };
    let mut files = Vec::new();
    for entry in std::fs::read_dir(directory).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let path = entry.path();
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| "H3 canonical component filename is not UTF-8")?;
        if path.is_file()
            && (path.extension().is_some_and(|ext| ext == "safetensors")
                || matches!(
                    name.as_str(),
                    "config.json" | "diffusion_pytorch_model.safetensors.index.json"
                ))
        {
            files.push((name, path));
        }
    }
    files.sort_by(|left, right| left.0.cmp(&right.0));
    let canonical =
        sceneworks_core::minimax_h3_codec::H3SourceInventory::from_files_with_config_and_check(
            &files, None, check,
        )?;
    if canonical.pruning.as_ref() != Some(expected) {
        return Err(
            "sealed H3 component has a different pruning table/basis identity or source precision"
                .into(),
        );
    }
    Ok(())
}

/// The request as its declared task partition sees it — for SEMANTICS only (shape validation, the
/// frame lattice, sampling defaults, resident tier order). The imported request itself is what
/// every identity-bearing record is written from.
#[cfg(native_lane)]
pub(super) fn imported_minimax_h3_partition_request(
    request: &VideoRequest,
) -> WorkerResult<VideoRequest> {
    let mut partition = request.clone();
    partition.model = sceneworks_core::minimax_h3_import::entry_partition_model(
        &request.model_manifest_entry,
        request.mode == "reference_to_video",
    )
    .map_err(|reason| {
        WorkerError::InvalidPayload(format!("[checkpoint-plan:unsupported-operation] {reason}"))
    })?
    .to_owned();
    Ok(partition)
}

/// Record the imported weight identity on the asset's raw settings.
#[cfg(native_lane)]
fn record_imported_minimax_h3_identity(
    raw_settings: &mut Value,
    dit: &ImportedMiniMaxH3Dit,
    shared_tier: &str,
) {
    if let Value::Object(raw) = raw_settings {
        // Advanced settings cannot claim a conversion. Only the lease retained through this
        // render names an actual shared-cache derivative; the API redeems its bound receipt.
        raw.remove("checkpointDerivative");
        if let Some(cache_key) = dit.load_authority.derivative_cache_key() {
            raw.insert(
                "checkpointDerivative".to_owned(),
                json!({"cacheKey":cache_key}),
            );
        }
        raw.insert(
            "importPlan".to_owned(),
            json!({
                "checkpointId": dit.checkpoint_id,
                "planId": dit.plan_id,
                "semanticDigest": dit.semantic_digest,
                "assembly": dit.assembly,
            }),
        );
        raw.insert(
            "minimaxH3Tier".to_owned(),
            Value::String(IMPORTED_MINIMAX_H3_TIER.to_owned()),
        );
        raw.insert(
            "minimaxH3SharedTier".to_owned(),
            Value::String(shared_tier.to_owned()),
        );
        raw.insert(
            "minimaxH3ComponentBindings".to_owned(),
            dit.component_bindings.clone(),
        );
    }
}

/// The tier label an imported dense DiT loads at: not one of the builtin tiers, so it is never
/// mistaken for (or reconciled against) a resident `q4`/`q8`/`bf16` DiT.
#[cfg(native_lane)]
const IMPORTED_MINIMAX_H3_TIER: &str = "imported";

/// Validate shared components with the pinned provider's parsers before provider loading.
#[cfg(native_lane)]
fn validate_imported_minimax_h3_shared(root: &Path, encoder: &Path) -> WorkerResult<()> {
    use crate::inference_runtime::memory_helpers::minimax_h3 as engine;
    let refuse = |reason: String| {
        WorkerError::InvalidPayload(format!("[checkpoint-plan:incompatible-component] {reason}"))
    };
    let read = |path: PathBuf| {
        std::fs::read_to_string(&path)
            .map_err(|error| refuse(format!("{}: {error}", path.display())))
    };
    let text = read(encoder.join("config.json"))?;
    let text_json: Value = serde_json::from_str(&text)
        .map_err(|error| refuse(format!("text_encoder/config.json: {error}")))?;
    let te = engine::text_encoder::MiniMaxH3TeConfig::from_config_json(&text)
        .map_err(|error| refuse(format!("text_encoder/config.json: {error}")))?;
    if text_json.get("model_type").and_then(Value::as_str) != Some("qwen3_vl")
        || te != engine::text_encoder::MiniMaxH3TeConfig::qwen3_vl_32b()
    {
        return Err(refuse(
            "text_encoder/config.json is not the compatible H3 Qwen3-VL-32B conditioning contract"
                .to_owned(),
        ));
    }
    let video = engine::config::MiniMaxH3VaeConfig::from_diffusers_json(&read(
        root.join("vae/config.json"),
    )?)
    .map_err(|error| refuse(format!("vae/config.json: {error}")))?;
    let expected = engine::config::MiniMaxH3VaeConfig::default();
    if (
        video.latent_channels,
        video.in_channels,
        video.out_channels,
        video.patch_size,
        video.patch_size_t,
        video.clip_length,
        video.token_drop,
    ) != (
        expected.latent_channels,
        expected.in_channels,
        expected.out_channels,
        expected.patch_size,
        expected.patch_size_t,
        expected.clip_length,
        expected.token_drop,
    ) {
        return Err(refuse(
            "vae/config.json is incompatible with H3's video latent/temporal contract".to_owned(),
        ));
    }
    let audio = engine::audio_config::MiniMaxH3AudioVaeConfig::from_source_files(
        &read(root.join("FL2VA/audio_vae/config.json"))?,
        &read(root.join("FL2VA/audio_vae/config.yaml"))?,
        &read(root.join("FL2VA/audio_vae/metadata.json"))?,
    )
    .map_err(|error| refuse(format!("FL2VA/audio_vae: {error}")))?;
    audio
        .cross_check_diffusers_json(&read(root.join("audio_vae/config.json"))?)
        .map_err(|error| refuse(format!("audio_vae/config.json: {error}")))?;
    if audio.sample_rate != 32000 || audio.latent_channels != 32 || audio.output_channels != 2 {
        return Err(refuse(
            "audio_vae/config.json must preserve H3's 32kHz stereo/32-channel latent contract"
                .to_owned(),
        ));
    }
    let tokenizer: Value = serde_json::from_str(&read(root.join("tokenizer/tokenizer.json"))?)
        .map_err(|error| refuse(format!("tokenizer/tokenizer.json: {error}")))?;
    if tokenizer
        .get("model")
        .and_then(|model| model.get("type"))
        .and_then(Value::as_str)
        != Some("BPE")
    {
        return Err(refuse(
            "tokenizer/tokenizer.json has no compatible tokenizer model".to_owned(),
        ));
    }
    let added = tokenizer.get("added_tokens").and_then(Value::as_array);
    for (token, id) in [
        ("<|image_pad|>", te.image_token_id),
        ("<|video_pad|>", te.video_token_id),
        ("<|vision_start|>", te.vision_start_token_id),
        ("<|vision_end|>", te.vision_end_token_id),
    ] {
        if !added.into_iter().flatten().any(|value| {
            value.get("content").and_then(Value::as_str) == Some(token)
                && value.get("id").and_then(Value::as_i64) == Some(i64::from(id))
        }) {
            return Err(refuse(format!(
                "tokenizer/tokenizer.json has incompatible {token} token id; expected {id}"
            )));
        }
    }
    // The H3 processor lives in the provider, not an external processor_config.json. Its token
    // presentation requires MiniMax's additions in exactly the published order.
    let config: Value = serde_json::from_str(&read(root.join("tokenizer/tokenizer_config.json"))?)
        .map_err(|error| refuse(format!("tokenizer/tokenizer_config.json: {error}")))?;
    let declared = config
        .get("additional_special_tokens")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            refuse("tokenizer/tokenizer_config.json has no additional_special_tokens".to_owned())
        })?;
    let specials = engine::text_encoder::MINIMAX_ADDED_SPECIALS;
    if declared.len() < specials.len()
        || !declared[declared.len() - specials.len()..]
            .iter()
            .zip(specials)
            .all(|(actual, expected)| actual.as_str() == Some(expected))
    {
        return Err(refuse("tokenizer/tokenizer_config.json must preserve MiniMax-H3's seven additional special tokens in order".to_owned()));
    }
    for token in &declared[..declared.len() - specials.len()] {
        let known = token.as_str().is_some_and(|token| {
            tokenizer["model"]["vocab"].get(token).is_some()
                || added
                    .into_iter()
                    .flatten()
                    .any(|value| value.get("content").and_then(Value::as_str) == Some(token))
        });
        if !known {
            return Err(refuse("tokenizer/tokenizer_config.json assigns unrecognized tokens before H3 specials, changing their ids".to_owned()));
        }
    }
    Ok(())
}

/// The reference DiT partition directory `mlx-gen-minimax-h3::load` probes as the staged DiT's
/// SIBLING (`REFERENCE_DIT_PARTITION` in the provider) — the `transformer_ref` row of
/// `minimax_h3_import::MINIMAX_H3_RESIDENT_COMPONENTS`.
#[cfg(native_lane)]
const MINIMAX_H3_REFERENCE_DIT_DIR: &str = "transformer_ref";

#[cfg(native_lane)]
struct ImportedH3Components {
    root: PathBuf,
    encoder: PathBuf,
    companion: PathBuf,
    tier: &'static str,
}

/// Imports consume the admitted component closure, not mutable refs/main or the stock model's
/// default tier search. Explicit precision controls may confirm this closure, never replace it.
#[cfg(native_lane)]
fn resolve_imported_h3_components(
    settings: &Settings,
    request: &VideoRequest,
    dit: &ImportedMiniMaxH3Dit,
) -> WorkerResult<ImportedH3Components> {
    let refuse = |reason: String| {
        WorkerError::InvalidPayload(format!("[checkpoint-plan:missing-component] {reason}"))
    };
    let tier = sceneworks_core::minimax_h3_import::selected_import_component_tier(
        &request.model_manifest_entry,
    )
    .map_err(refuse)?;
    let dit_config: Value =
        serde_json::from_slice(&std::fs::read(dit.transformer_dir.join("config.json"))?)
            .map_err(|error| refuse(format!("bound transformer config: {error}")))?;
    if let Some(bits) = request
        .options()
        .mlx_quantize
        .as_ref()
        .filter(|bound| {
            matches!(
                bound.origin,
                sceneworks_core::resolved_options::Origin::Authored { .. }
            )
        })
        .and_then(|bound| bound.value)
    {
        let explicit = crate::payload::tier_for_bits(Some(bits), "q4");
        if explicit != tier {
            return Err(refuse(format!("explicit {explicit} shared precision differs from the imported checkpoint's bound {tier} closure; no component substitution is permitted")));
        }
    }
    let rows = request
        .model_manifest_entry
        .get("downloads")
        .and_then(Value::as_array)
        .filter(|rows| !rows.is_empty())
        .ok_or_else(|| refuse("the imported checkpoint has no bound component downloads".into()))?;
    let resolver = sceneworks_core::model_artifacts::ModelArtifactResolver::new(
        sceneworks_core::hf_home::model_source_library(&settings.data_dir),
    );
    let mut components = std::collections::BTreeMap::new();
    for row in rows {
        if row.get("coRequisite").and_then(Value::as_bool) != Some(true) {
            return Err(refuse(
                "an imported component binding is not a co-requisite".into(),
            ));
        }
        if row
            .get("variant")
            .and_then(Value::as_str)
            .is_some_and(|selected| selected != tier)
        {
            return Err(refuse(
                "component binding disagrees with the selected shared tier".into(),
            ));
        }
        let repo = row
            .get("repo")
            .and_then(Value::as_str)
            .ok_or_else(|| refuse("component binding has no repository".into()))?;
        let revision = row
            .get("revision")
            .and_then(Value::as_str)
            .ok_or_else(|| refuse(format!("{repo}: component binding has no exact revision")))?;
        let (_, snapshot) = resolver
            .discover_source_snapshot(repo, Some(revision))
            .map_err(|error| refuse(format!("{repo}@{revision}: {error}")))?;
        if !sceneworks_core::minimax_h3_import::import_component_files_complete(&snapshot, row) {
            return Err(refuse(format!(
                "{repo}@{revision}: bound component is incomplete"
            )));
        }
        sceneworks_core::minimax_h3_import::import_component_configuration_compatible(
            &snapshot,
            row,
            &dit_config,
        )
        .map_err(|reason| {
            WorkerError::InvalidPayload(format!(
                "[checkpoint-plan:incompatible-component] {reason}"
            ))
        })?;
        let files = row
            .get("files")
            .and_then(Value::as_array)
            .ok_or_else(|| refuse("component binding has no files".into()))?;
        for file in files
            .iter()
            .filter_map(Value::as_str)
            .filter(|file| !file.contains(['*', '?', '[']))
        {
            if !crate::safe_join(&snapshot, file)?.is_file() {
                return Err(refuse(format!("{repo}@{revision}: missing {file}")));
            }
        }
        let subdir = row
            .get("subdir")
            .and_then(Value::as_str)
            .or_else(|| {
                files
                    .iter()
                    .filter_map(Value::as_str)
                    .find_map(|file| file.strip_suffix("/*"))
            })
            .ok_or_else(|| {
                refuse(format!(
                    "{repo}@{revision}: component binding has no directory"
                ))
            })?;
        let name = row
            .get("componentId")
            .and_then(Value::as_str)
            .or_else(|| subdir.rsplit('/').next())
            .unwrap_or_default();
        let name = match name {
            "video_vae" => "vae",
            "fl2va_audio_vae_config" => "FL2VA/audio_vae",
            other => other,
        };
        if components
            .insert(name.to_owned(), crate::safe_join(&snapshot, subdir)?)
            .is_some()
        {
            return Err(refuse(format!("duplicate bound {name} component")));
        }
    }
    let component = |name: &str| {
        components
            .get(name)
            .cloned()
            .ok_or_else(|| refuse(format!("the imported closure is missing {name}")))
    };
    let tokenizer = component("tokenizer")?;
    let base = tokenizer
        .parent()
        .ok_or_else(|| refuse("tokenizer has no snapshot root".into()))?
        .to_path_buf();
    let shared = ["tokenizer", "vae", "audio_vae", "FL2VA/audio_vae"];
    let root = if shared.iter().all(|name| {
        components
            .get(*name)
            .is_some_and(|dir| *dir == base.join(name))
    }) {
        base
    } else {
        use sha2::{Digest, Sha256};
        let mut identity = Sha256::new();
        for name in shared {
            identity.update(name.as_bytes());
            identity.update(component(name)?.as_os_str().as_encoded_bytes());
            identity.update([0]);
        }
        let root = settings
            .data_dir
            .join("cache/minimax-h3-shared")
            .join(format!("{:x}", identity.finalize()));
        std::fs::create_dir_all(&root)?;
        for name in shared {
            dit.load_authority
                .stage_component(
                    &settings.data_dir,
                    &dit.assembly,
                    &root.join(name),
                    &component(name)?,
                )
                .map_err(WorkerError::InvalidPayload)?;
        }
        root
    };
    let encoder = component("text_encoder")?;
    validate_imported_minimax_h3_shared(&root, &encoder)?;
    let companion = match dit.partition {
        sceneworks_core::minimax_h3_import::MiniMaxH3Partition::Fl2va => {
            component("transformer_ref")?
        }
        sceneworks_core::minimax_h3_import::MiniMaxH3Partition::Ref2va => component("transformer")?,
        sceneworks_core::minimax_h3_import::MiniMaxH3Partition::Hybrid => {
            dit.transformer_dir.clone()
        }
    };
    Ok(ImportedH3Components {
        root,
        encoder,
        companion,
        tier,
    })
}

/// Resolve shared components and the explicitly recorded load-only companion. MLX eagerly probes
/// both task directories, so an explicit hybrid binds the imported DiT at both paths; a single
/// partition import binds it only at its declared task path. Unsupported operations refuse before
/// this load can use a resident companion for denoising.
#[cfg(target_os = "macos")]
pub(super) fn resolve_imported_minimax_h3_load(
    settings: &Settings,
    request: &VideoRequest,
    dit: &ImportedMiniMaxH3Dit,
) -> WorkerResult<(MiniMaxH3Load, &'static str)> {
    let resident = resolve_imported_h3_components(settings, request, dit)?;
    let companion = resident.companion.clone();
    let staged = stage_imported_minimax_h3_assembly(settings, dit, &companion)?;
    Ok((
        MiniMaxH3Load {
            root: resident.root,
            dit_dir: staged.join(MINIMAX_H3_DIT_COMPONENT),
            text_encoder_dir: Some(resident.encoder),
            // The imported DiT is DENSE: `spec.quantize` asserts the staged DiT's tier, and a dense
            // directory carries no quantization marker. The resident reference partition may be
            // packed; the provider reconciles a packed partition against `None` as agreed.
            quant: None,
            tier: IMPORTED_MINIMAX_H3_TIER,
        },
        resident.tier,
    ))
}

/// Stage both task paths according to the declared compatibility. The key includes plan identity,
/// semantic digest, partition and source directories; Windows uses snapshot-style file hardlinks
/// rather than privilege-gated directory links, and Unix uses directory symlinks. No tensor copies.
/// Stage the Candle load's task paths inside preparation, while its seals can still be settled.
///
/// Windows stages them with file hard links, and a new link updates the linked file's ChangeTime,
/// which the post-load seal check reads as drift: the CUDA campaign's imported Ref2VA render failed
/// "artifact seal mismatch after load" on a file whose bytes never changed. Staging here and then
/// re-pinning only the drifted seals against their original digests leaves the load's own staging
/// call a no-op relink (staging skips a file already linked). Unix stages directory symlinks, which
/// leave the linked files untouched, so nothing drifts there.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn prestage_imported_minimax_h3_task_paths(
    settings: &Settings,
    request: &VideoRequest,
    mut dit: ImportedMiniMaxH3Dit,
    check: &dyn Fn() -> std::io::Result<()>,
) -> WorkerResult<ImportedMiniMaxH3Dit> {
    if dit.partition != sceneworks_core::minimax_h3_import::MiniMaxH3Partition::Fl2va {
        let bound = resolve_imported_h3_components(settings, request, &dit)?;
        stage_imported_minimax_h3_assembly(settings, &dit, &bound.companion)?;
    }
    dit.load_authority
        .reseal_after_link_staging(check)
        .map_err(|error| {
            WorkerError::InvalidPayload(format!(
                "[checkpoint-plan:source-drift] checkpoint {:?}: {error}",
                dit.checkpoint_id
            ))
        })?;
    Ok(dit)
}

/// MLX stages imported task paths with directory symlinks after preparation; nothing to settle.
#[cfg(target_os = "macos")]
fn prestage_imported_minimax_h3_task_paths(
    _settings: &Settings,
    _request: &VideoRequest,
    dit: ImportedMiniMaxH3Dit,
    _check: &dyn Fn() -> std::io::Result<()>,
) -> WorkerResult<ImportedMiniMaxH3Dit> {
    Ok(dit)
}

#[cfg(native_lane)]
fn stage_imported_minimax_h3_assembly(
    settings: &Settings,
    dit: &ImportedMiniMaxH3Dit,
    reference: &Path,
) -> WorkerResult<PathBuf> {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    for part in [
        dit.checkpoint_id.as_bytes(),
        dit.plan_id.as_bytes(),
        dit.semantic_digest
            .as_deref()
            .unwrap_or_default()
            .as_bytes(),
        dit.partition.as_str().as_bytes(),
        dit.transformer_dir.as_os_str().as_encoded_bytes(),
        reference.as_os_str().as_encoded_bytes(),
    ] {
        hasher.update(part);
        hasher.update([0]);
    }
    if let Some(pruning) = &dit.pruning {
        hasher.update(pruning.topology_id.as_bytes());
        hasher.update([0]);
        hasher.update(pruning.identity.as_bytes());
        hasher.update([0]);
    }
    let key = format!("{:x}", hasher.finalize());
    let staged = settings
        .data_dir
        .join("cache")
        .join("minimax-h3-assemblies")
        .join(&key[..32]);
    std::fs::create_dir_all(&staged)?;
    for (name, target) in [
        (
            MINIMAX_H3_DIT_COMPONENT,
            if dit.partition.supports_base() {
                dit.transformer_dir.as_path()
            } else {
                reference
            },
        ),
        (
            MINIMAX_H3_REFERENCE_DIT_DIR,
            if dit.partition.supports_references() {
                dit.transformer_dir.as_path()
            } else {
                reference
            },
        ),
    ] {
        dit.load_authority
            .stage_component(
                &settings.data_dir,
                &dit.assembly,
                &staged.join(name),
                target,
            )
            .map_err(WorkerError::InvalidPayload)?;
    }
    Ok(staged)
}

/// Candle shares the installed conditioner/VAEs and derives Ref2VA's DiT by the same sibling rule.
/// Base-only imports need no sibling staging; reference-capable imports stage the declared task
/// paths, retaining the imported bytes for every admitted operation.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn resolve_candle_imported_minimax_h3_load(
    settings: &Settings,
    request: &VideoRequest,
    dit: &ImportedMiniMaxH3Dit,
) -> WorkerResult<(CandleMiniMaxH3Load, &'static str)> {
    let bound = resolve_imported_h3_components(settings, request, dit)?;
    // Base imports keep their direct path (including linked sources on another Windows volume).
    // Semantic identity is carried by the supplemental prepared cache context, not by hardlinks.
    // The frozen companion the import committed is still ACQUIRED explicitly: the direct DiT
    // directory's sibling is not the library's q4/transformer_ref, so prepared-file acquisition
    // receives the companion path itself or the frozen component closure would refuse the
    // render before any provider execution.
    let (dit_dir, companion_dir) =
        if dit.partition == sceneworks_core::minimax_h3_import::MiniMaxH3Partition::Fl2va {
            (dit.transformer_dir.clone(), Some(bound.companion.clone()))
        } else {
            (
                stage_imported_minimax_h3_assembly(settings, dit, &bound.companion)?
                    .join(MINIMAX_H3_DIT_COMPONENT),
                // The staged assembly already exposes the companion as the DiT's sibling.
                None,
            )
        };
    Ok((
        CandleMiniMaxH3Load {
            root: bound.root,
            dit_dir: Some(dit_dir),
            text_encoder_dir: Some(bound.encoder),
            companion_dir,
            quant: None,
            tier: IMPORTED_MINIMAX_H3_TIER,
        },
        bound.tier,
    ))
}

#[cfg(all(test, native_lane))]
mod input_stream_regression {
    use super::*;

    #[test]
    fn audio_detection_survives_long_logs_and_ignores_output_only_audio() {
        for (input_audio, output_audio) in [(true, false), (false, true)] {
            let mut log =
                String::from("Input #0, mov, from 'fixture.mp4':\n  Stream #0:0: Video: h264\n");
            if input_audio {
                log.push_str("  Stream #0:1: Audio: aac\n");
            }
            log.push_str("Output #0, image2, to 'frames':\n");
            if output_audio {
                log.push_str("  Stream #0:1: Audio: pcm_s16le\n");
            }
            log.push_str(&"diagnostic progress\n".repeat(10_000));
            let mut capture = sceneworks_core::media_process::ParsedStderr::new(
                MinimaxH3InputStreams::default(),
                MinimaxH3InputStreams::read_line,
            );
            for bytes in log.as_bytes().chunks(7) {
                capture.push(bytes);
            }
            let capture = capture.complete();
            assert_eq!(capture.data.audio, input_audio);
            assert_eq!(minimax_h3_clip_input_has_audio(&log), input_audio);
            assert!(capture.as_ref().len() <= sceneworks_core::media_process::STDERR_LIMIT);
        }
    }
}
