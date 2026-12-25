#[cfg(native_lane)]
use super::ltx::resolve_keyframe_conditioning;
#[allow(unused_imports)]
use super::prelude::*;
#[cfg(target_os = "macos")]
use super::{ltx::resolve_clip_media_path, vace::FRAME_PAD_COLOR};
#[cfg(target_os = "macos")]
use super::{
    ltx::{ltx_engine_id, resolve_ltx_model_dir},
    mochi::{mochi_engine_id, resolve_mochi_model_dir},
    scail2::{resolve_scail2_model_dir, scail2_engine_id},
};

// ---------------------------------------------------------------------------
// Real MLX Wan2.2 generation (macOS, via mlx-gen-wan, sc-3034): T2V/TI2V (5B
// dense, z48 VAE), T2V/I2V (A14B dual-expert MoE) + MoE/Lightning LoRA. Decodes
// the engine's `GenerationOutput::Video { frames, fps, audio: None }` into a
// `DecodedVideo` and reuses the [`encode_media`] pipeline above. LTX (sc-3035) and
// every other model keep the procedural stub.
// ---------------------------------------------------------------------------

/// Adapter id recorded on a real MLX Wan asset (mirrors the image `mlx_*` convention).
#[cfg(target_os = "macos")]
pub(super) const WAN_ADAPTER: &str = "mlx_wan";

/// Resolve a Wan request into a [`VideoGenInput`] and run it (sc-3034).
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_wan(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &'static str,
    backend: &str,
) -> WorkerResult<DecodedVideo> {
    let (steps, guidance) = wan_sampling(engine_id, request);
    let negative_prompt = non_empty_negative_prompt(request);
    let conditioning = match request.mode.as_str() {
        "extend_clip" | "video_bridge" => {
            resolve_wan_clip_conditioning(api, settings, job, request, project_path, engine_id)
                .await?
        }
        _ => resolve_wan_conditioning(settings, request, project_path, engine_id)?,
    };
    ensure_wan_tier_present(api, settings, job, request).await?;
    ensure_wan_lightning_present(api, settings, job, request, engine_id).await?;
    let (model_dir, quant) = if wan_tier_repo(&request.model).is_some() {
        resolve_wan_tier_dir_and_quant(settings, request, engine_id)?
    } else {
        (
            resolve_wan_model_dir(settings, &request.model, engine_id)?,
            wan_load_quant(engine_id, request, false)?,
        )
    };
    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id,
        model_dir,
        quant,
        adapters: resolve_wan_adapters(settings, request, engine_id)?,
        conditioning,
        prompt: request.prompt.clone(),
        negative_prompt,
        width: request.width,
        height: request.height,
        frames: wan_frame_count(request.raw_frame_count()),
        fps: request.fps,
        steps,
        guidance,
        seed: resolve_video_seed(request) as u64,
        ..VideoGenInput::default()
    };
    generate_video(
        api,
        settings,
        job,
        backend,
        request.options(),
        &request.portable_aux,
        input,
    )
    .await
}

/// Raw-settings recorded on a real MLX Wan asset: the request's `advanced` knobs plus
/// the real-inference markers (mirrors the image `mlx_raw_settings`). Also records the
/// effective sampler the worker actually dispatched (sc-4997) — the 5B interim default / the
/// 14B Lightning preset — so the chosen steps/CFG is inspectable on the asset, not silent.
#[cfg(target_os = "macos")]
pub(super) fn wan_raw_settings(request: &VideoRequest, engine_id: &str) -> Value {
    let mut raw = request.advanced.clone();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("model".to_owned(), Value::String(request.model.clone()));
    raw.insert("fps".to_owned(), json!(request.fps));
    let (steps, guidance) = wan_sampling(engine_id, request);
    if let Some(steps) = steps {
        raw.insert("effectiveSteps".to_owned(), json!(steps));
    }
    if let Some(guidance) = guidance {
        raw.insert("effectiveGuidanceScale".to_owned(), json!(guidance));
    }
    Value::Object(raw)
}

/// SceneWorks Wan model id → mlx-gen registry id, or `None` if `model` is not a Wan
/// family id this worker serves.
#[cfg(target_os = "macos")]
pub(super) fn wan_engine_id(model: &str) -> Option<&'static str> {
    match model {
        "wan_2_2" => Some("wan2_2_ti2v_5b"),
        "wan_2_2_t2v_14b" => Some("wan2_2_t2v_14b"),
        "wan_2_2_i2v_14b" => Some("wan2_2_i2v_14b"),
        _ => None,
    }
}

/// Whether the linked Wan engine can serve this request now: a Wan model id with
/// resolvable on-disk weights. Off macOS / non-Wan / weights-absent → the stub
/// (mirrors the image `mlx_available` weights gate).
/// Fail-loud gate for the stub fallback (sc-4176): when the requested model id
/// maps to an MLX video engine family (Wan/LTX) but its weights/snapshot
/// can't be resolved, surface the resolver's precise re-download error instead
/// of silently degrading the job to procedural stub output. Non-engine model
/// ids pass through (the stub is their intended path).
#[cfg(target_os = "macos")]
pub(crate) fn ensure_video_engine_weights(
    request: &VideoRequest,
    settings: &Settings,
) -> WorkerResult<()> {
    // Plan-backed entries (epic 20398). Defense in depth for the MLX lane, mirroring the placement
    // of `candle::plan_backed_wan_video_route` on the other side: there is NO macOS video lane that
    // loads a checkpoint plan — every arm of `resolve_video_route` matches a builtin engine id, and
    // a plan-backed entry carries none of them — so such a request reaches `VideoRoute::Stub` and,
    // without this, COMPLETES with procedural video. The same silent-fake-clip hole sc-4176 opened
    // this gate for, arriving through a new door. Same `[checkpoint-plan:no-video-lane]` tag the
    // candle refusal uses, because it is the same verdict.
    if let Some(checkpoint_id) =
        sceneworks_core::jobs_store::checkpoint_plan_checkpoint_id(&request.model_manifest_entry)
    {
        return Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:no-video-lane] checkpoint {checkpoint_id:?}: no macOS video engine \
             loads a checkpoint plan, and a plan-backed entry never renders procedural stub output"
        )));
    }
    if let Some(engine_id) = wan_engine_id(&request.model) {
        resolve_wan_model_dir(settings, &request.model, engine_id)?;
    }
    if ltx_engine_id(&request.model).is_some() {
        resolve_ltx_model_dir(settings, request)?;
    }
    if scail2_engine_id(&request.model).is_some() {
        resolve_scail2_model_dir(settings)?;
    }
    // Mochi 1 (epic 1788 / sc-11992). Without this arm a Mochi job whose weights don't resolve falls
    // to `VideoRoute::Stub` and the user is handed a PROCEDURAL FAKE VIDEO instead of the resolver's
    // precise "download the tier" / "the shared components are missing" error — exactly the silent
    // degradation sc-4176 added this gate to prevent.
    if mochi_engine_id(&request.model).is_some() {
        resolve_mochi_model_dir(settings, request)?;
    }
    // MiniMax-H3 (epic 17137 / sc-19508). Without an arm here a MiniMax-H3 job whose engine or
    // weights are absent falls to `VideoRoute::Stub` and the user is handed a PROCEDURAL FAKE CLIP
    // — silently, since a generated-looking mp4 at the requested geometry is indistinguishable from
    // a real render until watched. That is the degradation sc-4176 added this gate to prevent, and
    // the same arm Mochi needed.
    //
    // sc-17159 filled this slot with an UNCONDITIONAL refusal carrying a hard-coded "not in the
    // pinned inference revision" string, because at that commit there was no dispatch arm to fall
    // through to. sc-19508 substitutes the real gate rather than deleting the guard: it now asks
    // the REGISTRY whether the engine is linked, checks the conditioning shape against the entry's
    // DiT partition, and then runs the real tier + shared-component resolver — so a job still fails
    // loudly at the current pin, an unprovisioned install still fails loudly after the pin bump,
    // and each failure names its own cause instead of one string covering all three.
    //
    // `crates/sceneworks-worker/src/pinned_engine_geometry.rs` still carries the two mechanisms
    // that force the GEOMETRY tie-in to be revisited on a pin move: `REV_WITHOUT_MINIMAX_H3` and
    // `minimax_h3_arrival_tripwire`. Neither is touched here — this arm no longer depends on the
    // pin being any particular revision, which is the point.
    super::minimax_h3::ensure_minimax_h3_renderable(request, settings)?;
    Ok(())
}

#[cfg(target_os = "macos")]
pub(super) fn wan_available(request: &VideoRequest, settings: &Settings) -> bool {
    match wan_engine_id(&request.model) {
        Some(engine_id) => resolve_wan_model_dir(settings, &request.model, engine_id).is_ok(),
        None => false,
    }
}

/// Resolve the converted MLX snapshot directory for a Wan model (mirrors the Python
/// `_resolve_wan_mlx`): an env override, then the app-managed `<data>/models/mlx/<id>`,
/// then the corresponding turnkey HF MLX snapshot. Final tier selection validates the load files.
#[cfg(target_os = "macos")]
pub(super) fn resolve_wan_model_dir(
    settings: &Settings,
    model: &str,
    _engine_id: &str,
) -> WorkerResult<PathBuf> {
    resolve_wan_candidate(settings, model, discover_mlx_family_root)
}

/// Resolve a Wan root or a family-specific directory inside it, in the existing
/// override / converted / HF-cache order. An incomplete candidate cannot hide
/// a complete one in a later location.
#[cfg(target_os = "macos")]
pub(super) fn resolve_wan_candidate<T>(
    settings: &Settings,
    model: &str,
    select: impl Fn(&Path) -> Option<T>,
) -> WorkerResult<T> {
    let (env, local_id, repo) = match model {
        "wan_2_2" => ("SCENEWORKS_MLX_WAN5B_DIR", "wan_2_2", WAN_TI2V_5B_REPO),
        "wan_2_2_t2v_14b" => (
            "SCENEWORKS_MLX_WAN14B_T2V_DIR",
            "wan_2_2_t2v_14b",
            WAN_T2V_14B_REPO,
        ),
        "wan_2_2_i2v_14b" => (
            "SCENEWORKS_MLX_WAN14B_I2V_DIR",
            "wan_2_2_i2v_14b",
            WAN_I2V_14B_REPO,
        ),
        other => {
            return Err(WorkerError::InvalidPayload(format!(
                "not a Wan model: {other}"
            )))
        }
    };
    resolve_mlx_family_candidate(settings, env, local_id, repo, select)
}

/// Shared family-root lookup for pre-fetch routing. A local conversion has a
/// config; a tier repository can have only a tier directory. Final load
/// selection below checks the family files after the optional tier fetch.
#[cfg(target_os = "macos")]
fn discover_mlx_family_root(root: &Path) -> Option<PathBuf> {
    (root.join("config.json").is_file()
        || ["q4", "q8", "bf16"]
            .iter()
            .any(|tier| root.join(tier).is_dir()))
    .then(|| root.to_path_buf())
}

#[cfg(target_os = "macos")]
pub(super) fn resolve_mlx_family_dir(
    settings: &Settings,
    env_key: &str,
    name: &str,
    repo: &str,
) -> WorkerResult<PathBuf> {
    resolve_mlx_family_candidate(settings, env_key, name, repo, discover_mlx_family_root)
}

/// The common precedence is independent of whether the caller needs a complete
/// model tier, a legacy flat root, or a set of shared assembly components.
#[cfg(target_os = "macos")]
pub(super) fn resolve_mlx_family_candidate<T>(
    settings: &Settings,
    env_key: &str,
    name: &str,
    repo: &str,
    select: impl Fn(&Path) -> Option<T>,
) -> WorkerResult<T> {
    let override_dir = std::env::var(env_key).ok().and_then(|value| {
        let trimmed = value.trim();
        (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
    });
    let managed = settings.data_dir.join("models").join("mlx").join(name);
    override_dir.into_iter()
        .chain(std::iter::once(managed.clone()))
        .chain(std::iter::once_with(|| huggingface_snapshot_dir(&settings.data_dir, repo)).flatten())
        .find_map(|root| select(&root))
        .ok_or_else(|| WorkerError::InvalidPayload(format!(
            "{name}: no usable MLX weights found. Download the complete turnkey {repo} snapshot via the Model Manager, set ${env_key}, or place a converted snapshot at {}.",
            managed.display()
        )))
}

/// The turnkey SceneWorks Wan2.2 **T2V-A14B** MLX repo (sc-9942, epic 8506). Hosts the quant matrix
/// as self-contained tier subdirs `q4/` (default) + `q8/` + `bf16/`, each a COMPLETE dual-expert
/// snapshot (both MoE experts + UMT5 T5 encoder + z16 VAE + tokenizer + `config.json`). This replaces
/// the flat dense-bf16 layout (which quantized at LOAD, staging the full bf16 experts first); the
/// worker now descends into the chosen tier so a pre-packed snapshot loads with no install-time
/// convert peak. The flat root files are kept for back-compat with already-shipped workers that
/// resolve the repo root (a cleanup story drops them once those age out); a new worker only ever
/// resolves the tier subdirs.
#[cfg(target_os = "macos")]
pub(super) const WAN_T2V_14B_REPO: &str = "SceneWorks/wan2.2-t2v-a14b-mlx";

/// Pinned revision for [`WAN_T2V_14B_REPO`] (mirrors [`LTX_BUNDLE_REVISION`], sc-9879). The repo is a
/// hard-coded const — no manifest/payload override reaches the on-demand `q8/*` + `bf16/*` fetches —
/// so pulling the mutable `main` branch would let an upstream re-push silently swap a checkpoint we
/// load. Pin the exact commit that adds the `q4/`/`q8/`/`bf16/` tier subdirs for defense-in-depth
/// (the native downloader still verifies each file's own hash on download). This is the commit that added the
/// `q4/`/`q8/`/`bf16/` tier subdirs (sc-9942).
#[cfg(target_os = "macos")]
pub(super) const WAN_T2V_14B_REVISION: &str = "991eb255c544bbb2e1f1e07da4355c2f0a5337b7";

/// The turnkey SceneWorks Wan2.2 **I2V-A14B** MLX repo (sc-9943, epic 8506). The image→video sibling
/// of [`WAN_T2V_14B_REPO`]: same self-contained `q4/`/`q8/`/`bf16/` tier layout (both MoE experts +
/// UMT5 T5 + z16 VAE + tokenizer + `config.json`), differing only in the experts' `in_dim` (36
/// image-concat conditioning vs 16 text-only). The worker descends into the chosen tier so a
/// pre-packed snapshot loads with no install-time convert peak; the legacy flat root files stay for
/// already-shipped workers.
#[cfg(target_os = "macos")]
pub(super) const WAN_I2V_14B_REPO: &str = "SceneWorks/wan2.2-i2v-a14b-mlx";

/// Pinned revision for [`WAN_I2V_14B_REPO`] (mirrors [`WAN_T2V_14B_REVISION`]). The commit that adds
/// the `q4/`/`q8/`/`bf16/` tier subdirs to the I2V-A14B repo (sc-9943); pinning the exact commit (not
/// the mutable `main`) stops an upstream re-push from silently swapping a checkpoint the on-demand
/// `q8/*` + `bf16/*` fetch loads (the native downloader still verifies each file's own hash on download).
#[cfg(target_os = "macos")]
pub(super) const WAN_I2V_14B_REVISION: &str = "c6c786170031eccc3a1fac0f98f1ad4ff988271e";

/// The turnkey SceneWorks Wan2.2 **TI2V-5B** MLX repo (sc-9941, epic 8506). The single-expert sibling
/// of the A14B repos: same self-contained `q4/`/`q8/`/`bf16/` tier layout, but ONE transformer
/// (`model.safetensors`) rather than the dual `high/low_noise_model` MoE experts (still + UMT5 T5 +
/// z16 VAE + tokenizer + `config.json`). The worker descends into the chosen tier so a pre-packed
/// snapshot loads with no install-time convert peak; the legacy flat root files stay for
/// already-shipped workers (cleanup sc-9977).
#[cfg(target_os = "macos")]
pub(super) const WAN_TI2V_5B_REPO: &str = "SceneWorks/wan2.2-ti2v-5b-mlx";

/// Pinned revision for [`WAN_TI2V_5B_REPO`] (mirrors [`WAN_T2V_14B_REVISION`]). The commit that adds
/// the `q4/`/`q8/`/`bf16/` tier subdirs to the TI2V-5B repo (sc-9941); pinning the exact commit (not
/// the mutable `main`) stops an upstream re-push from silently swapping a checkpoint the on-demand
/// `q8/*` + `bf16/*` fetch loads (the native downloader still verifies each file's own hash on download).
#[cfg(target_os = "macos")]
pub(super) const WAN_TI2V_5B_REVISION: &str = "bb1b055249614cf9d7cf4373fbdbc184b77dee88";

/// Pinned commit revision for the A14B Lightning distill-LoRA repo `lightx2v/Wan2.2-Lightning` (sc-11168 /
/// F-007 — completes the sc-9879 rollout). Both the MLX (`ensure_wan_lightning_present`) and candle
/// (formerly separate) self-heal fetches were pulling the mutable `main` branch, so an
/// upstream re-push (or a compromised token) could silently swap the high/low distill weights we load.
/// Pin the exact commit for defense-in-depth (the native downloader still verifies each file's own hash on
/// download). Shared by BOTH lanes so the twins agree. Gated to the lanes that actually fetch it (macOS
/// MLX or the candle build) so a Linux-non-candle build doesn't flag it dead.
#[cfg(native_lane)]
pub(super) const WAN_LIGHTNING_REVISION: &str = "18bccf8884ec0a078eed79785eb4ef13ea16ce1e";

/// The Wan Lightning product decisions: which engines bake the distill (default-on), its
/// per-architecture LoRA subdir, and its forced recipe. On macOS these come straight from the MLX Wan
/// provider crate (`product_load`), the single source the SC-20686 Metal campaign also loads through;
/// the candle lane links no MLX crate and keeps the same facts here.
#[cfg(native_lane)]
mod lightning_policy {
    #[cfg(target_os = "macos")]
    pub(super) use crate::inference_runtime::mlx::converters::wan::product_load::{
        lightning_default, lightning_subdir, LIGHTNING_GUIDANCE, LIGHTNING_STEPS,
    };

    #[cfg(not(target_os = "macos"))]
    pub(super) fn lightning_subdir(engine_id: &str) -> Option<&'static str> {
        match engine_id {
            "wan2_2_t2v_14b" => Some("Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1"),
            "wan2_2_i2v_14b" => Some("Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"),
            _ => None,
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) fn lightning_default(engine_id: &str) -> bool {
        lightning_subdir(engine_id).is_some()
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) const LIGHTNING_STEPS: u32 = 4;
    #[cfg(not(target_os = "macos"))]
    pub(super) const LIGHTNING_GUIDANCE: f32 = 1.0;
}

/// Architecture-specific directory in `lightx2v/Wan2.2-Lightning`.
///
/// This mapping is shared by both backends and by both the cache-healing and resolution paths so a
/// new architecture cannot silently fetch one pair and load another.
#[cfg(native_lane)]
pub(super) fn wan_lightning_subdir(engine_id: &str) -> Option<&'static str> {
    lightning_policy::lightning_subdir(engine_id)
}

/// The files that make an **A14B** (dual-expert MoE) Wan tier subdir COMPLETE: both experts + the T5
/// encoder + VAE + tokenizer + `config.json`.
#[cfg(target_os = "macos")]
pub(super) const WAN_A14B_TIER_FILES: &[&str] = &[
    "high_noise_model.safetensors",
    "low_noise_model.safetensors",
    "t5_encoder.safetensors",
    "vae.safetensors",
    "tokenizer.json",
    "config.json",
];

/// The files that make a **TI2V-5B** (single-expert) Wan tier subdir COMPLETE: the one transformer
/// (`model.safetensors`) + the T5 encoder + VAE + tokenizer + `config.json`.
#[cfg(target_os = "macos")]
pub(super) const WAN_TI2V_5B_TIER_FILES: &[&str] = &[
    "model.safetensors",
    "t5_encoder.safetensors",
    "vae.safetensors",
    "tokenizer.json",
    "config.json",
];

/// The tier-completeness file set for a Wan quant-matrix model: the single-expert TI2V-5B ships one
/// `model.safetensors`, the A14B MoE models ship the two `high/low_noise_model.safetensors` experts.
#[cfg(target_os = "macos")]
pub(super) fn wan_tier_files(model: &str) -> &'static [&'static str] {
    if model == "wan_2_2" {
        WAN_TI2V_5B_TIER_FILES
    } else {
        WAN_A14B_TIER_FILES
    }
}

/// Map a Wan quant-matrix video model id to its `(quant-matrix repo, pinned revision)` for the
/// on-demand tier fetch, or `None` for a model with no hosted tier matrix. The TI2V-5B (sc-9941),
/// T2V-A14B (sc-9942) and I2V-A14B (sc-9943) turnkeys host the SAME self-contained
/// `q4/`/`q8/`/`bf16/` tier layout (epic 8506); only the repo + pinned commit (and the single- vs
/// dual-expert file set, see [`wan_tier_files`]) differ, so the whole tier-resolve/fetch path is
/// shared and keyed only here. `request.model` is `"wan_2_2"` for the TI2V-5B engine.
#[cfg(target_os = "macos")]
pub(super) fn wan_tier_repo(model: &str) -> Option<(&'static str, &'static str)> {
    match model {
        "wan_2_2" => Some((WAN_TI2V_5B_REPO, WAN_TI2V_5B_REVISION)),
        "wan_2_2_t2v_14b" => Some((WAN_T2V_14B_REPO, WAN_T2V_14B_REVISION)),
        "wan_2_2_i2v_14b" => Some((WAN_I2V_14B_REPO, WAN_I2V_14B_REVISION)),
        _ => None,
    }
}

/// The Wan2.2 quant-matrix tier search order for a request — preferred tier first, then the
/// always-smaller fallback tiers so a repo missing the preferred subdir still loads (mirrors
/// [`ltx_bundle_tier_order`]): `mlxQuantize <= 0` ⇒ `bf16`, `>= 8` ⇒ `q8`, an explicit `1..=4` ⇒
/// `q4`, and — with NO explicit `mlxQuantize` — the **`q4`** default (q4-first).
///
/// The video lane deliberately does NOT take epic 10721's app-wide **Q8** default (sc-10726); it keeps
/// the pre-sc-10726 q4-first default (sc-10859). Rationale: the MLX video lane has no user Q8 lever
/// (Video Studio's quant control targets the GGUF import path), so a silent Q8 default gives no UI-accessible
/// quality benefit and only ever surfaces as an *accidental* default when the Q8 tier landed on disk via
/// a side lane — where it risks a video-runtime OOM at heavy res/frame counts (the install-fit clamp
/// doesn't help: the sc-8516 budget is 1024²-image-calibrated). Q8/bf16 stay reachable on an explicit
/// pick; `bf16` stays OUT of the default order so a default job never pulls the huge dense tier. The
/// precise "highest tier that fits the video-runtime budget" default is the deferred sc-10733 (S8).
#[cfg(target_os = "macos")]
pub(super) fn wan_tier_order(request: &VideoRequest) -> &'static [&'static str] {
    match request.resolved_quant_bits() {
        Some(b) if b <= 0 => &["bf16", "q8", "q4"],
        Some(b) if b >= 8 => &["q8", "q4"],
        // No explicit pick (`None`) OR an explicit `1..=4` ⇒ q4-first (sc-10859 video carve-out).
        _ => &["q4", "q8"],
    }
}

/// Whether `dir` is a COMPLETE self-contained Wan2.2 tier snapshot, given the model's expected tier
/// file set (`files`, from [`wan_tier_files`]): the transformer(s), the T5 encoder, VAE, tokenizer,
/// and `config.json`. A partially-downloaded tier fails this so [`wan_tier_subdir`] falls through to
/// a smaller complete tier rather than half-loading.
#[cfg(target_os = "macos")]
pub(super) fn wan_tier_is_complete(dir: &Path, files: &[&str]) -> bool {
    files.iter().all(|file| dir.join(file).is_file())
}

/// Descend a resolved Wan2.2 quant-matrix repo `root` into the requested quant tier subdir
/// (sc-9941 TI2V-5B / sc-9942 T2V / sc-9943 I2V, epic 8506), mirroring [`ltx_bundle_subdir`]. Returns
/// the first COMPLETE tier in [`wan_tier_order`] (all of a model's weights — one transformer for the
/// 5B, both experts for the A14B — live in the SAME subdir, so one resolution covers the model), or
/// `None` when the repo has no complete tier subdir — a legacy flat snapshot, where the caller keeps
/// the root + load-time quant.
#[cfg(target_os = "macos")]
pub(super) fn wan_tier_subdir(root: &Path, request: &VideoRequest) -> Option<PathBuf> {
    let files = wan_tier_files(&request.model);
    wan_tier_order(request)
        .iter()
        .map(|tier| root.join(tier))
        .find(|dir| wan_tier_is_complete(dir, files))
}

/// Resolve the Wan2.2 `(model_dir, load-time quant)` for a generation, descending into the
/// quant-matrix tier subdir when the turnkey ships them (sc-9941 TI2V-5B / sc-9942 T2V / sc-9943 I2V).
/// A pre-packed
/// tier's `config.json` is authoritative — [`WanTransformer::from_weights`] builds the experts at the
/// stored bits and `resolve_load_time_quant` rejects a conflicting `spec.quantize` as a hard error —
/// so a resolved tier loads with `quant = None`: `mlxQuantize` selects WHICH tier, never a load-time
/// requant (the `bf16/` tier is dense, so `None` ⇒ dense too). A legacy flat snapshot (no tier
/// subdirs) keeps today's behavior: load the root and quantize at load per [`resolve_wan_quant`].
#[cfg(target_os = "macos")]
pub(super) fn resolve_wan_tier_dir_and_quant(
    settings: &Settings,
    request: &VideoRequest,
    engine_id: &'static str,
) -> WorkerResult<(PathBuf, Option<Quant>)> {
    // The load quant is the product's decision for (route, pick, packed tier?): a packed tier's
    // config is authoritative, a complete legacy flat root takes the pick. Search every candidate
    // in precedence order so a torn earlier root cannot mask a loadable checkout.
    let (dir, packed_tier) = resolve_wan_candidate(settings, &request.model, |root| {
        wan_tier_subdir(root, request)
            .map(|tier| (tier, true))
            .or_else(|| {
                wan_tier_is_complete(root, wan_tier_files(&request.model))
                    .then(|| (root.to_path_buf(), false))
            })
    })?;
    Ok((dir, wan_load_quant(engine_id, request, packed_tier)?))
}

/// The load-time quant for a Wan-family MLX route: the provider crate's `product_load` decision over
/// the request's `advanced.mlxQuantize` pick ([`resolve_wan_quant`]).
#[cfg(target_os = "macos")]
pub(super) fn wan_load_quant(
    engine_id: &str,
    request: &VideoRequest,
    packed_tier: bool,
) -> WorkerResult<Option<Quant>> {
    crate::inference_runtime::mlx::converters::wan::product_load::load_quant(
        engine_id,
        resolve_wan_quant(request),
        packed_tier,
    )
    .map_err(|error| crate::classify_engine_error("Wan load quantization", error.into()))
}

/// On-demand fetch of a non-default Wan2.2 quant-matrix tier subdir (sc-9941 TI2V-5B / sc-9942 T2V /
/// sc-9943 I2V, mirrors [`ensure_ltx_q8_present`] / [`ensure_ltx_bf16_present`]). The macOS default
/// download is the lean `q4/` tier; a job that opts into a heavier tier (`mlxQuantize <= 0` ⇒ `bf16`,
/// `>= 8` ⇒ `q8`) pulls just that subdir from that model's FIXED [`wan_tier_repo`] revision the first
/// time it is requested so [`wan_tier_subdir`] can resolve it. No-op for a model with no hosted tier
/// matrix, a `q4` (default)
/// job, when the repo snapshot isn't downloaded yet (resolve surfaces the clear error), or when the
/// tier is already complete. Fails loud on a real download error — fast, before any compute; a
/// tier that isn't published yet stays absent so resolve falls back to a smaller complete
/// tier.
#[cfg(target_os = "macos")]
pub(super) async fn ensure_wan_tier_present(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
) -> WorkerResult<()> {
    let Some((repo, revision)) = wan_tier_repo(&request.model) else {
        return Ok(());
    };
    let tier = match request.resolved_quant_bits() {
        Some(b) if b <= 0 => "bf16",
        Some(b) if b >= 8 => "q8",
        // q4 default — ships with the base install, nothing to fetch on demand.
        _ => return Ok(()),
    };
    let Some(root) = huggingface_snapshot_dir(&settings.data_dir, repo) else {
        return Ok(());
    };
    if wan_tier_is_complete(&root.join(tier), wan_tier_files(&request.model)) {
        return Ok(());
    }
    let files = vec![format!("{tier}/*")];
    crate::model_jobs::ensure_hf_files_cached(api, settings, job, repo, revision, &files)
        .await
        .map(|_| ())
}

/// On-demand fetch of the 4-step Lightning distill LoRA pair (`lightx2v/Wan2.2-Lightning`) for the
/// A14B MoE models (sc-10030). Normally the pair installs as a manifest `coRequisite` alongside the
/// model (sc-9696), but a worker that installed the model BEFORE the coRequisite was added has the
/// tiers without the LoRA — and [`resolve_wan_adapters`] then hard-errors when the toggle is on. This
/// self-heals that case: it pulls just the per-architecture high/low pair the first time a gen needs
/// it (twin of [`ensure_wan_tier_present`] / the candle `ensure_qwen_lightning_lora_cached`). No-op
/// when the Lightning toggle is off (sc-10047 — the native multi-step recipe needs no LoRA), for a
/// non-A14B engine, or when the pair is already cached. A pair still missing after the fetch makes
/// resolve surface the clear "fetch it via the model manager" error. Fails loud on a real download error —
/// fast, before any compute.
#[cfg(native_lane)]
pub(super) async fn ensure_wan_lightning_present(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    engine_id: &str,
) -> WorkerResult<()> {
    // sc-10047: Lightning is a default-on toggle now. When the job opted out (`advanced.lightning`
    // = false), the native multi-step CFG recipe runs with no Lightning adapter, so we need nothing
    // here. Default-on (or explicitly on) still wants the pair present and self-heals if absent.
    if !wan_lightning_on(engine_id, request) {
        return Ok(());
    }
    // Per-architecture subdir (NOT cross-compatible, sc-4997); must match `resolve_lightning_loras`.
    let Some(subdir) = wan_lightning_subdir(engine_id) else {
        return Ok(());
    };
    const REPO: &str = "lightx2v/Wan2.2-Lightning";
    // Fast path: both halves already materialized in the hub cache (the common case after install).
    if let Some(snapshot) = huggingface_snapshot_dir(&settings.data_dir, REPO) {
        let base = snapshot.join(subdir);
        if base.join("high_noise_model.safetensors").is_file()
            && base.join("low_noise_model.safetensors").is_file()
        {
            return Ok(());
        }
    }
    let files = vec![
        format!("{subdir}/high_noise_model.safetensors"),
        format!("{subdir}/low_noise_model.safetensors"),
    ];
    crate::model_jobs::ensure_hf_files_cached(
        api,
        settings,
        job,
        REPO,
        WAN_LIGHTNING_REVISION,
        &files,
    )
    .await
    .map(|_| ())
}

/// The 4-step Lightning distill LoRA pair (high/low) for an A14B MoE model
/// (`lightx2v/Wan2.2-Lightning`, the rank-64 Seko distill). The subdir is architecture-specific:
/// T2V-A14B (V1.1) and I2V-A14B (V1) ship distinct LoRAs that are NOT cross-compatible (sc-4997).
/// Errors if not downloaded / the per-architecture subdir is missing.
#[cfg(native_lane)]
pub(super) fn resolve_lightning_loras(
    settings: &Settings,
    engine_id: &str,
) -> WorkerResult<(PathBuf, PathBuf)> {
    let snapshot = huggingface_snapshot_dir(&settings.data_dir, "lightx2v/Wan2.2-Lightning")
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "{engine_id}: the Lightning distill LoRA (lightx2v/Wan2.2-Lightning) is not \
                 downloaded — fetch it via the model manager"
            ))
        })?;
    // macOS: the MLX provider crate names the per-architecture pair (the product's single source).
    #[cfg(target_os = "macos")]
    {
        crate::inference_runtime::mlx::converters::wan::product_load::lightning_lora_files(
            engine_id, &snapshot,
        )
        .map_err(|error| {
            crate::provider_error(error, |error| {
                WorkerError::InvalidPayload(error.to_string())
            })
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let base = wan_lightning_subdir(engine_id).ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "{engine_id}: no Lightning distill LoRA — only the A14B MoE models bake Lightning"
            ))
        })?;
        let high = snapshot.join(base).join("high_noise_model.safetensors");
        let low = snapshot.join(base).join("low_noise_model.safetensors");
        for file in [&high, &low] {
            if !file.is_file() {
                return Err(WorkerError::InvalidPayload(format!(
                    "{engine_id}: Lightning LoRA file missing: {}",
                    file.display()
                )));
            }
        }
        Ok((high, low))
    }
}

/// The `.low_noise.safetensors` sibling of a Wan A14B MoE high-noise LoRA file, or
/// `None` when the file is not the high-noise half of a pair (port of the Python
/// `wan_moe_low_noise_sibling`; case-insensitive `.high_noise.safetensors` suffix).
#[cfg(native_lane)]
pub(super) fn wan_moe_low_noise_sibling(primary: &Path) -> Option<PathBuf> {
    const HIGH: &str = ".high_noise.safetensors";
    let name = primary.file_name()?.to_str()?;
    if !name.to_ascii_lowercase().ends_with(HIGH) {
        return None;
    }
    let stem = &name[..name.len() - HIGH.len()];
    let sibling = primary.with_file_name(format!("{stem}.low_noise.safetensors"));
    sibling.is_file().then_some(sibling)
}

/// Build the adapter specs for a Wan generation (sc-3034): the Lightning distill pair
/// (both A14B MoE models — T2V + I2V — tagged high/low, sc-4997) followed by the user LoRAs.
/// On the MoE models a user
/// `*.high_noise.safetensors` with a `.low_noise` sibling tags high→High / low→Low; a
/// single-file LoRA is shared (both experts on MoE, the single model on the 5B). peft LoKr AND
/// third-party LyCORIS (LoHa / non-peft LoKr) both apply on the MLX Wan/LTX paths now (epic 3641,
/// sc-3671) — `classify_adapter` returns `Lora` for third-party and the engine detects + merges it.
#[cfg(native_lane)]
pub(super) fn resolve_wan_adapters(
    settings: &Settings,
    request: &VideoRequest,
    engine_id: &str,
) -> WorkerResult<PreparedVideoAdapters> {
    if request.loras.len() > MAX_JOB_LORAS {
        return Err(WorkerError::InvalidPayload(format!(
            "Generation supports at most {MAX_JOB_LORAS} LoRAs per job."
        )));
    }
    let is_wan_a14b = engine_id == "wan2_2_t2v_14b" || engine_id == "wan2_2_i2v_14b";
    let is_moe = is_wan_a14b || engine_id == "wan2_2_vace_fun_14b";
    let mut specs = PreparedVideoAdapters::default();

    // Lightning distill (both A14B MoE models — T2V + I2V, sc-4997): 4-step, applied per-expert at
    // strength 1.0 through the standard adapter path. As of sc-10047 this is a **default-on toggle**
    // (`advanced.lightning`) rather than mandatory — the mlx-gen additive path (epic 10043) applies
    // it on the quantized tiers, so the pair is added only when the toggle is on. When off, the
    // native multi-step CFG recipe runs ([`wan_sampling`]) with no Lightning adapter. User LoRAs
    // below are honored in both states. The subdir is resolved per architecture (not cross-compatible).
    if is_wan_a14b && wan_lightning_on(engine_id, request) {
        let (high, low) = resolve_lightning_loras(settings, engine_id)?;
        // macOS: the MLX provider crate builds the product's pair (strength 1.0, high/low experts).
        #[cfg(target_os = "macos")]
        for adapter in
            crate::inference_runtime::mlx::converters::wan::product_load::lightning_adapters(
                high, low,
            )
        {
            specs.push(settings, adapter)?;
        }
        #[cfg(not(target_os = "macos"))]
        {
            specs.push(
                settings,
                moe_adapter(
                    high,
                    1.0,
                    gen_core::AdapterKind::Lora,
                    gen_core::MoeExpert::High,
                ),
            )?;
            specs.push(
                settings,
                moe_adapter(
                    low,
                    1.0,
                    gen_core::AdapterKind::Lora,
                    gen_core::MoeExpert::Low,
                ),
            )?;
        }
    }

    for lora in &request.loras {
        let (file, kind) = specs.user(settings, lora, &request.model)?;
        let scale = lora_scale(lora);
        // Sibling discovery historically used the normalized canonical filename, while the
        // source token must retain the lexical entry to detect alias retargeting.
        let sibling = specs
            .pins
            .get(&file)
            .and_then(|pin| wan_moe_low_noise_sibling(pin.canonical_target_path()));
        match (is_moe, sibling) {
            (true, Some(low)) => {
                // A MoE pair → high half to the high-noise expert, the sibling to the low.
                let low_lora = json!({"path":low});
                let (low, low_kind) = specs.user(settings, &low_lora, &request.model)?;
                specs
                    .specs
                    .push(moe_adapter(file, scale, kind, gen_core::MoeExpert::High));
                specs
                    .specs
                    .push(moe_adapter(low, scale, low_kind, gen_core::MoeExpert::Low));
            }
            _ => {
                // Single-file → shared (both experts on MoE; the dense single model on the 5B).
                specs.specs.push(AdapterSpec {
                    path: file,
                    scale,
                    kind,
                    pass_scales: None,
                    moe_expert: None,
                });
            }
        }
    }
    Ok(specs)
}

#[cfg(native_lane)]
pub(super) fn moe_adapter(
    path: PathBuf,
    scale: f32,
    kind: gen_core::AdapterKind,
    expert: gen_core::MoeExpert,
) -> AdapterSpec {
    AdapterSpec {
        path,
        scale,
        kind,
        pass_scales: None,
        moe_expert: Some(expert),
    }
}

/// Build the adapter specs for a Wan-VACE generation (sc-3893 worker routing). Unlike the base Wan
/// path, VACE-1.3B is a **single dense** transformer: no Lightning distill, no MoE high/low experts.
/// So every user LoRA/LoKr is applied shared with `moe_expert: None` — the engine `wan_vace` provider
/// merges diffusers-named LoRA/LoKr (mlx-gen #184) and rejects `moe_expert` tags. `classify_adapter`
/// tags SceneWorks peft LoKr as `Lokr` and everything else (incl. third-party LyCORIS LoHa / non-peft
/// LoKr) as `Lora`, which the engine then detects + merges by key sniff (epic 3641). Delegates to
/// the shared [`resolve_dense_adapters`] (sc-8830).
#[cfg(target_os = "macos")]
pub(super) fn resolve_wan_vace_adapters(
    settings: &Settings,
    request: &VideoRequest,
) -> WorkerResult<PreparedVideoAdapters> {
    resolve_dense_adapters(settings, request, MAX_JOB_LORAS)
}

/// Build the adapter specs for a SCAIL-2 generation (sc-5451 inference LoRA path, mlx-gen #462).
/// SCAIL-2 is a single **dense** Wan2.1-14B-I2V transformer — like Wan-VACE, no Lightning distill and
/// no MoE high/low experts — so every LoRA is applied shared with `moe_expert: None`. The engine
/// installs a standard `lora_down/up` (PEFT/diffusers/kohya/LoKr) adapter as a forward-time residual
/// over the (Q4/Q8) base; `classify_adapter` tags SceneWorks peft LoKr as `Lokr` and everything else
/// (incl. third-party LyCORIS) as `Lora`. This carries both a user-selected SCAIL-2 LoRA and the
/// bundled Bias-Aware DPO quality LoRA (both surface through `request.loras`). A lightx2v diff-patch
/// "lightning" LoRA installs via the engine's in-place diff-patch merge (sc-5684); selecting it makes
/// the worker apply the step-distill recipe (`scail2_sampling`, sc-5700). Delegates to the shared
/// [`resolve_dense_adapters`] (sc-8830) — the MLX Wan-VACE / SCAIL-2 twin.
#[cfg(native_lane)]
pub(super) fn resolve_scail2_adapters(
    settings: &Settings,
    request: &VideoRequest,
) -> WorkerResult<PreparedVideoAdapters> {
    resolve_dense_adapters(settings, request, MAX_JOB_LORAS)
}

/// The first-frame conditioning for a Wan generation: required for I2V-14B, optional for
/// the TI2V-5B (present → image-conditioned mask-blend, absent → pure T2V), and ignored
/// by the T2V-14B (text-only). Loads `source_asset_id` to an in-memory RGB8 image.
#[cfg(native_lane)]
pub(super) fn resolve_wan_conditioning(
    settings: &Settings,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &str,
) -> WorkerResult<Vec<Conditioning>> {
    // first_last_frame is Wan-native only on the TI2V-5B mask-blend keyframe path (sc-3357);
    // the routing gate (`video_mode_is_mlx_eligible`) already restricts FLF to `wan_2_2`, but
    // guard here too so a mis-routed 14B MoE job fails clearly instead of silently dropping it.
    if request.mode == "first_last_frame" {
        if engine_id != "wan2_2_ti2v_5b" {
            return Err(WorkerError::InvalidPayload(format!(
                "first_last_frame is only supported on wan_2_2 (TI2V-5B), not {engine_id}."
            )));
        }
        return resolve_keyframe_conditioning(settings, request, project_path);
    }
    if engine_id == "wan2_2_ti2v_5b" {
        match request.mode.as_str() {
            "text_to_video"
                if request.source_asset_id.is_some() || request.last_frame_asset_id.is_some() =>
            {
                return Err(WorkerError::InvalidPayload(
                    "wan_2_2 text-to-video must not carry sourceAssetId or lastFrameAssetId; select image_to_video or first_last_frame explicitly."
                        .to_owned(),
                ));
            }
            "image_to_video" if request.last_frame_asset_id.is_some() => {
                return Err(WorkerError::InvalidPayload(
                    "wan_2_2 image-to-video must not carry lastFrameAssetId; select first_last_frame explicitly."
                        .to_owned(),
                ));
            }
            _ => {}
        }
    }
    let required = engine_id == "wan2_2_i2v_14b"
        || (engine_id == "wan2_2_ti2v_5b" && request.mode == "image_to_video");
    let accepts = required || engine_id == "wan2_2_ti2v_5b";
    if !accepts {
        return Ok(Vec::new());
    }
    match request.source_asset_id.as_deref() {
        Some(asset_id) => {
            let image = load_reference_image(
                &settings.data_dir,
                &request.project_id,
                asset_id,
                project_path,
            )?;
            // Pre-fit to the output W×H by the chosen crop/pad mode (sc-6139) — see
            // `resolve_ltx_conditioning`; without it the provider VAE-encodes a stretched
            // first frame into its channel-concat `y`.
            let image = crate::image_jobs::fit_engine_image(
                image,
                request.width,
                request.height,
                &request.fit_mode,
            )?;
            Ok(vec![Conditioning::Reference {
                image,
                strength: None,
            }])
        }
        None if required => Err(WorkerError::InvalidPayload(format!(
            "{}: image-to-video requires a source image (sourceAssetId).",
            request.model
        ))),
        None => Ok(Vec::new()),
    }
}

/// Which boundary frame of a source clip to extract for Wan-native clip conditioning (sc-3357).
#[cfg(native_lane)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ClipFramePosition {
    /// The clip's first decoded frame (the right-side clip's head for `video_bridge`).
    First,
    /// The clip's last decoded frame (the source tail for `extend_clip` / the left-side clip).
    Last,
}

/// Build the Wan-native boundary [`Conditioning::Keyframe`] set for extend_clip / video_bridge
/// (sc-3357). Wan TI2V-5B has no in-context clip-append path (LTX's IC-LoRA `VideoClip`); its only
/// clip primitive is the single-frame mask-blend `Keyframe` (the same one Wan FLF rides). So the
/// faithful Wan-native form — matching the torch Wan reference, which routed these modes to plain
/// i2v (`_pipeline_kind` → `"image"`, never IC-LoRA/VACE) — pins the clip *boundary* frame(s):
/// - **extend_clip** → the source clip's last frame pinned at latent frame `0` (continue from it),
///   strength `videoConditioningStrength`.
/// - **video_bridge** → the left clip's last frame at `0` (`videoConditioningStrength`) + the right
///   clip's first frame at latent frame `-1` (the engine's negative-from-end index), strength
///   `bridgeRightVideoConditioningStrength`. Mechanically identical to first_last_frame.
///
/// Both strengths default to `1.0` (fully pinned), mirroring [`build_video_clip_conditioning`] and
/// the torch `_advanced_float` defaults. This is the single-frame fidelity ceiling for Wan; richer
/// motion-tail continuity is the LTX IC-LoRA path or native Wan-VACE (sc-3385 routing matrix).
#[cfg(target_os = "macos")]
pub(super) fn build_wan_boundary_conditioning(
    request: &VideoRequest,
    left_frame: Image,
    right_frame: Option<Image>,
) -> WorkerResult<Vec<Conditioning>> {
    let mut conditioning = vec![Conditioning::Keyframe {
        image: left_frame,
        frame_idx: 0,
        strength: request
            .options()
            .video_conditioning_strength
            .as_ref()
            .map(|v| v.value as f32)
            .unwrap_or(1.0),
    }];
    if request.mode == "video_bridge" {
        let right = right_frame.ok_or_else(|| {
            WorkerError::InvalidPayload(
                "video_bridge requires a right-side source clip (bridgeRightClipAssetId)."
                    .to_owned(),
            )
        })?;
        conditioning.push(Conditioning::Keyframe {
            image: right,
            frame_idx: -1,
            strength: request
                .options()
                .bridge_right_video_conditioning_strength
                .as_ref()
                .map(|v| v.value as f32)
                .unwrap_or(1.0),
        });
    }
    Ok(conditioning)
}

/// Resolve extend_clip / video_bridge into Wan-native boundary [`Conditioning::Keyframe`]s
/// (sc-3357). Wan-native clip conditioning is **only** the TI2V-5B mask-blend keyframe path, so
/// guard the engine (the routing gate `video_mode_is_mlx_eligible` already restricts these to
/// `wan_2_2`, but fail clearly here too if a 14B MoE job is mis-routed). Extracts the boundary
/// frame(s) — the source clip's last frame (+ the right clip's first frame for bridge) — then maps
/// them via [`build_wan_boundary_conditioning`]. Unlike the LTX path this needs **no** IC-LoRA.
#[cfg(target_os = "macos")]
pub(super) async fn resolve_wan_clip_conditioning(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &str,
) -> WorkerResult<Vec<Conditioning>> {
    if engine_id != "wan2_2_ti2v_5b" {
        return Err(WorkerError::InvalidPayload(format!(
            "{} is only supported on wan_2_2 (TI2V-5B), not {engine_id}.",
            request.mode.replace('_', " ")
        )));
    }
    let left_id = request.source_clip_asset_id.as_deref().ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "{} requires a source clip (sourceClipAssetId).",
            request.mode.replace('_', " ")
        ))
    })?;
    let left_frame = extract_clip_boundary_frame(
        api,
        settings,
        job,
        &request.project_id,
        project_path,
        left_id,
        request.width,
        request.height,
        ClipFramePosition::Last,
    )
    .await?;
    let right_frame = if request.mode == "video_bridge" {
        let right_id = request
            .bridge_right_clip_asset_id
            .as_deref()
            .ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "video_bridge requires a right-side source clip (bridgeRightClipAssetId)."
                        .to_owned(),
                )
            })?;
        Some(
            extract_clip_boundary_frame(
                api,
                settings,
                job,
                &request.project_id,
                project_path,
                right_id,
                request.width,
                request.height,
                ClipFramePosition::First,
            )
            .await?,
        )
    } else {
        None
    };
    build_wan_boundary_conditioning(request, left_frame, right_frame)
}

/// Decode a single boundary frame (first or last) of a source clip into an [`Image`], fit to the
/// output `width`×`height` by contain+pad (letterbox, `FRAME_PAD_COLOR`) so a clip whose aspect
/// differs from the output is not distorted — sc-6229, matching the `load_source_video_frames`
/// recipe (sc-3357, the Wan boundary-keyframe conditioning input). The last frame
/// uses ffmpeg `-sseof` to seek near the end + `-update 1` so each decoded frame overwrites the lone
/// output, leaving the final frame; the first frame is a plain `-frames:v 1`. Extracted via the
/// shared [`run_ffmpeg`] (binary resolution + heartbeat/cancel), then loaded off the async runtime.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
async fn extract_clip_boundary_frame(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    project_id: &str,
    project_path: &Path,
    asset_id: &str,
    width: u32,
    height: u32,
    position: ClipFramePosition,
) -> WorkerResult<Image> {
    let clip_path = resolve_clip_media_path(settings, project_id, asset_id, project_path)?;
    let frames_dir = project_path
        .join("assets")
        .join(".cond_clips")
        .join(Uuid::new_v4().simple().to_string());
    tokio::fs::create_dir_all(&frames_dir).await?;
    let out = frames_dir.join("boundary.png");
    let mut args = vec!["ffmpeg".to_owned(), "-nostdin".to_owned(), "-y".to_owned()];
    if position == ClipFramePosition::Last {
        // Seek to ~2s before EOF; short clips clamp to the start (whole clip decoded). `-update 1`
        // overwrites the single output per frame, so the final decoded frame is what remains.
        args.push("-sseof".to_owned());
        args.push("-2".to_owned());
    }
    args.push("-i".to_owned());
    args.push(clip_path.display().to_string());
    args.push("-vf".to_owned());
    // Contain+pad (letterbox) to the output dims so a source clip whose aspect differs from the
    // requested W×H is not stretched (sc-6229); reuses the `FRAME_PAD_COLOR` recipe.
    args.push(format!(
        "scale={width}:{height}:force_original_aspect_ratio=decrease,\
         pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={FRAME_PAD_COLOR},format=rgb24"
    ));
    if position == ClipFramePosition::Last {
        args.push("-update".to_owned());
        args.push("1".to_owned());
    } else {
        args.push("-frames:v".to_owned());
        args.push("1".to_owned());
    }
    args.push(out.display().to_string());
    let ctx = FfmpegContext::new(api, settings, &job.id, CANCEL_MESSAGE);
    let result = run_ffmpeg(args, Some(ctx)).await;
    let load = async {
        result?;
        let path = out.clone();
        crate::load_progress::spawn_blocking(move || -> WorkerResult<Image> {
            let decoded = crate::image_decode::decode_image_any(&path)
                .map_err(|error| {
                    WorkerError::InvalidPayload(format!(
                        "boundary conditioning frame {}: {error}",
                        path.display()
                    ))
                })?
                .to_rgb8();
            Ok(Image {
                width: decoded.width(),
                height: decoded.height(),
                pixels: decoded.into_raw(),
            })
        })
        .await
        .map_err(|error| WorkerError::Io(std::io::Error::other(error)))?
    };
    let frame = load.await;
    let _ = tokio::fs::remove_dir_all(&frames_dir).await;
    frame
}

/// Map `advanced.mlxQuantize` to a quant level (≤0 → dense, ≤4 → Q4, else Q8). Absent →
/// `None`: dense bf16, or the engine builds it quantized from a pre-quantized snapshot.
#[cfg(target_os = "macos")]
pub(super) fn resolve_wan_quant(request: &VideoRequest) -> Option<Quant> {
    match crate::payload::tier_for_bits(request.resolved_quant_bits(), "bf16") {
        "bf16" => None,
        "q4" => Some(Quant::Q4),
        _ => Some(Quant::Q8),
    }
}

/// Interim step count for the dense TI2V-5B until a 5B distill LoRA ships (sc-4999): half the
/// engine's 40-step default, so an out-of-the-box 1280×720 job no longer runs the ~40-min /
/// GPU-wedging 40-step+CFG schedule that wedged the GPU (sc-4986 / sc-4997). CFG is retained
/// (no 5B distill exists, so dropping it would hurt prompt adherence); the user can still dial
/// `steps`/`guidanceScale` lower from VideoStudio, and the engine pre-flight guard (sc-4986) is
/// the memory backstop. The full few-step / no-CFG preset lands once the 5B distill LoRA exists.
#[cfg(native_lane)]
pub(super) const WAN5B_INTERIM_STEPS: u32 = 20;

/// The resolved step override shared by the MLX and candle video lanes.
#[cfg(native_lane)]
pub(super) fn resolved_video_u32(request: &VideoRequest, key: &str) -> Option<u32> {
    match key {
        "steps" => request
            .options()
            .steps
            .as_ref()
            .and_then(|v| u32::try_from(v.value).ok()),
        _ => None,
    }
}

/// The resolved floating sampling overrides shared by the MLX and candle lanes.
#[cfg(native_lane)]
pub(super) fn resolved_video_f32(request: &VideoRequest, key: &str) -> Option<f32> {
    match key {
        "guidanceScale" => request
            .options()
            .guidance_scale
            .as_ref()
            .map(|v| v.value as f32),
        "schedulerShift" => request
            .options()
            .scheduler_shift
            .as_ref()
            .map(|v| v.value as f32),
        _ => None,
    }
}

/// `true` if the A14B MoE Lightning distill is engaged for this request (sc-10047). The Lightning
/// 4-step distill is now a **default-on toggle** (`advanced.lightning`) rather than mandatory: the
/// mlx-gen additive path (epic 10043) applies the high/low pair on the quantized tiers, so a job can
/// opt out and run the native multi-step CFG recipe instead. Only the two A14B MoE models (T2V + I2V)
/// bake Lightning — for every other engine (the dense 5B, non-Wan) this is irrelevant and returns
/// `false`. Backward compatible: an absent flag on an A14B job defaults to `true` (the prior
/// always-on behavior). A strict-bool `false` opts out; `true` (or absent) opts in.
#[cfg(native_lane)]
pub(super) fn wan_lightning_on(engine_id: &str, request: &VideoRequest) -> bool {
    if !lightning_policy::lightning_default(engine_id) {
        return false;
    }
    // Absent ⇒ default-on for A14B; only an explicit strict-bool `false` opts out.
    request
        .options()
        .lightning
        .as_ref()
        .map(|v| v.value)
        .unwrap_or(true)
}

/// Per-model sampling for the base Wan path (sc-3034 / sc-4997 / sc-10047). On the A14B MoE models
/// (T2V + I2V) the recipe is now conditional on the Lightning toggle ([`wan_lightning_on`]):
/// - toggle **on** (default) → the 4-step Lightning distill preset: forced 4 steps / CFG-off
///   (guide 1.0), unchanged from before.
/// - toggle **off** → the native Wan2.2 A14B multi-step + CFG recipe: honor an explicit user
///   `steps`/`guidanceScale`, else `None` so the engine's own config.json A14B defaults (40 steps,
///   dual CFG) stand exactly.
///
/// The dense TI2V-5B has no distill LoRA yet (sc-4999) and no toggle: honor an explicit user
/// `steps`/`guidanceScale`, else apply the interim default ([`WAN5B_INTERIM_STEPS`], CFG retained).
/// `None` ⇒ the engine config default.
#[cfg(native_lane)]
pub(super) fn wan_sampling(engine_id: &str, request: &VideoRequest) -> (Option<u32>, Option<f32>) {
    if engine_id == "wan2_2_t2v_14b" || engine_id == "wan2_2_i2v_14b" {
        if wan_lightning_on(engine_id, request) {
            // Lightning distill (default): 4 steps / CFG-off. The distill is applied as an
            // adapter (resolve_wan_adapters), so a user `steps`/`guidanceScale` can override the CFG-off recommendation.
            return (
                Some(lightning_policy::LIGHTNING_STEPS),
                resolved_video_f32(request, "guidanceScale")
                    .or(Some(lightning_policy::LIGHTNING_GUIDANCE)),
            );
        }
        // Toggle off: native multi-step CFG. Honor an explicit user override, else `None` so the
        // engine's config.json A14B non-distill defaults (multi-step + CFG on) stand exactly.
        let steps = resolved_video_u32(request, "steps");
        let guidance = resolved_video_f32(request, "guidanceScale");
        return (steps, guidance);
    }
    // wan2_2_ti2v_5b (dense): user override wins, else the interim default; CFG left to the
    // engine (guide 5.0) unless the user disables it via `guidanceScale`.
    let steps = resolved_video_u32(request, "steps").or(Some(WAN5B_INTERIM_STEPS));
    let guidance = resolved_video_f32(request, "guidanceScale");
    (steps, guidance)
}

/// The lightx2v lightning step-distill recipe (sc-5684 / sc-5700): 8 steps, CFG off, scheduler shift 1.
#[cfg(native_lane)]
const SCAIL2_LIGHTNING_STEPS: u32 = 8;
#[cfg(native_lane)]
const SCAIL2_LIGHTNING_GUIDANCE: f32 = 1.0;
#[cfg(native_lane)]
const SCAIL2_LIGHTNING_SHIFT: f32 = 1.0;

/// Resolve SCAIL-2 sampling with the selected Lightning recipe as defaults. Explicit
/// Advanced controls win; absent values preserve native or accelerator defaults.
#[cfg(native_lane)]
pub(super) fn scail2_sampling(
    request: &VideoRequest,
    lightning: bool,
) -> (Option<u32>, Option<f32>, Option<f32>) {
    (
        resolved_video_u32(request, "steps").or(lightning.then_some(SCAIL2_LIGHTNING_STEPS)),
        resolved_video_f32(request, "guidanceScale")
            .or(lightning.then_some(SCAIL2_LIGHTNING_GUIDANCE)),
        resolved_video_f32(request, "schedulerShift")
            .or(lightning.then_some(SCAIL2_LIGHTNING_SHIFT)),
    )
}

/// `true` if any resolved adapter is a lightx2v diff-patch ("lightning") LoRA — the engine's own
/// detector (a file carrying full-rank `.diff`/`.diff_b` tensors), so the recipe keys off the actual
/// format, not a catalog id or filename. A file that can't be read is treated as non-lightning (the
/// engine surfaces the real load error downstream).
#[cfg(target_os = "macos")]
pub(super) fn scail2_adapters_have_lightning(adapters: &[AdapterSpec]) -> bool {
    adapters.iter().any(|a| {
        crate::inference_runtime::mlx::converters::scail2::has_diff_patch_keys(&a.path)
            .unwrap_or(false)
    })
}

/// In-place ComfyUI Wan2.2 A14B experts for the sc-10671 base lane (epic 10451 Phase 2c). When set on a
/// [`VideoGenInput`], [`generate_video`] builds the two experts through the source codec readers
/// (`runtime_cuda::providers::wan::load_from_comfyui_experts`) via the uncached load path
/// instead of the registry snapshot. The UMT5 TE + VAE are read in place too when `te_file` / `vae_file`
/// are set (sc-10909), else they come from `model_dir` (a resident Wan snapshot tier); the tiny
/// tokenizer always comes from `model_dir`. Read in place, never copied.
#[cfg(native_lane)]
#[derive(Clone)]
#[cfg_attr(
    not(all(not(target_os = "macos"), feature = "backend-candle")),
    allow(dead_code)
)]
pub(super) struct ComfyuiWanExperts {
    /// The high-noise expert file (ComfyUI `*_high_noise_*`), read in place → candle `transformer/`.
    high_file: PathBuf,
    /// The low-noise expert file (ComfyUI `*_low_noise_*`), read in place → candle `transformer_2/`.
    low_file: PathBuf,
    /// The UMT5-XXL text encoder (`umt5_xxl_fp8_e4m3fn_scaled`, companion scaled-fp8), read in place
    /// when present (sc-10909); `None` ⇒ the snapshot `text_encoder/`.
    te_file: Option<PathBuf>,
    /// The Wan VAE (`wan_2.1_vae.safetensors`, native WAN-VAE keys), read in place when present
    /// (sc-10909); `None` ⇒ the snapshot `vae/`.
    vae_file: Option<PathBuf>,
    /// I2V (channel-concat) vs T2V — selects the Wan config (`patch_embedding` in-channels differ).
    i2v: bool,
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
impl ComfyuiWanExperts {
    pub(super) fn new(
        high_file: PathBuf,
        low_file: PathBuf,
        te_file: Option<PathBuf>,
        vae_file: Option<PathBuf>,
        i2v: bool,
    ) -> Self {
        Self {
            high_file,
            low_file,
            te_file,
            vae_file,
            i2v,
        }
    }

    fn checkpoint_receipt_scope(&self, snapshot: &Path) -> gen_core::Result<ComfyuiWanReceipts> {
        // The uncached constructor takes paths instead of a LoadSpec. Prepare the exact files
        // selected by the source resolver and only the snapshot components the provider opens.
        // In particular, neither of the snapshot's transformer directories is used here.
        let mut sources = LoadSpec::new(WeightsSource::File(self.high_file.clone()));
        sources.components.insert(
            "transformer_2".into(),
            WeightsSource::File(self.low_file.clone()),
        );
        sources.text_encoder = Some(self.te_file.clone().map_or_else(
            || WeightsSource::Dir(snapshot.join("text_encoder")),
            WeightsSource::File,
        ));
        sources.components.insert(
            "vae".into(),
            self.vae_file.clone().map_or_else(
                || WeightsSource::Dir(snapshot.join("vae")),
                WeightsSource::File,
            ),
        );
        sources.components.insert(
            "tokenizer".into(),
            WeightsSource::File(snapshot.join("tokenizer/tokenizer.json")),
        );
        let inventory = gen_core::SourceInventory::capture(&sources)?;
        sources.bind_source_inventory(inventory)?;
        let expert_pin = |path: &Path| {
            sources
                .prepared_file_pin_for(path)?
                .cloned()
                .ok_or_else(|| {
                    gen_core::Error::Msg(format!(
                        "missing prepared Wan expert at {}",
                        path.display()
                    ))
                })
        };
        Ok(ComfyuiWanReceipts {
            high: expert_pin(&self.high_file)?,
            low: expert_pin(&self.low_file)?,
            scope: gen_core::CheckpointReceiptScope::for_load(&sources)?,
        })
    }
}

#[cfg(native_lane)]
#[derive(Clone)]
struct ComfyuiWanReceipts {
    high: gen_core::PinnedWeightsFile,
    low: gen_core::PinnedWeightsFile,
    scope: gen_core::CheckpointReceiptScope,
}

#[cfg(native_lane)]
impl ComfyuiWanReceipts {
    fn expert_entry<'a>(
        &self,
        sources: &[gen_core::SourceBinding],
        primary: &'a serde_json::Map<String, Value>,
        low: &'a serde_json::Map<String, Value>,
    ) -> Option<(bool, &'a serde_json::Map<String, Value>)> {
        // Each ComfyUI expert is one prepared file. Auxiliary weights can also use a matching
        // codec, so the engine's observed source binding must identify the correct expert.
        let [source] = sources else { return None };
        let matches = |pin: &gen_core::PinnedWeightsFile| {
            source.canonical_path() == pin.canonical_target_path()
                && source.target_fingerprint() == pin.target_fingerprint()
        };
        if matches(&self.high) {
            Some((true, primary))
        } else if matches(&self.low) {
            Some((false, low))
        } else {
            None
        }
    }
}

#[cfg(native_lane)]
fn comfyui_wan_low_expert_entry(
    primary: &serde_json::Map<String, Value>,
) -> Option<serde_json::Map<String, Value>> {
    let low = primary
        .get("components")?
        .as_array()?
        .iter()
        .find(|component| {
            component.get("role").and_then(Value::as_str) == Some("transformer_low")
        })?;
    // This is the scanner's typed classification for the low expert. Give the shared receipt
    // translator that component's label; it still corroborates it against the observed reader.
    Some(serde_json::Map::from_iter([(
        "importQuantFormat".into(),
        low.get("quant")?.clone(),
    )]))
}

#[cfg(all(test, not(target_os = "macos"), feature = "backend-candle"))]
mod comfyui_checkpoint_receipt_tests {
    use super::*;

    fn write_source(root: &Path, name: &str) -> PathBuf {
        let path = root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"source").unwrap();
        path
    }

    #[test]
    fn every_in_place_wan_source_is_guarded_before_a_deferred_read() {
        let dir = tempfile::tempdir().unwrap();
        write_source(dir.path(), "tokenizer/tokenizer.json");
        let [high, low, te, vae] = ["high", "low", "te", "vae"].map(|name| dir.path().join(name));
        let experts = ComfyuiWanExperts::new(
            high.clone(),
            low.clone(),
            Some(te.clone()),
            Some(vae.clone()),
            false,
        );
        let paths = [&high, &low, &te, &vae];
        for changed in paths {
            for path in paths {
                std::fs::write(path, b"source").unwrap();
            }
            let scope = experts.checkpoint_receipt_scope(dir.path()).unwrap().scope;
            scope
                .with_prepared(|| {
                    assert!(gen_core::CheckpointReceiptScope::current().is_some());
                    Ok(())
                })
                .unwrap();
            std::fs::write(changed, b"changed source").unwrap();
            let result: gen_core::Result<()> =
                scope.with_prepared(|| panic!("read {changed:?} through a stale pin"));
            assert!(result.is_err(), "{changed:?} was outside the prepared set");
        }
    }

    #[test]
    fn fallback_snapshot_guards_only_selected_components_and_tokenizer() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let high = write_source(root, "external/high.safetensors");
        let low = write_source(root, "external/low.safetensors");
        let unused_expert = write_source(root, "transformer/unused.safetensors");
        for (external_te, external_vae) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let snapshot_te = write_source(root, "text_encoder/model.safetensors");
            let snapshot_vae = write_source(root, "vae/model.safetensors");
            let tokenizer = write_source(root, "tokenizer/tokenizer.json");
            let te = external_te.then(|| write_source(root, "external/te.safetensors"));
            let vae = external_vae.then(|| write_source(root, "external/vae.safetensors"));
            let experts = ComfyuiWanExperts::new(high.clone(), low.clone(), te, vae, false);
            let guarded = [
                Some(tokenizer),
                (!external_te).then(|| snapshot_te.clone()),
                (!external_vae).then(|| snapshot_vae.clone()),
            ];
            for path in guarded.into_iter().flatten() {
                let scoped = experts.checkpoint_receipt_scope(root).unwrap();
                std::fs::write(&unused_expert, b"unused expert change").unwrap();
                if external_te {
                    std::fs::write(&snapshot_te, b"unused encoder change").unwrap();
                }
                if external_vae {
                    std::fs::write(&snapshot_vae, b"unused VAE change").unwrap();
                }
                scoped.scope.with_prepared(|| Ok(())).unwrap();
                std::fs::write(&path, b"changed after preparation").unwrap();
                let result: gen_core::Result<()> = scoped
                    .scope
                    .with_prepared(|| panic!("read {path:?} through a stale pin"));
                assert!(result.is_err(), "{path:?} was outside the prepared set");
                std::fs::write(&path, b"source").unwrap();
            }
            for component in [
                (!external_te).then_some("text_encoder"),
                (!external_vae).then_some("vae"),
            ]
            .into_iter()
            .flatten()
            {
                let scoped = experts.checkpoint_receipt_scope(root).unwrap();
                let new_shard = write_source(root, &format!("{component}/added.safetensors"));
                let result: gen_core::Result<()> = scoped
                    .scope
                    .with_prepared(|| panic!("read a shard added after source preparation"));
                assert!(
                    result.is_err(),
                    "{component} did not guard shard membership"
                );
                std::fs::remove_file(new_shard).unwrap();
            }
        }
    }

    #[test]
    fn mixed_expert_receipts_select_the_codec_of_the_bound_expert() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let high = write_source(root, "high.safetensors");
        let low = write_source(root, "low.safetensors");
        let te = write_source(root, "te.safetensors");
        write_source(root, "tokenizer/tokenizer.json");
        let vae = write_source(root, "vae.safetensors");
        let binding = |path| {
            [
                gen_core::SourceBinding::verify(&gen_core::PinnedWeightsFile::pin(path).unwrap())
                    .unwrap(),
            ]
        };
        let experts = ComfyuiWanExperts::new(
            high.clone(),
            low.clone(),
            Some(te.clone()),
            Some(vae),
            false,
        );
        let scoped = experts.checkpoint_receipt_scope(root).unwrap();
        let entry = serde_json::json!({
            "importQuantFormat": "fp8_e4m3_scalar",
            "components": [
                {"role": "transformer_high", "quant": "fp8_e4m3_scalar"},
                {"role": "transformer_low", "quant": "fp8_e5m2_scalar"},
                {"role": "text_encoder", "quant": "fp8_e4m3_scalar"}
            ]
        });
        let primary = entry.as_object().unwrap();
        let secondary = comfyui_wan_low_expert_entry(primary).unwrap();
        let (is_high, entry) = scoped
            .expert_entry(&binding(&high), primary, &secondary)
            .unwrap();
        assert!(is_high);
        assert_eq!(entry["importQuantFormat"], "fp8_e4m3_scalar");
        let (is_high, entry) = scoped
            .expert_entry(&binding(&low), primary, &secondary)
            .unwrap();
        assert!(!is_high);
        assert_eq!(entry["importQuantFormat"], "fp8_e5m2_scalar");
        assert!(scoped
            .expert_entry(&binding(&te), primary, &secondary)
            .is_none());
        std::fs::write(&low, b"new expert at the original path").unwrap();
        assert!(scoped
            .expert_entry(&binding(&low), primary, &secondary)
            .is_none());
    }
}

/// The resolved inputs for one video generation (engine load + request build), shared by
/// Wan (sc-3034) and LTX (sc-3035) — split out so the engine call is unit-testable on real
/// weights without the API/job plumbing. The LTX-only knobs (`video_mode` no_audio,
/// prompt-enhance) default off for Wan; the Wan-only `moe_expert` rides on `adapters`.
#[cfg(native_lane)]
pub(super) struct VideoGenInput {
    pub(super) engine_id: &'static str,
    /// H3 optional predictor is resolved offline only for an explicitly enabled request.
    pub(super) veda: Option<gen_core::VedaRequest>,
    pub(super) veda_predictor: Option<WeightsSource>,
    pub(super) model_dir: PathBuf,
    pub(super) quant: Option<Quant>,
    /// Explicit fitted-memory pipeline axes. `None` is not inferred from execution knobs and
    /// therefore cannot match an LTX curve.
    pub(super) memory_transformer_variant:
        Option<sceneworks_core::memory_calibration::Ltx25TransformerVariant>,
    pub(super) memory_decoder: Option<sceneworks_core::memory_calibration::Ltx25Decoder>,
    pub(super) adapters: PreparedVideoAdapters,
    pub(super) conditioning: Vec<Conditioning>,
    pub(super) prompt: String,
    pub(super) negative_prompt: Option<String>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) frames: u32,
    pub(super) fps: u32,
    /// LTX-2.5's opt-in duration predictor. `Some` makes the provider own the frame count, while
    /// `frames` remains the conservative max-window planning count used by admission.
    pub(super) auto_duration: Option<gen_core::duration_head::AutoDurationRange>,
    /// LTX-2.5 DFR temporal x2 refinement rounds. `None`/0 is the established plain pipeline.
    pub(super) temporal_upsample_rounds: Option<u32>,
    /// MiniMax-H3's reference-image short edge in pixels (`advanced.referenceImageShortEdge`,
    /// sc-23402). `None` ⇒ the engine's own default; set only by the reference-partition arms, since
    /// it sizes a reference and a request carrying none has nothing to apply it to.
    pub(super) reference_image_short_edge: Option<u32>,
    /// MiniMax-H3's image-reference resize policy (`advanced.referenceImageResizeMode`, sc-26691).
    /// `None` ⇒ the engine's own default (`match`); set only by the MiniMax-H3 arms.
    pub(super) reference_image_resize_mode: Option<gen_core::ReferenceImageResizeMode>,
    /// MiniMax-H3's explicit video checkpoint (SW-6060), set from the selected catalog entry
    /// (`minimax_h3` -> Base, `minimax_h3_ref` -> Reference) so the engine no longer derives it from
    /// the conditioning. `None` for every other family and for imported checkpoints.
    pub(super) h3_checkpoint: Option<gen_core::H3Checkpoint>,
    /// MiniMax-H3's request-level RefMod composition (SW-6059: retention, A/B axis values, scramble
    /// seed, denoising-step curve), parsed from this job's own payload and passed to
    /// `H3Extension::refmods` unchanged. `None` = the identity composition. Per-RefMod options ride
    /// on each `Conditioning::RefModLatent` in `conditioning`.
    pub(super) h3_ref_mod_composition: Option<gen_core::refmod::RefModComposition>,
    pub(super) h3_continuity: Option<gen_core::h3_continuity::H3Continuity>,
    pub(super) h3_protection: Option<Box<gen_core::h3_protection::H3Protection>>,
    pub(super) ltx_continuity: Option<gen_core::ltx_continuity::LtxContinuity>,
    /// Stage the tier's alternate diffusion decoder instead of the default Conv VAE.
    pub(super) use_diffusion_decoder: bool,
    pub(super) steps: Option<u32>,
    pub(super) guidance: Option<f32>,
    /// Flow-matching scheduler shift (`req.scheduler_shift`); `None` ⇒ the engine default. Set by the
    /// SCAIL-2 lightning recipe (shift 1.0, sc-5700); the other models leave it at the engine default.
    pub(super) scheduler_shift: Option<f32>,
    /// Per-generation sampler / scheduler (epic 7114 P5, sc-7127). Left `None` by the handlers; the
    /// shared funnel [`generate_video`] reads them from the job's `advanced` block and N3-guards them
    /// against the resolved engine descriptor's advertised surface before they reach `req`. A video
    /// engine that does not advertise the curated sampler/scheduler axis (everything but the Wan
    /// fold-in + the LTX sampler-only outlier, until candle adoption) leaves these `None`.
    pub(super) sampler: Option<String>,
    pub(super) scheduler: Option<String>,
    /// Explicit user opt-in diffusion step caching (`advanced.stepCache`, SW-7444 / OPT-17).
    /// Default is `None`; never auto-enabled by admission or memory strategy.
    pub(super) step_cache: Option<gen_core::StepCacheConfig>,
    /// The job's validated `advanced.nag` (SW-7523), `Some` only while it is active (`phi` and
    /// `alpha` non-zero), so an inactive config stays byte-identical to an absent one. Resolved by
    /// the shared funnel [`generate_video_using`] and moved onto `GenerationRequest::features.nag`;
    /// the loaded provider's declared capability accepts or refuses it with a typed error.
    pub(super) nag: Option<gen_core::NagConfig>,
    pub(super) seed: u64,
    /// Per-request control-clip conditioning scale (Wan-VACE `conditioning_scale`, sc-3441 /
    /// sc-3521); `None` ⇒ the engine default (1.0). Unused by the non-control paths.
    pub(super) control_scale: Option<f32>,
    // LTX-only knobs (sc-3035); left at defaults by Wan + the other models.
    pub(super) video_mode: Option<String>,
    pub(super) enhance_prompt: bool,
    pub(super) use_uncensored_enhancer: bool,
    pub(super) enhance_max_tokens: Option<u32>,
    pub(super) enhance_temperature: Option<f32>,
    // SeedVR2 input pre-blur (sc-4816); `None` on the other models.
    pub(super) softness: Option<f32>,
    // LTX-only external Gemma-3 text-encoder snapshot dir (sc-8827): rides `LoadSpec::text_encoder` so
    // the LTX provider locates its Gemma encoder from the spec instead of the process-global
    // `$LTX_GEMMA_DIR` env var (the old `set_var` seam was unsound on the multithreaded runtime,
    // F-025). `None` on every other model (they bundle their TE) and when no override resolves.
    pub(super) text_encoder_dir: Option<PathBuf>,
    /// LTX-only optional **amoral 4-bit Gemma enhancer** snapshot dir (sc-2845 `useUncensoredEnhancer`).
    /// `Some` ⇒ staged in `LoadSpec::components["uncensored_enhancer"]` so the MLX LTX provider loads it
    /// on demand when a request sets the flag (sc-13664 deleted the provider's `$LTX_UNCENSORED_GEMMA_DIR`
    /// / HF-cache scan). `None` on every other model and when the enhancer is off or unprovisioned.
    pub(super) uncensored_enhancer_dir: Option<PathBuf>,
    /// In-place ComfyUI Wan MoE experts (epic 10451 Phase 2c, sc-10671). `Some` ⇒ [`generate_video`]
    /// takes the bespoke uncached load path (`load_from_comfyui_experts`) instead of the registry
    /// snapshot; `None` on every other job.
    pub(super) comfyui: Option<ComfyuiWanExperts>,
    /// MiniMax-H3's tiered DiT directory (epic 17137, sc-19508) — staged in
    /// `LoadSpec::components["transformer"]`. `None` on every other model.
    ///
    /// MiniMax-H3 is the first video family whose tiered weights live in a DIFFERENT repo from its
    /// shared components: the pre-quantized DiT partitions come from `SceneWorks/minimax-h3-mlx`
    /// (off-Mac q4/q8: the GGML-block `SceneWorks/minimax-h3-candle`) while the text encoder,
    /// tokenizer and both VAEs come from the upstream `MiniMaxAI/MiniMax-H3`
    /// snapshot. `model_dir` (⇒ `spec.weights`) can only name one root, so the other has to ride the
    /// components map — the same mechanism LTX's optional `uncensored_enhancer` uses.
    pub(super) dit_component_dir: Option<PathBuf>,
    /// MiniMax-H3's PER-TIER PACKED text encoder (epic 17137, sc-19120 / sc-19506) — staged in
    /// `LoadSpec::components["text_encoder"]`. `None` on every other model, and `None` for H3 when
    /// the selected tier ships no packed text encoder (the dense bf16 tier, or a q4/q8 install
    /// predating the packed co-requisite).
    ///
    /// NOT the same field as [`Self::text_encoder_dir`], and the distinction is load-bearing rather
    /// than stylistic: that one rides `LoadSpec::text_encoder`, which is what the LTX provider
    /// reads. `mlx-gen-minimax-h3::resolve_text_encoder_dir` reads
    /// `spec.components["text_encoder"]` and falls back to `<weights>/text_encoder` — the UPSTREAM
    /// DENSE bf16 Qwen3-VL-32B — when the key is absent. sc-19120 published q4/q8 packed text
    /// encoders and wired them into the manifest as per-tier co-requisites, but nothing staged them,
    /// so a q4 render loaded a 53 GB dense conditioner and the tier bought nothing on the largest
    /// component in the family. This field is that staging.
    pub(super) text_encoder_component_dir: Option<PathBuf>,
    /// Residency policy for the load (sc-12631). Defaults to [`OffloadPolicy::Resident`] — the historical
    /// video behavior (every component held for the whole run). The candle A14B (two 14B experts swapped
    /// one-resident-at-a-time) and the dense 5B (TE/VAE flushed off-GPU around the denoise, sc-13175) flip
    /// this to [`OffloadPolicy::Sequential`] so the measured `candle.vramGbByTier` peak (the SEQUENTIAL
    /// working set) is the one actually loaded; see `candle_video_offload_policy`. Left `Resident` on the
    /// MLX (macOS) path and the resident-only LTX candle engine.
    pub(super) offload_policy: OffloadPolicy,
    // Standalone provider fixtures can supply a preselected scope. Production admission
    // attaches the result directly to the owned GenerationRequest and its execution call.
    #[cfg(test)]
    pub(super) memory: Option<gen_core::GenerationMemory>,
    #[cfg(test)]
    pub(super) memory_context: Option<gen_core::MemoryRunContext>,
    /// Imported H3 plan/source identity. The shared load handoff seals the actual native component
    /// closure before deriving the warm key. This is not an executed-tensor attestation.
    pub(super) imported_h3_identity: Option<Value>,
    pub(super) imported_h3_authority: Option<sceneworks_core::minimax_h3_load::H3SourceAuthority>,
    /// The EXPLICIT frozen companion directory for imported H3 loads whose DiT keeps its direct
    /// path (Candle FL2VA): prepared-file acquisition pins it so the frozen component closure
    /// verifies, without staging, substitution, or cross-volume links. `None` on every route
    /// whose staged assembly already exposes the companion as the DiT's sibling.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    pub(super) imported_h3_companion_dir: Option<PathBuf>,
    #[cfg(test)]
    pub(super) scail2_fit_fixture: Option<crate::video_admission::Scail2FitFixture>,
    /// Optional fallible admission consumed only by the serialized generator-cache cold-miss path.
    /// SCAIL Candle and the uncalibrated dual-expert VACE-Fun lane set it; other video families leave
    /// it `None`. It is deliberately outside
    /// `LoadSpec`/the cache key: request-time free VRAM must be re-evaluated for a miss, while an exact
    /// resident key (including precision/adapters/layout) bypasses the cold-load gate.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    pub(super) cold_load_admission: Option<crate::generator_cache::GeneratorColdLoadAdmission>,
}

#[cfg(native_lane)]
impl Default for VideoGenInput {
    fn default() -> Self {
        Self {
            #[cfg(test)]
            memory: None,
            #[cfg(test)]
            memory_context: None,
            imported_h3_identity: None,
            imported_h3_authority: None,
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            imported_h3_companion_dir: None,
            engine_id: "",
            veda: None,
            veda_predictor: None,
            model_dir: PathBuf::new(),
            quant: None,
            memory_transformer_variant: None,
            memory_decoder: None,
            adapters: PreparedVideoAdapters::default(),
            conditioning: Vec::new(),
            prompt: String::new(),
            negative_prompt: None,
            width: 0,
            height: 0,
            frames: 0,
            fps: 0,
            auto_duration: None,
            temporal_upsample_rounds: None,
            reference_image_short_edge: None,
            reference_image_resize_mode: None,
            h3_checkpoint: None,
            h3_ref_mod_composition: None,
            h3_continuity: None,
            h3_protection: None,
            ltx_continuity: None,
            use_diffusion_decoder: false,
            steps: None,
            guidance: None,
            scheduler_shift: None,
            sampler: None,
            scheduler: None,
            step_cache: None,
            nag: None,
            seed: 0,
            control_scale: None,
            video_mode: None,
            enhance_prompt: false,
            use_uncensored_enhancer: false,
            enhance_max_tokens: None,
            enhance_temperature: None,
            softness: None,
            text_encoder_dir: None,
            uncensored_enhancer_dir: None,
            comfyui: None,
            dit_component_dir: None,
            text_encoder_component_dir: None,
            offload_policy: OffloadPolicy::Resident,
            #[cfg(test)]
            scail2_fit_fixture: None,
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            cold_load_admission: None,
        }
    }
}

#[cfg(native_lane)]
pub(super) fn video_load_spec(input: &VideoGenInput) -> LoadSpec {
    let mut spec = LoadSpec::new(WeightsSource::Dir(input.model_dir.clone()));
    spec.quantize = input.quant;
    spec.precision = Precision::Bf16;
    spec.adapters = input.adapters.specs.clone();
    // LTX's external Gemma-3 text encoder rides the spec (sc-8827); `None` retains the provider's
    // legacy fallback. Video providers otherwise have no image-only control/PiD/identity sources.
    spec.text_encoder = input.text_encoder_dir.clone().map(WeightsSource::Dir);
    // Never downgrade a Sequential policy selected by the candle A14B route.
    spec.offload_policy = input.offload_policy;
    // Named model components (epic 13657). Video providers advertise no `required_components`, so
    // the map is empty by default. Four OPTIONAL components ride it:
    //
    // * LTX-2.3's `uncensored_enhancer` (sc-2845 / sc-13664): when a `useUncensoredEnhancer` job
    //   resolved the amoral 4-bit Gemma snapshot, stage it here so the provider loads it on demand
    //   instead of the deleted `$LTX_UNCENSORED_GEMMA_DIR` / HF-cache scan.
    // * LTX-2.5's stock `enhancer` (sc-18764/sc-18780): the selected weights root is nested at
    //   `<snapshot>/<variant>/<tier>`, while the separately licensed offline enhancer is the
    //   snapshot-level `<snapshot>/enhancer`. Stage the exact sibling root so the provider never
    //   falls back to the nonexistent `<tier>/enhancer`. Candle does not advertise this MLX-only
    //   capability, so its distinct engine id deliberately receives no component.
    // * MiniMax-H3's tiered DiT (`"transformer"`, sc-19508): its quantized partitions live in a
    //   different repo from its shared components, and `weights` can only name one root.
    // * MiniMax-H3's per-tier PACKED text encoder (`"text_encoder"`, sc-19120 / sc-19506): the
    //   packed conditioner ships beside the DiT tiers in `SceneWorks/minimax-h3-mlx` (off-Mac:
    //   `SceneWorks/minimax-h3-candle`), while the
    //   dense bf16 one comes from upstream, so it is the same different-repo problem the DiT
    //   has. Absent ⇒ `mlx-gen-minimax-h3` falls back to `<weights>/text_encoder`, the dense
    //   upstream copy. It does NOT read `LoadSpec::text_encoder` — that field has zero hits in
    //   the whole engine crate, so staging there would resolve nothing and hard-error inside
    //   the engine at the `config.json` probe.
    //
    // * LTX-2.5's alternate DiffVAE (`"diffusion_video_vae"`): the provider deliberately selects
    //   it only when this explicit component is staged; omission keeps the faster Conv decoder.
    //
    // All absent ⇒ empty map, the video load path unchanged. They are collected rather than
    // branched so adding another cannot silently drop one.
    let ltx25_stock_enhancer = (input.engine_id == "ltx_2_5")
        .then(|| {
            input
                .model_dir
                .parent()
                .and_then(Path::parent)
                .map(|root| root.join("enhancer"))
        })
        .flatten();
    spec.components = [
        input
            .uncensored_enhancer_dir
            .clone()
            .map(|dir| ("uncensored_enhancer".to_owned(), WeightsSource::Dir(dir))),
        ltx25_stock_enhancer.map(|dir| ("enhancer".to_owned(), WeightsSource::Dir(dir))),
        input
            .dit_component_dir
            .clone()
            .map(|dir| ("transformer".to_owned(), WeightsSource::Dir(dir))),
        input
            .text_encoder_component_dir
            .clone()
            .map(|dir| ("text_encoder".to_owned(), WeightsSource::Dir(dir))),
        input.use_diffusion_decoder.then(|| {
            (
                "diffusion_video_vae".to_owned(),
                WeightsSource::File(input.model_dir.join("vae_diffusion_decoder.safetensors")),
            )
        }),
    ]
    .into_iter()
    .flatten()
    .collect::<BTreeMap<_, _>>();
    if input.veda.as_ref().is_some_and(|request| request.enabled) {
        if let Some(source) = &input.veda_predictor {
            spec.components
                .insert("veda_predictor".into(), source.clone());
        }
    }
    // LTX-2.5's split checkpoints can stage the Gemma encoder and DiT sequentially on every load.
    // Adapter-free loads also satisfy the providers' exact rung-4 prerequisite: their 48-block
    // transformer source can be reopened under the shared deferred-materialization contract.
    // Dev always carries its required refinement adapter, and user adapter loads do too; keeping
    // those eager prevents a block rebuild from silently dropping forward-time residuals.
    if matches!(input.engine_id, "ltx_2_5" | "ltx_2_5_distilled") {
        spec.offload_policy = OffloadPolicy::Sequential;
        if spec.adapters.is_empty() {
            spec = spec.with_load_shape(gen_core::LoadShape::DeferredMaterialization);
        }
    }
    // SCAIL-2 bf16 on Candle can stream its transformer blocks, which needs a deferred load and
    // refuses adapters. The route is what gives the loaded provider a memory contract. A deferred
    // load still renders fully resident when admission selects that. Several characters are outside
    // the engine's memory contract and keep the load their own fit check was measured on.
    if cfg!(not(target_os = "macos"))
        && input.engine_id == "scail2_14b"
        && spec.quantize.is_none()
        && spec.adapters.is_empty()
        && input
            .conditioning
            .iter()
            .filter(|item| matches!(item, Conditioning::Reference { .. }))
            .count()
            == 1
    {
        spec = spec
            .with_resolved_route("scail2_14b")
            .with_load_shape(gen_core::LoadShape::DeferredMaterialization);
    }
    spec
}

/// Provider-only request modifiers share the overlay evidence axis with adapters and enhancers.
/// A catalog `text_to_video` request can still select a different provider workload (LTX's
/// `no_audio` is the live case), so the resolved provider mode must not borrow the ordinary
/// no-overlay curve until a receipt names this exact carrier.
#[cfg(native_lane)]
pub(super) fn video_admission_overlay_for_carrier(
    input: &VideoGenInput,
    conditioning: &[Conditioning],
    mode: &str,
) -> WorkerResult<Option<String>> {
    let mut overlays = Vec::new();
    if !input.adapters.is_empty() {
        if input.engine_id == "scail2_14b" {
            // SCAIL-2's step-distill recipe is one fixed advertised stack; the seam spells its
            // overlay as the literal `adapter`, so keying anything else here can never match a
            // real record. The per-request carrier is sealed separately below.
            overlays.push("adapter".to_owned());
        } else if let Some(identity) = gen_core::adapter_stack_identity(&input.adapters) {
            // sc-20799: `adapters:{N}` was cardinality only — two different LoRA stacks of the
            // same length shared one admission identity. `adapter_stack_identity` is the exact
            // ordered content receipt (`adapters:<sha256>` over path, kind and scale) that the
            // Wan seam already requires, so this is the real spelling, not a parallel one.
            overlays.push(identity);
        } else {
            return Err(WorkerError::InvalidPayload(format!(
                "{} carries adapters with no exact ordered stack identity",
                input.engine_id
            )));
        }
    }
    if input.use_uncensored_enhancer || input.uncensored_enhancer_dir.is_some() {
        overlays.push("enhancer:uncensored".to_owned());
    } else if input.enhance_prompt {
        overlays.push("enhancer:standard".to_owned());
    }
    if let Some(video_mode) = input.video_mode.as_deref() {
        overlays.push(format!("provider_video_mode:{video_mode}"));
    }
    if input.use_diffusion_decoder {
        overlays.push("decoder:diffusion_vae".to_owned());
    }
    if let Some(range) = input.auto_duration {
        overlays.push(format!(
            "auto_duration:min:{:08x}:max:{:08x}",
            range.min_seconds.to_bits(),
            range.max_seconds.to_bits()
        ));
    }
    if let Some(rounds) = input.temporal_upsample_rounds.filter(|rounds| *rounds > 0) {
        overlays.push(format!("temporal_upsample_rounds:{rounds}"));
    }
    // sc-20799: seal the carriers that were keyed shape-`other` + `conditioning.len()` before any
    // curve exists for them. Each fails CLOSED on a shape it cannot price exactly — an unpriceable
    // carrier is a refusal, never an "unknown" token another request could also mint.
    if input.engine_id == "scail2_14b" && matches!(mode, "animate_character" | "replace_person") {
        overlays.push(
            crate::video_admission::scail2_carrier_receipt(
                crate::video_admission::LANE,
                mode,
                input.width,
                input.height,
                conditioning,
            )
            .map_err(WorkerError::InvalidPayload)?,
        );
    } else if mode == "replace_person"
        && !conditioning.is_empty()
        && !matches!(
            input.engine_id,
            "ltx_2_3" | "ltx_2_3_distilled" | "ltx_2_5" | "ltx_2_5_distilled"
        )
    {
        overlays.push(
            crate::video_admission::wan_vace_replace_person_receipt(
                crate::video_admission::LANE,
                input.width,
                input.height,
                conditioning,
            )
            .map_err(WorkerError::InvalidPayload)?,
        );
    }
    if matches!(
        input.engine_id,
        "ltx_2_3" | "ltx_2_3_distilled" | "ltx_2_5" | "ltx_2_5_distilled"
    ) {
        if let Some(receipt) =
            sceneworks_core::memory_contracts::ltx_reference_conditioning_receipt(conditioning)
        {
            overlays.push(receipt);
        }
        // SC-20776: native LTX replacement has a different physical carrier than I2V. Its exact
        // `ControlClip + MultiReference` request becomes a deterministic ordered contact sheet at
        // frame zero plus masked IC-LoRA clip tokens. Include every observable request fact in the
        // admission key so it cannot borrow an I2V/clip curve or silently erase a reference order.
        let controls = conditioning
            .iter()
            .filter_map(|conditioning| match conditioning {
                Conditioning::ControlClip {
                    frames,
                    mask,
                    masking_strength,
                    start_frame,
                    mode,
                } => Some((
                    frames.as_slice(),
                    mask.as_slice(),
                    *masking_strength,
                    *start_frame,
                    mode,
                )),
                _ => None,
            })
            .collect::<Vec<_>>();
        let multi_references = conditioning
            .iter()
            .filter_map(|conditioning| match conditioning {
                Conditioning::MultiReference { images } => Some(images.as_slice()),
                _ => None,
            })
            .collect::<Vec<_>>();
        if let ([(frames, masks, masking_strength, start_frame, mode)], [references]) =
            (controls.as_slice(), multi_references.as_slice())
        {
            if (1..=4).contains(&references.len())
                && frames.len() == masks.len()
                && *start_frame == 0
            {
                let reference_shapes = references
                    .iter()
                    .enumerate()
                    .map(|(ordinal, image)| format!("{ordinal}:{}x{}", image.width, image.height))
                    .collect::<Vec<_>>()
                    .join(",");
                let control_shapes = frames
                    .iter()
                    .zip(masks.iter())
                    .enumerate()
                    .map(|(ordinal, (frame, mask))| {
                        format!(
                            "{ordinal}:{}x{}@{}x{}",
                            frame.width, frame.height, mask.width, mask.height
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                let grid = match references.len() {
                    1 => "1x1",
                    2 => "2x1",
                    3 | 4 => "2x2",
                    _ => unreachable!("the cardinality guard is closed above"),
                };
                overlays.push(format!(
                    "replace_person:control:frames:{}:shapes:{}:frame:0:mode:{mode:?}:strength:{:08x}:references:ordered_grid:{}:count:{}:shapes:{}:composite:{}x{}",
                    frames.len(),
                    control_shapes,
                    masking_strength.to_bits(),
                    grid,
                    references.len(),
                    reference_shapes,
                    input.width,
                    input.height,
                ));
            }
        }
        let keyframes = conditioning
            .iter()
            .filter_map(|conditioning| {
                let Conditioning::Keyframe {
                    image,
                    frame_idx,
                    strength,
                } = conditioning
                else {
                    return None;
                };
                Some((image, *frame_idx, *strength))
            })
            .collect::<Vec<_>>();
        if let [(first, 0, first_strength), (last, -1, last_strength)] = keyframes.as_slice() {
            overlays.push(format!(
                "keyframe:first:image:{}x{}:frame:0:strength:{:08x}",
                first.width,
                first.height,
                first_strength.to_bits()
            ));
            overlays.push(format!(
                "keyframe:last:image:{}x{}:frame:-1:strength:{:08x}",
                last.width,
                last.height,
                last_strength.to_bits()
            ));
        }
        let clips = conditioning
            .iter()
            .filter_map(|conditioning| {
                let Conditioning::VideoClip {
                    frames,
                    frame_idx,
                    strength,
                } = conditioning
                else {
                    return None;
                };
                Some((frames, *frame_idx, *strength))
            })
            .collect::<Vec<_>>();
        if let [(frames, 0, strength)] = clips.as_slice() {
            if let Some(image) = frames.first() {
                if frames
                    .iter()
                    .all(|frame| frame.width == image.width && frame.height == image.height)
                {
                    overlays.push(format!(
                        "clip:append:frames:{}:image:{}x{}:frame:0:strength:{:08x}",
                        frames.len(),
                        image.width,
                        image.height,
                        strength.to_bits()
                    ));
                }
            }
        }
        if let [(left, 0, left_strength), (right, -1, right_strength)] = clips.as_slice() {
            if let (Some(first), Some(last)) = (left.first(), right.first()) {
                if left
                    .iter()
                    .chain(right.iter())
                    .all(|frame| frame.width == first.width && frame.height == first.height)
                    && first.width == last.width
                    && first.height == last.height
                {
                    overlays.push(format!(
                        "clip:append:frames:{}:image:{}x{}:frame:0:strength:{:08x}",
                        left.len(),
                        first.width,
                        first.height,
                        left_strength.to_bits()
                    ));
                    overlays.push(format!(
                        "clip:append:frames:{}:image:{}x{}:frame:-1:strength:{:08x}",
                        right.len(),
                        last.width,
                        last.height,
                        right_strength.to_bits()
                    ));
                }
            }
        }
    }
    Ok((!overlays.is_empty()).then(|| overlays.join("+")))
}

/// A count-only identity would let one temporal carrier borrow another's evidence, so admission
/// records the resolved carrier shape explicitly.
#[cfg(native_lane)]
pub(super) fn video_admission_reference_shape(
    model_id: &str,
    mode: &str,
    conditioning: &[Conditioning],
) -> &'static str {
    if conditioning.is_empty() {
        return "none";
    }
    if matches!(
        model_id,
        "ltx_2_3" | "ltx_2_3_distilled" | "ltx_2_5" | "ltx_2_5_distilled"
    ) {
        return match mode {
            "image_to_video" => "image",
            "first_last_frame" => "keyframe",
            // The LTX IC-LoRA clips are temporal carriers, not image references.
            "extend_clip" | "video_bridge" => "none",
            // sc-20799 round 2: `"other"` was a dead key here too — no evidence emitter ever
            // serializes the literal string, so an LTX mode that landed on it could match no
            // record. Every remaining LTX mode carries no image reference, which is exactly what
            // `"none"` names, so it binds to real evidence instead of an unmatchable label.
            _ => "none",
        };
    }
    // sc-20799: `"other"` was a DEAD key. The evidence emitters serialize a reference shape as
    // "none"/"image"/"video"/"mask" or the raw `Other(..)` payload — they never produce the literal
    // string "other" — so every carrier that landed here could match no real record while still
    // sharing one admission identity with every other such carrier. Name the resolved carrier
    // instead, per engine and mode.
    if model_id == "scail2_14b" {
        return match mode {
            // One physical assembly (identity still + painted mask + driving clip) under two
            // engine tasks with different working sets, so the task stays part of the shape.
            "animate_character" => "reference+mask+driving_video:animation",
            "replace_person" => "reference+mask+driving_video:replacement",
            _ => "none",
        };
    }
    if mode == "replace_person" {
        // Single-expert Wan-VACE: one driving ControlClip plus N ordered character references. The
        // reference cardinality is the axis a bare `"other"` erased.
        if let [Conditioning::ControlClip { .. }, references @ ..] = conditioning {
            if references
                .iter()
                .all(|entry| matches!(entry, Conditioning::Reference { .. }))
            {
                return if references.is_empty() {
                    "control_video"
                } else {
                    "control_video+references"
                };
            }
        }
        return "none";
    }
    // H3 (including imported checkpoints) carries ordered Reference/ReferenceVideo/ReferenceAudio
    // entries directly. Classify those shared carrier types rather than treating R2V as "none":
    // a nonzero reference count paired with "none" makes admission abstain before selecting a
    // memory strategy, which native CUDA correctly refuses before loading tensors.
    if mode == "reference_to_video" {
        let mut kinds = 0;
        for entry in conditioning {
            kinds |= match entry {
                Conditioning::Reference { .. } => 1,
                Conditioning::ReferenceVideo { .. } => 2,
                Conditioning::ReferenceAudio { .. } => 4,
                _ => return "none",
            };
        }
        return match kinds {
            1 if conditioning.len() == 1 => "image",
            1 => "multi_image",
            2 => "reference_video",
            3 => "image+reference_video",
            4 => "audio",
            5 => "image+audio",
            6 => "reference_video+audio",
            7 => "image+reference_video+audio",
            _ => "none",
        };
    }
    match mode {
        "image_to_video" => "image",
        "first_last_frame" | "extend_clip" | "video_bridge" => "keyframe",
        // No carrier this admission can name exactly. `"none"` is the emitters' own spelling for
        // an absent reference surface and cannot be confused with a measured carrier.
        _ => "none",
    }
}

/// The admission reference identity `(reference_count, reference_shape)` for one video request.
///
/// MiniMax-H3 (`engine_id == "minimax_h3"`: both checkpoints and every imported one) admits with
/// the engine's own [`GenerationRequest::memory_reference_count`]: the provider's request scope
/// refuses any request whose count differs from the admitted `MemoryGeometry::reference_count`,
/// so a private worker count is a guaranteed failure whenever the two disagree (SW-6062). That
/// count includes native reference images and keyframes, and excludes RefMods (stored latents,
/// priced as packed rows from the conditioning by the native allocation estimate), reference
/// clips, reference audio and guide clips. The shape is named by [`h3_admission_reference_shape`]
/// from those same counted carriers, so the pair cannot disagree for any H3 composition: admission
/// abstains on a shape/count disagreement, and native CUDA turns that abstention into a refusal
/// before any tensor loads.
///
/// Every other engine keeps its measured-evidence identity.
#[cfg(native_lane)]
pub(super) fn video_admission_references(
    engine_id: &str,
    model_id: &str,
    mode: &str,
    request: &GenerationRequest,
) -> (u32, &'static str) {
    let conditioning = &request.conditioning;
    if engine_id != "minimax_h3" {
        return (
            video_admission_reference_count(model_id, conditioning),
            video_admission_reference_shape(model_id, mode, conditioning),
        );
    }
    let count = request.memory_reference_count();
    (count, h3_admission_reference_shape(count, conditioning))
}

/// The H3 reference shape, named from exactly the carriers `memory_reference_count` counts on an H3
/// request — keyframes and native reference images — and from nothing it does not count (RefMods,
/// reference clips, reference audio, guide clips), whatever the mode. `none` exactly when `count`
/// is zero, and a named carrier otherwise, so the identity is always coherent. No stored H3 video
/// evidence is keyed on a shape, so these names bind nothing yet; they describe the carrier.
#[cfg(native_lane)]
fn h3_admission_reference_shape(count: u32, conditioning: &[Conditioning]) -> &'static str {
    if count == 0 {
        return "none";
    }
    let keyframes = conditioning
        .iter()
        .any(|entry| matches!(entry, Conditioning::Keyframe { .. }));
    let images = conditioning
        .iter()
        .filter(|entry| matches!(entry, Conditioning::Reference { .. }))
        .count();
    match (keyframes, images) {
        (true, 0) => "keyframe",
        (true, 1) => "keyframe+image",
        (true, _) => "keyframe+multi_image",
        (false, 1) => "image",
        (false, 2..) => "multi_image",
        // A counted image input H3 does not accept today (control, depth, mask, ...): still named,
        // never `none`, because the engine counts it.
        (false, 0) => "image_input",
    }
}

#[cfg(native_lane)]
pub(super) fn video_admission_reference_count(
    model_id: &str,
    conditioning: &[Conditioning],
) -> u32 {
    if matches!(
        model_id,
        "ltx_2_3" | "ltx_2_3_distilled" | "ltx_2_5" | "ltx_2_5_distilled"
    ) {
        return u32::try_from(
            conditioning
                .iter()
                .filter(|conditioning| {
                    matches!(
                        conditioning,
                        Conditioning::Reference { .. } | Conditioning::Keyframe { .. }
                    )
                })
                .count(),
        )
        .unwrap_or(u32::MAX);
    }
    // sc-20799: `conditioning.len()` collapses a MultiReference of ONE image and a MultiReference
    // of EIGHT into the same count — one entry either way — so two very different working sets
    // shared an admission identity. Count the images a MultiReference actually carries.
    conditioning
        .iter()
        .map(|entry| match entry {
            Conditioning::MultiReference { images } => {
                u32::try_from(images.len()).unwrap_or(u32::MAX)
            }
            _ => 1,
        })
        .fold(0_u32, u32::saturating_add)
}

/// Apply the admission result at the single loaded-video handoff. Keeping the provider knobs and
/// lifecycle context in one operation makes it impossible for the generation request to carry an
/// optimized rung while silently bypassing its safety/begin/configure/finish contract.
#[cfg(native_lane)]
pub(super) fn apply_video_admission_outcome(
    request: &mut GenerationRequest,
    outcome: crate::video_admission::VideoAdmissionOutcome,
) -> WorkerResult<Option<gen_core::MemoryRunContext>> {
    if let Some(error) = outcome.refusal_error() {
        return Err(error);
    }
    request.memory = outcome.memory;
    Ok(outcome.context)
}

/// Move the resolved carrier into its final request before the cache can start a load.
/// Admission and execution borrow these same images, including full temporal clips.
#[cfg(native_lane)]
pub(super) fn take_video_request(
    input: &mut VideoGenInput,
    cancel: &CancelFlag,
) -> GenerationRequest {
    let mut req = GenerationRequest {
        prompt: std::mem::take(&mut input.prompt),
        negative_prompt: input.negative_prompt.take(),
        width: input.width,
        height: input.height,
        // An explicit frame count wins over auto-duration in gen-core. Leave it absent only for an
        // opted-in LTX-2.5 request so the duration head is actually reached.
        frames: input.auto_duration.is_none().then_some(input.frames),
        fps: Some(input.fps),
        steps: input.steps,
        guidance: input.guidance,
        scheduler_shift: input.scheduler_shift,
        // Per-generation sampler / scheduler (sc-7127), already N3-guarded against the engine's
        // advertised surface in `generate_video`, so an unsupported name was dropped to `None` (the
        // engine default) before reaching here — `validate_request` only ever sees an advertised name.
        sampler: input.sampler.take().map(Into::into),
        scheduler: input.scheduler.take().map(Into::into),
        seed: Some(input.seed),
        conditioning: std::mem::take(&mut input.conditioning),
        control_scale: input.control_scale,
        video_mode: input.video_mode.clone().map(Into::into),
        enhance_prompt: input.enhance_prompt,
        enhance_max_tokens: input.enhance_max_tokens,
        enhance_temperature: input.enhance_temperature,
        #[cfg(test)]
        memory: input.memory,
        step_cache: input.step_cache,
        cancel: cancel.clone(),
        ..Default::default()
    };
    // SW-7523: the validated NAG config reaches the engine unchanged. The provider's declared
    // capability (`Capabilities::resolve_nag`) refuses it on a route that does not declare NAG.
    req.features.nag = input.nag.take();
    let veda = input.veda.take();
    let ref_mod_composition = input.h3_ref_mod_composition.take();
    let continuity = input.h3_continuity.take();
    let protection = input.h3_protection.take();
    if veda.is_some()
        || input.reference_image_short_edge.is_some()
        || input.reference_image_resize_mode.is_some()
        || input.h3_checkpoint.is_some()
        || ref_mod_composition.is_some()
        || continuity.is_some()
        || protection.is_some()
    {
        let h3 = req.extensions.h3_mut();
        h3.veda = veda;
        // sc-23402. `None` ⇒ gen-core's own `REFERENCE_IMAGE_SHORT_EDGE_DEFAULT`; an out-of-range
        // value never reaches here, because the parse that produced it refused it.
        h3.reference_image_short_edge = input.reference_image_short_edge;
        // sc-26691. `None` ⇒ gen-core's `match`; a misspelt mode never reaches here, because the
        // parse that produced it refused it.
        h3.reference_image_resize_mode = input.reference_image_resize_mode;
        // SW-6060: the engine takes the checkpoint from here; `None` keeps it derived.
        h3.checkpoint = input.h3_checkpoint;
        // SW-6059: the request-level RefMod composition, exactly as the job authored it.
        h3.refmods = ref_mod_composition;
        h3.continuity = continuity;
        h3.protection = protection;
    }
    let ltx_continuity = input.ltx_continuity.take();
    if input.auto_duration.is_some()
        || input.temporal_upsample_rounds.is_some()
        || input.use_uncensored_enhancer
        || ltx_continuity.is_some()
    {
        let ltx = req.extensions.ltx_mut();
        ltx.auto_duration = input.auto_duration;
        ltx.temporal_upsample_rounds = input.temporal_upsample_rounds;
        ltx.use_uncensored_enhancer = input.use_uncensored_enhancer;
        ltx.continuity = ltx_continuity;
    }
    // LTX's native I2V conditioning needs the same resolved libx264-enabled FFmpeg binary
    // as the rest of the worker (including the packaged desktop path and Windows reparse
    // resolution). Only attach this host capability to requests that actually encode a still.
    if matches!(
        input.engine_id,
        "ltx_2_3" | "ltx_2_3_distilled" | "ltx_2_5" | "ltx_2_5_distilled"
    ) && req.conditioning.iter().any(|entry| {
        matches!(
            entry,
            Conditioning::Reference { .. }
                | Conditioning::Keyframe { .. }
                | Conditioning::MultiReference { .. }
        )
    }) {
        req.extensions.ltx_mut().image_recompression =
            Some(gen_core::LtxImageRecompression::Ffmpeg {
                program: sceneworks_core::media_process::ffmpeg_program("ffmpeg").into(),
            });
    }
    if let Some(softness) = input.softness {
        req.extensions.seedvr2_mut().softness = Some(softness);
    }
    req
}

#[cfg(native_lane)]
pub(super) fn prepare_video_reservation(
    spec: &LoadSpec,
    input: &VideoGenInput,
    request: &GenerationRequest,
    model: &str,
    mode: &str,
) -> WorkerResult<Option<crate::video_admission::PlannedVideoReservation>> {
    let Some(plan) = crate::inference_runtime::media()
        .compile_video_plan(input.engine_id, spec, request)
        .map_err(|error| crate::classify_engine_error("video plan rejected", error))?
    else {
        return Ok(None);
    };
    let overlay = video_admission_overlay_for_carrier(input, &request.conditioning, mode)?;
    crate::video_admission::PlannedVideoReservation::new(
        plan,
        model,
        crate::video_admission::LANE,
        overlay,
    )
    .map(Some)
    .map_err(|error| crate::classify_engine_error("video reservation rejected", error))
}

#[cfg(all(test, native_lane))]
pub(super) fn run_loaded_video_generation(
    generator: &dyn Generator,
    mut input: VideoGenInput,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<DecodedVideo> {
    let mut request = take_video_request(&mut input, cancel);
    run_prepared_video_generation(
        generator,
        &mut request,
        input.memory_context.as_ref(),
        None,
        on_progress,
    )
}

#[cfg(all(test, native_lane))]
pub(super) fn run_prepared_video_generation(
    generator: &dyn Generator,
    request: &mut GenerationRequest,
    context: Option<&gen_core::MemoryRunContext>,
    plan: Option<(&gen_core::VideoRenderPlan, &LoadSpec)>,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<DecodedVideo> {
    run_prepared_video_generation_with_receipts(
        generator,
        request,
        context,
        plan,
        on_progress,
        None,
        0,
    )
}

#[cfg(native_lane)]
fn run_prepared_video_generation_with_receipts(
    generator: &dyn Generator,
    request: &mut GenerationRequest,
    context: Option<&gen_core::MemoryRunContext>,
    plan: Option<(&gen_core::VideoRenderPlan, &LoadSpec)>,
    on_progress: &mut dyn FnMut(Progress),
    receipts: Option<&gen_core::CheckpointReceiptScope>,
    continuity_bytes: u64,
) -> WorkerResult<DecodedVideo> {
    // The admitted peak includes carry for rung selection and reporting. On this inference pin
    // the H3 providers add that exact allowance inside prepare_memory_execution.
    let provider_context = match context {
        Some(context) if continuity_bytes != 0 => {
            let mut provider = context.clone();
            provider.predicted_peak_bytes = provider
                .predicted_peak_bytes
                .checked_sub(continuity_bytes)
                .ok_or_else(|| {
                    WorkerError::Engine("H3 continuity exceeds the admitted peak".to_owned())
                })?;
            Some(provider)
        }
        _ => None,
    };
    let execution_context = provider_context.as_ref().or(context);
    let mut generate = || match plan {
        Some((plan, spec)) => crate::memory_strategy::generate_video_with_scope_execution_report(
            generator,
            request,
            execution_context,
            plan,
            spec,
            on_progress,
        ),
        None => crate::memory_strategy::generate_with_scope_execution_report(
            generator,
            request,
            execution_context,
            on_progress,
        ),
    };
    let completed = match receipts {
        Some(scope) => scope.with_prepared(generate),
        None => generate(),
    }
    .map_err(|error| crate::classify_engine_error("video generation failed", error))?;
    let veda_execution = completed
        .generation
        .veda_report()
        .filter(|report| report.requested)
        .map(|report| report.outcome_json());
    let step_cache = completed.generation.step_cache;
    let nag = completed.generation.nag;
    let output = completed
        .generation
        .output
        .ok_or_else(|| WorkerError::Engine("video model produced no output".to_owned()))?;
    match output {
        GenerationOutput::Video { frames, fps, audio } => Ok(DecodedVideo {
            frames: frames
                .into_iter()
                .map(|image| RgbFrame {
                    width: image.width,
                    height: image.height,
                    pixels: image.pixels,
                })
                .collect(),
            fps,
            audio: audio.map(|track| AudioTrack {
                samples: track.samples,
                sample_rate: track.sample_rate,
                channels: track.channels,
            }),
            veda_execution,
            step_cache,
            nag,
            execution_report: Some(completed.execution),
            continuity_capture: None,
            memory_decision: context.map(|ctx| super::VideoMemoryDecisionStamp {
                strategy: ctx.selection.strategy,
                backend: if cfg!(target_os = "macos") {
                    "mlx"
                } else {
                    "candle"
                },
                predicted_peak_bytes: ctx.predicted_peak_bytes,
                minimum_bytes: None,
                minimum_basis: None,
            }),
        }),
        // Either channel count is the same contract violation. `ImagesRgba` (sc-24111) is
        // unreachable on this path — no video request sets `output_channels` — but the match
        // must name it rather than let a four-channel still arrive unannounced.
        GenerationOutput::Images(_) | GenerationOutput::ImagesRgba(_) => Err(WorkerError::Engine(
            "video model returned images, expected video frames".to_owned(),
        )),
        // `GenerationOutput::Audio` arrived with the candle-audio lane (sc-12834); no video engine
        // produces it, so it is as much an engine contract violation here as `Images`.
        GenerationOutput::Audio(_) => Err(WorkerError::Engine(
            "video model returned audio, expected video frames".to_owned(),
        )),
        GenerationOutput::Interleaved { .. } => Err(WorkerError::Engine(
            "video model returned interleaved output, expected video frames".to_owned(),
        )),
        GenerationOutput::Vector(_) => Err(WorkerError::Engine(
            "video model returned vector output, expected video frames".to_owned(),
        )),
        GenerationOutput::Latents { .. } => Err(WorkerError::Engine(
            "video model returned latent output, expected video frames".to_owned(),
        )),
    }
}

#[cfg(all(target_os = "macos", test))]
fn load_video_generation_for_tests(input: &VideoGenInput) -> WorkerResult<Box<dyn Generator>> {
    let spec = video_load_spec(input);
    crate::inference_runtime::load(input.engine_id, &spec)
        .map_err(|error| crate::classify_engine_error("video load failed", error))
}

#[cfg(all(target_os = "macos", test))]
pub(super) fn run_video_generation(
    input: VideoGenInput,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<DecodedVideo> {
    let generator = load_video_generation_for_tests(&input)?;
    run_loaded_video_generation(generator.as_ref(), input, cancel, on_progress)
}

/// Default forward-progress watchdog: if the engine emits no progress event (no denoise `Step`, no
/// `Decoding`) for this long — covering both the silent cold model-load phase and the gap between
/// steps — the generation is treated as wedged and the job is failed with a clear error instead of
/// heartbeating indefinitely.
///
/// MiniMax-H3 and the Wan A14B engines are request-aware exceptions: one legitimate step grows
/// with the request's workload and can exceed this default on a legal clip. See
/// [`video_stall_timeout_policy`] and, for H3's packed-sequence model,
/// [`super::minimax_h3_sequence`]. `SCENEWORKS_VIDEO_STALL_SECS` remains an absolute operator
/// override for every engine.
#[cfg(native_lane)]
pub(super) const VIDEO_STALL_TIMEOUT: Duration = Duration::from_secs(600);

/// The silent window allowed before an engine's FIRST denoise step: request preparation plus a
/// cold model load, which emits no progress of its own on the Candle MiniMax-H3 engine. The
/// per-step budgets above model the gap between steps, not this. Measured on the RTX PRO 6000
/// Windows host (sc-26691): an imported 31.7 GB MiniMax-H3 int8 DiT loaded at ~38 MB/s
/// (2.3 GB/min of device memory) and was still loading 13 minutes in, on course for about 25
/// minutes before its first step, so the 600 s step budget cancelled a healthy render. A load that
/// truly wedges is still caught, just later. Never shortens a larger per-step budget, and an
/// operator override stays absolute. MiniMax-H3 adds its reference-encode allowance and one full
/// step on top of this (its first `Step` event arrives only after the first step completes); see
/// [`super::minimax_h3_sequence`].
#[cfg(native_lane)]
pub(super) const VIDEO_PRE_STEP_STALL_TIMEOUT: Duration = Duration::from_secs(45 * 60);

/// The stall window in force: the request's per-step budget once a denoise step has arrived, the
/// policy's pre-step window (cold load, reference preparation and, for MiniMax-H3, the first
/// step itself) before then. Every progress event the engine reports resets the watchdog clock, so
/// an engine that reports its load phases (MLX H3's `Loading`) gets this window per phase.
#[cfg(native_lane)]
pub(super) fn video_stall_window(
    policy: VideoStallTimeoutPolicy,
    first_step_seen: bool,
) -> Duration {
    if first_step_seen {
        policy.timeout
    } else {
        policy.pre_step
    }
}

/// The timeout policy and its receipt-facing basis. Keeping the basis next to the duration makes a
/// request-aware watchdog observable instead of leaving an unexplained, model-specific number in a
/// later stall event.
#[cfg(native_lane)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct VideoStallTimeoutPolicy {
    /// The silent window allowed between denoise-step events.
    pub(super) timeout: Duration,
    /// The silent window allowed before the first denoise-step event.
    pub(super) pre_step: Duration,
    pub(super) basis: &'static str,
}

#[cfg(native_lane)]
impl VideoStallTimeoutPolicy {
    /// A per-step budget whose pre-step window is the generic cold-load window (or the larger
    /// per-step budget): every engine except MiniMax-H3 and an operator override.
    pub(super) fn with_generic_pre_step(timeout: Duration, basis: &'static str) -> Self {
        Self {
            timeout,
            pre_step: timeout.max(VIDEO_PRE_STEP_STALL_TIMEOUT),
            basis,
        }
    }
}

/// Grace period granted after a stall is detected and engine cancellation is requested, before
/// the still-running blocking task is abandoned. A cooperative engine bails between steps well
/// within this window (the manual-cancel path proves it honors the flag); the abandon escape
/// only matters for a hard Metal wedge that never re-checks cancel, and keeps the watchdog from
/// itself re-hanging on the join.
#[cfg(native_lane)]
const VIDEO_STALL_GRACE: Duration = Duration::from_secs(60);

/// The effective forward-progress stall timeout for one resolved engine input.
#[cfg(native_lane)]
fn video_stall_timeout(input: &VideoGenInput) -> WorkerResult<VideoStallTimeoutPolicy> {
    let raw_override = std::env::var("SCENEWORKS_VIDEO_STALL_SECS");
    sceneworks_core::env_util::env_u64_any_with(&["SCENEWORKS_VIDEO_STALL_SECS"], 0, true, |_| {
        raw_override.clone()
    })
    .map_err(WorkerError::InvalidPayload)?;
    Ok(video_stall_timeout_policy(
        raw_override.ok().as_deref(),
        input.engine_id,
        input.width,
        input.height,
        input.frames,
        input.guidance,
        super::minimax_h3_sequence::MinimaxH3StallRequest {
            prompt: &input.prompt,
            conditioning: &input.conditioning,
            reference_image_short_edge: input.reference_image_short_edge,
            reference_image_resize_mode: input.reference_image_resize_mode,
            refmods: input.h3_ref_mod_composition.as_ref(),
            trailing_scene: input
                .h3_protection
                .as_ref()
                .is_some_and(|protection| protection.trailing.is_some()),
            nag_negative_prompt: input
                .nag
                .as_ref()
                .filter(|nag| nag.is_active())
                .map(|nag| nag.negative_prompt.as_str()),
        },
    ))
}

/// Resolve the forward-progress timeout without reading process-global state (the test seam).
///
/// A positive `SCENEWORKS_VIDEO_STALL_SECS` value is absolute, before and after the first step.
/// Without one, every engine except MiniMax-H3 and the Wan A14B engines retains the 600-second
/// default. MiniMax-H3 (sc-26691) is budgeted on its **packed DiT sequence** (text, vision tokens,
/// reference image/clip latents and audio, not just the target canvas) with a linear-plus-quadratic
/// step cost scaled from the 600 s baseline at the shortest full-canvas request (`768 * 1344 *
/// 124`); `h3` carries the reference geometry that sequence is derived from. See
/// [`super::minimax_h3_sequence`] for the estimator, the cost model and the pre-step window.
///
/// The Wan A14B dual-expert engines scale too (sc-10299); see [`wan_a14b_stall_timeout`].
/// `guidance` is the resolved engine guidance (`None` ⇒ the engine's CFG-on default).
#[cfg(native_lane)]
pub(super) fn video_stall_timeout_policy(
    raw_override: Option<&str>,
    engine_id: &str,
    width: u32,
    height: u32,
    frames: u32,
    guidance: Option<f32>,
    h3: super::minimax_h3_sequence::MinimaxH3StallRequest<'_>,
) -> VideoStallTimeoutPolicy {
    if let Some(seconds) = raw_override
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|secs| *secs > 0)
    {
        let timeout = Duration::from_secs(seconds);
        return VideoStallTimeoutPolicy {
            timeout,
            pre_step: timeout,
            basis: "operator_override",
        };
    }

    if matches!(
        engine_id,
        "wan2_2_t2v_14b" | "wan2_2_i2v_14b" | "wan2_2_vace_fun_14b"
    ) {
        return wan_a14b_stall_timeout(width, height, frames, guidance);
    }

    if engine_id != "minimax_h3" {
        return VideoStallTimeoutPolicy::with_generic_pre_step(VIDEO_STALL_TIMEOUT, "default");
    }

    super::minimax_h3_sequence::minimax_h3_stall_timeout(width, height, frames, h3)
}

/// Measured silent gap between consecutive denoise-step events of the candle Wan A14B engine at
/// its shipped default request (sc-10299): 1280x720x77, packed q4 tier, Lightning 4-step (CFG off),
/// one RTX PRO 6000 Blackwell, ~453 s per step. The MLX lane is not separately measured; it is
/// covered by the headroom below and by never dropping under the global default. The engine emits one `Progress::Step` per denoise step
/// and nothing between, so a single step is the shortest silent window the watchdog can see.
#[cfg(native_lane)]
const WAN_A14B_REFERENCE_STEP_SECS: u64 = 453;

/// DiT tokens at that reference geometry: `latent_frames x (h/16) x (w/16)` = `20 x 45 x 80`.
#[cfg(native_lane)]
const WAN_A14B_REFERENCE_TOKENS: u64 = 72_000;

/// Headroom over the measured step for slower supported cards (sequential expert offload, per-block
/// synchronisation, smaller GPUs, the MLX lane).
#[cfg(native_lane)]
const WAN_A14B_STEP_HEADROOM: u64 = 3;

/// Silence allowed before the first step event: the cold two-expert load (+ text encode) measured
/// ~527 s on the reference card, doubled-and-rounded for slower disks, cards and cold page caches.
/// It does not scale with geometry, so it gets its own allowance instead of the step headroom.
#[cfg(native_lane)]
const WAN_A14B_LOAD_ALLOWANCE: Duration = Duration::from_secs(1200);

/// Engine bounds for an A14B request: the `maxPixels` area cap and 81 frames (21 latent frames).
/// The shipped 5 s @ 16 fps limit snaps to 77 frames; 81 is the engine's own bound.
#[cfg(native_lane)]
const WAN_A14B_MAX_PIXELS: u64 = 1280 * 720;
#[cfg(native_lane)]
const WAN_A14B_MAX_FRAMES: u32 = 81;

/// Forward-progress budget for the Wan A14B dual-expert engines (T2V, I2V, VACE-Fun).
///
/// One A14B denoise step at the default 1280x720x77 request takes ~7.5 minutes on the fastest
/// supported card, and the cold expert load precedes the first step event, so the flat 600 s
/// default reaped healthy renders (sc-10299). The budget is [`WAN_A14B_LOAD_ALLOWANCE`] plus
/// [`WAN_A14B_STEP_HEADROOM`] estimated steps. The step estimate scales linearly with DiT tokens
/// from the measured reference (generous below it for the attention share, which is quadratic;
/// fixed per-step costs such as expert swaps are absorbed by the load allowance) and doubles when
/// classifier-free guidance runs a second forward (`guidance > 1.0`, or `None` = the engine's
/// CFG-on default; the engines short-circuit to one forward at `guidance <= 1.0`). Dimensions and frames clamp to the
/// largest legal request, so an out-of-contract input cannot inflate the budget without bound.
#[cfg(native_lane)]
fn wan_a14b_stall_timeout(
    width: u32,
    height: u32,
    frames: u32,
    guidance: Option<f32>,
) -> VideoStallTimeoutPolicy {
    let grid = (u64::from(width) / 16)
        .saturating_mul(u64::from(height) / 16)
        .min(WAN_A14B_MAX_PIXELS / 256);
    let latent_frames = u64::from(frames.clamp(1, WAN_A14B_MAX_FRAMES).saturating_sub(1) / 4 + 1);
    let tokens = grid.saturating_mul(latent_frames);
    let passes = if guidance.is_none_or(|g| g > 1.0) {
        2
    } else {
        1
    };
    let step_secs = (WAN_A14B_REFERENCE_STEP_SECS * passes)
        .saturating_mul(tokens)
        .div_ceil(WAN_A14B_REFERENCE_TOKENS);
    VideoStallTimeoutPolicy::with_generic_pre_step(
        WAN_A14B_LOAD_ALLOWANCE
            + Duration::from_secs(WAN_A14B_STEP_HEADROOM.saturating_mul(step_secs)),
        "wan_a14b_token_work",
    )
}

/// First-detection handling for the in-loop video cancel poller (sc-5516): trip the engine
/// `CancelFlag` and post a NON-terminal "Cancelling…" update (indeterminate progress bar —
/// `running` + fraction 0.0 renders the "Working" animation, not a backward jump). The terminal
/// `Canceled` is posted only after the blocking generation actually stops (see `generate_video`),
/// so the worker row — and therefore the next queued job — is not freed until the GPU is genuinely
/// idle, and the UI honestly shows "Cancelling…" until completion. Best-effort: a failed status
/// update here is non-fatal because the post-run terminal write is what ultimately frees the
/// worker. Mirrors the image path's `begin_image_cancel` (sc-5515).
#[cfg(native_lane)]
pub(crate) async fn begin_video_cancel(
    api: &ApiClient,
    job_id: &str,
    cancel: &CancelFlag,
    backend: &str,
) {
    cancel.cancel();
    let _ = crate::progress::update_job_cancelling(
        api,
        job_id,
        video_progress(
            JobStatus::Running,
            ProgressStage::Generating,
            0.0,
            "Cancelling — finishing the current step…",
            None,
            backend,
        ),
    )
    .await;
}

/// The `(samplers, schedulers)` a video engine advertises (epic 7114), read from its registered
/// gen-core descriptor by engine id — the same `Capabilities` surface `validate_request` enforces, so
/// the N3 guard in [`generate_video`] mirrors the image lane's `model.descriptor.capabilities` read.
/// Empty (so every name N3-falls back to the engine default) when the id isn't registered on this
/// backend — e.g. a candle video engine before it adopts the unified framework.
#[cfg(native_lane)]
fn video_engine_sampling_surface(engine_id: &str) -> (Vec<&'static str>, Vec<&'static str>) {
    crate::inference_runtime::generators()
        .map(|reg| (reg.descriptor)())
        .find(|descriptor| descriptor.id == engine_id)
        .map(|descriptor| {
            (
                descriptor.capabilities.samplers,
                descriptor.capabilities.schedulers,
            )
        })
        .unwrap_or_default()
}

/// The effective video settings captured from the resolved [`VideoGenInput`] just
/// before it moves into the blocking generation task (epic 10402, sc-10418). Sourced
/// from the single resolved funnel so it reflects exactly what reached the engine —
/// the tier-resolved quant, the N3-guarded sampler/scheduler, and the recipe-resolved
/// steps/guidance — rather than re-deriving them from the sparse `advanced` payload
/// (the video engines' quant/guidance rules are engine-specific and would drift from
/// what actually ran). Captured like `log_engine_id`, before the move at the spawn.
#[cfg(native_lane)]
pub(super) struct VideoSettingsSnapshot {
    pub(super) quant: Option<Quant>,
    pub(super) sampler: Option<String>,
    pub(super) scheduler: Option<String>,
    pub(super) scheduler_shift: Option<f32>,
    pub(super) guidance: Option<f32>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) seed: u64,
}

#[cfg(native_lane)]
impl VideoSettingsSnapshot {
    fn from_input(input: &VideoGenInput) -> Self {
        Self {
            quant: input.quant,
            sampler: input.sampler.clone(),
            scheduler: input.scheduler.clone(),
            scheduler_shift: input.scheduler_shift,
            guidance: input.guidance,
            width: input.width,
            height: input.height,
            seed: input.seed,
        }
    }
}

/// Normalized quant label + bit-width for a resolved video [`Quant`] (epic 10402,
/// sc-10418): `Q8` → ("q8", 8), `Q4` → ("q4", 4), `Nvfp4` → ("nvfp4", None), `None`
/// (dense/bf16) → ("bf16", None). Mirrors the image lane's `effective_quant_label` mapping
/// so the Stats charts group video and image runs on the same tier labels.
///
/// **MATCH THE VARIANT — never derive a tier label from [`Quant::bits`] (sc-11042, epic 11037 SC#5).**
/// This function used to `format!("q{bits}")` from `q.bits()`, which was correct only while `Quant` was
/// `{Q4, Q8}`. `Quant::Nvfp4::bits()` returns **4** (its E2M1 elements are 4-bit), so the bits-derived
/// form stamped an NVFP4 video render as `"q4"` + bits 4 in Stats telemetry — falsely reporting one
/// creative choice as another, exactly the tier aliasing this epic forbids. **The compiler could not
/// catch it**: reading `.bits()` raises no E0004 when a variant is added, so it compiled silently on the
/// `backend-candle` lane. The explicit arms below make any future `Quant` variant a hard compile error
/// here instead of a silent mislabel — do not collapse them back into a catch-all or a `bits()` map.
///
/// NVFP4 reports **no** bit count: it is ~4.5 EFFECTIVE bits/weight (E2M1 elements + FP8-E4M3 block
/// scales + an FP32 per-tensor scale), so `Some(4)` would re-introduce the same `q4` aliasing in the
/// `quant_bits` column that the label fix removes. `None` is the honest "no integer width applies" —
/// the same signal the dense/bf16 arm uses, and the same reason `flux2_comfyui_raw_settings` writes
/// `mlxQuantize: null` for this tier.
#[cfg(native_lane)]
pub(super) fn video_quant_label(quant: Option<Quant>) -> (Option<String>, Option<u32>) {
    match quant {
        Some(Quant::Q4) => (Some("q4".to_owned()), Some(4)),
        Some(Quant::Q8) => (Some("q8".to_owned()), Some(8)),
        Some(Quant::Nvfp4) => (Some("nvfp4".to_owned()), None),
        Some(Quant::Fp8Rowwise) => (Some("fp8r".to_owned()), None),
        None => (Some("bf16".to_owned()), None),
    }
}

/// Copy only provider observations from this successful generation into the persisted metrics.
#[cfg(native_lane)]
pub(super) fn record_video_veda_metrics(metrics: &mut GenerationMetrics, outcome: Option<&Value>) {
    metrics.veda_execution = outcome.cloned();
}

/// Fold the effective video settings + model + observed step count into the
/// phase-timing metrics block for a finished video job (epic 10402, sc-10418). A
/// video job produces one output (sc-10426). Sampler/scheduler fall back to
/// "default" (engine-native) so the comparison charts always have a non-blank group,
/// mirroring the image lane. Guidance / scheduler-shift stay `None` when the engine's
/// own config default was used (not overridden) — an honest "not captured" rather
/// than a fabricated value the worker can't know without loading the engine config.
#[cfg(native_lane)]
pub(super) fn build_video_metrics(
    mut metrics: GenerationMetrics,
    settings: &VideoSettingsSnapshot,
    model: Option<String>,
    effective_steps: Option<u32>,
) -> GenerationMetrics {
    let (quant_label, quant_bits) = video_quant_label(settings.quant);
    metrics.model = model;
    metrics.quant_label = quant_label;
    metrics.quant_bits = quant_bits;
    metrics.sampler = Some(
        settings
            .sampler
            .clone()
            .unwrap_or_else(|| "default".to_owned()),
    );
    metrics.scheduler = Some(
        settings
            .scheduler
            .clone()
            .unwrap_or_else(|| "default".to_owned()),
    );
    metrics.scheduler_shift = settings
        .scheduler_shift
        .and_then(|shift| serde_json::Number::from_f64(shift as f64));
    metrics.steps = effective_steps;
    metrics.image_count = Some(1); // one video output per job (sc-10426)
    metrics.guidance_scale = settings
        .guidance
        .and_then(|scale| serde_json::Number::from_f64(scale as f64));
    metrics.guidance_method = Some("cfg".to_owned());
    metrics.width = Some(settings.width);
    metrics.height = Some(settings.height);
    metrics.seed = Some(settings.seed as i64);
    metrics
}

/// Drive a `run_video_generation` on a blocking thread, forwarding its streamed denoise
/// progress to the async worker (Generating stage ~0.25..0.58) + polling cancel ~every 2s.
/// The shared blocking + mpsc + cancel plumbing for Wan and LTX. A forward-progress watchdog
/// ([`video_stall_timeout`]) fails a wedged job loudly rather than letting it look alive forever.
#[cfg(native_lane)]
pub(super) async fn generate_video(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    backend: &str,
    options: &sceneworks_core::video_request::VideoOptions,
    portable_aux: &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
    input: VideoGenInput,
) -> WorkerResult<DecodedVideo> {
    generate_video_using(
        api,
        settings,
        job,
        backend,
        (options, portable_aux),
        input,
        crate::inference_runtime::load,
    )
    .await
}

/// [`generate_video`] with the engine loader supplied by the caller (sc-12318).
///
/// The `_using` half of the same pair [`crate::generator_cache::with_cached_generator`] already splits
/// one level down, and it exists for the same reason: with the loader threaded in, a test can drive an
/// async per-family arm (`generate_mochi`, `generate_candle_video`) against a stub `Generator` and
/// assert on the [`VideoGenInput`] that actually reached the engine. Without it, every decision an arm
/// makes inline — the frame lattice, the Mochi fit gate — is reachable only as the free function it
/// delegates to, never as the call itself.
///
/// SCOPE: the injected loader covers the registry **cached** path only. The in-place ComfyUI Wan MoE
/// branch builds its generator from per-file expert weights through `with_uncached_generator`, which has
/// no `(engine_id, spec)` key to load from, so it ignores `load_generator` and stays uncovered here.
#[cfg(native_lane)]
pub(super) async fn generate_video_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    backend: &str,
    resolved: (
        &sceneworks_core::video_request::VideoOptions,
        &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
    ),
    input: VideoGenInput,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
) -> WorkerResult<DecodedVideo> {
    match generate_video_with_windows_using(
        api,
        settings,
        job,
        backend,
        resolved,
        input,
        None,
        load_generator,
    )
    .await?
    {
        VideoLaneOutput::Clip(clip) => Ok(*clip),
        VideoLaneOutput::Windows(_) => Err(WorkerError::Engine(
            "Native video returned an unexpected window result.".into(),
        )),
    }
}

#[cfg(native_lane)]
pub(super) enum VideoLaneOutput {
    Clip(Box<DecodedVideo>),
    Windows(Box<super::long_video::WindowOutput>),
}

#[cfg(native_lane)]
impl VideoLaneOutput {
    fn memory_decision_mut(&mut self) -> &mut Option<super::VideoMemoryDecisionStamp> {
        match self {
            Self::Clip(output) => &mut output.memory_decision,
            Self::Windows(output) => &mut output.memory_decision,
        }
    }
}

#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_video_with_windows_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    backend: &str,
    resolved: (
        &sceneworks_core::video_request::VideoOptions,
        &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
    ),
    mut input: VideoGenInput,
    mut windows: Option<super::long_video::WindowExecution>,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
) -> WorkerResult<VideoLaneOutput> {
    let (options, portable_aux) = resolved;
    if input.veda.as_ref().is_some_and(|veda| veda.enabled) {
        if portable_aux.has_paths() {
            let path = portable_aux.path("veda_predictor").ok_or_else(|| {
                WorkerError::InvalidPayload("portable Veda predictor is not bound".to_owned())
            })?;
            input.veda_predictor = Some(WeightsSource::File(path.to_path_buf()));
        } else {
            let component_settings = settings.clone();
            // Hashing is blocking disk work. Absence/corruption is a soft omission; the provider
            // records its repair/install dense-fallback reason when the enabled request runs.
            input.veda_predictor = crate::load_progress::spawn_blocking(move || {
                super::minimax_h3::resolve_veda_predictor_offline(&component_settings)
            })
            .await
            .map_err(|error| WorkerError::Engine(error.to_string()))?;
        }
    }
    // Per-generation sampler / scheduler axis for video (epic 7114 P5, sc-7127). The handlers leave
    // `input.sampler`/`scheduler` `None`; read them from the caller's already-parsed `advanced` block
    // here — the single funnel every Wan / LTX path passes through — and N3-guard each against
    // the resolved engine descriptor's advertised surface. A name the engine does not advertise (every
    // video engine but the Wan fold-in + the LTX sampler-only outlier, until candle adoption) is
    // dropped to the engine default + a `sampling_knob_unsupported` event, never a hard-fail. Taking
    // `advanced` by reference avoids re-parsing the whole payload into a throwaway VideoRequest per
    // generation (F-118).
    {
        let raw_sampler = options.sampler.as_ref().map(|v| v.value.clone());
        let raw_scheduler = options.scheduler.as_ref().map(|v| v.value.clone());
        let raw_shift = options.scheduler_shift.as_ref().map(|v| v.value as f32);
        let (samplers, schedulers) = video_engine_sampling_surface(input.engine_id);
        input.sampler = crate::image_jobs::normalize_sampling_knob(
            raw_sampler,
            &samplers,
            "sampler",
            input.engine_id,
            &job.id,
            backend,
        );
        input.scheduler = crate::image_jobs::normalize_sampling_knob(
            raw_scheduler,
            &schedulers,
            "scheduler",
            input.engine_id,
            &job.id,
            backend,
        );
        // Schedule shift: only when the handler hasn't already forced it (the SCAIL-2 lightning recipe
        // sets shift 1.0), so the user knob can't clobber a model's required recipe. Parity with the
        // image lane's `advanced.schedulerShift` / `timestepShift` read.
        if input.scheduler_shift.is_none() {
            input.scheduler_shift = raw_shift;
        }
    }
    // The video memory gate (sc-18814, epic 18803). Resolved here — the ONE funnel every video
    // family on both lanes passes through — so no per-family edit is needed and neither lane can
    // silently miss it. The budget probe is async on the candle lane, so it happens before the
    // blocking task is spawned; the selection itself runs inside `run`, where the loaded
    // generator (and therefore the provider's memory contract) is in scope. That is the same
    // position the image lane calls `mlx_fit_gate::evaluate_request` from: after the load, before
    // `generate`.
    // The catalog model id, read straight off the payload rather than by re-parsing the whole
    // request into a throwaway `VideoRequest` (F-118, the same reason `advanced` arrives by
    // reference). Read through the SAME function `VideoRequest::from_payload` resolves `model`
    // with, so the two cannot diverge: a bare `.unwrap_or("ltx_2_3")` kept a present-but-empty
    // `model` as `""` while the parse resolved it to `ltx_2_3`, and the two ids grade different
    // families through `video_admission_surface`.
    let admission_model_id = sceneworks_core::video_request::payload_model_id(&job.payload);
    // The fitted-curve identity uses the catalog family, not the provider descriptor's internal
    // family. Resolve it exactly like the asset path's `resolve_family`, without re-parsing the
    // entire payload into another `VideoRequest` merely for this admission-only key.
    let manifest_entry = job
        .payload
        .get("modelManifestEntry")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    // SW-7444 (OPT-17): explicit user opt-in diffusion step caching. Default is `None`;
    // admission and memory strategy below MUST NEVER set or modify `input.step_cache`.
    if input.step_cache.is_none() {
        input.step_cache = options
            .resolved_step_cache(&admission_model_id, &manifest_entry)
            .map_err(WorkerError::InvalidPayload)?;
    }
    // SW-7523: the job's `advanced.nag`, carried to the engine for every video route. Whether the
    // route runs it is the loaded provider's declared capability, checked below before any load
    // (registered descriptor) and again by the provider itself; it is never silently dropped.
    if input.nag.is_none() {
        input.nag = video_request_nag(options)?;
    }
    // The checkpoint variant the request selects, so the pre-load check reads the selected
    // variant's declared NAG capability rather than the route's.
    let checkpoint_variant_choices = video_checkpoint_variant_choices(options);
    let admission_manifest_entry = manifest_entry.clone();
    let admission_model_family =
        super::resolve_catalog_video_family(&admission_model_id, &admission_manifest_entry);
    // Bind fitted curves to the same request mode `VideoRequest::from_payload` resolves. The
    // promoted LTX curve is T2V; every other mode falls back until its own curve exists.
    let admission_mode = sceneworks_core::video_request::payload_video_mode(&job.payload);
    let exact_replay_pinned =
        sceneworks_core::admission::payload_has_exact_replay_memory_pin(&job.payload);
    let has_payload_loras = job
        .payload
        .get("loras")
        .and_then(Value::as_array)
        .is_some_and(|loras| !loras.is_empty());
    let payload_overlay_bytes =
        sceneworks_core::admission::extract_payload_overlay_bytes(&job.payload);
    let admission_overlay_bytes = if payload_overlay_bytes > 0 {
        payload_overlay_bytes
    } else if has_payload_loras {
        gen_core::adapter_stack_resident_bytes(
            &input.adapters,
            gen_core::AdapterResidencyMode::Additive,
        )
        .unwrap_or(0)
    } else {
        0
    };
    // No closure lookup here (sc-22738): a packaged curve or anchor matches this request on its
    // identity alone, whether or not the provider's compile closure has moved since capture.

    let window_run = windows.is_some();
    let cancel = CancelFlag::new();
    let stall_policy = video_stall_timeout(&input)?;
    let stall_timeout = stall_policy.timeout;
    let log_engine_id = input.engine_id;
    tracing::info!(
        event = "rust_worker_video_stall_budget_selected",
        jobId = %job.id,
        engine = %log_engine_id,
        width = input.width,
        height = input.height,
        frames = input.frames,
        stallSeconds = stall_timeout.as_secs(),
        preStepStallSeconds = stall_policy.pre_step.as_secs(),
        basis = stall_policy.basis,
        "selected the request's forward-progress watchdog budget"
    );
    // Snapshot the effective settings before `input` moves into the blocking task
    // (sc-10418), so the completion-time metrics POST reports exactly what reached
    // the engine (resolved quant / sampler / scheduler / guidance / dims / seed).
    let video_settings = VideoSettingsSnapshot::from_input(&input);
    let (tx, rx) = tokio::sync::mpsc::channel::<crate::generation_lane::consumer::StreamEvent>(64);
    let chunk_collector =
        std::sync::Arc::new(std::sync::Mutex::new(gen_core::TerminalChunkCollector::<
            VideoLaneOutput,
        >::new(cancel.clone())));
    let measured_facts_slot = std::sync::Arc::new(std::sync::Mutex::new(Vec::<
        sceneworks_core::checkpoint_weight_facts::CheckpointWeightFactsV1,
    >::new()));
    let blocking = {
        let cancel = cancel.clone();
        let engine_id = input.engine_id;
        let receipt_job_id = job.id.clone();
        let receipt_backend = backend.to_owned();
        let chunk_collector_for_task = chunk_collector.clone();
        let measured_facts_for_task = measured_facts_slot.clone();
        // The frozen component closure comparison resolves the persisted declaration against the
        // data dir's source library; captured before `input` moves so it reaches the spawned task.
        let preparation_data_dir = settings.data_dir.clone();
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        let cold_load_admission = input.cold_load_admission.take();
        // sc-10671: an in-place ComfyUI Wan MoE takes the bespoke **uncached** load path
        // (`load_from_comfyui_experts` — two experts read in place with remapped keys), which frees
        // any resident cached generator first; every other job takes the registry cached path. On the
        // non-candle/macOS build `comfyui` is always `None`, so only the cached path is compiled.
        let comfyui_load = input
            .comfyui
            .clone()
            .map(|experts| (experts, input.model_dir.clone()));
        let fit_gpu = settings.gpu_id.clone();
        let warning_api = api.clone();
        let warning_settings = settings.clone();
        let warning_job_id = job.id.clone();
        let host_probe_runtime = tokio::runtime::Handle::current();
        crate::load_progress::spawn(async move {
            let mut spec = video_load_spec(&input);
            let (mut spec, h3_receipt) = if let Some(identity) = input.imported_h3_identity.clone()
            {
                let authority = input.imported_h3_authority.clone().ok_or_else(|| {
                    WorkerError::InvalidPayload(
                        "imported H3 load is missing its resolved source authority".into(),
                    )
                })?;
                // Finding 4's generation-time guarantee: the frozen component closure recorded at
                // import must be compared against the components ACTUALLY acquired for this render.
                // A closure that does not match the acquired seals refuses by component, revision
                // and hash; a historical assembly with no captured closure refuses the same way.
                let assembly = identity.get("assembly").cloned().ok_or_else(|| {
                    WorkerError::InvalidPayload(
                        "imported H3 load is missing its validated assembly binding".into(),
                    )
                })?;
                let preparation_cancel = cancel.clone();
                // The explicit frozen companion for direct-path imports: its files must be
                // ACQUIRED alongside the DiT or the frozen component closure refuses the render.
                #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
                let companion = input.imported_h3_companion_dir.clone();
                #[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
                let companion = None;
                let preparation_span = tracing::info_span!("h3_import_preparation",
                    jobId = %receipt_job_id, phase = "component-file-acquisition");
                crate::load_progress::spawn_blocking(move || {
                    let _entered = preparation_span.enter();
                    let receipt =
                        sceneworks_core::minimax_h3_load::PreparedH3Load::prepare_authorized_with_check(
                            &mut spec,
                            Some(authority),
                            companion,
                            &|| super::minimax_h3::h3_preparation_checkpoint(&preparation_cancel),
                        )
                        .map_err(|message| {
                            if preparation_cancel.is_cancelled() && message.contains(super::minimax_h3::H3_PREPARATION_CANCELED) {
                                WorkerError::Canceled(message)
                            } else { WorkerError::InvalidPayload(message) }
                        })?;
                    sceneworks_core::model_artifacts::provenance::verify_prepared_h3_component_closure_with_staging(
                        &preparation_data_dir,
                        &assembly,
                        receipt.files(),
                        &receipt.component_staging(),
                    )
                    .map_err(|message| {
                        WorkerError::InvalidPayload(format!(
                            "[checkpoint-plan:incompatible-component] {message}"
                        ))
                    })?;
                    Ok::<_, WorkerError>((spec, Some(receipt)))
                })
                .await
                .map_err(|e| WorkerError::Engine(e.to_string()))??
            } else {
                (spec, None)
            };
            input.adapters.install(&mut spec).map_err(|error| {
                crate::classify_engine_error("Video adapter source validation failed", error)
            })?;
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            if engine_id == "minimax_h3" {
                // Resolve the frozen source first, including adapter bindings. A metadata-only
                // provider contract decides whether this source has an executable deferred loader;
                // unsupported native formats retain their existing resident route.
                let deferred = spec
                    .clone()
                    .with_load_shape(gen_core::LoadShape::DeferredMaterialization);
                let supports_streaming = crate::inference_runtime::media()
                    .memory_strategy_contract(engine_id, &deferred)
                    .map_err(|error| {
                        crate::classify_engine_error("H3 source memory planning failed", error)
                    })?
                    .is_some_and(|contract| {
                        contract
                            .capability(gen_core::MemoryStrategy::BoundedTransformerResidency)
                            .is_some_and(|capability| {
                                capability.support == gen_core::MemoryStrategySupport::Implemented
                            })
                    });
                if supports_streaming {
                    spec = deferred;
                }
                spec.offload_policy = OffloadPolicy::Sequential;
            }

            let prepared_h3_context =
                h3_receipt
                    .as_ref()
                    .map(|receipt| crate::generator_cache::PreparedH3CacheContext {
                        identity:
                            json!({"import":input.imported_h3_identity, "operation":admission_mode,
                    "steps":input.steps,"schedulerShift":input.scheduler_shift,
                    "sampler":input.sampler,"scheduler":input.scheduler})
                            .to_string(),
                        receipt: receipt.clone(),
                    });
            if cancel.is_cancelled() {
                return Err(WorkerError::Canceled(
                    "Video generation canceled before H3 native load.".into(),
                ));
            }
            // A plan may seal full RGB clips or inspect snapshot metadata. Keep that work off
            // the async runtime and ahead of any cache eviction or provider factory call.
            let fit_runtime = host_probe_runtime.clone();
            let fit_job = receipt_job_id.clone();
            let prepare_cancel = cancel.clone();
            let prepare_model = admission_model_id.clone();
            let prepare_mode = admission_mode.clone();
            let prepared = crate::load_progress::spawn_blocking(move || {
                let request = take_video_request(&mut input, &prepare_cancel);
                if windows.is_some() && request.active_nag().is_some() {
                    return Err(WorkerError::InvalidPayload(
                        "Continuous video windows require disabling active Normalized Attention Guidance (NAG).".into(),
                    ));
                }
                refuse_undeclared_video_nag(engine_id, &request, &checkpoint_variant_choices)?;
                let ltx_carry =
                    super::ltx_continuity::memory_allowance(&request).map_err(|error| {
                        crate::classify_engine_error(
                            "LTX-2.3 continuity memory planning failed",
                            error,
                        )
                    })?;
                let character_count = if engine_id == "scail2_14b" {
                    gen_core::generator::Scail2CharacterReferences::from_request(
                        engine_id, &request,
                    )
                    .map_err(|e| {
                        crate::classify_engine_error("SCAIL-2 reference carrier rejected", e)
                    })?
                    .reference_count()
                } else {
                    0
                };
                let evidence = if character_count > 1 {
                    let probe = crate::video_admission::Scail2FitProbe {
                        runtime: fit_runtime,
                        gpu: fit_gpu,
                        #[cfg(test)]
                        fixture: input.scail2_fit_fixture.take(),
                    };
                    let rows = probe.witnesses(character_count as usize)?;
                    if !rows.is_empty() {
                        // The existing cache key includes the actual snapshot members. Avoid
                        // acquiring any large files when this hardware has no measured row.
                        gen_core::generator::scail2_fit::Scail2FitProfile::prepare_load(
                            &mut spec, &request,
                        )
                        .map_err(|e| {
                            WorkerError::InvalidPayload(format!(
                                "SCAIL-2 plural memory source could not be verified: {e}"
                            ))
                        })?;
                    }
                    Some((probe, rows))
                } else {
                    None
                };
                // Native windows have their own timeline-aware plan. The ordinary clip
                // planner cannot interpret an absolute logical keyframe on a physical window.
                let (plan, window_plan) = match windows.as_mut() {
                    Some(windows) => (None, Some(windows.prepare(&request)?)),
                    None => (
                        prepare_video_reservation(
                            &spec,
                            &input,
                            &request,
                            &prepare_model,
                            &prepare_mode,
                        )?,
                        None,
                    ),
                };
                let plural_fit = match evidence {
                    Some((probe, rows)) => {
                        let p = plan.as_ref().ok_or_else(|| {
                            WorkerError::InvalidPayload(
                                "SCAIL-2 plural fit requires its registered native render plan"
                                    .into(),
                            )
                        })?;
                        Some(std::sync::Arc::new(
                            crate::video_admission::Scail2PluralFit::prepare(
                                p, &spec, &request, &fit_job, probe, &rows,
                            )?,
                        ))
                    }
                    None => None,
                };
                Ok::<_, WorkerError>((
                    input,
                    request,
                    plan,
                    spec,
                    plural_fit,
                    windows,
                    window_plan,
                    ltx_carry,
                ))
            })
            .await
            .map_err(|error| WorkerError::Engine(error.to_string()))?;
            if cancel.is_cancelled() {
                return Err(WorkerError::Canceled(
                    "Video generation canceled during reservation preparation.".into(),
                ));
            }
            let (input, mut request, plan, spec, plural_fit, windows, window_plan, ltx_carry) =
                prepared?;
            let is_plural = plural_fit.is_some();
            let cold_fit = plural_fit.clone();
            let fit_cancel = cancel.clone();
            let cold_h3_receipt = h3_receipt.clone();
            let load_generator = move |id: &str, spec: &LoadSpec| {
                #[cfg(not(target_os = "macos"))]
                if let Some(fit) = &cold_fit {
                    // The NAG workspace is a denoise-time activation only the loaded provider
                    // prices; the execution-stage check below charges it before any denoise.
                    fit.check_live(spec, gen_core::MemoryCacheState::Cold, "cold_load", 0, 0)
                        .map_err(|error| match error {
                            WorkerError::ProcessPoisoned(detail) => {
                                gen_core::Error::ProcessPoisoned(detail)
                            }
                            WorkerError::Canceled(_) => gen_core::Error::Canceled,
                            other => crate::loader_error(other),
                        })?;
                }
                if is_plural && fit_cancel.is_cancelled() {
                    return Err(gen_core::Error::Canceled);
                }
                if let Some(receipt) = &cold_h3_receipt {
                    receipt
                        .validate(spec)
                        .map_err(gen_core::Error::Unsupported)?;
                }
                let generator = load_generator(id, spec)?;
                if let Some(receipt) = &cold_h3_receipt {
                    receipt
                        .validate(spec)
                        .map_err(gen_core::Error::Unsupported)?;
                }
                Ok(generator)
            };
            let admission_spec = spec.clone();
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            let cold_load_cancel = cancel.clone();
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            let comfyui_load = if let Some((experts, snapshot)) = comfyui_load {
                Some(
                    crate::load_progress::spawn_blocking(move || {
                        let receipts =
                            experts
                                .checkpoint_receipt_scope(&snapshot)
                                .map_err(|error| {
                                    crate::classify_engine_error(
                                        "ComfyUI Wan source preparation failed",
                                        error,
                                    )
                                })?;
                        Ok::<_, WorkerError>((experts, snapshot, receipts))
                    })
                    .await
                    .map_err(|error| WorkerError::Engine(error.to_string()))??,
                )
            } else {
                None
            };
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            let comfyui_receipts = comfyui_load
                .as_ref()
                .map(|(_, _, receipts)| receipts.clone());
            #[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
            let comfyui_receipts: Option<ComfyuiWanReceipts> = None;
            let run = move |generator: &dyn Generator,
                            cache_state: gen_core::MemoryCacheState,
                            loaded_policy: crate::generator_cache::ExecutionPolicy,
                            warm_policy: crate::execution_planner::WarmPolicyProposal,
                            _external_committed_bytes: u64,
                            provider_resident_bytes: u64| {
                // The video lane has no request-scoped memory block for a policy switch to act
                // through; admission below keeps using the LOADED policy. Decline truthfully.
                warm_policy.decline(
                    crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory,
                );
                let load_policy = loaded_policy.offload_policy;
                let mut admission_spec = admission_spec;
                if plan.is_some() {
                    admission_spec = admission_spec.with_load_shape(loaded_policy.load_shape);
                    admission_spec.offload_policy = load_policy;
                    admission_spec.load_shape_declaration_result =
                        loaded_policy.load_shape_declaration_result;
                }
                // SW-7523: every memory figure below (packaged evidence, anchors, provider
                // contracts, the SCAIL-2 plural witnesses) is NAG-off. The loaded provider prices
                // what its active NAG adds; it is charged once on each budget this admission
                // grades (the plural fit, the ladder's headroom, the anchor minimum, and the Veda
                // floor).
                let nag_workspace_bytes = query_video_nag_workspace_bytes(
                    generator,
                    &mut request,
                    input.width,
                    input.height,
                    input.frames,
                )?;
                if let (Some(fit), Some(plan)) = (&plural_fit, &plan) {
                    fit.check_live(
                        &admission_spec,
                        cache_state,
                        "execution",
                        generator
                            .video_plan_resident_weight_bytes(&plan.plan)
                            .unwrap_or(0),
                        nag_workspace_bytes,
                    )?;
                    if cancel.is_cancelled() {
                        return Err(WorkerError::Canceled(
                            "Video generation canceled during SCAIL-2 fit verification.".into(),
                        ));
                    }
                }
                let execution_span = if let Some(identity) = &input.imported_h3_identity {
                    tracing::info_span!("h3_import_execution", jobId = %receipt_job_id,
                        checkpointId = %identity["checkpointId"], semanticDigest = %identity["semanticDigest"])
                } else {
                    tracing::Span::none()
                };
                let _entered = execution_span.enter();
                if let (Some(receipt), Some(identity)) = (&h3_receipt, &input.imported_h3_identity)
                {
                    receipt
                        .validate(&admission_spec)
                        .map_err(WorkerError::InvalidPayload)?;
                    tracing::info!(
                        event = "h3_import_prepared_load",
                        jobId = %receipt_job_id,
                        provider = engine_id,
                        backend = %receipt_backend,
                        native_backend = if cfg!(target_os = "macos") { "mlx" } else { "cuda" },
                        seal_validated = true,
                        identity = %identity,
                        prepared_sources = %receipt.prepared_sources_json(),
                        cache_state = ?cache_state,
                        cache_layer = "generator_metadata",
                        retains_dit_weights = false,
                        loaded_spec_offload_policy = ?load_policy,
                        loaded_spec_load_shape = ?loaded_policy.load_shape,
                        provider_resident_delta_bytes = provider_resident_bytes,
                        operation = %admission_mode,
                        steps = ?input.steps,
                        scheduler_shift = ?input.scheduler_shift,
                        seed = input.seed,
                        "Imported H3 acquired a generator with its sealed file closure; not an executed-tensor or peak-memory receipt"
                    );
                }
                let sparse_bound = if windows.is_some() {
                    if !generator.supports_video_windows() {
                        return Err(WorkerError::InvalidPayload(
                            super::long_video::ROUTE_REQUIRED.into(),
                        ));
                    }
                    // The window provider computes the workspace for each local request.
                    None
                } else {
                    query_video_workspace_bound(
                        generator,
                        &mut request,
                        input.width,
                        input.height,
                        input.frames,
                    )?
                };
                let planned = plan
                    .as_ref()
                    .map(|reservation| {
                        let provider_tier =
                            generator.video_memory_evidence_tier(&reservation.plan, &request)?;
                        Ok::<_, gen_core::Error>(crate::video_admission::PlannedVideoRequest {
                            reservation,
                            request: &request,
                            provider_tier,
                        })
                    })
                    .transpose()
                    .map_err(|error| {
                        crate::classify_engine_error("video admission evidence rejected", error)
                    })?;
                let admission_tier = match planned.and_then(|planned| planned.provider_tier) {
                    Some(tier) => tier,
                    None => crate::mlx_fit_gate::resolved_video_numeric_tier(
                        engine_id,
                        &admission_spec,
                    )?,
                };
                let spec_headroom_bytes =
                    crate::mlx_fit_gate::spec_headroom_bytes(engine_id, &admission_spec);
                let geometry = planned.map(|planned| planned.reservation.plan.geometry());
                // The shape is the provider-facing carrier, not a synonym for the user-visible
                // mode: Wan turns clip extension/bridging into pinned keyframes, while I2V reaches
                // the reference-image encoder. A future measured row must name that real residency
                // surface before request-scoped selection can use it.
                let (request_reference_count, admission_reference_shape) =
                    video_admission_references(
                        engine_id,
                        &admission_model_id,
                        &admission_mode,
                        &request,
                    );
                let reference_count =
                    geometry.map_or(request_reference_count, |geometry| geometry.reference_count);
                let unplanned_overlay;
                let admission_overlay = if let Some(reservation) = &plan {
                    reservation.overlay.as_deref()
                } else {
                    unplanned_overlay = video_admission_overlay_for_carrier(
                        &input,
                        &request.conditioning,
                        &admission_mode,
                    )?;
                    unplanned_overlay.as_deref()
                };
                let native_quant_request = generator
                    .memory_strategy_contract()
                    .and_then(|contract| contract.phase_facts.as_ref())
                    .and_then(|phase| phase.native_quant.as_ref())
                    .map(|_| crate::video_admission::NativeQuantRequest {
                        shape: gen_core_h3::veda::workspace::Request {
                            width: input.width,
                            height: input.height,
                            frames: input.frames,
                            count: 1,
                            reference_image_short_edge: input.reference_image_short_edge,
                            reference_image_resize_mode: input.reference_image_resize_mode,
                            ..gen_core_h3::veda::workspace::Request::from(&request)
                        },
                        evaluations: input.steps,
                    });
                let carry_allowance = super::h3_continuity::run_memory_allowance(
                    &request,
                    crate::video_admission::LANE,
                )
                .map_err(|error| {
                    crate::classify_engine_error("H3 continuity memory planning failed", error)
                })?;
                let window_allowance = window_plan.as_ref().map(|(_, allowance)| *allowance);
                let continuity_bytes = match (window_allowance, crate::video_admission::LANE) {
                    (Some(windows), sceneworks_core::video_request::VideoLane::Mlx) => {
                        windows.combined_bytes()
                    }
                    (Some(windows), sceneworks_core::video_request::VideoLane::Candle) => {
                        windows.device_bytes
                    }
                    (None, lane) => carry_allowance.map_or(0, |carry| match lane {
                        sceneworks_core::video_request::VideoLane::Mlx => carry.combined_bytes(),
                        sceneworks_core::video_request::VideoLane::Candle => carry.device_bytes,
                    }),
                };
                let continuity_bytes =
                    continuity_bytes.saturating_add(ltx_carry.map_or(0, |carry| {
                        match crate::video_admission::LANE {
                            sceneworks_core::video_request::VideoLane::Mlx => carry.unified_bytes(),
                            sceneworks_core::video_request::VideoLane::Candle => carry.device_bytes,
                        }
                    }));
                let mut admission_inputs = crate::video_admission::VideoAdmissionInputs {
                    planned,
                    continuity_bytes,
                    native_quant_request,
                    model_id: &admission_model_id,
                    model_family: &admission_model_family,
                    route: engine_id,
                    mode: &admission_mode,
                    reference_count,
                    reference_shape: admission_reference_shape,
                    overlay: admission_overlay,
                    lane: crate::video_admission::LANE,
                    tier: admission_tier,
                    transformer_variant: input.memory_transformer_variant,
                    decoder: input.memory_decoder,
                    width: geometry.map_or(input.width, |g| g.width),
                    height: geometry.map_or(input.height, |g| g.height),
                    frames: geometry.map_or(input.frames, |g| g.frames),
                    decode_chunk_size: None,
                    fps: input.fps,
                    runtime: None,
                    headroom_bytes: spec_headroom_bytes,
                    overlay_bytes: admission_overlay_bytes,
                    manifest_entry: (!admission_manifest_entry.is_empty())
                        .then_some(&admission_manifest_entry),
                    exact_replay_pinned,
                    nag_workspace_bytes,
                };
                // Evidence is the preflight: an unsupported request stays direct generation without
                // attempting a platform memory probe that could fail independently of admission.
                let resolved_minimum =
                    crate::video_admission::resolve_video_request_minimum(&admission_inputs);
                let packaged_or_sparse = sparse_bound.is_some()
                    || crate::video_admission::packaged_video_evidence_covers_request(
                        generator,
                        &admission_inputs,
                    );
                let admission_runtime = if packaged_or_sparse {
                    crate::video_admission::live_video_runtime_state(
                        engine_id,
                        cache_state,
                        load_policy,
                        provider_resident_bytes,
                        generator.retained_weight_bytes(),
                    )?
                } else if resolved_minimum.is_some() {
                    crate::video_admission::live_video_runtime_state(
                        engine_id,
                        cache_state,
                        load_policy,
                        provider_resident_bytes,
                        generator.retained_weight_bytes(),
                    )
                    .ok()
                    .flatten()
                } else {
                    None
                };
                let admission_headroom_bytes = match admission_runtime {
                    Some(runtime) => spec_headroom_bytes
                        .checked_sub(runtime.budget.reserved_headroom_bytes)
                        .ok_or_else(|| {
                            WorkerError::InvalidPayload(format!(
                                "{engine_id} live memory reserve {} exceeds fallback headroom {}; \
                                 refusing an inconsistent video budget",
                                runtime.budget.reserved_headroom_bytes, spec_headroom_bytes,
                            ))
                        })?,
                    // Unsupported surfaces and lanes without a canonical post-load snapshot fail
                    // open before selection, so this value is observationally inert there.
                    None => spec_headroom_bytes,
                };
                admission_inputs.runtime = admission_runtime;
                admission_inputs.headroom_bytes =
                    admission_headroom_bytes.saturating_add(nag_workspace_bytes);
                // Native CUDA composes sparse execution in its selected denoise phase; the
                // legacy unified-memory routes retain their existing accounting.
                let outcome = crate::video_admission::admit_video_generation_with_veda(
                    generator,
                    admission_inputs,
                    sparse_bound.as_ref(),
                    spec_headroom_bytes.saturating_add(nag_workspace_bytes),
                )?;
                #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
                if engine_id == "minimax_h3" && outcome.refusal.is_none() {
                    if outcome.context.is_none() {
                        return Err(crate::admission::refusal_to_worker_error(
                            sceneworks_core::admission::AdmissionRefusal::probe_unavailable(
                                "minimax_h3",
                                sceneworks_core::admission::AdmissionPhase::Run,
                                sceneworks_core::admission::BudgetDomain::DeviceVram,
                                Vec::new(),
                                Vec::new(),
                                "H3 CUDA source allocation facts or the current GPU budget are unavailable",
                            )
                            .with_message(
                                "H3 CUDA source allocation facts or the current GPU budget are unavailable; refusing before tensor materialization.",
                            ),
                        ));
                    }
                    let host_bytes =
                        crate::inference_runtime::cuda::memory_helpers::minimax_h3::memory_strategy::host_peak_bytes(
                            &admission_spec,
                            gen_core_h3::veda::workspace::Request {
                                width: input.width,
                                height: input.height,
                                frames: input.frames,
                                count: 1,
                                reference_image_short_edge: input.reference_image_short_edge,
                                reference_image_resize_mode: input.reference_image_resize_mode,
                                ..gen_core_h3::veda::workspace::Request::from(&request)
                            },
                            outcome
                                .memory
                                .is_some_and(|memory| memory.stream_transformer_blocks),
                        )
                        .map_err(|error| {
                            crate::provider_error(error, |error| {
                                WorkerError::InvalidPayload(error.to_string())
                            })
                        })?;
                    let carry_bytes = super::h3_continuity::additional_cuda_host_bytes(
                        &request,
                        carry_allowance.map_or(0, |carry| carry.host_bytes),
                    )
                    .map_err(|error| {
                        crate::classify_engine_error("H3 continuity host planning failed", error)
                    })?;
                    crate::video_admission::admit_h3_host_bytes(
                        host_bytes.saturating_add(carry_bytes).saturating_add(
                            window_allowance.map_or(0, |windows| windows.host_bytes),
                        ),
                        host_probe_runtime
                            .block_on(crate::admission::budget::probe_host_available_bytes()),
                    )?;
                }
                #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
                if let Some(planned) = planned.filter(|_| outcome.context.is_some()) {
                    let needed = planned.reservation.additional_host_bytes;
                    if needed > 0 {
                        let available = host_probe_runtime
                            .block_on(crate::admission::budget::probe_host_available_bytes());
                        crate::video_admission::admit_video_host_bytes(needed, available)?;
                    }
                }
                let run_memory_warning = outcome.memory_warning.clone();
                let context = apply_video_admission_outcome(&mut request, outcome)?;
                #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
                let context = if let Some(carry) = ltx_carry {
                    super::ltx_continuity::admit_host(
                        carry.capture_storage_bytes,
                        host_probe_runtime
                            .block_on(crate::admission::budget::probe_host_available_bytes()),
                    )?;
                    context.map(|mut context| {
                        context.mode = gen_core::MemoryMode::Other(
                            super::ltx_continuity::CARRY_MEMORY_MODE.into(),
                        );
                        context
                    })
                } else {
                    context
                };
                if let Some(warning) = run_memory_warning {
                    host_probe_runtime.block_on(crate::progress::report_memory_warning(
                        &warning_api,
                        &warning_settings,
                        &warning_job_id,
                        &warning,
                    ));
                }
                #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
                let proof_observation_error = std::cell::RefCell::new(None);
                let mut on_progress = |progress: Progress| {
                    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
                    if engine_id == "minimax_h3" && proof_observation_error.borrow().is_none() {
                        let stage = match &progress {
                            Progress::Loading(_) => Some("loading"),
                            Progress::ConditioningComplete => Some("conditioning-complete"),
                            Progress::Step { .. } => Some("denoise-step"),
                            Progress::Decoding => Some("decoding"),
                            _ => None,
                        };
                        if let Some(stage) = stage {
                            if let Err(error) =
                                super::minimax_h3::record_cuda_proof_pool(&receipt_job_id, stage)
                            {
                                *proof_observation_error.borrow_mut() = Some(error);
                                cancel.cancel();
                            }
                        }
                    }
                    // A closed channel means the consumer loop returned early (POST failure /
                    // 409); trip the engine flag so the denoise bails instead of running unheard
                    // (sc-8804, F-003 — the swallowed-closed-channel leak).
                    crate::load_progress::generator_progress(&progress);
                    let stream_event = match progress {
                        Progress::Step { current, total } => {
                            Some(crate::generation_lane::consumer::StreamEvent::Step {
                                index: 0,
                                current,
                                total,
                            })
                        }
                        Progress::Decoding => {
                            Some(crate::generation_lane::consumer::StreamEvent::Decoding {
                                index: 0,
                            })
                        }
                        Progress::PostProcessing => Some(
                            crate::generation_lane::consumer::StreamEvent::PostProcessing {
                                index: 0,
                            },
                        ),
                        Progress::Loading(phase) => {
                            Some(crate::generation_lane::consumer::StreamEvent::Loading {
                                index: 0,
                                phase,
                            })
                        }
                        Progress::PromptEncodingComplete
                        | Progress::PromptUpsamplingComplete
                        | Progress::ConditioningComplete
                        | Progress::Upsampling { .. } => None,
                    };
                    if let Some(event) = stream_event {
                        if tx.blocking_send(event).is_err() {
                            cancel.cancel();
                        }
                    }
                };
                #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
                if engine_id == "minimax_h3" {
                    super::minimax_h3::record_cuda_proof_pool(&receipt_job_id, "before")?;
                }
                let receipt_scope = comfyui_receipts.as_ref().map(|receipts| &receipts.scope);
                let mut generate = || {
                    if let (Some(windows), Some((window_plan, allowance))) =
                        (&windows, &window_plan)
                    {
                        let native_workspace_bytes = match crate::video_admission::LANE {
                            sceneworks_core::video_request::VideoLane::Mlx => 0,
                            sceneworks_core::video_request::VideoLane::Candle => {
                                allowance.device_bytes
                            }
                        };
                        let mut output = windows.render(
                            generator,
                            &mut request,
                            context.as_ref(),
                            native_workspace_bytes,
                            window_plan,
                            &host_probe_runtime,
                            &mut on_progress,
                            (&tx, stall_policy.basis != "operator_override"),
                        )?;
                        output.memory_decision =
                            context
                                .as_ref()
                                .map(|context| super::VideoMemoryDecisionStamp {
                                    strategy: context.selection.strategy,
                                    backend: if cfg!(target_os = "macos") {
                                        "mlx"
                                    } else {
                                        "candle"
                                    },
                                    predicted_peak_bytes: context.predicted_peak_bytes,
                                    minimum_bytes: None,
                                    minimum_basis: None,
                                });
                        return Ok(VideoLaneOutput::Windows(Box::new(output)));
                    }
                    run_prepared_video_generation_with_receipts(
                        generator,
                        &mut request,
                        context.as_ref(),
                        plan.as_ref()
                            .map(|reservation| (&reservation.plan, &admission_spec)),
                        &mut on_progress,
                        receipt_scope,
                        continuity_bytes,
                    )
                    .map(|decoded| VideoLaneOutput::Clip(Box::new(decoded)))
                };
                let mut result = match &plural_fit {
                    Some(fit) => fit.with_execution(generate),
                    None => generate(),
                };
                if let (Ok(ref mut output), Some(ref min)) = (&mut result, &resolved_minimum) {
                    let decision = output.memory_decision_mut();
                    match decision {
                        Some(stamp) => {
                            stamp.minimum_bytes = Some(min.minimum_bytes);
                            stamp.minimum_basis = Some(min.basis);
                        }
                        None => {
                            *decision = Some(super::VideoMemoryDecisionStamp {
                                strategy: gen_core::MemoryStrategy::Resident,
                                backend: if cfg!(target_os = "macos") {
                                    "mlx"
                                } else {
                                    "candle"
                                },
                                predicted_peak_bytes: min.minimum_bytes,
                                minimum_bytes: Some(min.minimum_bytes),
                                minimum_basis: Some(min.basis),
                            });
                        }
                    }
                }
                let mut primary_checkpoint_facts = None;
                let mut low_checkpoint_facts = None;
                let mut same_codec_experts = false;
                if result.is_ok() {
                    // Read this generator's receipts after lazy component loads and the actual
                    // forward. Keep each physical source binding; one primary getter cannot
                    // describe a normalized multi-shard checkpoint or its inherited components.
                    if let Some(primary_codec) =
                        sceneworks_core::jobs_store::imported_entry_source_codec(
                            &admission_manifest_entry,
                        )
                    {
                        let source_facts = match &comfyui_receipts {
                            Some(receipts) => receipts.scope.try_snapshots().map_err(|error| {
                                crate::classify_engine_error(
                                    "ComfyUI Wan checkpoint receipt validation failed",
                                    error,
                                )
                            })?,
                            None => generator.checkpoint_weight_facts_by_source(),
                        };
                        let low_entry = comfyui_receipts
                            .as_ref()
                            .and_then(|_| comfyui_wan_low_expert_entry(&admission_manifest_entry));
                        same_codec_experts = low_entry
                            .as_ref()
                            .and_then(sceneworks_core::jobs_store::imported_entry_source_codec)
                            == Some(primary_codec);
                        let receipts: Vec<_> = source_facts
                            .into_iter()
                            .filter_map(|facts| {
                                let (entry, primary, same_codec_low) = match &comfyui_receipts {
                                    Some(receipts) => {
                                        let (high, entry) = receipts.expert_entry(
                                            facts.source_bindings(),
                                            &admission_manifest_entry,
                                            low_entry.as_ref().unwrap_or(&admission_manifest_entry),
                                        )?;
                                        (entry, high, !high && same_codec_experts)
                                    }
                                    None => (
                                        &admission_manifest_entry,
                                        h3_receipt.as_ref().is_some_and(|receipt| {
                                            receipt
                                                .binds_transformer_receipt(facts.source_bindings())
                                        }),
                                        false,
                                    ),
                                };
                                let codec =
                                    sceneworks_core::jobs_store::imported_entry_source_codec(
                                        entry,
                                    )?;
                                if !facts.source().declares(codec) {
                                    return None;
                                }
                                let sources: Vec<_> = facts
                                    .source_bindings()
                                    .iter()
                                    .map(|binding| binding.canonical_path().to_path_buf())
                                    .collect();
                                if sources.is_empty() {
                                    return None;
                                }
                                let single_source = match sources.as_slice() {
                                    [source] => Some(source.as_path()),
                                    _ => None,
                                };
                                let measured =
                                    crate::checkpoint_weight_facts_host::runtime_checkpoint_facts(
                                        entry,
                                        single_source,
                                        Some(facts),
                                    )?;
                                let log = serde_json::json!({
                                    "sourcePaths": sources,
                                    "checkpointWeightFacts": measured,
                                });
                                if primary {
                                    primary_checkpoint_facts = Some(measured);
                                } else if same_codec_low {
                                    low_checkpoint_facts = Some(measured);
                                }
                                Some(log)
                            })
                            .collect();
                        tracing::info!(event = "checkpoint_weight_materialization",
                            jobId = %receipt_job_id, provider = engine_id,
                            receipts = %serde_json::Value::Array(receipts),
                            "Completed video request source-bound weight materialization");
                    }
                }
                #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
                if engine_id == "minimax_h3" {
                    // Scope cleanup has already run, including cancellation and failed forwards.
                    if let Some(error) = proof_observation_error.into_inner() {
                        super::minimax_h3::record_cuda_proof_pool(&receipt_job_id, "after")?;
                        return Err(error);
                    }
                    let observation =
                        super::minimax_h3::record_cuda_proof_pool(&receipt_job_id, "after");
                    if result.is_ok() {
                        observation?;
                    } else if let Err(error) = observation {
                        tracing::error!(%error, "H3 proof-pool observation failed after generation error");
                    }
                }
                // The phase record has one codec. Include both Wan experts when the verified
                // primary codec describes both, and leave it unmeasured if either is missing.
                result.map(|decoded| {
                    let facts = match (primary_checkpoint_facts, low_checkpoint_facts) {
                        (Some(primary), Some(low)) => vec![primary, low],
                        (Some(primary), None) if !same_codec_experts => vec![primary],
                        _ => Vec::new(),
                    };
                    (decoded, facts)
                })
            };
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            let result = match comfyui_load {
                Some((experts, snapshot, receipts)) => {
                    debug_assert!(cold_load_admission.is_none());
                    crate::generator_cache::with_uncached_generator(
                        move || {
                            receipts.scope.with_prepared(|| {
                                crate::inference_runtime::cuda::converters::wan::wan14b::load_from_comfyui_experts_with_offload(
                                    experts.high_file,
                                    experts.low_file,
                                    experts.te_file,
                                    experts.vae_file,
                                    snapshot,
                                    experts.i2v,
                                    OffloadPolicy::Sequential,
                                )
                            })
                            .map_err(|error| {
                                crate::classify_engine_error("video load failed", error)
                            })
                        },
                        // The uncached in-place route uses sequential offload and
                        // has no request-scoped planner seam, so the loaded policy is synthesized
                        // here and the proposal is inert (the run closure declines it regardless).
                        move |generator, cache_state, load_policy, external, provider| {
                            run(
                                generator,
                                cache_state,
                                crate::generator_cache::ExecutionPolicy {
                                    offload_policy: load_policy,
                                    load_shape: gen_core::LoadShape::EagerMaterialization,
                                    load_shape_declaration_result:
                                        gen_core::LoadShapeDeclarationResult::NotEvaluated,
                                },
                                crate::execution_planner::WarmPolicyProposal::inert(engine_id),
                                external,
                                provider,
                            )
                        },
                    )
                    .await
                }
                None => match cold_load_admission {
                    Some(admission) => {
                        crate::generator_cache::with_cached_generator_for_request_using_cold_admission(
                            engine_id,
                            spec,
                            "video load failed",
                            cold_load_cancel,
                            admission,
                            load_generator,
                            run,
                        )
                        .await
                    }
                    None => {
                        crate::generator_cache::with_cached_generator_for_request_using(
                            engine_id,
                            (spec, prepared_h3_context),
                            "video load failed",
                            load_generator,
                            run,
                        )
                        .await
                    }
                },
            };
            #[cfg(target_os = "macos")]
            let result = {
                let _ = comfyui_load;
                let mut load =
                    crate::generator_cache::GeneratorRequestLoad::from((spec, prepared_h3_context));
                load.scail2_fit = cold_fit;
                crate::generator_cache::with_cached_generator_for_request_using(
                    engine_id,
                    load,
                    "video load failed",
                    load_generator,
                    run,
                )
                .await
            };
            let (decoded, facts) = result?;
            let causal_policy = Some(gen_core::CausalCodecStatePolicy::Stateless);
            gen_core::emit_terminal_chunk(
                &mut *chunk_collector_for_task
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner()),
                decoded,
                causal_policy,
            )
            .map_err(|error| match error {
                gen_core::Error::Canceled => WorkerError::Canceled(CANCEL_MESSAGE.to_owned()),
                other => {
                    WorkerError::Engine(format!("video terminal chunk emission failed: {other}"))
                }
            })?;
            *measured_facts_for_task
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()) = facts;
            Ok(())
        })
    };

    // Bind the blocking generation task to the shared StreamSupervisor-backed event consumer
    // (`SW-7062` / `LANE-4` / `PIPE-16`), guaranteeing producer cancellation + bounded join on
    // every exit path while preserving the dynamic load-vs-step stall watchdog and video metrics.
    struct VideoStreamSink<'a> {
        window_run: bool,
        api: &'a ApiClient,
        job: &'a JobSnapshot,
        backend: &'a str,
        cancel: CancelFlag,
        video_settings: &'a VideoSettingsSnapshot,
        manifest_entry: &'a JsonObject,
        chunk_collector:
            std::sync::Arc<std::sync::Mutex<gen_core::TerminalChunkCollector<VideoLaneOutput>>>,
        measured_facts: std::sync::Arc<
            std::sync::Mutex<
                Vec<sceneworks_core::checkpoint_weight_facts::CheckpointWeightFactsV1>,
            >,
        >,
        asset_writes: Vec<Value>,
    }

    impl crate::generation_lane::OutputSink for VideoStreamSink<'_> {
        fn on_progress(
            &mut self,
            update: crate::generation_lane::ProgressUpdate,
        ) -> crate::generation_lane::BoxFuture<'_, WorkerResult<()>> {
            Box::pin(async move {
                if self.window_run {
                    return Ok(());
                }
                update_job(
                    self.api,
                    &self.job.id,
                    video_progress(
                        update.status,
                        update.stage,
                        update.progress,
                        &update.message,
                        None,
                        self.backend,
                    ),
                )
                .await?;
                Ok(())
            })
        }

        fn stage_output(
            &mut self,
            input: crate::generation_lane::StagedOutputInput,
        ) -> crate::generation_lane::BoxFuture<
            '_,
            WorkerResult<crate::generation_lane::StagedOutputArtifact>,
        > {
            Box::pin(async move {
                match input {
                    crate::generation_lane::StagedOutputInput::PrewrittenAsset {
                        index,
                        fact,
                        output,
                    } => {
                        let fact_val = Value::Object(fact);
                        self.asset_writes.push(fact_val.clone());
                        Ok(crate::generation_lane::StagedOutputArtifact {
                            index,
                            fact: fact_val,
                            output,
                        })
                    }
                    crate::generation_lane::StagedOutputInput::ImagePixels { .. } => {
                        Err(WorkerError::InvalidPayload(
                            "video stream sink does not stage raw image pixels".to_owned(),
                        ))
                    }
                }
            })
        }

        fn on_cancel_detected(&mut self) -> crate::generation_lane::BoxFuture<'_, ()> {
            Box::pin(async move {
                begin_video_cancel(self.api, &self.job.id, &self.cancel, self.backend).await;
            })
        }

        fn on_canceled(
            &mut self,
            message: &str,
        ) -> crate::generation_lane::BoxFuture<'_, WorkerResult<()>> {
            let message = message.to_owned();
            Box::pin(async move {
                crate::progress::update_job_terminal_with_redelivery(
                    self.api,
                    &self.job.id,
                    video_progress(
                        JobStatus::Canceled,
                        ProgressStage::Canceled,
                        1.0,
                        &message,
                        None,
                        self.backend,
                    ),
                )
                .await?;
                Ok(())
            })
        }

        fn on_stream_completed(
            &mut self,
            effective_steps: Option<u32>,
            _measured_checkpoint_facts: Option<
                &sceneworks_core::checkpoint_weight_facts::CheckpointWeightFactsV1,
            >,
            phase_metrics: Option<(Option<u64>, Option<u64>, Option<u64>)>,
        ) -> crate::generation_lane::BoxFuture<'_, ()> {
            Box::pin(async move {
                let mut timing = GenerationMetrics::default();
                if let Some((load_ms, sample_ms, decode_ms)) = phase_metrics {
                    timing.load_ms = load_ms;
                    timing.sample_ms = sample_ms;
                    timing.decode_ms = decode_ms;
                }
                let model = self
                    .job
                    .payload
                    .get("model")
                    .and_then(|value| value.as_str())
                    .map(str::to_owned);
                let mut metrics =
                    build_video_metrics(timing, self.video_settings, model, effective_steps);
                let measured_facts = self
                    .measured_facts
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .clone();
                crate::checkpoint_weight_facts_host::record_checkpoint_metrics(
                    &mut metrics,
                    self.manifest_entry,
                    &measured_facts,
                );
                {
                    let collector_guard = self
                        .chunk_collector
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner());
                    if let Some(chunk) = collector_guard.chunk() {
                        if let VideoLaneOutput::Clip(clip) = &chunk.payload {
                            record_video_veda_metrics(&mut metrics, clip.veda_execution.as_ref());
                        }
                    }
                }
                crate::job_metrics::post_generation_metrics(self.api, &self.job.id, &metrics).await;
            })
        }

        fn asset_writes(&self) -> &[Value] {
            self.asset_writes.as_slice()
        }
    }

    let watchdog = crate::generation_lane::WatchdogPolicy::for_settings(settings)
        .with_load_and_step_stall_timeout(
            video_stall_window(stall_policy, false),
            video_stall_window(stall_policy, true),
        )
        .with_stall_grace(VIDEO_STALL_GRACE);
    let consumer_config = crate::generation_lane::consumer::StreamConsumerConfig::for_video(
        watchdog,
        CANCEL_MESSAGE,
        Some(crate::generation_lane::consumer::StallWatchdogMeta {
            job_id: job.id.clone(),
            engine_id: log_engine_id.to_owned(),
            exit_on_abandon: Some(70),
        }),
    );
    let mut control = crate::stream_supervision::ApiStreamControl::new(api, settings, &job.id);
    let mut sink = VideoStreamSink {
        window_run,
        api,
        job,
        backend,
        cancel: cancel.clone(),
        video_settings: &video_settings,
        manifest_entry: &manifest_entry,
        chunk_collector: chunk_collector.clone(),
        measured_facts: measured_facts_slot,
        asset_writes: Vec::new(),
    };
    match crate::generation_lane::consumer::consume_stream_events(
        consumer_config,
        rx,
        cancel,
        blocking,
        &mut control,
        &mut sink,
        crate::mlx_worker_recovery::global(),
    )
    .await?
    {
        crate::generation_lane::consumer::StreamConsumeOutcome::Canceled { message, .. } => {
            Err(WorkerError::Canceled(message))
        }
        crate::generation_lane::consumer::StreamConsumeOutcome::Completed(_) => {
            drop(sink);
            let collector = std::sync::Arc::try_unwrap(chunk_collector)
                .map_err(|_| {
                    WorkerError::Engine(
                        "video terminal chunk collector still referenced after producer join"
                            .to_owned(),
                    )
                })?
                .into_inner()
                .unwrap_or_else(|poison| poison.into_inner());
            collector.into_output().map_err(|error| {
                WorkerError::Engine(format!("video terminal chunk missing: {error}"))
            })
        }
    }
}

/// Query a generator's optional sparse-attention workspace bound for the effective video geometry
/// without cloning `request.conditioning` (which can carry full decoded multi-clip video frames).
#[cfg(native_lane)]
pub(super) fn query_video_workspace_bound(
    generator: &dyn Generator,
    request: &mut GenerationRequest,
    width: u32,
    height: u32,
    frames: u32,
) -> WorkerResult<Option<gen_core_h3::veda::workspace::WorkspaceBound>> {
    let saved = (request.width, request.height, request.frames, request.count);
    request.width = width;
    request.height = height;
    request.frames = Some(frames);
    request.count = 1;
    let result = generator.request_workspace_bound(request);
    (request.width, request.height, request.frames, request.count) = saved;
    result
        .map_err(|e| crate::provider_error(e, |e| WorkerError::InvalidPayload(e.to_string())))
        .map(|bound| bound.and_then(gen_core::RequestWorkspaceBound::into_sparse_attention))
}

/// The job's typed `advanced.nag` binding as the engine config, `Some` only while active (SW-7523).
///
/// Read through the resolved [`VideoOptions`](sceneworks_core::video_request::VideoOptions)
/// binding (never the raw payload), so a malformed config is a typed payload refusal here too,
/// never a silently dropped field. An inactive config (`phi` 0 or `alpha` 0) is the exact bypass
/// and maps to `None`, keeping the request byte-identical to one that never carried NAG.
#[cfg(native_lane)]
pub(super) fn video_request_nag(
    options: &sceneworks_core::video_request::VideoOptions,
) -> WorkerResult<Option<gen_core::NagConfig>> {
    options.active_nag().map_err(WorkerError::InvalidPayload)
}

/// A NAG policy refusal from the engine (`Capabilities::resolve_nag`) as a typed payload refusal:
/// the route does not declare NAG, or the request keeps CFG/PAG on beside it. Fatal provider
/// states keep their own classification.
#[cfg(native_lane)]
fn video_nag_refusal(engine_id: &str, error: gen_core::Error) -> WorkerError {
    match error {
        error @ (gen_core::Error::Unsupported(_) | gen_core::Error::Msg(_)) => {
            WorkerError::InvalidPayload(format!("{engine_id}: advanced.nag refused: {error}"))
        }
        other => crate::classify_engine_error("video NAG request rejected", other),
    }
}

/// The job's checkpoint-variant selections (SW-7523), read once from the typed option binding:
/// each registered selecting option ([`sceneworks_core::options::nag::CHECKPOINT_VARIANT_FIELDS`])
/// the request sets, by option name. Owned so it can travel into the blocking load task.
#[cfg(native_lane)]
pub(super) fn video_checkpoint_variant_choices(
    options: &sceneworks_core::video_request::VideoOptions,
) -> BTreeMap<&'static str, String> {
    sceneworks_core::options::nag::CHECKPOINT_VARIANT_FIELDS
        .iter()
        .filter_map(|field| Some((*field, options.checkpoint_variant(field)?)))
        .collect()
}

/// Refuse an active NAG request on a video route whose registered provider declares no NAG
/// capability (or rejects this request's guidance), before any weight load (SW-7523). Reads the
/// weights-free registered descriptor, the same declaration the loaded provider validates against;
/// an engine id with no registration defers to that provider-side check.
///
/// A route whose capability export declares checkpoint variants (`checkpoint_variants`) loads the
/// variant the request selects (`choices`, else the declared default), and the provider loaded with
/// it serves that variant's capability, not the route-level one: a selected variant that declares
/// no NAG refuses here, naming the selecting option, before its weights are touched.
#[cfg(native_lane)]
pub(super) fn refuse_undeclared_video_nag(
    engine_id: &str,
    request: &GenerationRequest,
    choices: &BTreeMap<&'static str, String>,
) -> WorkerResult<()> {
    if request.active_nag().is_none() {
        return Ok(());
    }
    let Some(registration) = crate::inference_runtime::media()
        .generators()
        .find(|registration| (registration.descriptor)().id == engine_id)
    else {
        return Ok(());
    };
    let descriptor = (registration.descriptor)();
    if let Some(declared) = sceneworks_core::sga_capabilities::route_checkpoint_variant_nag(
        descriptor.backend,
        engine_id,
    ) {
        let selected = declared.select(|field| choices.get(field).cloned());
        if selected.nag.is_none() {
            let option = selected.field.map_or_else(
                || format!("checkpoint variant ({})", declared.axis),
                |field| format!("advanced.{field}"),
            );
            return Err(WorkerError::InvalidPayload(format!(
                "{engine_id}: advanced.nag refused: {} with {option} {:?}; the selected checkpoint \
                 variant declares no NAG capability",
                sceneworks_core::options::nag::NagPolicyError::Unsupported,
                selected.value
            )));
        }
    }
    descriptor
        .capabilities
        .resolve_nag(request)
        .map(|_| ())
        .map_err(|error| video_nag_refusal(engine_id, error))
}

/// The NAG bytes the loaded provider says an active request adds above its NAG-off peak
/// (`Generator::request_nag_workspace_bytes`, SW-7523), priced at the effective admission geometry
/// exactly like [`query_video_workspace_bound`]. `0` without active NAG or when the provider's own
/// estimate already carries it (`Some(0)`); a provider refusal is a typed payload refusal.
#[cfg(native_lane)]
pub(super) fn query_video_nag_workspace_bytes(
    generator: &dyn Generator,
    request: &mut GenerationRequest,
    width: u32,
    height: u32,
    frames: u32,
) -> WorkerResult<u64> {
    if request.active_nag().is_none() {
        return Ok(0);
    }
    let saved = (request.width, request.height, request.frames, request.count);
    request.width = width;
    request.height = height;
    request.frames = Some(frames);
    request.count = 1;
    let result = generator.request_nag_workspace_bytes(request);
    (request.width, request.height, request.frames, request.count) = saved;
    result
        .map(|bytes| bytes.unwrap_or(0))
        .map_err(|error| video_nag_refusal(generator.descriptor().id, error))
}
