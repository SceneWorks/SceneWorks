#[allow(unused_imports)]
use super::prelude::*;
#[cfg(native_lane)]
use super::vace::{
    load_source_video_frames, replacement_mode_from, replacement_status_value,
    resolve_character_reference_receipts, rgb_image_to_engine, CharacterReferenceReceipt,
    FRAME_PAD_COLOR,
};
#[cfg(target_os = "macos")]
use super::wan::generate_video;
#[cfg(native_lane)]
use super::wan::VideoGenInput;

// ---------------------------------------------------------------------------
// Real MLX LTX-2.3 generation (macOS, via mlx-gen-ltx, sc-3035): T2V/I2V with
// SYNCHRONIZED AUDIO (the 2-stage distilled A/V pipeline; CFG forced 1.0). One
// engine model `ltx_2_3` serves both `ltx_2_3` + `ltx_2_3_eros` (the checkpoint dir
// selects quant via split_model.json). The Gemma-3 text encoder is resolved by the
// engine ($LTX_GEMMA_DIR / the HF cache). Audio rides the sc-3033 WAV→AAC mux path.
// ---------------------------------------------------------------------------

/// Adapter id recorded on a real MLX LTX asset.
#[cfg(target_os = "macos")]
pub(super) const LTX_ADAPTER: &str = "mlx_ltx";

/// LTX-2.5 has two independently packed transformer components under the
/// single SceneWorks rehost.  The selector is part of the request contract, not
/// a display-only model label: absent requests retain the shipped distilled
/// default and every explicit value is fail-closed.
#[cfg(native_lane)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ltx25TransformerVariant {
    Distilled,
    Dev,
}

#[cfg(native_lane)]
impl Ltx25TransformerVariant {
    pub(super) const fn component_dir(self) -> &'static str {
        match self {
            Self::Distilled => "distilled",
            Self::Dev => "dev",
        }
    }
}

#[cfg(native_lane)]
pub(super) fn ltx25_transformer_variant(
    request: &VideoRequest,
) -> WorkerResult<Ltx25TransformerVariant> {
    match request
        .options()
        .transformer_variant
        .as_ref()
        .map(|v| v.value.as_str())
    {
        None => Ok(Ltx25TransformerVariant::Distilled),
        Some("distilled") => Ok(Ltx25TransformerVariant::Distilled),
        Some("dev") => Ok(Ltx25TransformerVariant::Dev),
        Some(value) => Err(WorkerError::InvalidPayload(format!(
            "unsupported LTX-2.5 transformerVariant {value:?}; choose \"distilled\" or \"dev\""
        ))),
    }
}

/// The explicit fitted-memory pipeline axes both video lanes stamp onto their `VideoGenInput`.
///
/// Admission's curve lookup requires BOTH axes to be `Some` — `curve_evidence_covers_request` and
/// `fitted_or_floor_phase_peaks` bail out on either `None` — while `VideoGenInput::default()`
/// leaves both `None`. A lane that lets them fall out of its struct literal's `..default()` tail
/// therefore declares "no pipeline shape", can never match measured curve evidence, and silently
/// degrades admission to the weights floor. That is exactly what the candle arm did for `ltx_2_5`
/// while the MLX arm derived them, so the derivation lives HERE, once: two lanes deriving the same
/// axes separately is what let one of them forget.
///
/// Keyed on the SceneWorks model id rather than a lane-specific engine id, since the two lanes name
/// the same checkpoints differently (`ltx_2_5` vs `ltx_2_5_distilled`). A non-LTX model carries no
/// LTX-2.5 axes and stays `None` — the candle arm shares one `VideoGenInput` literal with Wan,
/// Mochi and SVD. LTX-2.3 has no transformer-variant axis at all and is recorded as the distilled
/// shape, which is what the MLX arm has always done.
#[cfg(native_lane)]
pub(super) fn ltx_memory_axes(
    request: &VideoRequest,
    use_diffusion_decoder: bool,
) -> WorkerResult<(
    Option<sceneworks_core::memory_calibration::Ltx25TransformerVariant>,
    Option<sceneworks_core::memory_calibration::Ltx25Decoder>,
)> {
    if !matches!(
        request.model.as_str(),
        "ltx_2_3" | "ltx_2_3_eros" | "ltx_2_5"
    ) {
        return Ok((None, None));
    }
    let variant = if request.model == "ltx_2_5" {
        match ltx25_transformer_variant(request)? {
            Ltx25TransformerVariant::Dev => {
                sceneworks_core::memory_calibration::Ltx25TransformerVariant::Dev
            }
            Ltx25TransformerVariant::Distilled => {
                sceneworks_core::memory_calibration::Ltx25TransformerVariant::Distilled
            }
        }
    } else {
        sceneworks_core::memory_calibration::Ltx25TransformerVariant::Distilled
    };
    let decoder = if use_diffusion_decoder {
        sceneworks_core::memory_calibration::Ltx25Decoder::DiffVae
    } else {
        sceneworks_core::memory_calibration::Ltx25Decoder::Conv
    };
    Ok((Some(variant), Some(decoder)))
}

/// Provider-bound LTX-2.5 controls after model scoping, type validation, and explicit-duration
/// precedence. The planning frame count is conservative when the duration head owns the real count
/// so admission never sizes the request below the user's selected maximum.
#[cfg(native_lane)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Ltx25GenerationOptions {
    pub(super) planning_frames: u32,
    pub(super) auto_duration: Option<gen_core::duration_head::AutoDurationRange>,
    pub(super) temporal_upsample_rounds: Option<u32>,
    pub(super) use_diffusion_decoder: bool,
}

#[cfg(native_lane)]
pub(super) fn ltx25_generation_options(
    request: &VideoRequest,
) -> WorkerResult<Ltx25GenerationOptions> {
    // Every LTX-2.5-only `advanced` key. `transformerVariant` belongs here for the same reason as
    // its siblings: `ltx25_transformer_variant` is only ever consulted for `ltx_2_5`, so without
    // this entry a non-2.5 request carrying it selected nothing and was silently ignored while the
    // adjacent 2.5-only knobs failed closed.
    if request.model != "ltx_2_5" {
        let options = request.options();
        if options.vae_decoder.is_some()
            || options.auto_duration.is_some()
            || options.auto_duration_min_seconds.is_some()
            || options.auto_duration_max_seconds.is_some()
            || options.temporal_upsample_rounds.is_some()
            || options.transformer_variant.is_some()
        {
            return Err(WorkerError::InvalidPayload(format!(
                "LTX-2.5 transformer-variant, decoder, auto-duration, and temporal-upsample \
                 controls are not supported by {}",
                request.model
            )));
        }
        return Ok(Ltx25GenerationOptions {
            planning_frames: ltx_frame_count(request.raw_frame_count()),
            auto_duration: None,
            temporal_upsample_rounds: None,
            use_diffusion_decoder: false,
        });
    }

    if request.options().guidance_scale.is_some() {
        return Err(WorkerError::InvalidPayload(
            "LTX-2.5 does not accept advanced.guidanceScale; distilled guidance is baked in and \
             the dev checkpoint uses its fixed native video/audio guider parameters"
                .to_owned(),
        ));
    }

    let decoder = request
        .options()
        .ltx25_vae_decoder()
        .map_err(WorkerError::InvalidPayload)?;
    let temporal_upsample_rounds = request
        .options()
        .temporal_upsample_rounds()
        .map_err(WorkerError::InvalidPayload)?;

    // The API removes these keys when an explicit duration is present. This duplicate precedence
    // is intentional: replayed jobs and any future non-HTTP producer must reach the same contract.
    let auto_range = if request.duration_was_explicit {
        None
    } else {
        request
            .options()
            .auto_duration_range()
            .map_err(WorkerError::InvalidPayload)?
    };
    if let Some(range) = auto_range {
        if range.min_seconds < 1.0 || range.max_seconds > 30.0 {
            return Err(WorkerError::InvalidPayload(
                "advanced auto-duration min/max seconds must stay between 1 and 30".to_owned(),
            ));
        }
        if let Some(message) = sceneworks_core::video_request::duration_limit_error(
            &request.model,
            range.min_seconds,
            &request.model_manifest_entry,
        )
        .or_else(|| {
            sceneworks_core::video_request::duration_limit_error(
                &request.model,
                range.max_seconds,
                &request.model_manifest_entry,
            )
        }) {
            return Err(WorkerError::InvalidPayload(format!(
                "Auto-duration range is outside the model's supported duration window. {message}"
            )));
        }
    }
    let auto_duration = auto_range
        .map(|range| {
            gen_core::duration_head::AutoDurationRange::new(range.min_seconds, range.max_seconds)
        })
        .transpose()
        .map_err(|error| {
            crate::provider_error(error, |error| {
                WorkerError::InvalidPayload(error.to_string())
            })
        })?;
    let planning_frames = auto_range.map_or_else(
        || ltx_frame_count(request.raw_frame_count()),
        |range| {
            // Round the maximum UP and then align UP to the next 8k+1 rung. This value is for
            // admission only; gen-core resolves and snaps the predictor's actual value itself.
            let raw = (range.max_seconds * request.fps as f32).ceil().max(1.0) as u32;
            let remainder = raw.saturating_sub(1) % 8;
            if remainder == 0 {
                raw
            } else {
                raw.saturating_add(8 - remainder)
            }
        },
    );
    Ok(Ltx25GenerationOptions {
        planning_frames,
        auto_duration,
        temporal_upsample_rounds: (temporal_upsample_rounds > 0)
            .then_some(temporal_upsample_rounds),
        use_diffusion_decoder: decoder
            == sceneworks_core::video_request::LTX25_VAE_DECODER_DIFFUSION,
    })
}

/// SceneWorks LTX model id → mlx-gen registry id (one engine model serves both), or
/// `None` if not an LTX family id.
#[cfg(target_os = "macos")]
pub(super) fn ltx_engine_id(model: &str) -> Option<&'static str> {
    match model {
        "ltx_2_3" | "ltx_2_3_eros" => Some("ltx_2_3"),
        "ltx_2_5" => Some("ltx_2_5"),
        _ => None,
    }
}

/// Whether the linked LTX engine can serve this request now (resolvable weights).
#[cfg(target_os = "macos")]
pub(super) fn ltx_available(request: &VideoRequest, settings: &Settings) -> bool {
    ltx_engine_id(&request.model).is_some() && resolve_ltx_model_dir(settings, request).is_ok()
}

/// The turnkey SceneWorks LTX-2.3 MLX bundle (sc-5608, epic 5594; replaces the third-party
/// `notapalindrome/ltx23-mlx-av-q4` + `mlx-community/gemma-3-12b-it-bf16` mirrors). One repo with
/// the LTX `q4/` (default) + `q8/` (opt-in) checkpoint subdirs — each the full audio+I2V component
/// set — plus the bundled `gemma/` text encoder the engine reads via `$LTX_GEMMA_DIR`.
///
/// Pinned revision for the fixed [`LTX_BUNDLE_REPO`] (sc-9879, F-077 follow-up; bumped in sc-13870
/// and sc-18853 for dense `bf16/`). Re-exported from `sceneworks_core::text_encoder_selection` so
/// API and worker share one owner.
#[cfg(native_lane)]
pub(super) use sceneworks_core::text_encoder_selection::{
    bundled_ltx_gemma_dir, LTX_BUNDLE_REPO, LTX_BUNDLE_REVISION,
};
/// The LTX-2.5 rehost contains shared Gemma-4/enhancer components plus nested
/// `distilled/{q4,q8,bf16}` and `dev/{q4,q8,bf16}` packed transformer roots.
/// A publishing revision and measured byte receipts are deliberately owned by
/// SC-18780; this source contract does not manufacture either fact.
#[cfg(native_lane)]
pub(super) const LTX25_BUNDLE_REPO: &str = "SceneWorks/ltx-2.5-mlx";
/// Immutable revision of the finalized public LTX-2.5 bundle. The installer, MLX resolver and
/// Candle resolver all bind this same snapshot so a mutable `refs/main` or a larger cached sibling
/// can never replace the published artifact at runtime.
#[cfg(native_lane)]
pub(super) const LTX25_BUNDLE_REVISION: &str = "081658ce6886cacba20817ce0359bbefef706ff2";

/// The only older LTX bundle snapshot whose contents are allowed to complement the current pin.
/// [`LTX_BUNDLE_REVISION`] is a proven strict superset of this direct parent: its only additions are
/// the ten `bf16/` files. Keeping the parent explicit prevents an unrelated cached revision from
/// bypassing the immutable product pin during the split-cache compatibility scan (sc-18853).
#[cfg(native_lane)]
pub(super) const LTX_BUNDLE_PRE_BF16_REVISION: &str = "254989c3ca7ee691187647f350b112c0c448789d";

/// Whether `dir` is a converted LTX snapshot **complete for the current engine** — it must
/// carry the audio `vocoder` + I2V `vae_encoder` + single `upsampler`/`vae_decoder` the
/// engine `load()` reads. Older conversions (`spatial_/temporal_upscaler_*`, no vocoder)
/// fail this, so a stale local dir is skipped in favour of the turnkey snapshot.
#[cfg(native_lane)]
pub(super) fn ltx_dir_is_complete(dir: &Path) -> bool {
    [
        "connector.safetensors",
        "transformer.safetensors",
        "upsampler.safetensors",
        "vae_decoder.safetensors",
        "vae_encoder.safetensors",
        "audio_vae.safetensors",
        "vocoder.safetensors",
    ]
    .iter()
    .all(|file| dir.join(file).is_file())
}

/// Files the ordinary LTX-2.5 split provider can reach from one selected tier. The 2.5 converter
/// deliberately does not emit the legacy `upsampler.safetensors`/`quantize_config.json` markers
/// used by 2.3, so sharing [`ltx_dir_is_complete`] would reject every published 2.5 tier.
#[cfg(native_lane)]
pub(super) const LTX25_TIER_REQUIRED_FILES: &[&str] = &[
    "split_model.json",
    "transformer.safetensors",
    "connector.safetensors",
    "text_encoder.safetensors",
    "vae_decoder.safetensors",
    "vae_encoder.safetensors",
    "diffusion_vae_encoder.safetensors",
    "vae_diffusion_decoder.safetensors",
    "audio_vae.safetensors",
    "vocoder.safetensors",
    "spatial_upsampler.safetensors",
    "temporal_upsampler.safetensors",
    "duration_head.safetensors",
];

#[cfg(native_lane)]
pub(super) fn ltx25_dir_is_complete(dir: &Path) -> bool {
    LTX25_TIER_REQUIRED_FILES
        .iter()
        .all(|file| dir.join(file).is_file())
}

/// Whether `dir` is a complete Gemma-3 text-encoder snapshot the LTX engine can load: parseable,
/// non-empty config and tokenizer JSON, plus a structurally valid single safetensors file or every
/// structurally valid, safely-relative shard mapped by a non-empty index. The API readiness gate uses
/// this same core predicate, so it cannot admit a snapshot the worker rejects. Used so runtime option
/// discovery and eros provisioning never accept filename-only placeholders, path escapes, or
/// half-downloaded snapshots.
#[cfg(native_lane)]
pub(super) fn ltx_gemma_dir_is_complete(dir: &Path) -> bool {
    sceneworks_core::safetensors::gemma_text_encoder_dir_is_complete(dir)
}

/// Whether the request opts into the higher-quality Q8 LTX checkpoint (`advanced.mlxQuantize: 8`,
/// accepted as int or string). The default is Q4 (sc-5608).
#[cfg(target_os = "macos")]
pub(super) fn ltx_wants_q8(request: &VideoRequest) -> bool {
    request
        .resolved_quant_bits()
        .map(|bits| bits >= 8)
        .unwrap_or(false)
}

/// Whether the request opts into the dense **bf16** LTX checkpoint (`advanced.mlxQuantize <= 0`,
/// int or string) — the ~47 GB power-user tier (sc-8513, epic 8506). Never the default: absent ⇒ Q4,
/// so the big bf16 bundle is a deliberate opt-in (mirrors [`resolve_mlx_dense_quant`]'s `<= 0` rule).
#[cfg(target_os = "macos")]
pub(super) fn ltx_wants_bf16(request: &VideoRequest) -> bool {
    request
        .resolved_quant_bits()
        .map(|bits| bits <= 0)
        .unwrap_or(false)
}

/// The SceneWorks LTX bundle tier search order for a request — preferred tier first, then the
/// always-smaller fallback tiers so a bundle missing the preferred subdir still loads (sc-8513):
/// `mlxQuantize <= 0` ⇒ `bf16`, `>= 8` ⇒ `q8`, and — with an explicit `1..=4` OR NO explicit
/// `mlxQuantize` — the **`q4`** default (q4-first). bf16 stays OUT of the default order, so a default
/// job never loads the huge dense tier by accident.
///
/// The video lane keeps the pre-sc-10726 q4-first default (sc-10859), NOT epic 10721's app-wide Q8 —
/// see [`wan_tier_order`] for the rationale (no MLX video Q8 lever ⇒ a silent Q8 only risks a
/// video-runtime OOM). The no-explicit-pick and explicit-`q4` cases now share one q4-first arm.
#[cfg(target_os = "macos")]
pub(super) fn ltx_bundle_tier_order(request: &VideoRequest) -> &'static [&'static str] {
    if ltx_wants_bf16(request) {
        &["bf16", "q8", "q4"]
    } else if ltx_wants_q8(request) {
        &["q8", "q4"]
    } else {
        // No explicit pick OR an explicit `1..=4` ⇒ q4-first (sc-10859 video carve-out).
        &["q4", "q8"]
    }
}

/// Pick the engine-complete `bf16/`/`q8/`/`q4/` checkpoint subdir of a SceneWorks LTX bundle `root`,
/// trying `order` (preferred tier first, sc-5608/sc-8513). Returns the first **complete**
/// ([`ltx_dir_is_complete`]) subdir — so a partially-downloaded bundle falls through rather than
/// half-loading — or `None`.
#[cfg(target_os = "macos")]
pub(super) fn ltx_bundle_subdir(root: &Path, order: &[&str]) -> Option<PathBuf> {
    order
        .iter()
        .map(|sub| root.join(sub))
        .find(|dir| ltx_dir_is_complete(dir))
}

/// Search the two proven-compatible Hugging Face bundle revisions while keeping tier preference
/// dominant (sc-18853). An existing install can retain q4/q8 in the old snapshot and place bf16 in
/// the bumped one; selecting only one snapshot would silently downgrade a bf16 request to q8.
///
/// Do not enumerate arbitrary sibling snapshots here. A cache can contain manually downloaded or
/// future revisions; letting one of those satisfy a preferred tier would bypass the immutable
/// [`LTX_BUNDLE_REVISION`] pin. The only admitted fallback is its direct parent, whose old paths were
/// verified byte-identical before this hotfix. The current pin wins a same-tier tie.
#[cfg(target_os = "macos")]
pub(super) fn ltx_bundle_subdir_across_revisions(
    selected: &Path,
    order: &[&str],
) -> Option<PathBuf> {
    let Some(snapshots) = selected
        .parent()
        .filter(|parent| parent.file_name().and_then(|name| name.to_str()) == Some("snapshots"))
    else {
        return ltx_bundle_subdir(selected, order);
    };
    let roots = [
        snapshots.join(LTX_BUNDLE_REVISION),
        snapshots.join(LTX_BUNDLE_PRE_BF16_REVISION),
    ];
    order.iter().find_map(|sub| {
        roots
            .iter()
            .find_map(|root| ltx_bundle_subdir(root, &[sub]))
    })
}

/// Resolve the converted LTX MLX snapshot dir. A portable job uses the guard's verified private
/// manifest locator and bound tier exclusively. Ordinary jobs retain env override (`SCENEWORKS_MLX_LTX_DIR` /
/// `…_EROS_DIR`) → `<data>/models/mlx/<candidate>` → (base only) the turnkey SceneWorks bundle
/// [`LTX_BUNDLE_REPO`], descending into its `q4/`/`q8/` subdir. Only a dir **complete for the
/// current engine** ([`ltx_dir_is_complete`]) counts, so a stale local conversion is skipped. For
/// the base model the Q4 checkpoint is the default (`mlxQuantize: 8` prefers the Q8 one); the engine
/// reads the actual bits from `split_model.json`, so this only picks *which* dir to load.
#[cfg(target_os = "macos")]
pub(super) fn resolve_ltx_model_dir(
    settings: &Settings,
    request: &VideoRequest,
) -> WorkerResult<PathBuf> {
    resolve_ltx_model_dir_with_tier(settings, request, false)
}

#[cfg(target_os = "macos")]
fn resolve_ltx_model_dir_with_tier(
    settings: &Settings,
    request: &VideoRequest,
    native_take: bool,
) -> WorkerResult<PathBuf> {
    let exact_quant = native_take
        .then(|| native_ltx23_requested_quant(request))
        .transpose()?;
    let compatible_ltx_dir = |dir: &Path| {
        ltx_dir_is_complete(dir)
            && exact_quant.is_none_or(|quant| {
                let spec = LoadSpec::new(WeightsSource::Dir(dir.to_path_buf()));
                crate::mlx_fit_gate::resolved_video_numeric_tier("ltx_2_3", &spec)
                    .is_ok_and(|tier| tier.quant == quant)
            })
    };
    if portable_ltx_sources_bound(request) {
        let root = request
            .model_manifest_entry
            .get("paths")
            .and_then(Value::as_object)
            .and_then(|paths| paths.get("model"))
            .and_then(Value::as_str)
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| {
                WorkerError::InvalidPayload("portable LTX primary has no verified path".to_owned())
            })?;
        let dir = if request.model == "ltx_2_5" {
            let tier = request
                .portable_aux
                .bound_tier()
                .filter(|tier| matches!(*tier, "q4" | "q8" | "bf16"))
                .ok_or_else(|| {
                    WorkerError::InvalidPayload(
                        "portable LTX-2.5 primary has no verified tier".to_owned(),
                    )
                })?;
            root.join(ltx25_transformer_variant(request)?.component_dir())
                .join(tier)
        } else {
            root
        };
        let complete = if request.model == "ltx_2_5" {
            ltx25_dir_is_complete(&dir)
        } else {
            compatible_ltx_dir(&dir)
        };
        return complete.then_some(dir).ok_or_else(|| {
            WorkerError::InvalidPayload(
                "portable LTX primary is incomplete at its verified path".to_owned(),
            )
        });
    }
    if request.model == "ltx_2_5" {
        let variant = ltx25_transformer_variant(request)?;
        let tier = ltx_bundle_tier_order(request)
            .first()
            .expect("LTX tier order is non-empty");
        let root = crate::model_jobs::huggingface_pinned_snapshot_dir(
            &settings.data_dir,
            LTX25_BUNDLE_REPO,
            LTX25_BUNDLE_REVISION,
        )
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "LTX-2.5 bundle revision {LTX25_BUNDLE_REVISION} not found; install \
                     {LTX25_BUNDLE_REPO} with {} / {tier} first",
                variant.component_dir(),
            ))
        })?;
        let dir = root.join(variant.component_dir()).join(tier);
        return ltx25_dir_is_complete(&dir).then_some(dir).ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "LTX-2.5 {} packed {tier} component is incomplete in {}; reinstall that exact variant",
                variant.component_dir(),
                root.display()
            ))
        });
    }
    let eros = request.model == "ltx_2_3_eros";
    let env = if eros {
        "SCENEWORKS_MLX_LTX_EROS_DIR"
    } else {
        "SCENEWORKS_MLX_LTX_DIR"
    };
    if let Ok(override_dir) = std::env::var(env) {
        let path = PathBuf::from(override_dir.trim());
        if compatible_ltx_dir(&path) {
            return Ok(path);
        }
    }
    let wants_bf16 = ltx_wants_bf16(request);
    let wants_q8 = ltx_wants_q8(request);
    let candidates: &[&str] = if eros {
        &["ltx_2_3_eros"]
    } else if wants_bf16 {
        // No local bf16 conversion id exists (install-time convert only emits Q4/Q8), so don't let a
        // local quantized dir shadow the dense turnkey tier — fall straight through to the bundle's
        // bf16/ subdir below.
        &[]
    } else if wants_q8 {
        &["ltx_2_3_base_q8", "ltx_2_3_base_q4", "ltx_2_3"]
    } else {
        &["ltx_2_3_base_q4", "ltx_2_3_base_q8", "ltx_2_3"]
    };
    for id in candidates {
        let dir = settings.data_dir.join("models").join("mlx").join(id);
        if compatible_ltx_dir(&dir) {
            return Ok(dir);
        }
    }
    // Turnkey SceneWorks bundle for the base model (sc-5608): one repo with `bf16/` + `q8/` + `q4/`
    // LTX subdirs (+ a bundled `gemma/` the engine reads via $LTX_GEMMA_DIR). Pick the preferred tier
    // subdir; the engine reads the actual bits from split_model.json, so this only selects which to
    // load.
    if !eros {
        if let Some(root) = huggingface_snapshot_dir(&settings.data_dir, LTX_BUNDLE_REPO) {
            let tiers = ltx_bundle_tier_order(request);
            let tiers = if exact_quant.is_some() {
                &tiers[..1]
            } else {
                tiers
            };
            if let Some(dir) = ltx_bundle_subdir_across_revisions(&root, tiers)
                .filter(|dir| compatible_ltx_dir(dir))
            {
                return Ok(dir);
            }
        }
    }
    if native_take {
        return Err(WorkerError::InvalidPayload(format!(
            "{}: no complete installed LTX-2.3 checkpoint matches the requested tier; install or repair it in Model Manager.",
            request.model,
        )));
    }
    Err(WorkerError::InvalidPayload(format!(
        "{}: no complete converted LTX MLX weights found under {} (expected one of {candidates:?} \
         with the audio vocoder + i2v vae_encoder; or the turnkey {LTX_BUNDLE_REPO} q4/ or q8/ \
         subdir; or set ${env})",
        request.model,
        settings.data_dir.join("models").join("mlx").display(),
    )))
}

#[cfg(target_os = "macos")]
fn portable_ltx_sources_bound(request: &VideoRequest) -> bool {
    request.portable_aux.frozen_sources()
}

/// The required Gemma encoder must come from the verified portable publisher snapshot.
/// Both base and Eros routes bind that co-requisite, including when their primary is converted.
#[cfg(target_os = "macos")]
pub(super) fn portable_ltx_gemma_dir() -> WorkerResult<PathBuf> {
    let (_, snapshot) =
        sceneworks_core::model_artifacts::local_preference::unique_portable_snapshot(
            LTX_BUNDLE_REPO,
        )
        .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?
        .ok_or_else(|| {
            WorkerError::InvalidPayload("portable LTX Gemma has no verified source".to_owned())
        })?;
    let gemma = snapshot.join("gemma");
    ltx_gemma_dir_is_complete(&gemma)
        .then_some(gemma)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(
                "portable LTX Gemma is incomplete at its verified path".to_owned(),
            )
        })
}

/// The operator `$LTX_GEMMA_DIR` override as an existence-checked gemma snapshot path (pure over the
/// raw env value so it is unit-testable without mutating the process-global env). As of sc-13664 the MLX
/// LTX provider no longer reads this env itself — `LoadSpec::text_encoder` is the ONLY (now required) TE
/// source — so the worker must resolve the override HERE and thread it onto the spec, rather than
/// returning `None` and deferring to the deleted `$LTX_GEMMA_DIR` / HF-cache fallback. A set-but-incomplete
/// override yields `None` so a good bundled / cache gemma still wins (a bad override never shadows it).
#[cfg(native_lane)]
pub(super) fn ltx_gemma_override_path(raw: Option<std::ffi::OsString>) -> Option<PathBuf> {
    let dir = PathBuf::from(raw?);
    ltx_gemma_dir_is_complete(&dir).then_some(dir)
}

/// [`ltx_gemma_override_path`] applied to the live `$LTX_GEMMA_DIR`.
#[cfg(native_lane)]
pub(crate) fn ltx_gemma_env_override() -> Option<PathBuf> {
    ltx_gemma_override_path(std::env::var_os("LTX_GEMMA_DIR"))
}

/// Resolve the Gemma-3 text encoder bundled beside the resolved LTX dir (sc-5608), returning it so the
/// caller can thread it onto `LoadSpec::text_encoder` (sc-8827) — a fresh install is self-contained (no
/// separate `mlx-community/gemma` download) without mutating the process-global `$LTX_GEMMA_DIR` at job
/// time on the multithreaded runtime (the old `set_var` seam was unsound, F-025). Resolution order: an
/// operator `$LTX_GEMMA_DIR` override (existence-checked, [`ltx_gemma_env_override`]) — threaded onto the
/// spec because the MLX provider dropped its own env read (sc-13664; the spec override already wins,
/// sc-8827) — then the bundled `<parent>/gemma` sibling ([`bundled_ltx_gemma_dir`]). `None` only when
/// neither resolves (a legacy local conversion with no co-located gemma), where the load now surfaces the
/// provider's required-`LoadSpec::text_encoder` error rather than a silent HF-cache scan.
///
/// `pub(crate)` so the LoRA trainer path reuses it (sc-9989): training resolves the TE identically to
/// inference, so a self-contained install trains without a separate `mlx-community/gemma` download.
#[cfg(native_lane)]
pub(crate) fn resolve_bundled_ltx_gemma_dir(model_dir: &Path) -> Option<PathBuf> {
    ltx_gemma_env_override().or_else(|| bundled_ltx_gemma_dir(model_dir))
}

pub use sceneworks_core::text_encoder_selection::ltx_catalog_gemma_dir;

/// The local and portable training paths share the same encoder lookup. Existing plans can still
/// use their original bundled sibling, while a Candle twin has its encoder in a separate repo.
#[cfg(native_lane)]
pub(crate) fn resolve_ltx_training_gemma_dir(
    model_dir: &Path,
    data_dir: Option<&Path>,
) -> Option<PathBuf> {
    resolve_bundled_ltx_gemma_dir(model_dir).or_else(|| data_dir.and_then(ltx_catalog_gemma_dir))
}

/// Resolve the Gemma-3 text encoder for an **eros** generation. Unlike the base model — whose turnkey
/// bundle ships `gemma/` beside its checkpoint ([`resolve_bundled_ltx_gemma_dir`]) — the eros install
/// is a bare local conversion under `models/mlx/ltx_2_3_eros/` with no bundled TE, so gemma is
/// provisioned separately ([`ensure_ltx_gemma_present`]) and resolved here: a `models/mlx/gemma`
/// sibling of the checkpoint (the `<parent>/gemma` convention [`bundled_ltx_gemma_dir`] already uses)
/// first, then the fetched [`LTX_BUNDLE_REPO`] snapshot's `gemma/`. Resolution order: an operator
/// `$LTX_GEMMA_DIR` override (existence-checked, [`ltx_gemma_env_override`]) — threaded onto the spec
/// because the MLX provider dropped its own env read (sc-13664) — then the complete `<parent>/gemma`
/// sibling, then the bundle snapshot's `gemma/` **and its sibling revisions'** (sc-18809: the same
/// cross-revision predicate [`ensure_ltx_bundle_gemma_present`] probes with, so the probe can never be
/// more permissive than this resolver). `None` only when nothing complete is on disk (the provider
/// then surfaces its required-`LoadSpec::text_encoder` error) — a partial dir never wins.
#[cfg(target_os = "macos")]
pub(super) fn resolve_ltx_eros_gemma_dir(settings: &Settings, model_dir: &Path) -> Option<PathBuf> {
    if let Some(env_dir) = ltx_gemma_env_override() {
        // Operator override rides the spec so it survives the sc-13664 provider env-read deletion.
        return Some(env_dir);
    }
    if let Some(sibling) = bundled_ltx_gemma_dir(model_dir) {
        if ltx_gemma_dir_is_complete(&sibling) {
            return Some(sibling);
        }
    }
    // The SAME sibling-revision scan [`ensure_ltx_bundle_gemma_present`] probes with: it takes a tier
    // dir and reads its parent snapshot, so `root.join("gemma")` asks it about `root` itself, then the
    // siblings. A single-snapshot check here would be STRICTLY NARROWER than that probe — on a
    // split-revision install the probe would report gemma present, skip the fetch, and this resolver
    // would then return `None`, dead-ending the job on the provider's required-`LoadSpec::text_encoder`
    // error (sc-18809). Probe and resolver share one predicate.
    bundled_ltx_gemma_dir(
        &huggingface_snapshot_dir(&settings.data_dir, LTX_BUNDLE_REPO)?.join("gemma"),
    )
}

#[cfg(all(test, target_os = "macos"))]
pub use sceneworks_core::text_encoder_selection::ltx_text_encoder_options;
#[cfg(target_os = "macos")]
pub use sceneworks_core::text_encoder_selection::{
    resolve_ltx_uncensored_enhancer_dir, AMORAL_TEXT_ENCODER_ID, DEFAULT_TEXT_ENCODER_ID,
};
pub use sceneworks_core::text_encoder_selection::{
    text_encoder_options_for_adapter, TextEncoderOption,
};

#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LtxTextEncoderSelection {
    Default,
    Amoral,
}

#[cfg(target_os = "macos")]
pub(super) fn selected_ltx_text_encoder(
    options: &sceneworks_core::video_request::VideoOptions,
) -> WorkerResult<LtxTextEncoderSelection> {
    let legacy = options
        .use_uncensored_enhancer
        .as_ref()
        .filter(|value| {
            matches!(
                value.origin,
                sceneworks_core::resolved_options::Origin::Authored { .. }
            )
        })
        .map(|value| value.value);
    let selected = match options
        .text_encoder_model
        .as_ref()
        .map(|v| v.value.as_str())
    {
        None => {
            return Ok(if legacy == Some(true) {
                LtxTextEncoderSelection::Amoral
            } else {
                LtxTextEncoderSelection::Default
            });
        }
        Some(id) if id == DEFAULT_TEXT_ENCODER_ID => LtxTextEncoderSelection::Default,
        Some(id) if id == AMORAL_TEXT_ENCODER_ID => LtxTextEncoderSelection::Amoral,
        Some(id) => Err(WorkerError::InvalidPayload(format!(
            "unsupported LTX text encoder {id:?}; choose {DEFAULT_TEXT_ENCODER_ID:?} or an \
             installed option returned by GET /api/v1/models"
        )))?,
    };
    if legacy.is_some_and(|legacy| legacy != (selected == LtxTextEncoderSelection::Amoral)) {
        return Err(WorkerError::InvalidPayload(format!(
            "advanced.textEncoderModel conflicts with advanced.useUncensoredEnhancer={}",
            legacy.unwrap_or_default()
        )));
    }
    Ok(selected)
}

#[cfg(target_os = "macos")]
pub(super) fn resolve_selected_ltx_text_encoder(
    options: &sceneworks_core::video_request::VideoOptions,
    staged_alternate: Option<PathBuf>,
) -> WorkerResult<(bool, Option<PathBuf>)> {
    let selection = selected_ltx_text_encoder(options)?;
    let use_alternate = selection == LtxTextEncoderSelection::Amoral;
    if use_alternate && !options.enhance_prompt.as_ref().is_some_and(|v| v.value) {
        return Err(WorkerError::InvalidPayload(format!(
            "text encoder {AMORAL_TEXT_ENCODER_ID:?} is selected but prompt enhancement is off; \
             enable advanced.enhancePrompt or choose the default encoder"
        )));
    }
    let dir = if use_alternate {
        Some(staged_alternate.ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "text encoder {AMORAL_TEXT_ENCODER_ID:?} is selected but its complete weights are \
                 not staged; set $LTX_UNCENSORED_GEMMA_DIR to a complete snapshot or pre-stage \
                 TheCluster/amoral-gemma-3-12B-v2-mlx-4bit in the worker's Hugging Face cache"
            ))
        })?)
    } else {
        None
    };
    Ok((use_alternate, dir))
}

/// Resolve the prompt-enhancer choice for one concrete LTX generation model. LTX-2.5 has a
/// self-contained Gemma-4 generation encoder and exactly one separately staged stock enhancer; it
/// must never inherit LTX-2.3's optional amoral Gemma-3 selection through the shared adapter id.
#[cfg(target_os = "macos")]
pub(super) fn resolve_ltx_text_encoder_for_model(
    model: &str,
    options: &sceneworks_core::video_request::VideoOptions,
    staged_alternate: Option<PathBuf>,
) -> WorkerResult<(bool, Option<PathBuf>)> {
    if model == "ltx_2_5" {
        if selected_ltx_text_encoder(options)? != LtxTextEncoderSelection::Default {
            return Err(WorkerError::InvalidPayload(
                "LTX-2.5 does not support alternate textEncoderModel or uncensored enhancer selections; use its tier-local Gemma-4 encoder and stock prompt enhancer"
                    .to_owned(),
            ));
        }
        return Ok((false, None));
    }
    resolve_selected_ltx_text_encoder(options, staged_alternate)
}

/// On-demand fetch of the bundle's `q8/` subdir (sc-5679). The macOS default download is lean
/// (`q4/` + `gemma/`); when a job opts into Q8 ([`ltx_wants_q8`]) and the bundle's `q8/` isn't already
/// complete, pull just `q8/*` from [`LTX_BUNDLE_REPO`] into the HF cache so [`resolve_ltx_model_dir`]
/// can load it. Base model only (eros has its own single-dir conversion). No-op when Q8 isn't
/// requested, the bundle snapshot isn't downloaded yet (resolve surfaces the clear "download the
/// bundle" error), or `q8/` is already present. Fails loud on a real download error — fast, before
/// any compute; a `q8/` tier that isn't published yet stays absent so resolve falls back to Q4.
/// Mirrors the eros [`ensure_ltx_upscaler_cached`] on-demand fetch.
///
/// The presence probe must be the SAME cross-revision scan [`resolve_ltx_model_dir`] loads through
/// (sc-18809). Probing only the selected snapshot on a split-revision install is permanently false —
/// the pre-bump `254989c3…` snapshot wins `resolve_huggingface_snapshot_dir`'s most-files fallback and
/// never gains the tier — so every job would re-enter `ensure_hf_files_cached` for weights already on
/// disk. That transfers no bytes, but it still does a `HuggingFaceSnapshot::resolve` plus a HEAD per
/// file, which turns a fully-provisioned tier into a HARD FAILURE offline or during a hub outage.
#[cfg(target_os = "macos")]
pub(super) async fn ensure_ltx_q8_present(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
) -> WorkerResult<()> {
    if request.model != "ltx_2_3" || !ltx_wants_q8(request) {
        return Ok(());
    }
    let Some(root) = huggingface_snapshot_dir(&settings.data_dir, LTX_BUNDLE_REPO) else {
        return Ok(());
    };
    if ltx_bundle_subdir_across_revisions(&root, &["q8"]).is_some() {
        return Ok(());
    }
    let files = vec!["q8/*".to_owned()];
    crate::model_jobs::ensure_hf_files_cached(
        api,
        settings,
        job,
        LTX_BUNDLE_REPO,
        LTX_BUNDLE_REVISION,
        &files,
    )
    .await
    .map(|_| ())
}

/// Fetch the SceneWorks LTX bundle's dense `bf16/` subdir on demand (sc-8513, epic 8506). The macOS
/// default download is lean (`q4/` + `gemma/`); a bf16 job ([`ltx_wants_bf16`]) pulls the ~47 GB
/// `bf16/*` from the FIXED [`LTX_BUNDLE_REVISION`] the first time it is requested. No-op for eros, for
/// non-bf16 jobs, or when `bf16/` is already complete. Mirrors [`ensure_ltx_q8_present`], including its
/// cross-revision presence probe — and bf16 is the tier that MAKES installs split-revision, since
/// `bf16/` only exists at the bumped pin, so a single-snapshot probe here would be wrong on exactly the
/// machines this story creates.
#[cfg(target_os = "macos")]
pub(super) async fn ensure_ltx_bf16_present(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
) -> WorkerResult<()> {
    if request.model != "ltx_2_3" || !ltx_wants_bf16(request) {
        return Ok(());
    }
    let Some(root) = huggingface_snapshot_dir(&settings.data_dir, LTX_BUNDLE_REPO) else {
        return Ok(());
    };
    if ltx_bundle_subdir_across_revisions(&root, &["bf16"]).is_some() {
        return Ok(());
    }
    let files = vec!["bf16/*".to_owned()];
    crate::model_jobs::ensure_hf_files_cached(
        api,
        settings,
        job,
        LTX_BUNDLE_REPO,
        LTX_BUNDLE_REVISION,
        &files,
    )
    .await
    .map(|_| ())
}

/// Ensure the Gemma-3 text encoder an **eros** generation needs is on disk (the eros gate over
/// [`ensure_ltx_bundle_gemma_present`]). No-op for the base model, which bundles gemma with its
/// turnkey checkpoint. Called just before resolving the LTX text encoder so an eros job that was
/// installed before install-time provisioning existed still self-heals on first generation.
#[cfg(target_os = "macos")]
async fn ensure_ltx_gemma_present(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
) -> WorkerResult<()> {
    if request.model != "ltx_2_3_eros" {
        return Ok(());
    }
    ensure_ltx_bundle_gemma_present(api, settings, job, &request.portable_aux).await
}

/// Ensure the eros Gemma-3 text encoder is on disk, fetching the bundle's `gemma/` on demand. The
/// eros install produces a bare converted checkpoint under `models/mlx/ltx_2_3_eros/` with no bundled
/// TE (unlike the base turnkey bundle, which ships `gemma/` beside its `q4/`), so without this an
/// eros generation dead-ends on "gemma snapshot not found". Pulls just `gemma/*` (~24 GB) from the
/// FIXED [`LTX_BUNDLE_REVISION`] — the same SceneWorks re-host the base model uses, so no separate
/// `mlx-community/gemma-3-12b-it-bf16` download. No-op when an operator `$LTX_GEMMA_DIR` is set, when
/// a local `models/mlx/gemma` sibling is already complete, or when the bundle snapshot's `gemma/` is
/// already complete. `pub(crate)` so the eros convert job provisions gemma at install time
/// ([`crate::model_jobs::run_model_convert_job`]) — the generation path is the self-healing backstop.
/// Mirrors [`ensure_ltx_q8_present`].
#[cfg(target_os = "macos")]
pub(crate) async fn ensure_ltx_bundle_gemma_present(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    portable_aux: &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
) -> WorkerResult<()> {
    // A portable convert already admitted the exact pinned Gemma co-requisite
    // and installed its verified mini-HF overlay. Do not let the legacy
    // provisioning fallback fetch a different revision after that guard.
    if portable_aux.has_paths() {
        let source = huggingface_snapshot_dir(&settings.data_dir, LTX_BUNDLE_REPO)
            .map(|root| root.join("gemma"))
            .ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "portable LTX conversion lacks its verified pinned Gemma source".to_owned(),
                )
            })?;
        let files: Vec<PortableGemmaFile> = portable_aux
            .gemma_files()
            .ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "portable LTX conversion lacks its frozen Gemma ledger".to_owned(),
                )
            })?
            .iter()
            .map(|file| PortableGemmaFile {
                relative_path: file.relative_path.to_string_lossy().into_owned(),
                size_bytes: file.size_bytes,
                sha256: file.sha256.clone(),
            })
            .collect();
        let data_dir = settings.data_dir.clone();
        let task = crate::load_progress::spawn_blocking(move || {
            install_portable_gemma(&source, &data_dir, &files)
        });
        return crate::run_blocking_with_heartbeat_keeping_ok(
            api,
            settings,
            &job.id,
            None,
            "LTX Gemma installation canceled by user.",
            "portable LTX Gemma installation",
            None::<fn() -> std::future::Ready<WorkerResult<()>>>,
            task,
        )
        .await;
    }
    if std::env::var_os("LTX_GEMMA_DIR").is_some() {
        return Ok(());
    }
    // A complete `<data>/models/mlx/gemma` sibling already satisfies the eros resolver — nothing to
    // fetch (also short-circuits an operator who provisioned gemma there by hand).
    let local_sibling = settings.data_dir.join("models").join("mlx").join("gemma");
    if ltx_gemma_dir_is_complete(&local_sibling) {
        return Ok(());
    }
    if let Some(root) = huggingface_snapshot_dir(&settings.data_dir, LTX_BUNDLE_REPO) {
        // Probe with the SAME sibling-revision scan the eros resolver loads through
        // ([`bundled_ltx_gemma_dir`], sc-14377) — it takes a tier dir and reads its parent snapshot,
        // so `root.join("gemma")` asks it about `root` itself, then the siblings. Probing only
        // `root/gemma` would re-fetch a co-requisite the resolver can already see in a sibling
        // revision, which needs the hub for weights that are on disk (sc-18809, same class as the
        // q8/bf16 probes above).
        if bundled_ltx_gemma_dir(&root.join("gemma")).is_some() {
            return Ok(());
        }
    }
    let files = vec!["gemma/*".to_owned()];
    crate::model_jobs::ensure_hf_files_cached(
        api,
        settings,
        job,
        LTX_BUNDLE_REPO,
        LTX_BUNDLE_REVISION,
        &files,
    )
    .await
    .map(|_| ())
}

#[cfg(target_os = "macos")]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PortableGemmaFile {
    relative_path: String,
    size_bytes: u64,
    sha256: String,
}

/// Publish a copy of the frozen Gemma closure outside the evictable portable attempt cache.
#[cfg(target_os = "macos")]
fn install_portable_gemma(
    source: &Path,
    data_dir: &Path,
    files: &[PortableGemmaFile],
) -> WorkerResult<()> {
    /// With `store`, an unchanged file already verified on this host is not read again.
    fn verify_file(
        store: Option<&sceneworks_core::verified_source_cache::VerifiedSourceCache>,
        path: &Path,
        expected: &PortableGemmaFile,
    ) -> WorkerResult<()> {
        use sha2::{Digest, Sha256};
        use std::io::Read;
        let metadata = std::fs::symlink_metadata(path).map_err(|error| {
            WorkerError::Engine(format!(
                "frozen Gemma file {} unavailable: {error}",
                path.display()
            ))
        })?;
        if !metadata.is_file() || metadata.len() != expected.size_bytes {
            return Err(WorkerError::Engine(format!(
                "frozen Gemma file {} has different bytes",
                path.display()
            )));
        }
        if let Some(store) = store {
            let real = std::fs::canonicalize(path)
                .map_err(|error| WorkerError::Engine(error.to_string()))?;
            store
                .verify(&real, &expected.sha256, &|| Ok(()))
                .map_err(|error| {
                    WorkerError::Engine(if error.kind() == std::io::ErrorKind::InvalidData {
                        format!("frozen Gemma file {} has different bytes", path.display())
                    } else {
                        error.to_string()
                    })
                })?;
            return Ok(());
        }
        let mut input =
            std::fs::File::open(path).map_err(|error| WorkerError::Engine(error.to_string()))?;
        let mut hasher = Sha256::new();
        let mut buffer = [0u8; 1024 * 1024];
        loop {
            let count = input
                .read(&mut buffer)
                .map_err(|error| WorkerError::Engine(error.to_string()))?;
            if count == 0 {
                break;
            }
            hasher.update(&buffer[..count]);
        }
        if format!("sha256:{:x}", hasher.finalize()) != expected.sha256 {
            return Err(WorkerError::Engine(format!(
                "frozen Gemma file {} has different bytes",
                path.display()
            )));
        }
        Ok(())
    }

    fn plain_member(root: &Path, relative: &Path) -> WorkerResult<PathBuf> {
        let mut directory = root.to_path_buf();
        let mut ancestors = vec![directory.clone()];
        if let Some(parent) = relative.parent() {
            for component in parent.components() {
                directory.push(component.as_os_str());
                ancestors.push(directory.clone());
            }
        }
        for component in ancestors {
            // The staged source and published sibling must not escape through directory links.
            if std::fs::symlink_metadata(&component)
                .is_ok_and(|metadata| metadata.file_type().is_symlink())
            {
                return Err(WorkerError::Engine(format!(
                    "Gemma directory {} is a symlink",
                    component.display()
                )));
            }
        }
        Ok(root.join(relative))
    }

    if files.is_empty() {
        return Err(WorkerError::InvalidPayload(
            "portable Gemma ledger is empty".to_owned(),
        ));
    }
    let mut seen = std::collections::HashSet::new();
    let mut members = Vec::with_capacity(files.len());
    for file in files {
        let relative = file.relative_path.strip_prefix("gemma/").ok_or_else(|| {
            WorkerError::InvalidPayload(
                "portable Gemma ledger contains a non-Gemma file".to_owned(),
            )
        })?;
        let path = Path::new(relative);
        if relative.is_empty()
            || !path
                .components()
                .all(|component| matches!(component, std::path::Component::Normal(_)))
            || file.sha256.strip_prefix("sha256:").is_none_or(|digest| {
                digest.len() != 64
                    || !digest
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            })
            || !seen.insert(relative.to_owned())
        {
            return Err(WorkerError::InvalidPayload(
                "portable Gemma ledger contains an unsafe member".to_owned(),
            ));
        }
        members.push((path.to_path_buf(), file));
    }
    let store = sceneworks_core::verified_source_cache::VerifiedSourceCache::for_data_dir(data_dir);
    let parent = data_dir.join("models").join("mlx");
    std::fs::create_dir_all(&parent).map_err(|error| WorkerError::Engine(error.to_string()))?;
    let _lock =
        sceneworks_core::file_lock::FileLock::open_exclusive(&parent.join(".gemma.portable.lock"))
            .map_err(|error| {
                WorkerError::Engine(format!("Gemma installation lock failed: {error}"))
            })?;
    let target = parent.join("gemma");
    if target.exists() {
        if !ltx_gemma_dir_is_complete(&target) {
            return Err(WorkerError::Engine(
                "existing Gemma installation is incomplete".to_owned(),
            ));
        }
        let mut pending = vec![target.clone()];
        while let Some(directory) = pending.pop() {
            for entry in std::fs::read_dir(&directory)
                .map_err(|error| WorkerError::Engine(error.to_string()))?
            {
                let entry = entry.map_err(|error| WorkerError::Engine(error.to_string()))?;
                let kind = entry
                    .file_type()
                    .map_err(|error| WorkerError::Engine(error.to_string()))?;
                if kind.is_dir() {
                    pending.push(entry.path());
                } else if !kind.is_file()
                    || !seen.contains(
                        entry
                            .path()
                            .strip_prefix(&target)
                            .map_err(|error| WorkerError::Engine(error.to_string()))?
                            .to_str()
                            .ok_or_else(|| {
                                WorkerError::Engine("non-UTF-8 Gemma member".to_owned())
                            })?,
                    )
                {
                    return Err(WorkerError::Engine(
                        "existing Gemma installation differs from the frozen closure".to_owned(),
                    ));
                }
            }
        }
        for (relative, file) in &members {
            verify_file(Some(&store), &plain_member(&target, relative)?, file)?;
        }
        return Ok(());
    }
    let staging = tempfile::Builder::new()
        .prefix(".gemma-portable-")
        .tempdir_in(&parent)
        .map_err(|error| WorkerError::Engine(error.to_string()))?;
    for (relative, file) in &members {
        let input = plain_member(source, relative)?;
        // A pinned Gemma member is served in place from the hub snapshot, whose files are links
        // into the repository's `blobs/`: read the file the link names, then hold it to this
        // ledger as before (`verify_file` refuses anything that is not a regular file).
        let input = std::fs::canonicalize(&input).map_err(|error| {
            WorkerError::Engine(format!(
                "frozen Gemma file {} unavailable: {error}",
                input.display()
            ))
        })?;
        verify_file(Some(&store), &input, file)?;
        let output = staging.path().join(relative);
        if let Some(directory) = output.parent() {
            std::fs::create_dir_all(directory)
                .map_err(|error| WorkerError::Engine(error.to_string()))?;
        }
        std::fs::copy(&input, &output).map_err(|error| WorkerError::Engine(error.to_string()))?;
        // A fresh copy: hashed in full; it moves into place afterwards, so it is not recorded.
        verify_file(None, &output, file)?;
    }
    if !ltx_gemma_dir_is_complete(staging.path()) {
        return Err(WorkerError::Engine(
            "frozen Gemma ledger does not form a complete installation".to_owned(),
        ));
    }
    std::fs::rename(staging.path(), &target).map_err(|error| {
        WorkerError::Engine(format!("Gemma installation publish failed: {error}"))
    })?;
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
mod portable_gemma_tests {
    use super::*;
    use sha2::{Digest, Sha256};

    /// Codex review of PR #3379: a portable LTX conversion hands the Gemma installer the pinned
    /// member in place, in the hub's own layout (snapshot links into `blobs/`); it installs
    /// regular copies of the linked bytes, held to the frozen ledger.
    #[cfg(unix)]
    #[test]
    fn frozen_gemma_installs_from_the_hub_snapshot_in_place() {
        use sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile;

        let temp = tempfile::tempdir().unwrap();
        let repository = temp.path().join("hub/models--SceneWorks--ltx-2.3-mlx");
        let source = repository.join("snapshots/0123456789abcdef0123456789abcdef01234567/gemma");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::create_dir_all(repository.join("blobs")).unwrap();
        let mut weights = Vec::new();
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        weights.extend_from_slice(&(header.len() as u64).to_le_bytes());
        weights.extend_from_slice(header);
        weights.push(7);
        let sources = [
            ("config.json", br#"{"model_type":"gemma3"}"#.to_vec()),
            ("tokenizer.json", br#"{"model":{}}"#.to_vec()),
            ("model.safetensors", weights),
        ];
        for (name, bytes) in &sources {
            std::fs::write(repository.join("blobs").join(name), bytes).unwrap();
            std::os::unix::fs::symlink(format!("../../../blobs/{name}"), source.join(name))
                .unwrap();
        }
        let files: Vec<PortableGemmaFile> = serde_json::from_value(
            serde_json::to_value(
                sources
                    .iter()
                    .map(|(name, bytes)| PortableArtifactFile {
                        relative_path: format!("gemma/{name}").into(),
                        size_bytes: bytes.len() as u64,
                        sha256: format!("sha256:{:x}", Sha256::digest(bytes)),
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        )
        .unwrap();
        let data = temp.path().join("data");
        install_portable_gemma(&source, &data, &files).unwrap();
        let target = data.join("models/mlx/gemma");
        for (name, bytes) in &sources {
            let installed = target.join(name);
            assert!(std::fs::symlink_metadata(&installed).unwrap().is_file());
            assert_eq!(std::fs::read(installed).unwrap(), *bytes);
        }
        // A hub file that no longer matches its ledger is never installed.
        std::fs::remove_dir_all(&target).unwrap();
        std::fs::write(
            repository.join("blobs/config.json"),
            br#"{"model_type":"other"}"#,
        )
        .unwrap();
        assert!(install_portable_gemma(&source, &data, &files).is_err());
    }

    #[test]
    fn frozen_gemma_survives_source_removal_and_refuses_divergent_sibling() {
        use sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile;

        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("attempt/gemma");
        std::fs::create_dir_all(&source).unwrap();
        let mut weights = Vec::new();
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        weights.extend_from_slice(&(header.len() as u64).to_le_bytes());
        weights.extend_from_slice(header);
        weights.push(7);
        let sources = [
            ("config.json", br#"{"model_type":"gemma3"}"#.to_vec()),
            ("tokenizer.json", br#"{"model":{}}"#.to_vec()),
            ("model.safetensors", weights),
        ];
        let frozen: Vec<_> = sources
            .iter()
            .map(|(name, bytes)| {
                std::fs::write(source.join(name), bytes).unwrap();
                PortableArtifactFile {
                    relative_path: format!("gemma/{name}").into(),
                    size_bytes: bytes.len() as u64,
                    sha256: format!("sha256:{:x}", Sha256::digest(bytes)),
                }
            })
            .collect();
        let files: Vec<PortableGemmaFile> =
            serde_json::from_value(serde_json::to_value(frozen).unwrap()).unwrap();
        let data = temp.path().join("data");
        install_portable_gemma(&source, &data, &files).unwrap();
        std::fs::remove_dir_all(source.parent().unwrap()).unwrap();
        let target = data.join("models/mlx/gemma");
        assert!(ltx_gemma_dir_is_complete(&target));
        let converted = data.join("models/mlx/ltx_2_3_eros");
        std::fs::create_dir_all(&converted).unwrap();
        assert_eq!(bundled_ltx_gemma_dir(&converted), Some(target.clone()));
        for (name, bytes) in &sources {
            assert_eq!(std::fs::read(target.join(name)).unwrap(), *bytes);
        }
        // Settled installed members are read once per host, then reused while unchanged.
        for (name, _) in &sources {
            std::fs::OpenOptions::new()
                .write(true)
                .open(target.join(name))
                .unwrap()
                .set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(10))
                .unwrap();
        }
        let reads = || {
            sources
                .iter()
                .map(|(name, _)| {
                    sceneworks_core::verified_source_cache::read_counts::of(
                        &std::fs::canonicalize(target.join(name)).unwrap(),
                    )
                })
                .sum::<usize>()
        };
        let start = reads();
        install_portable_gemma(&source, &data, &files).unwrap();
        assert_eq!(reads(), start + sources.len());
        install_portable_gemma(&source, &data, &files).unwrap();
        assert_eq!(
            reads(),
            start + sources.len(),
            "an unchanged install is not read again"
        );
        std::fs::write(target.join("unexpected.bin"), b"other").unwrap();
        assert!(install_portable_gemma(&source, &data, &files).is_err());
        std::fs::remove_file(target.join("unexpected.bin")).unwrap();
        std::fs::write(target.join("config.json"), b"{} ").unwrap();
        assert!(install_portable_gemma(&source, &data, &files).is_err());
    }
}

/// LoRAs for an LTX generation: the manifest-declared auto distill LoRA (when present) followed by
/// the user LoRAs (sc-3035). A model that declares `mlx.autoDistillLora` (10Eros) is NOT
/// pre-distilled, so its distill LoRA must be injected at runtime with per-pass strengths or its
/// video degrades to noise — see [`resolve_ltx_distill_adapter`]. Every user LoRA applies at a
/// uniform per-pass strength (`pass_scales` left `None` → the engine uses `scale` on every distilled
/// stage). peft LoKr allowed (engine residual), LyCORIS rejected.
#[cfg(native_lane)]
pub(super) fn resolve_ltx_adapters(
    settings: &Settings,
    request: &VideoRequest,
) -> WorkerResult<PreparedVideoAdapters> {
    let mut specs = PreparedVideoAdapters::default();
    // The auto distill LoRA is the model's base recipe (per-pass 1.0/0.4); user LoRAs stack on top.
    if let Some((distill, pin)) = resolve_ltx_distill_adapter(settings, request)? {
        crate::adapter_resolution::retain_adapter_pin(&mut specs.pins, pin)?;
        specs.specs.push(distill);
    }
    specs.append(resolve_ltx_user_adapters(settings, request)?)?;
    Ok(specs)
}

/// Resolve user-selected LTX video LoRAs for both native providers. MLX and Candle consume the same
/// PEFT attention-projection files and strengths. This deliberately excludes the model-required
/// 10Eros distill recipe: MLX injects that two-pass recipe in [`resolve_ltx_adapters`], while Candle
/// does not route 10Eros after exact-head CUDA acceptance proved that the undistilled checkpoint
/// collapses to noise and its cond_safe adapter does not fit Candle's single-pass adapter surface
/// (sc-18902, run 31766800005).
#[cfg(native_lane)]
pub(super) fn resolve_ltx_user_adapters(
    settings: &Settings,
    request: &VideoRequest,
) -> WorkerResult<PreparedVideoAdapters> {
    if request.loras.len() > MAX_JOB_LORAS {
        return Err(WorkerError::InvalidPayload(format!(
            "Generation supports at most {MAX_JOB_LORAS} LoRAs per job."
        )));
    }
    let mut specs = PreparedVideoAdapters::default();
    for lora in &request.loras {
        let (file, kind) = specs.user(settings, lora, &request.model)?;
        if request.model == "ltx_2_3" {
            let pin = specs.pins.get(&file).expect("resolved adapter pin");
            if verify_ltx23_guide_attestation(lora.get("ltx23IcLoraAttested"), kind, pin)? {
                specs.ltx23_ic_loras.push(pin.clone());
            }
        }
        specs
            .specs
            .push(AdapterSpec::new(file, lora_scale(lora), kind));
    }
    Ok(specs)
}

#[cfg(native_lane)]
fn verify_ltx23_guide_attestation(
    proof: Option<&Value>,
    kind: gen_core::AdapterKind,
    pin: &gen_core::PinnedWeightsFile,
) -> WorkerResult<bool> {
    let Some(proof) = proof else {
        // Native validation can still authenticate its built-in stock IC-LoRA digests.
        return Ok(false);
    };
    let digest = pin.require_content_sha256_hex().map_err(|error| {
        crate::classify_engine_error("LTX-2.3 decoded guide adapter digest", error)
    })?;
    if kind != gen_core::AdapterKind::Lora || proof.as_str() != Some(digest.as_str()) {
        return Err(WorkerError::InvalidPayload(
            "The selected LTX-2.3 decoded guide adapter differs from the authenticated catalog file. Choose the installed IC-LoRA again.".into(),
        ));
    }
    Ok(true)
}

#[cfg(all(test, native_lane))]
#[test]
fn ltx23_guide_attestation_rejects_style_bytes_selected_under_the_same_catalog_id() {
    let dir = tempfile::tempdir().unwrap();
    let catalog_path = dir.path().join("guide.safetensors");
    let style_path = dir.path().join("style.safetensors");
    std::fs::write(&catalog_path, b"catalog guide weights").unwrap();
    std::fs::write(&style_path, b"ordinary style weight").unwrap();
    let guide = gen_core::PinnedWeightsFile::pin(&catalog_path).unwrap();
    let style = gen_core::PinnedWeightsFile::pin(&style_path).unwrap();
    assert_eq!(
        std::fs::metadata(catalog_path).unwrap().len(),
        std::fs::metadata(style_path).unwrap().len(),
    );
    let proof = json!(guide.require_content_sha256_hex().unwrap());
    assert!(
        verify_ltx23_guide_attestation(Some(&proof), gen_core::AdapterKind::Lora, &guide).unwrap()
    );
    assert!(
        verify_ltx23_guide_attestation(Some(&proof), gen_core::AdapterKind::Lora, &style).is_err()
    );
    assert!(verify_ltx23_guide_attestation(
        Some(&json!(true)),
        gen_core::AdapterKind::Lora,
        &guide
    )
    .is_err());
    assert!(!verify_ltx23_guide_attestation(None, gen_core::AdapterKind::Lora, &style).unwrap());
}

/// The auto-injected per-pass distill LoRA for an LTX model that declares `mlx.autoDistillLora`
/// (`ltx_2_3_eros` today), or `None` when the model declares none or the user opted out via
/// `advanced.useDistillLora = false`. 10Eros's base checkpoint is not pre-distilled, so without this
/// LoRA its MLX video collapses to noise a few frames in (the manifest documents that exact symptom).
///
/// The LoRA is the `coRequisite` `resources.distilledLora` (the cond_safe variant, sc-9696), so it
/// installs alongside the checkpoint and is resolved from the HF cache here. Strengths come from
/// `mlx.autoDistillLora` (`stage1Strength` full first pass / `stage2Strength` reduced spatial-upscale
/// pass — TenStrip's guidance for rank<=72 cond_safe LoRAs), and applied as
/// `pass_scales = [stage1, stage2]` (the engine's LTX per-pass feature, sc-2687). Declared-but-missing
/// fails with an actionable error rather than silently producing noise.
/// LTX-2.5 dev is deliberately stricter: its raw stage-one transformer requires the manifest's exact
/// `[0, 1]` stage contract and refuses request-level scale overrides.
///
/// Ported from the deleted Python `MlxVideoAdapter` (b821d74e): the injection was lost when video
/// generation moved to the Rust worker in the sc-3037 cutover, which is why 10Eros regressed to noise.
#[cfg(native_lane)]
pub(super) fn resolve_ltx_distill_adapter(
    settings: &Settings,
    request: &VideoRequest,
) -> WorkerResult<Option<(AdapterSpec, gen_core::PinnedWeightsFile)>> {
    // LTX-2.5's distilled checkpoint already contains the refinement.  Its dev
    // checkpoint, by contrast, needs the bundled adapter only for stage two;
    // never let an absent selector double-apply it to the default path.
    let ltx25_variant = (request.model == "ltx_2_5")
        .then(|| ltx25_transformer_variant(request))
        .transpose()?;
    if ltx25_variant == Some(Ltx25TransformerVariant::Distilled) {
        return Ok(None);
    }
    let Some(auto) = request
        .model_manifest_entry
        .get("autoDistillLora")
        .or_else(|| {
            request
                .model_manifest_entry
                .get("mlx")
                .and_then(Value::as_object)
                .and_then(|mlx| mlx.get("autoDistillLora"))
        })
        .and_then(Value::as_object)
    else {
        if ltx25_variant == Some(Ltx25TransformerVariant::Dev) {
            return Err(WorkerError::InvalidPayload(
                "LTX-2.5 dev requires mlx.autoDistillLora with pass scales [0, 1]; the built-in \
                 stage-two refinement contract is missing from the manifest."
                    .to_owned(),
            ));
        }
        return Ok(None);
    };
    // Opt-out knob (default on): the distill LoRA is a required runtime component for these models.
    let enabled = request
        .options()
        .use_distill_lora
        .as_ref()
        .map(|v| v.value)
        .unwrap_or(true);
    let ltx25_dev = ltx25_variant == Some(Ltx25TransformerVariant::Dev);
    // The knob is only rejected where honoring it would contradict required behavior — on LTX-2.5
    // dev, whose raw stage-one transformer has no built-in refinement and needs the bundled adapter
    // for stage two. (The 2.5 distilled variant returned above with no adapter in either case, so
    // `false` there already matches what actually happens and stays accepted.) Ignoring it silently
    // here was the same class of defect as an ignored `distillStage*Strength` override, which the
    // sibling check below rejects outright.
    if !enabled {
        if ltx25_dev {
            return Err(WorkerError::InvalidPayload(
                "The LTX-2.5 dev pipeline requires its bundled stage-two refinement adapter; \
                 advanced.useDistillLora cannot be false. Select the distilled transformer variant \
                 instead if you do not want a refinement pass."
                    .to_owned(),
            ));
        }
        return Ok(None);
    }
    let manifest_stage1 = auto
        .get("stage1Strength")
        .and_then(Value::as_f64)
        .unwrap_or(1.0) as f32;
    let manifest_stage2 = auto
        .get("stage2Strength")
        .and_then(Value::as_f64)
        .unwrap_or(0.4) as f32;
    let (stage1, stage2) = if ltx25_dev {
        let authored_strength = [
            request.options().distill_stage1_strength.as_ref(),
            request.options().distill_stage2_strength.as_ref(),
        ]
        .into_iter()
        .flatten()
        .any(|bound| {
            matches!(
                bound.origin,
                sceneworks_core::resolved_options::Origin::Authored { .. }
            )
        });
        if authored_strength {
            return Err(WorkerError::InvalidPayload(
                "LTX-2.5 dev fixes the bundled refinement adapter to pass scales [0, 1]; \
                 distillStage1Strength and distillStage2Strength cannot be overridden."
                    .to_owned(),
            ));
        }
        if manifest_stage1 != 0.0 || manifest_stage2 != 1.0 {
            return Err(WorkerError::InvalidPayload(format!(
                "LTX-2.5 dev requires mlx.autoDistillLora pass scales [0, 1], found \
                 [{manifest_stage1}, {manifest_stage2}]."
            )));
        }
        (manifest_stage1, manifest_stage2)
    } else {
        (
            request
                .options()
                .distill_stage1_strength
                .as_ref()
                .map(|v| v.value as f32)
                .unwrap_or(manifest_stage1),
            request
                .options()
                .distill_stage2_strength
                .as_ref()
                .map(|v| v.value as f32)
                .unwrap_or(manifest_stage2),
        )
    };
    // The distill LoRA repo/file live in `resources.distilledLora` (the recommended cond_safe variant).
    let (repo, file) = request
        .model_manifest_entry
        .get("resources")
        .and_then(Value::as_object)
        .and_then(|res| res.get("distilledLora"))
        .and_then(Value::as_object)
        .and_then(|d| {
            Some((
                d.get("repo").and_then(Value::as_str)?,
                d.get("file").and_then(Value::as_str)?,
            ))
        })
        .ok_or_else(|| {
            WorkerError::InvalidPayload(
                "This model declares mlx.autoDistillLora but resources.distilledLora is missing its \
                 repo/file, so the distill LoRA cannot be resolved."
                    .to_owned(),
            )
        })?;
    // The LoRA is a download co-requisite (sc-9696), so it is expected in the HF cache. Fail with an
    // actionable message if it is absent rather than silently degrading the output to noise.
    //
    // LTX-2.5's refinement LoRA ships inside the SAME `LTX25_BUNDLE_REPO` snapshot as the checkpoint
    // bundle, which every other resolver binds at the immutable `LTX25_BUNDLE_REVISION` (the MLX
    // `resolve_ltx_model_dir` and the candle snapshot arm both do). Resolving it through the
    // UNPINNED `huggingface_snapshot_dir` would let a mutable `refs/main` or a larger cached sibling
    // snapshot hand the transformer's stage-two pass a different adapter than the pinned bundle the
    // rest of the load came from. Non-2.5 models (10Eros) keep the unpinned co-requisite lookup:
    // their LoRA lives in its own repo with no bundle revision to agree with.
    let path = if request.model == "ltx_2_5" {
        crate::model_jobs::huggingface_pinned_snapshot_dir(
            &settings.data_dir,
            repo,
            LTX25_BUNDLE_REVISION,
        )
    } else {
        huggingface_snapshot_dir(&settings.data_dir, repo)
    }
    .map(|dir| dir.join(file))
    .filter(|candidate| candidate.is_file())
    .ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "The required distill LoRA for this model is not installed ({repo}/{file}). \
             Re-download the model to fetch its co-requisite distill LoRA."
        ))
    })?;
    let pin = crate::paths::pin_app_managed_model_file(settings, &path, "LTX distill adapter")?;
    let kind = crate::image_jobs::classify_prepared_adapter(&pin)?;
    let spec = AdapterSpec::new(pin.loader_path().to_path_buf(), stage1, kind)
        .with_pass_scales(vec![stage1, stage2]);
    Ok(Some((spec, pin)))
}

/// Optional I2V conditioning for LTX: a `source_asset_id` → a single `Reference` image
/// (image→video); absent → pure text→video. `first_last_frame` → two `Keyframe`s (sc-3055).
/// (Audio is produced either way.)
#[cfg(native_lane)]
pub(super) fn resolve_ltx_conditioning(
    settings: &Settings,
    request: &VideoRequest,
    project_path: &Path,
) -> WorkerResult<Vec<Conditioning>> {
    if request.mode == "first_last_frame" {
        return resolve_keyframe_conditioning(settings, request, project_path);
    }
    if request.mode != "image_to_video" {
        return if request.source_asset_id.is_some() {
            Err(WorkerError::InvalidPayload(format!(
                "{} does not accept sourceAssetId on the {} mode.",
                request.model, request.mode
            )))
        } else {
            Ok(Vec::new())
        };
    }
    match request.source_asset_id.as_deref() {
        Some(asset_id) => {
            let strength = ltx_i2v_conditioning_strength(request)?;
            let image = load_reference_image(
                &settings.data_dir,
                &request.project_id,
                asset_id,
                project_path,
            )?;
            // Pre-fit the starting image to the output W×H by the chosen crop/pad mode
            // (sc-6139) — without this the engine resizes it internally = stretch. Reuses
            // the image-edit lane's helper; a pre-fit-to-exact-dims reference is a no-op
            // for any further internal resize.
            let image = crate::image_jobs::fit_engine_image(
                image,
                request.width,
                request.height,
                &request.fit_mode,
            )?;
            Ok(vec![Conditioning::Reference {
                image,
                strength: Some(strength),
            }])
        }
        None => Err(WorkerError::InvalidPayload(
            "image_to_video requires a source image (sourceAssetId).".to_owned(),
        )),
    }
}

/// The SC20772 conditioned memory cells are calibrated only for a fully pinned starting image, but
/// `imageConditioningStrength` is a public advanced knob that accepted any value before this epic,
/// and the LTX first/last-frame path (`resolve_keyframe_conditioning`, below) still does. Refusing
/// it here broke previously-working requests to protect an evidence identity that is already
/// protected elsewhere: `video_jobs::wan::video_admission_overlay` keys the LTX reference carrier
/// as `reference:image:{w}x{h}:strength:{bits}` from `strength.to_bits()`, so a non-1.0 strength is
/// a DISTINCT admission axis and cannot borrow the 1.0 receipt (sc-20799).
///
/// A strength with no fitted cell therefore finds no candidate and falls open to the historical
/// weights-plus-headroom path — the same outcome as any other uncalibrated geometry — instead of
/// failing the job. The fallback is disclosed rather than silent.
#[cfg(native_lane)]
pub(super) fn ltx_i2v_conditioning_strength(request: &VideoRequest) -> WorkerResult<f32> {
    let strength = request
        .options()
        .image_conditioning_strength
        .as_ref()
        .map(|v| v.value as f32)
        .unwrap_or(1.0);
    if strength.to_bits() != 1.0f32.to_bits() {
        tracing::info!(
            event = "video_memory_evidence_excluded",
            model = %request.model,
            mode = %request.mode,
            axis = "imageConditioningStrength",
            strength,
            "LTX image_to_video conditioning strength is outside the calibrated 1.0 cell; \
             admission keys its own strength axis and falls back to the direct estimate"
        );
    }
    Ok(strength)
}

/// Read an `advanced` boolean flag (JSON bool), default `false` (Python `bool(.get(k))`).
/// First/last-frame conditioning (sc-3055 cutover): two [`Conditioning::Keyframe`]s — the source
/// image pinned at latent frame 0 and the last-frame image at latent frame `-1` (the engine's
/// Python-style negative-from-end index, so the worker needs no latent-frame math; the engine
/// bounds-checks it). Mirrors the torch `_ltx_conditioning_images` first_last_frame path: first @
/// `imageConditioningStrength`, last @ `lastFrameConditioningStrength` (both default 1.0 = fully
/// pinned). Shared by LTX (`ltx_2_3`) and Wan TI2V-5B (`wan_2_2`), the engines whose providers
/// advertise `Keyframe`. `imageFrameIndex` (default 0) is forwarded as the first keyframe's latent
/// index — for the universal FLF case (0) latent 0 == output 0.
#[cfg(native_lane)]
pub(super) fn resolve_keyframe_conditioning(
    settings: &Settings,
    request: &VideoRequest,
    project_path: &Path,
) -> WorkerResult<Vec<Conditioning>> {
    let first_id = request.source_asset_id.as_deref().ok_or_else(|| {
        WorkerError::InvalidPayload(
            "first_last_frame requires a source image (sourceAssetId).".to_owned(),
        )
    })?;
    let last_id = request.last_frame_asset_id.as_deref().ok_or_else(|| {
        WorkerError::InvalidPayload(
            "first_last_frame requires a last-frame image (lastFrameAssetId).".to_owned(),
        )
    })?;
    let first = load_reference_image(
        &settings.data_dir,
        &request.project_id,
        first_id,
        project_path,
    )?;
    let last = load_reference_image(
        &settings.data_dir,
        &request.project_id,
        last_id,
        project_path,
    )?;
    // Fit both keyframes to the output W×H by the chosen crop/pad mode (sc-6139) so a
    // square first/last frame letterboxes (pad) or fills+trims (crop) into an off-aspect
    // clip instead of the engine stretching each internally.
    let first = crate::image_jobs::fit_engine_image(
        first,
        request.width,
        request.height,
        &request.fit_mode,
    )?;
    let last = crate::image_jobs::fit_engine_image(
        last,
        request.width,
        request.height,
        &request.fit_mode,
    )?;
    Ok(vec![
        Conditioning::Keyframe {
            image: first,
            frame_idx: request
                .options()
                .image_frame_index
                .as_ref()
                .map(|v| v.value as i32)
                .unwrap_or(0),
            strength: request
                .options()
                .image_conditioning_strength
                .as_ref()
                .map(|v| v.value as f32)
                .unwrap_or(1.0),
        },
        Conditioning::Keyframe {
            image: last,
            frame_idx: -1,
            strength: request
                .options()
                .last_frame_conditioning_strength
                .as_ref()
                .map(|v| v.value as f32)
                .unwrap_or(1.0),
        },
    ])
}

/// Whether the job's LoRA set includes an IC-LoRA — the in-context conditioning adapter the
/// LTX extend/bridge keyframe-append path needs (without it the appended clip tokens are inert,
/// per the engine `apply_ltx_adapters` seam). Port of the torch `lora_looks_like_ic_lora`
/// (lora_adapters.py): an explicit `icLora`/`isIcLora` flag, a `conditioningRole: ic_lora`, or an
/// "ic-lora" / "ltx-2-3-ic-" marker anywhere in the id / name / path / file list. The IC-LoRA is a
/// user-installed LoRA flowing through `request.loras` (not an auto-provisioned fixed repo), so it
/// rides the existing [`resolve_ltx_adapters`] seam with no new adapter-loading code.
#[cfg(native_lane)]
pub(super) fn loras_contain_ic_lora(loras: &[Value]) -> bool {
    loras.iter().any(lora_looks_like_ic_lora)
}

#[cfg(native_lane)]
pub(super) fn lora_looks_like_ic_lora(lora: &Value) -> bool {
    sceneworks_core::video_request::lora_looks_like_ltx_ic_lora(lora)
}

/// The torch `lora_looks_like_ic_lora` text test (already `_`→`-` normalised + lowercased).
/// Build the in-context [`Conditioning::VideoClip`] set for extend_clip / video_bridge (sc-3522).
/// Source-of-truth = torch `_ltx_video_conditioning` (video_adapters.py) + the engine consumer
/// `runtime_macos::providers::ltx::build_clips`: each source clip's frames are appended as IC-LoRA in-context tokens
/// at an output **latent** frame index, with a `1 − strength` denoise mask.
/// - **extend_clip** → one clip pinned at latent frame `0`, strength `videoConditioningStrength`.
/// - **video_bridge** → a left clip at `0` (strength `videoConditioningStrength`) + a right clip at
///   latent frame `-1` (the engine's negative-from-end index, `lf + idx`, so the worker needs no
///   latent-frame math), strength `bridgeRightVideoConditioningStrength`.
///
/// Both strengths default to `1.0` (fully pinned), mirroring the torch `_advanced_float` defaults.
#[cfg(native_lane)]
pub(super) fn build_video_clip_conditioning(
    request: &VideoRequest,
    left_frames: Vec<Image>,
    right_frames: Option<Vec<Image>>,
) -> WorkerResult<Vec<Conditioning>> {
    let mut conditioning = vec![Conditioning::VideoClip {
        frames: left_frames,
        frame_idx: 0,
        strength: request
            .options()
            .video_conditioning_strength
            .as_ref()
            .map(|v| v.value as f32)
            .unwrap_or(1.0),
    }];
    if request.mode == "video_bridge" {
        let right = right_frames.ok_or_else(|| {
            WorkerError::InvalidPayload(
                "video_bridge requires a right-side source clip (bridgeRightClipAssetId)."
                    .to_owned(),
            )
        })?;
        conditioning.push(Conditioning::VideoClip {
            frames: right,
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

/// Resolve an asset id to its on-disk media file path (the source clip mp4), mirroring the asset
/// lookup in [`load_reference_image`] but returning the path for ffmpeg frame extraction (the
/// Rust equivalent of the torch `source_asset_media_path`).
///
/// Ungated (compiled in every feature/target config): besides the macOS/candle video conditioning
/// callers, the cross-platform `audio_jobs` path resolves the voice-clone reference and the
/// audio-edit source clip through this same project-scoped guard (sc-13410 / sc-13411), so gating
/// it to the video lanes broke the default Linux `parity` build with an unresolved reference
/// (sc-13523). The body depends only on cross-platform helpers (`ProjectStore`,
/// `safe_project_path`), so it compiles everywhere.
pub(crate) fn resolve_clip_media_path(
    settings: &Settings,
    project_id: &str,
    asset_id: &str,
    project_path: &Path,
) -> WorkerResult<PathBuf> {
    let asset = ProjectStore::new(settings.data_dir.clone(), "worker")
        .get_asset(project_id, asset_id)
        .map_err(|error| {
            WorkerError::InvalidPayload(format!("source clip asset {asset_id}: {error}"))
        })?;
    clip_media_path_from_asset(&asset, asset_id, project_path)
}

pub(super) fn clip_media_path_from_asset(
    asset: &Value,
    asset_id: &str,
    project_path: &Path,
) -> WorkerResult<PathBuf> {
    let rel = asset
        .get("file")
        .and_then(|file| file.get("path"))
        .and_then(Value::as_str)
        .filter(|path| !path.trim().is_empty())
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!("source clip asset {asset_id} has no media path"))
        })?;
    // file.path is sidecar-sourced (user-editable on disk), so guard it through
    // safe_project_path instead of a bare join so a poisoned sidecar can't escape
    // the project to read an arbitrary file as the source clip (sc-4278 / F-MLXW-14).
    let path = crate::safe_project_path(project_path, rel)?;
    if !path.exists() {
        return Err(WorkerError::InvalidPayload(format!(
            "source clip file is missing for asset {asset_id}: {}",
            path.display()
        )));
    }
    Ok(path)
}

/// Decode the first `count` frames of a source clip into [`Image`]s for in-context conditioning.
/// Mirrors the torch reference `decode_video_by_frame(starting_frame=0, frame_cap=num_frames)` /
/// `video_preprocess` (ltx_pipelines): **sequential** frames from the start at the clip's native
/// cadence (no fps resample), fit to the output `width`×`height` by contain+pad (letterbox,
/// `FRAME_PAD_COLOR`) so a clip whose aspect differs from the output is not distorted (sc-6229;
/// the engine `build_clips` LANCZOS-downsizes each frame to stage-1 half-res, so this only bounds
/// memory). `count` is the
/// generation's snapped frame count (`8k+1`); a clip shorter than `count` yields fewer frames,
/// which the engine VAE encode accepts. Extracted via the shared [`run_ffmpeg`] (binary
/// resolution + heartbeat/cancel), then loaded off the async runtime.
///
/// Shared by the macOS MLX Bernini conditioning and the candle Bernini VIDEO lane (sc-10997): both
/// resolve arbitrary source-clip asset ids (mv2v supplies several via `sourceClipAssetIds`, ads2v
/// appends the reference video) into planner `VideoClip` conditioning, so the per-asset-id loader is
/// gated to both lanes (unlike `load_source_video_frames`, which reads only the request's single
/// `sourceClipAssetId`).
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn extract_clip_frames(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    project_id: &str,
    project_path: &Path,
    asset_id: &str,
    width: u32,
    height: u32,
    count: u32,
) -> WorkerResult<Vec<Image>> {
    let clip_path = resolve_clip_media_path(settings, project_id, asset_id, project_path)?;
    let frames_dir = project_path
        .join("assets")
        .join(".cond_clips")
        .join(Uuid::new_v4().simple().to_string());
    tokio::fs::create_dir_all(&frames_dir).await?;
    let pattern = frames_dir.join("frame_%05d.png");
    let ctx = FfmpegContext::new(api, settings, &job.id, CANCEL_MESSAGE);
    let result = run_ffmpeg(
        vec![
            "ffmpeg".to_owned(),
            "-nostdin".to_owned(),
            "-y".to_owned(),
            "-i".to_owned(),
            clip_path.display().to_string(),
            // Contain+pad (letterbox) to the output dims so a clip whose aspect differs from the
            // requested W×H is not stretched (sc-6229); reuses the `FRAME_PAD_COLOR` recipe. The
            // engine re-resizes to stage-1 half-res, so this only bounds the extracted footprint.
            "-vf".to_owned(),
            clip_rgb_filter(width, height),
            // First `count` decoded frames, sequential from the start at native cadence.
            "-frames:v".to_owned(),
            count.to_string(),
            "-start_number".to_owned(),
            "0".to_owned(),
            pattern.display().to_string(),
        ],
        Some(ctx),
    )
    .await;
    // Load the extracted PNGs (sorted by frame index) into `Image`s, off the async runtime.
    let load = async {
        result?;
        let dir = frames_dir.clone();
        crate::load_progress::spawn_blocking(move || -> WorkerResult<Vec<Image>> {
            let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)?
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("png"))
                .collect();
            paths.sort();
            let mut frames = Vec::with_capacity(paths.len());
            for path in paths {
                let decoded = crate::image_decode::decode_image_any(&path)
                    .map_err(|error| {
                        WorkerError::InvalidPayload(format!(
                            "conditioning frame {}: {error}",
                            path.display()
                        ))
                    })?
                    .into_rgb8();
                frames.push(Image {
                    width: decoded.width(),
                    height: decoded.height(),
                    pixels: decoded.into_raw(),
                });
            }
            Ok(frames)
        })
        .await
        .map_err(|error| WorkerError::Io(std::io::Error::other(error)))?
    };
    let frames = load.await;
    // Best-effort cleanup of the scratch frame dir regardless of outcome.
    let _ = tokio::fs::remove_dir_all(&frames_dir).await;
    let frames = frames?;
    if frames.is_empty() {
        return Err(WorkerError::InvalidPayload(format!(
            "source clip {asset_id} produced no decodable frames for conditioning"
        )));
    }
    Ok(frames)
}

#[cfg(native_lane)]
pub(super) fn clip_rgb_filter(width: u32, height: u32) -> String {
    format!(
        "scale={width}:{height}:force_original_aspect_ratio=decrease,\
         pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={FRAME_PAD_COLOR},format=rgb24"
    )
}

/// Resolve extend_clip / video_bridge into the in-context [`Conditioning::VideoClip`] set (sc-3522).
/// Requires an installed IC-LoRA (the keyframe-append adapter) — mirrors the torch gate
/// (`_uses_ic_lora_pipeline` + the "requires at least one installed LTX-compatible LoRA" error),
/// since without it the appended clip tokens are inert. Then decodes each source clip's first
/// `num_frames` frames and builds the clips. `num_frames` is the generation's snapped frame count,
/// the same value [`generate_ltx`] passes to the engine.
#[cfg(native_lane)]
pub(super) async fn resolve_video_clip_conditioning(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
) -> WorkerResult<Vec<Conditioning>> {
    if !loras_contain_ic_lora(&request.loras) {
        return Err(WorkerError::InvalidPayload(format!(
            "{} requires an installed IC-LoRA (in-context conditioning adapter) — add an \
             LTX IC-LoRA to the selected preset; without it the source-clip conditioning is inert.",
            request.mode.replace('_', " ")
        )));
    }
    let left_id = request.source_clip_asset_id.as_deref().ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "{} requires a source clip (sourceClipAssetId).",
            request.mode.replace('_', " ")
        ))
    })?;
    let num_frames = ltx_frame_count(request.raw_frame_count());
    let left_frames = extract_clip_frames(
        api,
        settings,
        job,
        &request.project_id,
        project_path,
        left_id,
        request.width,
        request.height,
        num_frames,
    )
    .await?;
    let right_frames = if request.mode == "video_bridge" {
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
            extract_clip_frames(
                api,
                settings,
                job,
                &request.project_id,
                project_path,
                right_id,
                request.width,
                request.height,
                num_frames,
            )
            .await?,
        )
    } else {
        None
    };
    build_video_clip_conditioning(request, left_frames, right_frames)
}

/// Build the closed native LTX replacement composite: one masked control clip plus one ordered 1–4
/// character-reference carrier. This differs from Wan-VACE's repeated `Reference` layout: LTX
/// physically composites all identities into its one frame-zero IC-LoRA latent, so repeated
/// `Reference` values would be rejected (or worse, permit a later backend to ignore all but one).
#[cfg(native_lane)]
pub(super) fn build_ltx_replace_conditioning(
    frames: Vec<Image>,
    masks: Vec<image::RgbImage>,
    references: Vec<Image>,
    masking_strength: f32,
    mode: ReplacementMode,
) -> WorkerResult<Vec<Conditioning>> {
    if frames.len() != masks.len() {
        return Err(WorkerError::InvalidPayload(format!(
            "replace_person: control frames ({}) and masks ({}) length mismatch",
            frames.len(),
            masks.len()
        )));
    }
    if !(1..=4).contains(&references.len()) {
        return Err(WorkerError::InvalidPayload(format!(
            "LTX replace person requires 1–4 ordered character references (got {})",
            references.len()
        )));
    }
    Ok(vec![
        Conditioning::ControlClip {
            frames,
            mask: masks.into_iter().map(rgb_image_to_engine).collect(),
            masking_strength,
            start_frame: 0,
            mode,
        },
        Conditioning::MultiReference { images: references },
    ])
}

/// Extend the generic replacement status with LTX's immutable physical carrier receipt: source
/// asset ids and order, source image shapes, contact-sheet geometry, exact control geometry, and
/// the fixed native schedule. This is the data the worker actually passes to both MLX and Candle.
#[cfg(native_lane)]
fn ltx_replace_status_value(
    mut status: Value,
    request: &VideoRequest,
    frames: &[Image],
    masks: &[image::RgbImage],
    references: &[CharacterReferenceReceipt],
) -> Value {
    let grid = match references.len() {
        1 => "1x1",
        2 => "2x1",
        3 | 4 => "2x2",
        _ => "invalid",
    };
    let source = frames.first().map(|frame| {
        json!({
            "width": frame.width,
            "height": frame.height,
        })
    });
    let mask = masks.first().map(|image| {
        json!({
            "width": image.width(),
            "height": image.height(),
        })
    });
    let reference_receipts = references
        .iter()
        .enumerate()
        .map(|(ordinal, reference)| {
            json!({
                "ordinal": ordinal,
                "assetId": reference.asset_id,
                "width": reference.image.width,
                "height": reference.image.height,
            })
        })
        .collect::<Vec<_>>();
    if let Some(object) = status.as_object_mut() {
        object.insert(
            "ltxReplaceConditioning".to_owned(),
            json!({
                "providerCarrier": "control_clip+ordered_multi_reference_grid",
                "referenceGrid": grid,
                "references": reference_receipts,
                "control": {
                    "frameCount": frames.len(),
                    "maskCount": masks.len(),
                    "sourceGeometry": source,
                    "maskGeometry": mask,
                    "startFrame": 0,
                },
                "requestGeometry": {
                    "width": request.width,
                    "height": request.height,
                    "frames": ltx_frame_count(request.raw_frame_count()),
                    "fps": request.fps,
                },
                "nativeSchedule": {
                    "steps": 8,
                    "sampler": "euler",
                    "scheduler": Value::Null,
                    "cfg": Value::Null,
                },
            }),
        );
    }
    status
}

/// Resolve native LTX/Eros person replacement into the provider's `ControlClip` plus ordered
/// `MultiReference` carrier. The selected IC-LoRA is mandatory because it teaches the
/// keyframe-append tokens used by this mode; without it the source clip would be accepted but its
/// replacement conditioning would be inert. This helper is backend-neutral and preserves the
/// selected LTX model instead of silently substituting the unrelated Wan-VACE checkpoint.
#[cfg(native_lane)]
pub(super) async fn resolve_ltx_replace_conditioning(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    adapter: &'static str,
) -> WorkerResult<(Vec<Conditioning>, Value)> {
    if !loras_contain_ic_lora(&request.loras) {
        return Err(WorkerError::InvalidPayload(
            "LTX replace person requires a selected LTX IC-LoRA; without it the native control-clip conditioning is inert."
                .to_owned(),
        ));
    }
    let track_id = request.person_track_id.as_deref().ok_or_else(|| {
        WorkerError::InvalidPayload(
            "replace_person requires a person track (personTrackId).".to_owned(),
        )
    })?;
    let track = ProjectStore::new(settings.data_dir.clone(), "worker")
        .get_person_track(&request.project_id, track_id)
        .map_err(|error| {
            WorkerError::InvalidPayload(format!("person track {track_id}: {error}"))
        })?;
    let frame_count = ltx_frame_count(request.raw_frame_count()) as usize;
    let frames =
        load_source_video_frames(api, settings, job, request, project_path, frame_count).await?;
    let (masks, mask_mode) = crate::person_replace::person_track_masks(
        project_path,
        &track,
        request.width,
        request.height,
        frames.len(),
    )?;
    let references = resolve_character_reference_receipts(settings, request, project_path)?;
    let reference_count = references.len();
    let frame_total = frames.len();
    let masking_strength = request
        .options()
        .masking_strength
        .as_ref()
        .map(|v| v.value as f32)
        .unwrap_or(1.0);
    let reference_images = references
        .iter()
        .map(|reference| reference.image.clone())
        .collect();
    let conditioning = build_ltx_replace_conditioning(
        frames.clone(),
        masks.clone(),
        reference_images,
        masking_strength,
        replacement_mode_from(&request.replacement_mode),
    )?;
    let status = ltx_replace_status_value(
        replacement_status_value(
            &track,
            track_id,
            mask_mode,
            masking_strength,
            reference_count,
            frame_total,
            adapter,
        ),
        request,
        &frames,
        &masks,
        &references,
    );
    Ok((conditioning, status))
}

#[cfg(native_lane)]
pub(super) async fn resolve_ltx_window_conditioning(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    physical_frames: u32,
    total_frames: Option<u32>,
) -> WorkerResult<Vec<Conditioning>> {
    let guides = super::ltx_guides::prepare(
        api,
        settings,
        job,
        request,
        project_path,
        physical_frames,
        total_frames,
    )
    .await?;
    let mut conditioning = resolve_ltx_conditioning(settings, request, project_path)?;
    let strength = request
        .options()
        .video_conditioning_strength
        .as_ref()
        .map_or(1.0, |value| value.value as f32);
    for guide in guides {
        let frames = guide
            .decode(api, settings, job, (request.width, request.height))
            .await?;
        conditioning.push(Conditioning::VideoClip {
            frames,
            frame_idx: 0,
            strength,
        });
    }
    Ok(conditioning)
}

#[cfg(native_lane)]
pub(super) fn ltx_audio_mode(request: &VideoRequest) -> Option<String> {
    request
        .options()
        .no_audio
        .as_ref()
        .is_some_and(|value| value.value)
        .then(|| "no_audio".to_owned())
}

#[cfg(native_lane)]
pub(super) fn native_ltx23_requested_quant(request: &VideoRequest) -> WorkerResult<Option<Quant>> {
    use sceneworks_core::payload_util::ResolvedQuantSelection;
    let selection = sceneworks_core::payload_util::resolved_quant_selection(
        request.options().mlx_quantize.as_ref(),
        request.portable_aux.bound_tier(),
    );
    match selection {
        ResolvedQuantSelection::Unselected => Ok(Some(Quant::Q4)),
        ResolvedQuantSelection::Null => Err(WorkerError::InvalidPayload(
            "Native LTX-2.3 requires a supported checkpoint tier (Q4, Q8 or BF16).".into(),
        )),
        ResolvedQuantSelection::Explicit(bits) | ResolvedQuantSelection::Bound(bits) => {
            match bits {
                ..=0 => Ok(None),
                4 => Ok(Some(Quant::Q4)),
                8 => Ok(Some(Quant::Q8)),
                _ => Err(WorkerError::InvalidPayload(
                    "Native LTX-2.3 requires a supported checkpoint tier (Q4, Q8 or BF16).".into(),
                )),
            }
        }
    }
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn candle_ltx23_quant(model_dir: &Path) -> WorkerResult<Option<gen_core::Quant>> {
    let config = model_dir.join("quantize_config.json");
    let bytes = match std::fs::read(config) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    match serde_json::from_slice::<Value>(&bytes)
        .map_err(WorkerError::Json)?
        .pointer("/quantization/bits")
        .and_then(Value::as_u64)
    {
        Some(4) => Ok(Some(gen_core::Quant::Q4)),
        Some(8) => Ok(Some(gen_core::Quant::Q8)),
        _ => Err(WorkerError::InvalidPayload(
            "The selected LTX-2.3 tier does not declare a supported quantization width.".into(),
        )),
    }
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn require_native_candle_ltx23_tier(
    request: &VideoRequest,
    model_dir: &Path,
) -> WorkerResult<Option<Quant>> {
    let expected = native_ltx23_requested_quant(request)?;
    let actual = candle_ltx23_quant(model_dir).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "LTX-2.3 could not verify its installed tier. Repair it in Model Manager: {error}"
        ))
    })?;
    if expected.is_none() || actual != expected || !ltx_dir_is_complete(model_dir) {
        return Err(WorkerError::InvalidPayload(
            "LTX-2.3 needs a complete installed Candle Q4 or Q8 tier with the requested quantization. Install or repair that tier in Model Manager.".into(),
        ));
    }
    Ok(actual)
}

#[cfg(native_lane)]
pub(super) fn record_ltx23_tier(input: &VideoGenInput, raw: &mut Value) -> WorkerResult<()> {
    #[cfg(target_os = "macos")]
    let bits = match crate::mlx_fit_gate::resolved_video_numeric_tier(
        input.engine_id,
        &super::wan::video_load_spec(input),
    )?
    .quant
    {
        Some(gen_core::Quant::Q4) => 4,
        Some(gen_core::Quant::Q8) => 8,
        None => 16,
        _ => {
            return Err(WorkerError::InvalidPayload(
                "The selected LTX-2.3 numeric tier is unsupported.".into(),
            ))
        }
    };
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let bits = match candle_ltx23_quant(&input.model_dir)? {
        Some(gen_core::Quant::Q4) => 4,
        Some(gen_core::Quant::Q8) => 8,
        None => 16,
        _ => unreachable!("candle_ltx23_quant checks supported tiers"),
    };
    raw["ltx23Tier"] = json!(match bits {
        4 => "q4",
        8 => "q8",
        16 => "bf16",
        _ =>
            return Err(WorkerError::InvalidPayload(
                "The selected LTX-2.3 numeric tier is unsupported.".into()
            )),
    });
    Ok(())
}

#[cfg(native_lane)]
pub(super) fn require_native_ltx_gemma(resolved: Option<PathBuf>) -> WorkerResult<PathBuf> {
    resolved
        .filter(|path| ltx_gemma_dir_is_complete(path))
        .ok_or_else(|| WorkerError::InvalidPayload(
            "LTX-2.3 requires the installed Gemma-3 text encoder; install or repair it in Model Manager.".into(),
        ))
}

/// The regular provider routes own load and input resolution for both outputs.
#[cfg(native_lane)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_ltx_windows(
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
    if request.model != "ltx_2_3" {
        return Err(WorkerError::InvalidPayload(
            super::ltx_continuity::ROUTE_REQUIRED.into(),
        ));
    }
    #[cfg(target_os = "macos")]
    let (input, mut raw, adapter) = prepare_mlx_ltx_windows_input(
        api,
        settings,
        job,
        request,
        project_path,
        engine_id,
        options,
    )
    .await?;
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let (input, mut raw, adapter) = super::candle::prepare_candle_ltx_windows_input(
        api,
        settings,
        job,
        request,
        project_path,
        options,
    )
    .await?;
    if input.engine_id != engine_id {
        return Err(WorkerError::InvalidPayload(
            super::ltx_continuity::ROUTE_REQUIRED.into(),
        ));
    }
    record_ltx23_tier(&input, &mut raw)?;
    let output = super::wan::generate_video_with_windows_using(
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
    let super::wan::VideoLaneOutput::Windows(output) = output else {
        return Err(WorkerError::Engine(
            "Continuous LTX-2.3 returned a short clip.".into(),
        ));
    };
    Ok((*output, raw, adapter))
}

#[cfg(target_os = "macos")]
pub(super) async fn prepare_mlx_ltx_windows_input(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &'static str,
    options: &sceneworks_core::video_request::VideoWindowOptions,
) -> WorkerResult<(VideoGenInput, Value, &'static str)> {
    let prepared = prepare_mlx_ltx_conditioning(
        api,
        settings,
        job,
        request,
        project_path,
        Some(options),
        None,
    )
    .await?;
    let (input, _) = resolve_prepared_mlx_ltx_input(
        settings,
        request,
        engine_id,
        Some(options),
        None,
        prepared,
    )?;
    Ok((input, ltx_raw_settings(request), LTX_ADAPTER))
}

/// Raw-settings recorded on a real MLX LTX asset (`advanced` knobs + real-inference markers).
#[cfg(target_os = "macos")]
pub(super) fn ltx_raw_settings(request: &VideoRequest) -> Value {
    let mut raw = request.advanced.clone();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("model".to_owned(), Value::String(request.model.clone()));
    raw.insert("fps".to_owned(), json!(request.fps));
    Value::Object(raw)
}

/// Resolve an LTX request into a [`VideoGenInput`] and run it (sc-3035). Distilled 2-stage
/// → no negative prompt / guidance (CFG 1.0); quant is checkpoint-driven (`None`); frames
/// snap to `8k+1`; `advanced.noAudio` → `video_mode = "no_audio"` (full A/V denoise, audio
/// decode skipped); prompt-enhance + per-pass LoRA flow through.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_ltx(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    engine_id: &'static str,
    backend: &str,
) -> WorkerResult<(DecodedVideo, Option<Value>, Value)> {
    let mut carry = super::ltx_continuity::PreparedLtxTake::resolve(
        settings,
        job,
        request,
        project_path,
        ltx_frame_count(request.raw_frame_count()),
    )
    .await?;
    let prepared = prepare_mlx_ltx_conditioning(
        api,
        settings,
        job,
        request,
        project_path,
        None,
        carry.as_ref(),
    )
    .await?;
    // Only legacy short clips retain the sanctioned tier/Gemma self-healing.
    if carry.is_none() && !portable_ltx_sources_bound(request) {
        ensure_ltx_q8_present(api, settings, job, request).await?;
        ensure_ltx_bf16_present(api, settings, job, request).await?;
        ensure_ltx_gemma_present(api, settings, job, request).await?;
    }
    let (input, replacement_status) = resolve_prepared_mlx_ltx_input(
        settings,
        request,
        engine_id,
        None,
        carry.as_ref(),
        prepared,
    )?;
    let mut raw = ltx_raw_settings(request);
    if carry.is_some() {
        record_ltx23_tier(&input, &mut raw)?;
    }
    let mut decoded = generate_video(
        api,
        settings,
        job,
        backend,
        request.options(),
        &request.portable_aux,
        input,
    )
    .await?;
    if let Some(carry) = carry.take() {
        carry.finish(&mut decoded, &mut raw)?;
    }
    Ok((decoded, replacement_status, raw))
}

#[cfg(target_os = "macos")]
struct PreparedMlxLtxConditioning {
    conditioning: Vec<Conditioning>,
    replacement_status: Option<Value>,
    use_uncensored_enhancer: bool,
    uncensored_enhancer_dir: Option<PathBuf>,
    ltx25_options: Ltx25GenerationOptions,
    physical_frames: u32,
}

#[cfg(target_os = "macos")]
async fn prepare_mlx_ltx_conditioning(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &VideoRequest,
    project_path: &Path,
    windows: Option<&sceneworks_core::video_request::VideoWindowOptions>,
    carry: Option<&super::ltx_continuity::PreparedLtxTake>,
) -> WorkerResult<PreparedMlxLtxConditioning> {
    // Validate and resolve an explicit encoder choice before any clip decoding, model download, or
    // engine setup. A bad request must remain a cheap, actionable InvalidPayload.
    let (use_uncensored_enhancer, uncensored_enhancer_dir) = resolve_ltx_text_encoder_for_model(
        &request.model,
        request.options(),
        if request.portable_aux.has_paths() {
            request
                .portable_aux
                .path("ltx_amoral_gemma_3_12b")
                .map(Path::to_path_buf)
        } else {
            resolve_ltx_uncensored_enhancer_dir(&settings.data_dir)
        },
    )?;
    let ltx25_options = ltx25_generation_options(request)?;
    // extend_clip / video_bridge build in-context VideoClip conditioning from decoded source
    // clips (async ffmpeg extraction); every other mode resolves keyframe/reference conditioning
    // synchronously from images.
    let physical_frames = windows.map_or(ltx25_options.planning_frames, |options| {
        options.largest_window_frames()
    });
    let (conditioning, replacement_status) = match request.mode.as_str() {
        mode if windows.is_some() || (carry.is_some() && mode != "video_bridge") => (
            resolve_ltx_window_conditioning(
                api,
                settings,
                job,
                request,
                project_path,
                physical_frames,
                windows.map(|options| options.total_frames),
            )
            .await?,
            None,
        ),
        "extend_clip" | "video_bridge" => (
            resolve_video_clip_conditioning(api, settings, job, request, project_path).await?,
            None,
        ),
        "replace_person" => {
            let (conditioning, status) = resolve_ltx_replace_conditioning(
                api,
                settings,
                job,
                request,
                project_path,
                LTX_ADAPTER,
            )
            .await?;
            (conditioning, Some(status))
        }
        _ => (
            resolve_ltx_conditioning(settings, request, project_path)?,
            None,
        ),
    };
    Ok(PreparedMlxLtxConditioning {
        conditioning,
        replacement_status,
        use_uncensored_enhancer,
        uncensored_enhancer_dir,
        ltx25_options,
        physical_frames,
    })
}

#[cfg(target_os = "macos")]
fn resolve_prepared_mlx_ltx_input(
    settings: &Settings,
    request: &VideoRequest,
    engine_id: &'static str,
    windows: Option<&sceneworks_core::video_request::VideoWindowOptions>,
    carry: Option<&super::ltx_continuity::PreparedLtxTake>,
    prepared: PreparedMlxLtxConditioning,
) -> WorkerResult<(VideoGenInput, Option<Value>)> {
    let PreparedMlxLtxConditioning {
        conditioning,
        replacement_status,
        use_uncensored_enhancer,
        uncensored_enhancer_dir,
        ltx25_options,
        physical_frames,
    } = prepared;
    let native_take = windows.is_some() || carry.is_some();
    let enhance_prompt = request
        .options()
        .enhance_prompt
        .as_ref()
        .is_some_and(|v| v.value);
    let video_mode = ltx_audio_mode(request);
    let enhance_max_tokens = request
        .options()
        .enhance_max_tokens
        .as_ref()
        .and_then(|v| u32::try_from(v.value).ok());
    let enhance_temperature = request
        .options()
        .enhance_temperature
        .as_ref()
        .map(|v| v.value as f32);
    let model_dir = resolve_ltx_model_dir_with_tier(settings, request, native_take)?;
    // Thread the Gemma-3 text encoder onto the 2.3 LoadSpec (sc-8827, was `$LTX_GEMMA_DIR`).
    // LTX-2.5 deliberately leaves this slot empty: its self-contained Gemma-4 encoder is the
    // `text_encoder` component inside the selected tier, resolved from `split_model.json` by the
    // engine. The separate `enhancer/` directory is the stock prompt enhancer, not this slot.
    let text_encoder_dir = if request.model == "ltx_2_5" {
        None
    } else if portable_ltx_sources_bound(request) {
        Some(portable_ltx_gemma_dir()?)
    } else if request.model == "ltx_2_3_eros" {
        resolve_ltx_eros_gemma_dir(settings, &model_dir)
    } else {
        resolve_bundled_ltx_gemma_dir(&model_dir)
    };
    let text_encoder_dir = if native_take {
        Some(require_native_ltx_gemma(text_encoder_dir)?)
    } else {
        text_encoder_dir
    };
    let ltx25_variant = (request.model == "ltx_2_5")
        .then(|| ltx25_transformer_variant(request))
        .transpose()?;
    let ltx25_dev = ltx25_variant == Some(Ltx25TransformerVariant::Dev);
    // Shared with the candle arm so the two lanes cannot describe the same request's pipeline shape
    // differently — see [`ltx_memory_axes`].
    let (memory_transformer_variant, memory_decoder) =
        ltx_memory_axes(request, ltx25_options.use_diffusion_decoder)?;
    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id,
        model_dir,
        quant: None,
        memory_transformer_variant,
        memory_decoder,
        adapters: resolve_ltx_adapters(settings, request)?,
        conditioning,
        prompt: request.prompt.clone(),
        negative_prompt: ltx25_dev.then(|| request.negative_prompt.clone()),
        width: request.width,
        height: request.height,
        frames: physical_frames,
        fps: request.fps,
        auto_duration: ltx25_options.auto_duration,
        temporal_upsample_rounds: ltx25_options.temporal_upsample_rounds,
        use_diffusion_decoder: ltx25_options.use_diffusion_decoder,
        // The dev checkpoint's SC-18759 schedule is a fixed 30-transition contract. Its video and
        // audio CFG/STG/rescale/modality scales are likewise checkpoint-native, not the generic
        // request guidance axis; `ltx25_generation_options` rejects a forged override above.
        steps: if windows.is_some() {
            Some(gen_core_ltx::LTX_NATIVE_DISTILLED_STEPS)
        } else {
            ltx25_dev.then_some(30)
        },
        guidance: None,
        seed: windows.map_or_else(
            || resolve_video_seed(request) as u64,
            |options| options.seed,
        ),
        ltx_continuity: carry.map(|carry| carry.native.clone()),
        control_scale: None,
        video_mode,
        enhance_prompt,
        use_uncensored_enhancer,
        enhance_max_tokens,
        enhance_temperature,
        text_encoder_dir,
        uncensored_enhancer_dir,
        ..VideoGenInput::default()
    };
    Ok((input, replacement_status))
}
