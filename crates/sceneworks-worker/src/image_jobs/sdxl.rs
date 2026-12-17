use super::adapters::resolve_adapters;
use super::artifact_resolution::model_repo;
use super::artifact_resolution::resolve_weights_dir;
use super::artifact_resolution::resolved_mlx_artifact_provenance;
use super::artifact_resolution::resolved_mlx_artifact_tier;
use super::conditioning::load_reference_image;
use super::conditioning::non_empty;
use super::conditioning::resolve_character_image_likeness_source;
use super::conditioning::stage_likeness;
use super::events::consume_gen_events;
use super::geometry::fit_engine_image;
use super::mlx_model;
use super::quantization::resolve_quant;
use super::resolve_seed;
use super::sampling::mlx_raw_settings;
use super::sampling::resolve_guidance;
use super::sampling::resolve_negative_prompt;
use super::sampling::resolve_steps;
#[cfg(not(target_os = "macos"))]
use super::sdxl_imported::SDXL_EDIT_STRENGTH;
#[cfg(not(target_os = "macos"))]
use super::sdxl_imported::SDXL_INPAINT_STRENGTH;
use super::stream::drive_gen_items_scored;
use super::stream::start_cached_gen_stream;
use super::AdapterSpec;
use super::CancelFlag;
use super::Conditioning;
use super::GenerationOutput;
use super::GenerationRequest;
use super::Generator;
use super::Image;
use super::ImagePlan;
use super::ImageRequest;
use super::LoadSpec;
use super::Progress;
use super::Quant;
use super::ResolvedModel;
use super::WeightsSource;
use crate::huggingface_snapshot_dir;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;
/// Default h94 IP-Adapter snapshot repo (ViT-H encoder + plus/plus-face SDXL weights).
const SDXL_IP_ADAPTER_REPO: &str = "h94/IP-Adapter";
/// img2img strength for a plain SDXL edit (torch `SdxlDiffusersAdapter` default 0.6).
pub(super) const SDXL_EDIT_STRENGTH: f32 = 0.6;
/// img2img strength for masked inpaint / outpaint (torch default 0.85).
pub(super) const SDXL_INPAINT_STRENGTH: f32 = 0.85;
/// IP-Adapter scale when the request omits it — matches the torch plus-face default 0.7
/// (`SdxlDiffusersAdapter._ip_adapter_scale`); the engine's own fallback is 0.6.
const SDXL_IP_SCALE: f32 = 0.7;

/// Which advanced SDXL path a request maps onto (or `None` for plain txt2img, which stays
/// on [`generate_stream`]). Outpaint wins over a plain mask when `fit_mode == outpaint`
/// (the torch path checks outpaint first, then unions any user mask into the border).
pub(super) enum SdxlSubMode {
    /// Reference image-prompt via IP-Adapter (txt2img + decoupled cross-attn).
    Ip,
    /// Plain img2img edit (Reference init only).
    Edit,
    /// Masked inpaint (Reference init + Mask).
    Inpaint,
    /// Outpaint = inpaint with a generated border mask (+ optional user-mask union).
    Outpaint,
}

// `non_empty` moved to `base.rs` (shared by the candle InstantID lane, sc-5491); still in scope
// here via the shared `image_jobs` module.

/// The engine-backed SDXL family row for a model id (`sdxl` / `realvisxl`), if any.
fn sdxl_engine_model(model: &str) -> Option<ResolvedModel> {
    mlx_model(model).filter(|entry| entry.engine_id() == "sdxl")
}

/// Classify an SDXL job into an advanced sub-mode. `None` = plain txt2img (no reference,
/// not an edit) → handled by the base MLX path.
pub(super) fn sdxl_sub_mode(request: &ImageRequest) -> Option<SdxlSubMode> {
    if request.mode == "edit_image" {
        if !non_empty(&request.source_asset_id) {
            return None;
        }
        if request.fit_mode == "outpaint" {
            return Some(SdxlSubMode::Outpaint);
        }
        if non_empty(&request.mask_asset_id) {
            return Some(SdxlSubMode::Inpaint);
        }
        return Some(SdxlSubMode::Edit);
    }
    if non_empty(&request.reference_asset_id) {
        return Some(SdxlSubMode::Ip);
    }
    None
}

/// True when this is an SDXL advanced job (sdxl-family model + an advanced sub-mode) whose
/// base weights resolve — routed here rather than to plain txt2img.
pub(super) fn sdxl_advanced_available(request: &ImageRequest, settings: &Settings) -> bool {
    sdxl_engine_model(&request.model).is_some()
        && sdxl_sub_mode(request).is_some()
        && matches!(resolve_weights_dir(request, settings), Ok(Some(_)))
}

/// Resolve the IP-Adapter snapshot directory (`advanced.ipAdapterRepo` override, else the
/// h94 default). The engine loader finds the ViT-H encoder + plus/plus-face weights inside.
fn resolve_ip_adapter_dir(request: &ImageRequest, settings: &Settings) -> Option<PathBuf> {
    let repo = request
        .advanced_text("ipAdapterRepo")
        .map(str::trim)
        .filter(|repo| !repo.is_empty())
        .unwrap_or(SDXL_IP_ADAPTER_REPO);
    huggingface_snapshot_dir(&settings.data_dir, repo)
}

/// An [`Image`] (RGB8) as an `image::RgbImage` for host-side compositing.
pub(super) fn engine_image_to_rgb(image: Image) -> WorkerResult<image::RgbImage> {
    image::RgbImage::from_raw(image.width, image.height, image.pixels)
        .ok_or_else(|| WorkerError::InvalidPayload("image buffer size mismatch".to_owned()))
}

/// Build the SDXL generator spec for an advanced job. `ip_adapter_dir` (Some only in IP mode)
/// adds the decoupled cross-attn weights at load — the engine then treats a `Reference` as the
/// image prompt rather than an img2img init.
fn sdxl_advanced_spec(
    weights_dir: PathBuf,
    quant: Option<Quant>,
    adapters: Vec<AdapterSpec>,
    ip_adapter_dir: Option<PathBuf>,
) -> LoadSpec {
    let mut spec = LoadSpec::new(WeightsSource::Dir(weights_dir));
    if let Some(quant) = quant {
        spec = spec.with_quant(quant);
    }
    let character = ip_adapter_dir.is_some();
    if let Some(ip) = ip_adapter_dir {
        spec = spec.with_ip_adapter(WeightsSource::Dir(ip));
    }
    if !adapters.is_empty() {
        spec = spec.with_adapters(adapters);
    }
    // sc-21609: consult the route registry with this lane's REAL mode before the cache seam. The
    // generator-cache cold path consults with `TextToImage` for every load, which the
    // character-image coordinate (ip_adapter profiles) deliberately does not match — without this
    // call the registry's character_image row could never shape anything and its witnesses would
    // be fiction. The edit sub-mode consults as edit_image, matching the base/edit row.
    crate::memory_route_registry::apply_registered_load_shape(
        crate::memory_route_registry::MemoryRouteBackend::Mlx,
        "sdxl",
        if character {
            crate::memory_route_registry::MemoryRouteMode::CharacterImage
        } else {
            crate::memory_route_registry::MemoryRouteMode::EditImage
        },
        spec,
        false,
    )
}

/// One finished SDXL advanced image: its pixels, the provider's execution identity, and its NAG
/// execution receipt (SW-7523; `None` when NAG did not run).
struct SdxlAdvancedImage {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    execution: gen_core::generator::ExecutionIdentity,
    nag: Option<gen_core::NagExecutionReport>,
}

/// Generate one SDXL image conditioned on `conditioning` (Reference[/Mask]). SDXL is true-CFG
/// (negative prompt + guidance honoured). The img2img strength / IP scale ride the Reference
/// `strength` field, so no separate `req.strength` is needed.
#[allow(clippy::too_many_arguments)]
fn sdxl_advanced_generate_one(
    generator: &dyn Generator,
    sampling_controls: &GenerationRequest,
    prompt: &str,
    negative_prompt: Option<String>,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    conditioning: Vec<Conditioning>,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<SdxlAdvancedImage> {
    // `sampling_controls.features.nag` is the config the lane resolved against the model's
    // declared capability (SW-7523), never the raw wire block.
    let request = GenerationRequest {
        prompt: prompt.to_owned(),
        negative_prompt,
        width,
        height,
        count: 1,
        seed: Some(seed as u64),
        steps: Some(steps),
        guidance,
        conditioning,
        preview,
        cancel: cancel.clone(),
        ..sampling_controls.clone()
    };
    let completed = generator
        .generate_with_execution_report(&request, on_progress)
        .map_err(|error| crate::generation_error("sdxl advanced generation failed", error))?;
    let nag = completed.generation.nag;
    match completed.generation.output {
        Some(GenerationOutput::Images(mut images)) => {
            let image = images
                .pop()
                .ok_or_else(|| WorkerError::Engine("sdxl advanced produced no image".to_owned()))?;
            Ok(SdxlAdvancedImage {
                width: image.width,
                height: image.height,
                pixels: image.pixels,
                execution: completed.execution,
                nag,
            })
        }
        _ => Err(WorkerError::Engine(
            "sdxl advanced returned non-image output".to_owned(),
        )),
    }
}

/// Recipe facts recorded on the assets (the sub-mode + strengths/IP scale that drove it).
#[allow(clippy::too_many_arguments)]
fn sdxl_advanced_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    quant_bits: Option<i64>,
    guidance: Option<f32>,
    mode_tag: &str,
    strength: f32,
    ip_scale: Option<f32>,
) -> JsonObject {
    let mut raw = mlx_raw_settings(request, repo, steps, quant_bits, guidance);
    raw.insert("sdxlMode".to_owned(), Value::String(mode_tag.to_owned()));
    raw.insert("strength".to_owned(), json!(strength));
    if let Some(scale) = ip_scale {
        raw.insert("ipAdapterScale".to_owned(), json!(scale));
    }
    raw
}

/// Real SDXL advanced generation: resolve the conditioning images on the async side, then load
/// once + generate `count` images on the blocking thread (the MLX generator is `!Send`). Reuses
/// [`consume_gen_events`] for streaming + asset writes.
pub(super) async fn generate_sdxl_advanced_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    let mut sampling_controls = super::sampling::explicit_sampling_request(request);
    let model = sdxl_engine_model(&request.model)
        .ok_or_else(|| WorkerError::InvalidPayload("not an SDXL engine model".to_owned()))?;
    let sub_mode = sdxl_sub_mode(request)
        .ok_or_else(|| WorkerError::InvalidPayload("not an SDXL advanced job".to_owned()))?;
    let guidance = resolve_guidance(request, &model);
    // SW-7523: replace the raw wire NAG block with the config resolved against the model's
    // declared capability at the true-CFG guidance this lane sends; the twin of the Candle SDXL
    // edit lane. CFG left on, or a model without NAG, is a typed refusal before any load.
    sampling_controls.features.nag =
        super::lane_controls::resolve_declared_lane_nag(request, guidance)?;
    let weights_dir = resolve_weights_dir(request, settings)?
        .ok_or_else(|| WorkerError::InvalidPayload("SDXL weights not found".to_owned()))?;
    let (quant, quant_bits) = resolve_quant(request, Some(&weights_dir));
    let steps = resolve_steps(request, &model);
    let negative_prompt = resolve_negative_prompt(request, &model);
    let adapters = resolve_adapters(request, settings)?;
    let repo = model_repo(request, &model);
    let adapter_label = model.adapter_label();
    let (width, height) = (request.width, request.height);

    // Build the (seed-independent) conditioning + decide whether IP weights load. Images are
    // decoded here on the async side and moved into the blocking task (each cloned per seed).
    let (conditioning, ip_adapter_dir, mode_tag, strength, ip_scale): (
        Vec<Conditioning>,
        Option<PathBuf>,
        &str,
        f32,
        Option<f32>,
    ) = match sub_mode {
        SdxlSubMode::Ip => {
            let reference_id = request
                .reference_asset_id
                .as_deref()
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| {
                    WorkerError::InvalidPayload("IP-Adapter requires a reference image".to_owned())
                })?;
            let reference = load_reference_image(
                &settings.data_dir,
                &request.project_id,
                reference_id,
                project_path,
            )?;
            let ip_dir = resolve_ip_adapter_dir(request, settings).ok_or_else(|| {
                WorkerError::InvalidPayload(format!(
                    "SDXL IP-Adapter weights not found (download {SDXL_IP_ADAPTER_REPO})."
                ))
            })?;
            let scale = super::sampling::resolved_f32_clamped(
                request,
                "ipAdapterScale",
                SDXL_IP_SCALE,
                0.0..=1.0,
            );
            (
                vec![Conditioning::Reference {
                    image: reference,
                    strength: Some(scale),
                }],
                Some(ip_dir),
                "ip_adapter",
                scale,
                Some(scale),
            )
        }
        SdxlSubMode::Edit | SdxlSubMode::Inpaint => {
            let source_id = request
                .source_asset_id
                .as_deref()
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| {
                    WorkerError::InvalidPayload("SDXL edit requires a source image".to_owned())
                })?;
            let source = load_reference_image(
                &settings.data_dir,
                &request.project_id,
                source_id,
                project_path,
            )?;
            // Pre-fit the source to the output W×H (crop/pad) so an off-aspect edit doesn't
            // stretch — torch parity with `load_source_image` + `fit_image`.
            let source = fit_engine_image(source, width, height, &request.fit_mode)?;
            let is_inpaint = matches!(sub_mode, SdxlSubMode::Inpaint);
            let strength = super::sampling::resolved_f32_clamped(
                request,
                "strength",
                if is_inpaint {
                    SDXL_INPAINT_STRENGTH
                } else {
                    SDXL_EDIT_STRENGTH
                },
                0.0..=1.0,
            );
            let mut conditioning = vec![Conditioning::Reference {
                image: source,
                strength: Some(strength),
            }];
            if is_inpaint {
                let mask_id = request
                    .mask_asset_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| {
                        WorkerError::InvalidPayload("inpaint requires a mask image".to_owned())
                    })?;
                // The engine luma-converts + binarizes the mask asset, so it loads through the shared
                // reference-image loader (sc-8946 inlined the one-line `load_mask_asset_image` alias).
                let mask = load_reference_image(
                    &settings.data_dir,
                    &request.project_id,
                    mask_id,
                    project_path,
                )?;
                // Align the mask to the source with the SAME fit geometry.
                let mask = fit_engine_image(mask, width, height, &request.fit_mode)?;
                conditioning.push(Conditioning::Mask { image: mask });
            }
            (
                conditioning,
                None,
                if is_inpaint { "inpaint" } else { "edit" },
                strength,
                None,
            )
        }
        SdxlSubMode::Outpaint => {
            let source_id = request
                .source_asset_id
                .as_deref()
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| {
                    WorkerError::InvalidPayload("outpaint requires a source image".to_owned())
                })?;
            let source = load_reference_image(
                &settings.data_dir,
                &request.project_id,
                source_id,
                project_path,
            )?;
            let (src_w, src_h) = (source.width, source.height);
            // Letterbox composite is the SHARED `fit_engine_image(.., "outpaint")` (base.rs) — the
            // same `gen_core::imageops::contain_box` + Lanczos3 + black-canvas overlay the outpaint
            // border mask keys off, so fit + mask stay pixel-identical (sc-9420 dedupe of the old
            // per-lane `sdxl_outpaint_canvas` twin).
            let canvas = fit_engine_image(source, width, height, "outpaint")?;
            // White = generate (the padded border), black = keep (the centered source).
            let mut mask = gen_core::imageops::outpaint_border_mask(src_w, src_h, width, height);
            if non_empty(&request.mask_asset_id) {
                // Union the user edit region with the border (white wins) — pad-fit the user
                // mask onto the same contained geometry first.
                let mask_id = request.mask_asset_id.as_deref().unwrap().trim();
                let user_mask = load_reference_image(
                    &settings.data_dir,
                    &request.project_id,
                    mask_id,
                    project_path,
                )?;
                let user_mask = fit_engine_image(user_mask, width, height, "pad")?;
                mask = gen_core::imageops::union_masks(&mask, &user_mask).map_err(|error| {
                    crate::generation_error("outpaint mask union failed", error)
                })?;
            }
            let strength = super::sampling::resolved_f32_clamped(
                request,
                "strength",
                SDXL_INPAINT_STRENGTH,
                0.0..=1.0,
            );
            (
                vec![
                    Conditioning::Reference {
                        image: canvas,
                        strength: Some(strength),
                    },
                    Conditioning::Mask { image: mask },
                ],
                None,
                "outpaint",
                strength,
                None,
            )
        }
    };

    let raw_settings = sdxl_advanced_raw_settings(
        request, &repo, steps, quant_bits, guidance, mode_tag, strength, ip_scale,
    );
    let count = request.count as usize;
    let seeds: Vec<i64> = (0..count)
        .map(|index| resolve_seed(request, index))
        .collect();
    let total = seeds.len();

    // Identity-likeness scoring (epic 4406, sc-4411 plain With-Character): the SDXL IP-Adapter sub-mode
    // (`SdxlSubMode::Ip`) is the With-Character route for an SDXL-family model — score every output
    // against the reference face through the SHARED generator-agnostic seam, but only for an Image Studio
    // "With Character" (`character_image`) generation (an Edit/Inpaint/Outpaint job has no identity
    // reference; a non-character reference job records no identity score). `resolve_character_image_
    // likeness_source` resolves the CURRENT job's `referenceAssetId` (so changing the reference changes
    // the scored source) and is non-fatal (a decode failure → `None` → scores omitted). Decoding the
    // source here is independent of the conditioning Reference above, so the existing IP path is
    // untouched. The `!Send` scorer is built ONCE inside the closure and reused across the N outputs.
    let likeness = matches!(sub_mode, SdxlSubMode::Ip)
        .then(|| resolve_character_image_likeness_source(request, settings, project_path));
    let face_stack_dir = stage_likeness(
        api,
        settings,
        job,
        &request.portable_aux,
        matches!(likeness, Some(Some(_))),
        "character_image face-stack staging failed; likeness scores omitted",
    )
    .await;
    let likeness_source = match (&face_stack_dir, likeness.flatten()) {
        (Some(_), Some((image, asset_id))) => Some((image, asset_id)),
        _ => None,
    };

    let prompt = request.prompt.clone();
    let negative_prompt = negative_prompt.clone();
    let adapter_count = adapters.len();
    let effective_tier = resolved_mlx_artifact_tier(&weights_dir, quant_bits);
    let resolved_artifact = if crate::mlx_fit_gate::manifest_declares_decode_quality_policies(
        &request.model_manifest_entry,
    ) {
        resolved_mlx_artifact_provenance(request, settings, &repo, &weights_dir, effective_tier)?
    } else {
        None
    };
    let decode_quality_binding = crate::mlx_fit_gate::bind_decode_quality_policies_from_manifest(
        &request.model_manifest_entry,
        &request.model,
        resolved_artifact.as_ref(),
    )?;
    let spec = sdxl_advanced_spec(weights_dir, quant, adapters, ip_adapter_dir)
        .with_resolved_route(request.model.clone());
    let spec = crate::mlx_fit_gate::attach_decode_quality_binding(
        spec,
        decode_quality_binding,
        &request.model,
    );
    let (cancel, rx, blocking) = start_cached_gen_stream(
        job.id.clone(),
        "sdxl",
        adapter_count,
        spec,
        "sdxl advanced load failed".to_owned(),
        move |generator, tx, cancel| {
            // Per-job identity-likeness scorer built ONCE on the generator-worker thread (the `!Send`
            // face stack lives here); source embedded once, reused across every output (sc-4411). `None`
            // ⇒ not an IP character_image job, or non-fatal staging/construction failure ⇒ scores omitted.
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some((source, _))) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            let likeness_source_ref = likeness_source.as_ref().map(|(_, id)| id.clone());
            drive_gen_items_scored(
                tx.clone(),
                seeds,
                move |index, seed, preview, on_progress| {
                    let SdxlAdvancedImage {
                        width: out_w,
                        height: out_h,
                        pixels,
                        execution,
                        nag,
                    } = sdxl_advanced_generate_one(
                        generator,
                        &sampling_controls,
                        &prompt,
                        negative_prompt.clone(),
                        width,
                        height,
                        seed,
                        steps,
                        guidance,
                        conditioning.clone(),
                        preview,
                        &cancel,
                        on_progress,
                    )?;
                    let mut facts = crate::JsonObject::new();
                    facts.insert(
                        "workerExecutionReport".into(),
                        serde_json::to_value(execution).map_err(WorkerError::Json)?,
                    );
                    super::lane_controls::record_nag_execution_report(&mut facts, nag.as_ref());
                    let _ = tx.blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                    // Score this finished image against the cached source embedding (sc-4411). Clone paid
                    // ONLY when a scorer exists (an IP character_image job); non-frontal → honest
                    // detected:false N/A; `None` scorer ⇒ field omitted.
                    let face_likeness = scorer
                        .as_ref()
                        .map(|scorer| {
                            crate::face_likeness::score_generated_image(
                                Some(scorer),
                                &Image {
                                    width: out_w,
                                    height: out_h,
                                    pixels: pixels.clone(),
                                },
                                likeness_source_ref.as_deref(),
                            )
                        })
                        .transpose()?
                        .flatten();
                    Ok(Some((seed, out_w, out_h, pixels, face_likeness)))
                },
            )
        },
    );

    consume_gen_events(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        adapter_label,
        &raw_settings,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

// ---------------------------------------------------------------------------
// InstantID identity-preserving character image (macOS, epic 3109 engine / sc-3345
// integration): the production `instantid_realvisxl` model — InstantID on RealVisXL +
// the stock SDXL IdentityNet ControlNet + the native MLX face stack (SCRFD + ArcFace),
// all in-process with zero Python. It serves single-identity `character_image`, the 11-view
// Character-Studio angle set, pose-library mode (`advanced.poses`), and face restore
// (`advanced.faceRestore`) through the native InstantID provider. fp16 only for now (the
// validated envelope); Q8/Q4 ride explicit `mlxQuantize`
// (unvalidated at 1024², gated by sc-3329 follow-up). The provider is the bespoke
// `runtime_macos::providers::instantid::InstantId` (not an inventory `Generator`), so this is a dedicated
// stream parallel to `generate_sdxl_advanced_stream`, not an MLX_MODELS row.
// ---------------------------------------------------------------------------

#[cfg(all(test, target_os = "macos"))]
mod advanced_load_shape_tests {
    use super::*;

    /// sc-21609: the advanced lane consults the route registry with its REAL sub-mode. Deleting
    /// the `apply_registered_load_shape` call from `sdxl_advanced_spec` (the cold path would then
    /// consult as `TextToImage`, which the ip_adapter coordinate does not match) turns the
    /// character case red; the edit case defers through the edit_image row.
    #[test]
    fn advanced_specs_carry_the_production_deferred_load_shape() {
        let root = tempfile::tempdir().unwrap();
        let character = sdxl_advanced_spec(
            root.path().to_owned(),
            Some(Quant::Q4),
            Vec::new(),
            Some(root.path().join("ip")),
        );
        assert_eq!(
            character.load_shape,
            gen_core::LoadShape::DeferredMaterialization,
            "an SDXL character (IP-adapter) load must be shaped by the character_image registry row"
        );
        let edit = sdxl_advanced_spec(root.path().to_owned(), Some(Quant::Q4), Vec::new(), None);
        assert_eq!(
            edit.load_shape,
            gen_core::LoadShape::DeferredMaterialization,
            "an SDXL advanced edit load must be shaped by the edit_image registry row"
        );
    }
}
