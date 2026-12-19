use super::flux3_references;
use super::lane_controls;
use super::memory::scrub_untrusted_memory_strategy_disclosure;
use super::CancelFlag;
use super::ImageRequest;
use super::ResolvedModel;
use crate::emit_event;
use crate::JsonObject;
use crate::Path;
use crate::Value;
use crate::WorkerResult;
use serde_json::json;

/// Apply an existing lane bound to a canonical effective number. The shared resolver owns
/// parsing and static compatibility; this only retains the provider's historical range.
pub(super) fn resolved_f32_clamped(
    request: &ImageRequest,
    key: &'static str,
    default: f32,
    range: std::ops::RangeInclusive<f32>,
) -> f32 {
    request
        .advanced_f64(key)
        .map(|value| value as f32)
        .unwrap_or(default)
        .clamp(*range.start(), *range.end())
}

pub(super) fn resolved_u32_clamped(
    request: &ImageRequest,
    key: &'static str,
    default: u32,
    range: std::ops::RangeInclusive<u32>,
) -> u32 {
    request
        .advanced_i64(key)
        .and_then(|value| u32::try_from(value).ok())
        .unwrap_or(default)
        .clamp(*range.start(), *range.end())
}

pub(super) fn resolved_text(request: &ImageRequest, key: &'static str, default: &str) -> String {
    request
        .advanced_text(key)
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| default.to_owned())
}
/// Resolve denoise steps: `advanced.steps` (clamped 1..=max(80, family default)) else the family
/// default.
/// Shared by the MLX path and the candle lane (sc-5096).
#[cfg(native_lane)]
pub(super) fn resolve_steps(request: &ImageRequest, model: &ResolvedModel) -> u32 {
    resolve_steps_with(request, model, request.advanced_i64("steps"))
}

#[cfg(native_lane)]
pub(super) fn resolve_authored_steps(request: &ImageRequest, model: &ResolvedModel) -> u32 {
    resolve_steps_with(request, model, request.authored_advanced_steps())
}

#[cfg(native_lane)]
fn resolve_steps_with(request: &ImageRequest, model: &ResolvedModel, steps: Option<i64>) -> u32 {
    steps
        .and_then(|value| u32::try_from(value).ok())
        // The historical 80-step ceiling, raised to the model's own default where that is higher
        // (Iris-3B's release default is 100, sc-25679) so the default is always reachable rather
        // than silently clamped below what the model ships with.
        // A declared `limits.hardMaxSteps` (sc-24215) replaces the historical ceiling; the
        // model's own boundary refuses a request above it before this point.
        .map(|steps| {
            let ceiling =
                sceneworks_core::video_request::hard_max_steps(&request.model_manifest_entry)
                    .unwrap_or_else(|| max_requested_steps(model.default_steps()));
            steps.clamp(1, ceiling)
        })
        .unwrap_or(model.default_steps())
}

/// The largest `advanced.steps` the generic image lane forwards: the historical 80, or the model's
/// own default when that is higher. Mirrored by Image Studio's Steps input (`maxStepsForModel`).
#[cfg(native_lane)]
pub(super) fn max_requested_steps(default_steps: u32) -> u32 {
    default_steps.max(sceneworks_core::image_request::BASE_MAX_IMAGE_STEPS)
}

/// Resolve explicit guidance or the native default for providers that accept this axis.
/// Capability declarations distinguish CFG-off defaults from unsupported guidance.
#[cfg(native_lane)]
pub(super) fn resolve_guidance(request: &ImageRequest, model: &ResolvedModel) -> Option<f32> {
    if !model.supports_guidance() {
        return None;
    }
    let scale = request
        .advanced_f64("guidanceScale")
        .map(|value| value as f32)
        .unwrap_or(model.default_guidance());
    Some(scale)
}

/// Resolve an unsigned advanced knob with a manifest fallback (sc-8825). The single mechanism the
/// bespoke edit/adapter/control lanes (`*_edit_candle.rs`, `sdxl_ipadapter.rs`, `kolors_*.rs`,
/// `qwen_control.rs`, `instantid.rs`, `pulid.rs`) had each re-implemented as an inline parse closure:
/// `advanced[key]` (JSON uint OR numeric string) → the manifest `[key]` (same parse) → `default`.
/// The parsed **advanced-or-manifest** value is clamped to `range`; the `default` is returned
/// **unclamped** (it is a trusted per-lane constant, and clamping it would silently change a lane
/// whose default sits outside its own historical range). Each caller passes its OWN `range`/`default`,
/// so the drifting steps bounds (1..=80 / 1..=50 / 1..=100) are preserved byte-for-byte — this is a
/// dedup-of-mechanism refactor, not a policy change.
#[cfg(native_lane)]
pub(super) fn resolved_option_or_manifest_u32(
    request: &ImageRequest,
    key: &'static str,
    default: u32,
    range: std::ops::RangeInclusive<u32>,
) -> u32 {
    resolved_option_or_manifest_u32_with(request, key, || default, range)
}

/// Resolve an advanced float with manifest fallback. Guidance remains uncapped; other
/// knobs retain their existing mathematical bounds.
#[cfg(native_lane)]
pub(super) fn resolved_option_or_manifest_f32(
    request: &ImageRequest,
    key: &'static str,
    default: f32,
    range: std::ops::RangeInclusive<f32>,
) -> f32 {
    resolved_option_or_manifest_f32_with(request, key, || default, range)
}

/// Closure-default twin of [`resolved_option_or_manifest_u32`] (sc-8825). Identical mechanism —
/// `advanced[key]` → manifest `[key]` (parsed, clamped to `range`) — except the fallback is a
/// per-lane `default_fn` closure evaluated **only** when both advanced and manifest are absent (and,
/// like the const twin, returned **unclamped**). This covers the lanes whose default is model-dependent
/// (`flux_ipadapter` variant steps, `qwen_edit_candle`/`zimage_control` per-variant steps) rather than a
/// bare constant. Every caller passes its OWN `range`/`default_fn`, so per-lane bounds stay byte-for-byte.
///
#[cfg(any(native_lane, test))]
pub(super) fn resolved_option_or_manifest_u32_with(
    request: &ImageRequest,
    key: &'static str,
    default_fn: impl FnOnce() -> u32,
    range: std::ops::RangeInclusive<u32>,
) -> u32 {
    let parse = |value: &Value| {
        value
            .as_u64()
            .or_else(|| value.as_str()?.trim().parse().ok())
    };
    request
        .advanced_i64(key)
        .and_then(|value| u64::try_from(value).ok())
        .or_else(|| request.model_manifest_entry.get(key).and_then(parse))
        .map(|value| value.clamp(*range.start() as u64, *range.end() as u64) as u32)
        .unwrap_or_else(default_fn)
}

/// Closure-default twin of [`resolved_option_or_manifest_f32`] (sc-8825). Identical mechanism —
/// the resolved option wins over the manifest value or per-lane `default_fn` closure; the selected
/// value is clamped to `range`. Covers `flux_ipadapter`, whose guidance fallback is a
/// per-variant fn. Each caller passes its OWN `range`/`default_fn`.
#[cfg(any(native_lane, test))]
pub(super) fn resolved_option_or_manifest_f32_with(
    request: &ImageRequest,
    key: &'static str,
    default_fn: impl FnOnce() -> f32,
    range: std::ops::RangeInclusive<f32>,
) -> f32 {
    let manifest_default = request
        .model_manifest_entry
        .get(key)
        .and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_str()?.trim().parse().ok())
        })
        .map(|value| value as f32)
        .unwrap_or_else(default_fn);
    if key == "guidanceScale" {
        // Guidance recommendations are defaults, not experiment bounds. Native validation
        // owns finite values and the provider's actual mathematical restrictions.
        request
            .advanced_f64(key)
            .map(|value| value as f32)
            .unwrap_or(manifest_default)
    } else {
        request
            .advanced_f64(key)
            .map(|value| (value as f32).clamp(*range.start(), *range.end()))
            .unwrap_or(manifest_default)
    }
}

/// True for a TRUE-CFG family whose engine reads the CFG scale from `true_cfg` (with a real
/// negative prompt) and **rejects** the distilled `guidance` scalar, identified by
/// `supports_guidance=false` + `supports_negative_prompt=true` (Chroma, epic 3531, was that
/// family until SW-F408 retired it). The
/// guidance-distilled families (`z_image_turbo`, `flux_schnell`) are `false`/`false` (no CFG at
/// all), and the `guidance`-scalar families (qwen / sdxl / flux2 …) are `true`/*. For a true-CFG
/// family the worker forwards `advanced.guidanceScale` as `true_cfg`, not `guidance`.
#[cfg(native_lane)]
pub(super) fn uses_true_cfg(model: &ResolvedModel) -> bool {
    !model.supports_guidance() && model.supports_negative_prompt()
}

/// Apply the Ideogram placeholder recovery policy to one completed render. The renderer is injected
/// so the MLX and candle lanes share cancellation, reseeding, retry exhaustion, and error behavior.
#[cfg(native_lane)]
pub(super) fn recover_ideogram_placeholder<R>(
    enabled: bool,
    seed: i64,
    cancel: &CancelFlag,
    initial: (u32, u32, Vec<u8>),
    mut render: R,
) -> WorkerResult<(i64, u32, u32, Vec<u8>)>
where
    R: FnMut(i64) -> WorkerResult<(u32, u32, Vec<u8>)>,
{
    recover_ideogram_placeholder_with(
        enabled,
        crate::ideogram_caption::placeholder_recovery_retries(),
        seed,
        cancel,
        initial,
        |pixels, width, height| {
            crate::ideogram_caption::looks_like_placeholder(pixels, width, height)
        },
        &mut render,
    )
}

#[cfg(native_lane)]
pub(super) fn recover_ideogram_placeholder_with<R, P>(
    enabled: bool,
    retries: u32,
    seed: i64,
    cancel: &CancelFlag,
    initial: (u32, u32, Vec<u8>),
    mut is_placeholder: P,
    mut render: R,
) -> WorkerResult<(i64, u32, u32, Vec<u8>)>
where
    R: FnMut(i64) -> WorkerResult<(u32, u32, Vec<u8>)>,
    P: FnMut(&[u8], u32, u32) -> bool,
{
    let (mut width, mut height, mut pixels) = initial;
    if !enabled || !is_placeholder(&pixels, width, height) {
        return Ok((seed, width, height, pixels));
    }

    let mut final_seed = seed;
    for attempt in 0..retries {
        if cancel.is_cancelled() {
            break;
        }
        let retry_seed = crate::ideogram_caption::recovery_seed(seed, attempt);
        tracing::warn!(
            "ideogram 4 placeholder detected (seed {seed}); reseeding {retry_seed} \
             (attempt {}/{retries})",
            attempt + 1,
        );
        (width, height, pixels) = render(retry_seed)?;
        final_seed = retry_seed;
        if !is_placeholder(&pixels, width, height) {
            break;
        }
    }
    Ok((final_seed, width, height, pixels))
}

/// Resolve the true-CFG scale for a true-CFG family. `None` for every other family
/// (their CFG, if any, flows through [`resolve_guidance`]). The scale is `advanced.guidanceScale`
/// (the same user knob) else the family default — forwarded to the engine as `GenerationRequest.true_cfg`.
/// Shared by the MLX path and the candle lane (sc-5096).
#[cfg(native_lane)]
pub(super) fn resolve_true_cfg(request: &ImageRequest, model: &ResolvedModel) -> Option<f32> {
    if !uses_true_cfg(model) {
        return None;
    }
    let scale = request
        .advanced_f64("guidanceScale")
        .map(|value| value as f32)
        .unwrap_or(model.default_guidance());
    Some(scale)
}

/// The negative prompt to pass to the engine. `None` for variants without true CFG
/// (the engine rejects `negative_prompt` on the distilled families) and for an empty
/// prompt (the true-CFG engines fall back to their own neutral negative).
/// Shared by the MLX path and the candle lane (sc-5096); on the Windows lane `supports_negative_prompt`
/// is the candle descriptor, so distilled candle families (z-image, flux schnell) get `None`.
#[cfg(native_lane)]
pub(super) fn resolve_negative_prompt(
    request: &ImageRequest,
    model: &ResolvedModel,
) -> Option<String> {
    if !model.supports_negative_prompt() {
        return None;
    }
    let trimmed = request.negative_prompt.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Insert the common native image telemetry. The outer option leaves the caller's raw field
/// untouched; the inner option distinguishes a known value from an explicit JSON null.
pub(super) fn insert_native_sampling(
    raw: &mut JsonObject,
    repo: &str,
    steps: u32,
    guidance: Option<Option<f32>>,
    mlx_quantize: Option<Option<i64>>,
) {
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("repo".to_owned(), Value::String(repo.to_owned()));
    raw.insert("numInferenceSteps".to_owned(), json!(steps));
    if let Some(guidance) = guidance {
        raw.insert("guidanceScale".to_owned(), json!(guidance));
    }
    if let Some(bits) = mlx_quantize {
        raw.insert("mlxQuantize".to_owned(), json!(bits));
    }
}

pub(super) fn mlx_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    quant_bits: Option<i64>,
    guidance: Option<f32>,
) -> JsonObject {
    mlx_raw_settings_for_bundle(request, None, repo, steps, quant_bits, guidance)
}

/// [`mlx_raw_settings`] for a render whose weights LOADED from `bundle` (the generic lane's resolved
/// `weights_dir`): Supra2's unconditional-context record is read off that bundle's manifest, never
/// re-resolved from the request (sc-24217 pre-merge review).
pub(super) fn mlx_raw_settings_for_bundle(
    request: &ImageRequest,
    bundle: Option<&Path>,
    repo: &str,
    steps: u32,
    quant_bits: Option<i64>,
    guidance: Option<f32>,
) -> JsonObject {
    let mut raw = if sceneworks_core::image_request::flux3::is_model(&request.model) {
        flux3_references::resolved_output_settings(request)
    } else {
        request.effective_advanced_wire()
    };
    // This key is worker-owned. A replayed recipe or hostile advanced payload must never be able to
    // forge Auto's rung-4 decision; the trusted Candle path may add it back after final admission.
    scrub_untrusted_memory_strategy_disclosure(&mut raw);
    // Worker-owned too (epic 25899): only the image's own render report adds the record back.
    raw.remove(lane_controls::PREFIX_KV_CACHE_KEY);
    raw.remove(lane_controls::PAG_EXECUTION_REPORT_KEY);
    raw.remove(sceneworks_core::options::pag::PAG_REPORT_SNAKE_KEY);
    raw.remove(sceneworks_core::options::nag::NAG_REPORT_KEY);
    raw.remove(sceneworks_core::options::nag::NAG_REPORT_SNAKE_KEY);
    raw.remove(sceneworks_core::moss_image::EDIT_REPORT_KEY);
    raw.remove("moss_image_edit_execution_report");
    raw.remove(sceneworks_core::moss_image::REPORT_KEY);
    raw.remove("moss_image_execution_report");
    // Worker-owned (sc-24215): the pinned weights Supra2 rendered from, never a replayed copy.
    // So are the unconditional context CFG steered against and the rendering backend (epic-review
    // follow-up): the reproducibility record, never a replayed copy.
    raw.remove(sceneworks_core::supra2::MODEL_REVISIONS_KEY);
    if sceneworks_core::supra2::is_supra2(&request.model) {
        raw.insert(
            sceneworks_core::supra2::MODEL_REVISIONS_KEY.to_owned(),
            sceneworks_core::supra2::pinned_revisions(&request.model_manifest_entry),
        );
        raw.insert(
            sceneworks_core::supra2::UNCONDITIONAL_KEY.to_owned(),
            sceneworks_core::supra2::unconditional_source(bundle, guidance),
        );
        raw.insert(
            sceneworks_core::supra2::BACKEND_KEY.to_owned(),
            Value::from(if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "candle"
            }),
        );
    }
    // Distilled variants run without CFG (guidance == None → null in the recipe).
    insert_native_sampling(&mut raw, repo, steps, Some(guidance), Some(quant_bits));
    if request.hires_fix.enabled {
        raw.insert(
            "hiresFix".to_owned(),
            serde_json::to_value(&request.hires_fix).expect("HiresFixRequest is serializable"),
        );
    }
    raw
}

/// Append resolved user LoRA labels onto a lane telemetry map when at least one LoRA is present
/// (the sc-4408 omit-when-absent contract).
pub(super) fn attach_lora_labels(request: &ImageRequest, raw: &mut JsonObject) {
    let loras: Vec<Value> = request
        .loras
        .iter()
        .filter_map(super::metrics::lora_label)
        .map(Value::String)
        .collect();
    if !loras.is_empty() {
        raw.insert("loras".to_owned(), Value::Array(loras));
    }
}

/// Shared flat telemetry recorded on image-edit assets across MLX and Candle edit lanes
/// (`SW-7060`). Preserves exact per-backend key semantics: `quant_bits = Some(bits)` writes
/// `"mlxQuantize"` (and `"guidanceScale": null` when `guidance` is `None`); `quant_bits = None`
/// omits `"mlxQuantize"` and records `"guidanceScale"` only when `Some`.
#[allow(clippy::too_many_arguments)]
pub(super) fn edit_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    guidance: Option<f32>,
    quant_bits: Option<Option<i64>>,
    edit_engine: &str,
    reference_count: Option<usize>,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    let guidance = guidance.map(Some).or_else(|| quant_bits.map(|_| None));
    insert_native_sampling(&mut raw, repo, steps, guidance, quant_bits);
    raw.insert(
        "editEngine".to_owned(),
        Value::String(edit_engine.to_owned()),
    );
    if let Some(count) = reference_count {
        raw.insert("referenceCount".to_owned(), json!(count));
    }
    raw
}

/// Shared flat telemetry recorded on Candle IP-Adapter assets (`sdxl`, `kolors`, `flux`) (`SW-7060`).
#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
pub(super) fn ipadapter_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    guidance: f32,
    ip_scale: f32,
    engine: &str,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    insert_native_sampling(&mut raw, repo, steps, Some(Some(guidance)), None);
    raw.insert("ipAdapterScale".to_owned(), json!(ip_scale));
    raw.insert(
        "ipAdapterEngine".to_owned(),
        Value::String(engine.to_owned()),
    );
    raw
}

/// Shared flat telemetry base recorded on Candle external ComfyUI checkpoint assets (`SW-7060`).
#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
pub(super) fn comfyui_raw_settings(request: &ImageRequest, steps: u32, engine: &str) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("numInferenceSteps".to_owned(), json!(steps));
    raw.insert("mode".to_owned(), Value::String("text_to_image".to_owned()));
    raw.insert("engine".to_owned(), Value::String(engine.to_owned()));
    raw.insert(
        "externalComfyuiBase".to_owned(),
        Value::String(request.model.clone()),
    );
    raw
}

/// Emit an `image_pipeline_load_{start,complete}` event from inside a blocking
/// generation closure (sc-3450), parity with the Python worker's pipeline-load
/// events. On the backend path `crate::inference_runtime::load` is a single atomic call that also fuses
/// any distill LoRA and applies user LoRAs (`spec.with_adapters`), so there is no
/// separable fuse/apply step to bracket: the adapter total (`adapter_count` =
/// distill + user) is reported here instead of via the torch worker's separate
/// `image_distill_lora_fuse_*` / `image_lora_apply_*` sub-phase events. A `start`
/// with no matching `complete` means the load failed (the error propagates via `?`).
pub(crate) fn emit_load_event(event: &str, job_id: &str, engine: &str, adapter_count: usize) {
    emit_event(
        event,
        json!({
            "jobId": job_id,
            "engine": engine,
            "adapterCount": adapter_count,
        }),
    );
}

/// N3 (epic 7114): a per-generation `sampler` / `scheduler` knob that names something the engine does
/// NOT advertise must never hard-fail the generation. `gen_core::Capabilities::validate_request` (and
/// each engine's own `validate`) rejects an unadvertised name with an `Err`, so the worker pre-filters
/// the knob here against the linked descriptor's advertised surface (`Capabilities.samplers` /
/// `.schedulers`): an advertised name passes through untouched; an unknown one — a stale recipe, a
/// per-backend capability gap (candle advertises a narrower set than mlx until P4), or manifest drift —
/// is dropped back to the engine default (`None`) and a `sampling_knob_unsupported` worker event is
/// emitted for observability. `None` and the `"default"` sentinel are already stripped at the read site,
/// so this only fires on a real, unsupported name. Shared by the MLX (`generate_stream`) + candle
/// (`generate_candle_stream`) image lanes and the video lane (`run_loaded_video_generation`).
pub(crate) fn normalize_sampling_knob(
    requested: Option<String>,
    advertised: &[&str],
    knob: &str,
    model_id: &str,
    job_id: &str,
    engine: &str,
) -> Option<String> {
    let name = requested?;
    if advertised.contains(&name.as_str()) {
        return Some(name);
    }
    tracing::warn!(
        "{engine}: requested {knob} {name:?} is not advertised (supported: {advertised:?}); \
         falling back to the engine default"
    );
    emit_sampling_knob_unsupported(knob, json!(name), advertised, model_id, job_id, engine);
    None
}

/// The `sampling_knob_unsupported` worker event [`normalize_sampling_knob`] emits when it drops a
/// requested knob back to the engine default. Shared with the other per-request drops that remove a
/// value the engine would refuse (Iris-3B's CFG-bound negative prompt and schedule shift, sc-25679),
/// so every silent drop is observable through the one event.
pub(crate) fn emit_sampling_knob_unsupported(
    knob: &str,
    requested: Value,
    advertised: &[&str],
    model_id: &str,
    job_id: &str,
    engine: &str,
) {
    emit_event(
        "sampling_knob_unsupported",
        json!({
            "jobId": job_id,
            "engine": engine,
            "model": model_id,
            "knob": knob,
            "requested": requested,
            "supported": advertised,
        }),
    );
}

/// Read the raw per-generation sampler / scheduler / schedule-shift knobs from a job's `advanced`
/// block (the 1753 front-half carrier). `sampler` / `scheduler` strip the `"default"` sentinel + blanks
/// to `None`, so the engine default — N1's guaranteed no-op — is the ABSENCE of a name, not a magic
/// string; `scheduler_shift` accepts the `schedulerShift` (or legacy `timestepShift`) key as a number or
/// numeric string. Shared by the MLX (`generate_stream`) + candle (`generate_candle_stream`) image lanes
/// — the result is then realvisxl-forced (the lightning checkpoint) and N3-guarded via
/// [`normalize_sampling_knob`]. Returns `(sampler, scheduler, scheduler_shift)`.
#[cfg(test)]
pub(crate) fn read_advanced_sampling_knobs(
    advanced: &JsonObject,
) -> (Option<String>, Option<String>, Option<f32>) {
    let name = |key: &str| {
        advanced
            .get(key)
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|value| !value.is_empty() && *value != "default")
            .map(str::to_owned)
    };
    let scheduler_shift = advanced
        .get("schedulerShift")
        .or_else(|| advanced.get("timestepShift"))
        .and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_str()?.trim().parse().ok())
        })
        .map(|value| value as f32);
    (name("sampler"), name("scheduler"), scheduler_shift)
}

/// Read the per-generation guidance method (epic 7434 P5, sc-7448) from a job's `advanced` block —
/// the 4th sampling axis (`cfg` / `cfg_rescale` / `apg` / `cfg_pp`), alongside the sampler/scheduler
/// knobs. Strips the `"default"` sentinel + blanks to `None` so the engine default (the N1 no-op) is
/// the ABSENCE of a method. The result is then N3-guarded via [`normalize_sampling_knob`] against the
/// model descriptor's `supported_guidance_methods` and threaded onto `GenerationRequest.guidance_method`.
#[cfg(test)]
pub(crate) fn read_advanced_guidance_method(advanced: &JsonObject) -> Option<String> {
    advanced
        .get("guidanceMethod")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|value| !value.is_empty() && *value != "default")
        .map(str::to_owned)
}

/// Read only the shared validator's effective image options. Provider capability checks still
/// decide whether the requested names can be forwarded to the selected engine.
pub(crate) fn read_resolved_image_sampling_knobs(
    request: &ImageRequest,
) -> (Option<String>, Option<String>, Option<f32>) {
    let name = |key| {
        request
            .advanced_text(key)
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty() && value != "default")
    };
    let shift = request
        .advanced_f64("schedulerShift")
        .or_else(|| request.advanced_f64("timestepShift"))
        .map(|value| value as f32);
    (name("sampler"), name("scheduler"), shift)
}

pub(crate) fn read_resolved_image_guidance_method(request: &ImageRequest) -> Option<String> {
    request
        .advanced_text("guidanceMethod")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty() && value != "default")
}

/// The curated sampler/scheduler menu (epic 7114 decision 2) the **bespoke** conditioned image paths
/// honor — the shared `gen_core` solver/scheduler vocabulary the unified-sampler engines gate on
/// (`Solver::from_name` / the additive `denoise_curated` path; mlx #537/#538/#539, candle #130). The
/// bespoke per-family paths (InstantID, Kolors-conditioned, PuLID — sc-7432) build CUSTOM request
/// structs OUTSIDE `generate_stream`'s generic plumbing, so they N3-normalize the per-request knob
/// against THIS menu instead of a `Capabilities` list: every engine's advertised set is a superset of
/// it (their native default is the only extra, and `"default"`/`None` already strip to the engine
/// default), so a name that survives [`normalize_sampling_knob`] here also passes the engine's own
/// `validate_request`. This is also the single source of truth the manifest⊆engine drift guard
/// (`engines.rs`) checks these out-of-`MODEL_TABLE` models against, so the runtime and the guard never
/// disagree. Derived from `gen_core` (the engines' own vocab), so it tracks the framework on BOTH
/// backends rather than hard-coding names. Returns `(samplers, schedulers)`.
pub(crate) fn curated_image_menu() -> (Vec<&'static str>, Vec<&'static str>) {
    (
        gen_core::sampling::Solver::ALL
            .iter()
            .map(|solver| solver.name())
            .collect(),
        gen_core::sampling::Scheduler::ALL
            .iter()
            .map(|scheduler| scheduler.name())
            .collect(),
    )
}

#[cfg(native_lane)]
#[cfg(test)]
#[path = "tests/sampling_knob_tests.rs"]
mod sampling_knob_tests;

/// Explicit Advanced values for bespoke paths whose defaults belong to a selected recipe.
/// Deliberately omit manifest fallbacks here: an accelerator can have different defaults from
/// the selected base checkpoint. Its adapter supplies those only when an override is absent.
#[cfg(any(native_lane, test))]
pub(super) fn explicit_sampling_request(request: &ImageRequest) -> gen_core::GenerationRequest {
    let (sampler, scheduler, scheduler_shift) = read_resolved_image_sampling_knobs(request);
    let guidance = request
        .advanced_f64("guidanceScale")
        .map(|value| value as f32);
    let mut req = gen_core::GenerationRequest {
        sampler: sampler.map(Into::into),
        scheduler: scheduler.map(Into::into),
        scheduler_shift,
        guidance,
        negative_prompt: (!request.negative_prompt.trim().is_empty())
            .then(|| request.negative_prompt.clone()),
        ..Default::default()
    };
    req.features.pag = request.resolved_pag().ok().flatten();
    req.step_cache = request.resolved_step_cache().ok().flatten();
    if let Some(bound) = request
        .resolved_advanced
        .as_ref()
        .expect("image options must be resolved")
        .nag
        .as_ref()
    {
        // NagWireConfig validates authored f64 values during decoding; no route error is erased.
        // The selected native descriptor still validates CFG/phases and capability before load.
        let config = bound
            .value
            .to_policy_config()
            .expect("bound NAG wire config is validated");
        req.features.nag = config.is_active().then_some(config);
    }
    req
}

/// Validate `advanced.pag` for a bespoke worker lane before weight loading, returning the resolved
/// [`gen_core::PagConfig`] (`None` when omitted) or a typed `InvalidPayload` refusal.
#[cfg(any(native_lane, test))]
pub(super) fn resolve_bespoke_pag(
    request: &ImageRequest,
) -> WorkerResult<Option<gen_core::PagConfig>> {
    request
        .resolved_pag()
        .map_err(crate::WorkerError::InvalidPayload)
}

/// [`resolve_bespoke_pag`] validated directly against a linked provider's [`gen_core::PagCapability`].
#[cfg(any(native_lane, test))]
pub(super) fn resolve_bespoke_pag_with_capability(
    request: &ImageRequest,
    capability: Option<&gen_core::PagCapability>,
) -> WorkerResult<Option<gen_core::PagConfig>> {
    request
        .resolved_pag_with_capability(capability)
        .map_err(crate::WorkerError::InvalidPayload)
}

/// Validate `advanced.stepCache` for a bespoke worker lane before weight loading, returning the
/// resolved [`gen_core::StepCacheConfig`] (`None` when omitted/off) or a typed `InvalidPayload`
/// refusal so unsupported or distilled routes fail closed instead of silently dropping the opt-in.
#[cfg(any(native_lane, test))]
pub(super) fn resolve_bespoke_step_cache(
    request: &ImageRequest,
) -> WorkerResult<Option<gen_core::StepCacheConfig>> {
    request
        .resolved_step_cache()
        .map_err(crate::WorkerError::InvalidPayload)
}

/// Fail closed when a bespoke lane cannot forward `advanced.stepCache` to its engine request
/// struct (e.g., Candle FLUX.2-dev edit / strict-control routes).
#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
pub(super) fn reject_bespoke_step_cache(
    request: &ImageRequest,
    route_label: &str,
) -> WorkerResult<()> {
    if resolve_bespoke_step_cache(request)?.is_some() {
        return Err(crate::WorkerError::InvalidPayload(format!(
            "advanced.stepCache is not supported on the {route_label} route"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod resolved_sampling_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sampling_reads_canonical_values_without_reinterpreting_authored_strings() {
        let authored = json!({"advanced": {
            "sampler": " euler ", "scheduler": "default", "schedulerShift": "0.5",
            "guidanceScale": "4.25"
        }});
        let effective = json!({"advanced": {
            "sampler": " euler ", "scheduler": "default", "schedulerShift": 0.5,
            "guidanceScale": 4.25
        }});
        let request = ImageRequest::from_resolved(
            authored.as_object().unwrap(),
            effective.as_object().unwrap(),
        )
        .unwrap();
        assert_eq!(
            read_resolved_image_sampling_knobs(&request),
            (Some("euler".to_owned()), None, Some(0.5))
        );
        assert_eq!(explicit_sampling_request(&request).guidance, Some(4.25));

        let malformed = ImageRequest::from_resolved(
            authored.as_object().unwrap(),
            authored.as_object().unwrap(),
        );
        assert!(matches!(
            malformed,
            Err(sceneworks_core::resolved_options::BindingError::InvalidEffectiveValue { .. })
        ));
    }

    #[test]
    fn common_native_sampling_preserves_omitted_fields_and_overwrites_known_facts() {
        let mut raw = json!({
            "realModelInference": false,
            "repo": "client",
            "numInferenceSteps": 99,
            "guidanceScale": 3.0,
            "mlxQuantize": 8,
            "trueCfgScale": 4.0,
            "untouched": true
        })
        .as_object()
        .unwrap()
        .clone();
        insert_native_sampling(&mut raw, "actual/repo", 12, None, None);
        assert_eq!(raw["realModelInference"], json!(true));
        assert_eq!(raw["repo"], json!("actual/repo"));
        assert_eq!(raw["numInferenceSteps"], json!(12));
        assert_eq!(raw["guidanceScale"], json!(3.0));
        assert_eq!(raw["mlxQuantize"], json!(8));
        insert_native_sampling(&mut raw, "actual/repo", 12, Some(None), Some(None));
        assert_eq!(raw["guidanceScale"], Value::Null);
        assert_eq!(raw["mlxQuantize"], Value::Null);
        insert_native_sampling(&mut raw, "actual/repo", 12, Some(Some(2.5)), Some(Some(4)));
        assert_eq!(raw["guidanceScale"], json!(2.5));
        assert_eq!(raw["mlxQuantize"], json!(4));
        assert_eq!(raw["trueCfgScale"], json!(4.0));
        assert_eq!(raw["untouched"], json!(true));
    }

    #[test]
    fn sw7060_shared_raw_settings_helpers_preserve_exact_telemetry_keys() {
        let payload = json!({
            "model": "external_base_demo",
            "loras": [{ "name": "style-lora", "path": "/tmp/style.safetensors" }],
            "advanced": {}
        });
        let request =
            ImageRequest::from_resolved(payload.as_object().unwrap(), payload.as_object().unwrap())
                .unwrap();

        let mlx_edit = edit_raw_settings(
            &request,
            "repo/edit",
            24,
            None,
            Some(Some(4)),
            "krea_2_turbo_edit",
            Some(2),
        );
        assert_eq!(mlx_edit["realModelInference"], json!(true));
        assert_eq!(mlx_edit["repo"], json!("repo/edit"));
        assert_eq!(mlx_edit["numInferenceSteps"], json!(24));
        assert!(mlx_edit["guidanceScale"].is_null());
        assert_eq!(mlx_edit["mlxQuantize"], json!(4));
        assert_eq!(mlx_edit["editEngine"], json!("krea_2_turbo_edit"));
        assert_eq!(mlx_edit["referenceCount"], json!(2));

        let candle_edit = edit_raw_settings(
            &request,
            "repo/edit",
            30,
            Some(4.5),
            None,
            "candle_qwen_edit",
            Some(1),
        );
        assert_eq!(candle_edit["guidanceScale"], json!(4.5));
        assert!(!candle_edit.contains_key("mlxQuantize"));
        assert_eq!(candle_edit["editEngine"], json!("candle_qwen_edit"));

        let mut ip =
            ipadapter_raw_settings(&request, "repo/ip", 28, 5.0, 0.75, "candle_sdxl_ipadapter");
        assert_eq!(ip["ipAdapterScale"], json!(0.75));
        assert_eq!(ip["ipAdapterEngine"], json!("candle_sdxl_ipadapter"));
        attach_lora_labels(&request, &mut ip);
        assert_eq!(ip["loras"], json!(["style-lora"]));

        let comfy = comfyui_raw_settings(&request, 20, "candle_qwen_comfyui");
        assert_eq!(comfy["mode"], json!("text_to_image"));
        assert_eq!(comfy["engine"], json!("candle_qwen_comfyui"));
        assert_eq!(comfy["externalComfyuiBase"], json!("external_base_demo"));
    }

    #[test]
    fn sw_7444_bespoke_step_cache_fails_closed_on_invalid_or_unsupported_routes() {
        // Absent / disabled resolves to Ok(None) even on unsupported routes.
        let off = json!({
            "model": "flux2_klein_9b",
            "advanced": { "stepCache": { "enabled": false, "threshold": 0.15 } }
        });
        let off_req =
            ImageRequest::from_resolved(off.as_object().unwrap(), off.as_object().unwrap())
                .unwrap();
        assert_eq!(resolve_bespoke_step_cache(&off_req).unwrap(), None);
        assert!(reject_bespoke_step_cache(&off_req, "Candle FLUX.2-dev edit").is_ok());

        // Supported multi-step flux2_dev resolves cleanly, and reject_bespoke_step_cache fails
        // closed with an explicit InvalidPayload on routes whose engine request lacks step_cache.
        let active_dev = json!({
            "model": "flux2_dev",
            "advanced": {
                "stepCache": { "enabled": true, "strategy": "tea_cache", "threshold": 0.15 }
            }
        });
        let dev_req = ImageRequest::from_resolved(
            active_dev.as_object().unwrap(),
            active_dev.as_object().unwrap(),
        )
        .unwrap();
        let cfg = resolve_bespoke_step_cache(&dev_req)
            .unwrap()
            .expect("active flux2_dev step_cache");
        assert_eq!(cfg.strategy, gen_core::StepCacheStrategy::TeaCache);
        assert_eq!(cfg.threshold, 0.15);

        let err = reject_bespoke_step_cache(&dev_req, "Candle FLUX.2-dev edit").unwrap_err();
        assert!(
            matches!(err, crate::WorkerError::InvalidPayload(ref msg) if msg.contains("Candle FLUX.2-dev edit")),
            "expected InvalidPayload naming route, got {err:?}"
        );

        // Distilled flux2_klein_9b fails closed via resolve_bespoke_step_cache.
        let active_klein = json!({
            "model": "flux2_klein_9b",
            "advanced": {
                "stepCache": { "enabled": true, "strategy": "first_block_cache", "threshold": 0.12 }
            }
        });
        let klein_req = ImageRequest::from_resolved(
            active_klein.as_object().unwrap(),
            active_klein.as_object().unwrap(),
        )
        .unwrap();
        let err = resolve_bespoke_step_cache(&klein_req).unwrap_err();
        assert!(
            matches!(err, crate::WorkerError::InvalidPayload(ref msg) if msg.contains("distilled")),
            "expected distilled refusal, got {err:?}"
        );
    }
}
