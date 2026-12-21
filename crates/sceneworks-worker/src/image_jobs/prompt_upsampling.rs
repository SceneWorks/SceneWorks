//! Tensor-neutral FLUX 3 prompt-upsampling composition and provenance. The same functions run
//! in both native production lanes; CPU tests exercise them without linking a CUDA/MLX bundle.

#[cfg(all(test, native_lane))]
use super::events::consume_gen_events;
#[cfg(test)]
use super::parse_prompt_enhancement_fields;
#[cfg(all(test, native_lane))]
use super::stream::GenEvent;
use super::ImageRequest;
use crate::Settings;
use crate::WorkerError;
use crate::WorkerResult;
use gen_core::{LoadSpec, WeightsSource};
use gen_core_flux3::pup::{
    UpsampleMode, MAX_EFFECTIVE_CAPTION_CHARS as PROMPT_ENHANCE_MAX_EFFECTIVE_CHARS,
};
use serde_json::{json, Value};
const PROMPT_ENHANCE_MAX_REASON_CHARS: usize = 512;
/// Four characters per token of the MOSS enhancer's 32768-token ceiling.
const MOSS_MAX_EFFECTIVE_CHARS: usize = 131_072;
/// The report modes of MOSS's in-job enhancer: a caption it generated, or one a replay recorded.
fn is_moss_mode(mode: &str) -> bool {
    matches!(mode, "moss_caption" | "moss_recorded_caption")
}

/// Optional prompt-enhancement settings resolved from a job request's `advanced` block and threaded
/// into a [`gen_core::GenerationRequest`] (sc-6135). Mirrors the LTX-2.3 video path (`advanced.enhancePrompt` /
/// `enhanceTemperature` / `enhanceMaxTokens`). FLUX.2-dev owns its integrated Mistral3 enhancer;
/// FLUX 3 Image Klein owns a separately provisioned optional Qwen3.5 VLM (sc-26238). API/worker
/// route checks fail closed for other engines; manifest `ui.promptEnhance` controls the existing
/// Image Studio toggle. Disabled requests do not attach the optional FLUX 3 component.

#[derive(Clone, Default)]
pub(crate) struct PromptEnhance {
    pub(super) enabled: bool,
    pub(super) temperature: Option<f32>,
    pub(super) max_tokens: Option<u32>,
}

impl PromptEnhance {
    #[cfg(native_lane)]
    pub(crate) fn from_resolved(request: &ImageRequest) -> WorkerResult<Self> {
        let (enabled, temperature, max_tokens) =
            super::resolved_prompt_enhancement_fields(request)?;
        Ok(Self {
            enabled,
            temperature,
            max_tokens,
        })
    }

    /// Resolve from a job request's `advanced` settings without truthy/string coercions. These
    /// values drive a native LLM sampler and therefore have one typed, bounded contract shared with
    /// the API and inference providers.
    #[cfg(test)]
    pub(crate) fn from_advanced(
        model_id: &str,
        advanced: &serde_json::Map<String, Value>,
    ) -> WorkerResult<Self> {
        let (enabled, temperature, max_tokens) =
            parse_prompt_enhancement_fields(model_id, advanced)?;
        Ok(Self {
            enabled,
            temperature,
            max_tokens,
        })
    }

    /// Write the resolved enhancement settings onto a `GenerationRequest`.
    pub(super) fn apply(
        &self,
        request: &mut gen_core::GenerationRequest,
        prompt_enhancement: gen_core::PromptEnhancementSink,
    ) {
        request.enhance_prompt = self.enabled;
        request.enhance_temperature = self.temperature;
        request.enhance_max_tokens = self.max_tokens;
        request.prompt_enhancement = if self.enabled {
            prompt_enhancement
        } else {
            gen_core::PromptEnhancementSink::default()
        };
    }
}

/// Stage FLUX 3's separately installed optional VLM only for an enabled request. This must run
/// before memory admission and cache identity on both native backends: a plain render never
/// requires or pays for it, and an enabled request never silently falls back to a missing model.
pub(super) fn attach_prompt_upsampler(
    spec: LoadSpec,
    engine_id: &str,
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<LoadSpec> {
    if !matches!(engine_id, "flux3_klein" | "flux3_klein_base")
        || !request.advanced_bool("enhancePrompt").unwrap_or(false)
    {
        return Ok(spec);
    }
    use gen_core_flux3::pup::{
        UpsamplePackage, UPSAMPLER_COMPONENT, UPSAMPLER_REPO, UPSAMPLER_REVISION,
    };
    let manifest = Value::Object(request.model_manifest_entry.clone());
    let declared = manifest
        .get("downloads")
        .and_then(Value::as_array)
        .and_then(|downloads| {
            downloads.iter().find(|download| {
                download.get("coRequisite").and_then(Value::as_bool) == Some(true)
                    && download.get("componentId").and_then(Value::as_str)
                        == Some(UPSAMPLER_COMPONENT)
            })
        });
    if !declared.is_some_and(|download| {
        download.get("repo").and_then(Value::as_str) == Some(UPSAMPLER_REPO)
            && download.get("revision").and_then(Value::as_str) == Some(UPSAMPLER_REVISION)
    }) {
        return Err(WorkerError::InvalidPayload(format!(
            "FLUX 3 enhancement requires the pinned optional {UPSAMPLER_COMPONENT} component: {UPSAMPLER_REPO} @ {UPSAMPLER_REVISION}; refresh the model catalog"
        )));
    }
    let dir = if request.portable_aux.has_paths() {
        request
            .portable_aux
            .path(UPSAMPLER_COMPONENT)
            .map(std::path::Path::to_path_buf)
            .ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "portable FLUX 3 prompt upsampler is not bound".to_owned(),
                )
            })?
    } else {
        crate::model_jobs::flux3_prompt_upsampler_snapshot(&settings.data_dir)
            .ok_or_else(|| WorkerError::InvalidPayload(format!(
                "Install or reinstall FLUX 3 Prompt Upsampler ({UPSAMPLER_REPO} @ {UPSAMPLER_REVISION}) in Models: its exact receipt, complete inventory and contained files must verify before enabling Enhance prompt; or turn enhancement off"
            )))?
    };
    UpsamplePackage::check(&dir).map_err(|error| crate::provider_error(error, |error| WorkerError::InvalidPayload(format!(
        "FLUX 3 prompt_upsampler is incomplete or incompatible: {error}; reinstall FLUX 3 Prompt Upsampler or turn enhancement off"
    ))))?;
    Ok(spec.with_component(UPSAMPLER_COMPONENT, WeightsSource::Dir(dir)))
}

#[cfg(test)]
pub(super) fn prompt_enhancement_fact(
    report: gen_core::PromptEnhancementReport,
    requested_prompt: &str,
) -> WorkerResult<Value> {
    prompt_enhancement_fact_for_model(report, requested_prompt, "flux2_dev")
}

pub(crate) fn prompt_enhancement_fact_for_model(
    report: gen_core::PromptEnhancementReport,
    requested_prompt: &str,
    model: &str,
) -> WorkerResult<Value> {
    if report.original_prompt != requested_prompt {
        return Err(WorkerError::Engine(
            "prompt-enhancement report original_prompt did not match the per-image request"
                .to_owned(),
        ));
    }
    let moss = sceneworks_core::moss_image::is_moss(model);
    // MOSS captions are bounded by the enhancer's own token budget (up to 32768 tokens), not by
    // FLUX 3's upsampler caption limit.
    let max_chars = if moss {
        MOSS_MAX_EFFECTIVE_CHARS
    } else {
        PROMPT_ENHANCE_MAX_EFFECTIVE_CHARS
    };
    if report.effective_prompt.trim().is_empty()
        || report.effective_prompt.chars().count() > max_chars
    {
        return Err(WorkerError::Engine(format!(
            "prompt-enhancement report effective_prompt must contain 1..={max_chars} characters"
        )));
    }
    let (outcome, fallback_reason) = match report.outcome {
        gen_core::PromptEnhancementOutcome::Enhanced => {
            if report.fallback_reason.is_some() {
                return Err(WorkerError::Engine(
                    "enhanced prompt report unexpectedly carried a fallback reason".to_owned(),
                ));
            }
            // A known PUP mode records that the VLM ran and its answer was accepted; an
            // already-rich prompt can validly be returned unchanged. Keep the legacy single-mode
            // FLUX.2 guard, and never trust arbitrary user-provided mode/report metadata.
            if report.effective_prompt == report.original_prompt
                && !(moss && report.mode.as_deref().is_some_and(is_moss_mode))
                && report
                    .mode
                    .as_deref()
                    .and_then(UpsampleMode::from_system_key)
                    .is_none()
            {
                return Err(WorkerError::Engine(
                    "enhanced prompt report did not rewrite the original prompt".to_owned(),
                ));
            }
            ("enhanced", None)
        }
        gen_core::PromptEnhancementOutcome::Fallback => {
            // FLUX 3's native aspect-ratio bypass still appends the trusted locked canvas
            // table. Legacy FLUX.2 has no locked annotations and must preserve the prompt exactly.
            let expected = match report.locked_annotations.as_deref() {
                Some(rows) if matches!(model, "flux3_klein" | "flux3_klein_base") => {
                    let rows = gen_core_flux3::pup::loads(rows).map_err(|error| {
                        WorkerError::Engine(format!("invalid fallback locked annotations: {error}"))
                    })?;
                    if !rows.as_array().is_some_and(|rows| !rows.is_empty()) {
                        return Err(WorkerError::Engine(
                            "fallback locked annotations must be a nonempty array".to_owned(),
                        ));
                    }
                    format!(
                        "{} {}",
                        gen_core_flux3::pup::py_rstrip(&report.original_prompt),
                        gen_core_flux3::pup::dumps(&rows)
                    )
                }
                _ => report.original_prompt.clone(),
            };
            if report.effective_prompt != expected {
                return Err(WorkerError::Engine(
                    "fallback prompt report did not preserve the canonical original prompt and locked annotations".to_owned(),
                ));
            }
            let reason = report
                .fallback_reason
                .as_deref()
                .map(str::trim)
                .filter(|reason| {
                    !reason.is_empty()
                        && reason.chars().count() <= PROMPT_ENHANCE_MAX_REASON_CHARS
                        && !reason.chars().any(char::is_control)
                })
                .ok_or_else(|| {
                    WorkerError::Engine(
                        "fallback prompt report did not carry a safe bounded reason".to_owned(),
                    )
                })?;
            ("fallback", Some(reason.to_owned()))
        }
        gen_core::PromptEnhancementOutcome::Absent
            if model == sceneworks_core::image_request::ideogram46::ID
                && report.effective_prompt == report.original_prompt
                && report.original_prompt.trim_start().starts_with('{')
                && report.fallback_reason.is_none()
                && report.mode.is_none()
                && report.locked_annotations.is_none() =>
        {
            ("absent", None)
        }
        gen_core::PromptEnhancementOutcome::Absent => {
            return Err(WorkerError::Engine(
                "enabled prompt enhancement reported an absent outcome".to_owned(),
            ));
        }
    };
    let mut fact = json!({
        "outcome": outcome,
        "originalPrompt": report.original_prompt,
        "effectivePrompt": report.effective_prompt,
        "fallbackReason": fallback_reason,
    });
    if let Some(mode) = report.mode {
        let allowed = if model == sceneworks_core::image_request::ideogram46::ID {
            matches!(mode.as_str(), "text_to_image" | "image_to_image")
        } else if moss {
            is_moss_mode(&mode)
        } else {
            matches!(mode.as_str(), "t2i" | "i2i" | "t2i_bbox" | "i2i_bbox")
        };
        if !allowed {
            return Err(WorkerError::Engine(
                "prompt-enhancement report carried an unknown mode".to_owned(),
            ));
        }
        fact["mode"] = Value::String(mode);
    }
    if let Some(rows) = report.locked_annotations {
        if rows.chars().count() > PROMPT_ENHANCE_MAX_EFFECTIVE_CHARS
            || !gen_core_flux3::pup::loads(&rows).is_ok_and(|value| value.as_array().is_some())
        {
            return Err(WorkerError::Engine(
                "prompt-enhancement locked annotations must be a bounded JSON array".to_owned(),
            ));
        }
        // Keep the exact canvas-row text; parsing/reformatting would discard reproducibility bytes.
        fact["lockedAnnotations"] = Value::String(rows);
    }
    Ok(fact)
}

/// Coalesce per-token VLM callbacks before posting progress. The independent heartbeat/cancel
/// interval remains active even between these updates; no diffusion step is synthesized.
#[cfg(test)]
pub(super) use crate::generation_lane::consumer::publish_upsampling_progress;

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core_flux3::pup::{
        UPSAMPLER_COMPONENT, UPSAMPLER_REPO, UPSAMPLER_REQUIRED_FILES, UPSAMPLER_REVISION,
    };
    use std::path::{Path, PathBuf};

    fn setup() -> (tempfile::TempDir, Settings, crate::test_env::EnvVars) {
        let env = crate::test_env::EnvVars::set(&[
            ("HF_HOME", ""),
            ("HF_HUB_CACHE", ""),
            ("HUGGINGFACE_HUB_CACHE", ""),
        ]);
        let root = tempfile::Builder::new()
            .prefix(&format!("sc26238-{}-", std::process::id()))
            .tempdir()
            .unwrap();
        let settings = Settings {
            data_dir: root.path().to_path_buf(),
            ..crate::test_env::offline_settings()
        };
        (root, settings, env)
    }

    fn request(enabled: bool) -> ImageRequest {
        let payload = json!({
            "model": "flux3_klein", "mode": "text_to_image", "prompt": "a fox",
            "advanced": { "enhancePrompt": enabled },
            "modelManifestEntry": { "downloads": [{
                "provider": "huggingface", "repo": UPSAMPLER_REPO, "revision": UPSAMPLER_REVISION,
                "coRequisite": true, "componentId": UPSAMPLER_COMPONENT, "required": "soft", "files": []
            }] }
        });
        let authored = payload.as_object().unwrap();
        ImageRequest::from_resolved(authored, authored).unwrap()
    }

    fn spec() -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir(PathBuf::from("/unused-image-backbone")))
    }

    fn package_shape(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        // File-presence fixture only: never load these marker weights/tokenizer. The inference
        // native miniature tests independently prove that the real package loaders execute.
        for name in UPSAMPLER_REQUIRED_FILES {
            std::fs::write(dir.join(name), b"fixture").unwrap();
        }
        std::fs::write(
            dir.join("config.json"),
            br#"{"model_type":"qwen3_5","vision_config":{}}"#,
        )
        .unwrap();
    }

    fn receipt_fixture(settings: &Settings, snapshot: &Path, revision: &str) -> PathBuf {
        fn members(root: &Path, dir: &Path, files: &mut Vec<String>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    members(root, &path, files);
                } else {
                    files.push(
                        path.strip_prefix(root)
                            .unwrap()
                            .to_str()
                            .unwrap()
                            .replace('\\', "/"),
                    );
                }
            }
        }
        let mut files = Vec::new();
        members(snapshot, snapshot, &mut files);
        files.sort();
        let marker = settings
            .data_dir
            .join("models")
            .join(crate::paths::safe_download_dir("flux3_image_klein_pup"))
            .join(crate::INSTALL_MARKER);
        std::fs::create_dir_all(marker.parent().unwrap()).unwrap();
        std::fs::write(&marker, serde_json::to_vec(&json!({
            "schemaVersion": 2, "repo": UPSAMPLER_REPO, "modelId": "flux3_image_klein_pup",
            "variant": "default", "snapshotRevision": revision, "resolvedFiles": files,
            "artifactTreeStamp": crate::model_jobs::resolved_files_tree_stamp(snapshot, &files).unwrap(),
        })).unwrap()).unwrap();
        marker
    }

    #[test]
    fn bypass_and_other_engines_never_require_or_attach_the_optional_model() {
        let (_root, settings, _env) = setup();
        let mut bypass = request(false);
        bypass.model_manifest_entry.clear();
        assert!(
            attach_prompt_upsampler(spec(), "flux3_klein", &bypass, &settings)
                .unwrap()
                .components
                .is_empty()
        );
        assert!(
            attach_prompt_upsampler(spec(), "flux2_dev", &request(true), &settings)
                .unwrap()
                .components
                .is_empty()
        );
    }

    #[test]
    fn enabled_requests_resolve_only_the_frozen_complete_package_shape() {
        let (root, settings, _env) = setup();
        let repo = root
            .path()
            .join("cache/huggingface/hub/models--black-forest-labs--flux-3-image-klein-pup");
        let stale = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        package_shape(&repo.join("snapshots").join(stale));
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), stale).unwrap();
        let req = request(true);
        let missing = attach_prompt_upsampler(spec(), "flux3_klein", &req, &settings)
            .unwrap_err()
            .to_string();
        assert!(
            missing.contains("FLUX 3 Prompt Upsampler") && missing.contains("receipt"),
            "{missing}"
        );
        let pinned = repo.join("snapshots").join(UPSAMPLER_REVISION);
        package_shape(&pinned);
        assert!(
            attach_prompt_upsampler(spec(), "flux3_klein", &req, &settings).is_err(),
            "a directory named after the pin is not receipt proof"
        );
        receipt_fixture(&settings, &repo.join("snapshots").join(stale), stale);
        assert!(
            attach_prompt_upsampler(spec(), "flux3_klein", &req, &settings).is_err(),
            "another revision receipt cannot authorize the pinned package"
        );
        // Explicit synthetic receipt fixture: marker weights are never model-load authorization
        // outside this isolated data directory; production requires the downloader-owned receipt.
        receipt_fixture(&settings, &pinned, UPSAMPLER_REVISION);
        for engine_id in ["flux3_klein", "flux3_klein_base"] {
            let mut model_request = req.clone();
            model_request.model = engine_id.to_owned();
            model_request
                .advanced
                .insert("enhanceMaxTokens".to_owned(), json!(3_584));
            let prepared =
                attach_prompt_upsampler(spec(), engine_id, &model_request, &settings).unwrap();
            assert_eq!(prepared.components.len(), 1);
            assert_eq!(prepared.weights, spec().weights);
            let Some(WeightsSource::Dir(attached)) = prepared.components.get(UPSAMPLER_COMPONENT)
            else {
                panic!("component directory missing")
            };
            assert_eq!(
                attached.canonicalize().unwrap(),
                pinned.canonicalize().unwrap()
            );
        }
        std::fs::remove_file(pinned.join("chat_template.jinja")).unwrap();
        let incomplete = attach_prompt_upsampler(spec(), "flux3_klein", &req, &settings)
            .unwrap_err()
            .to_string();
        assert!(
            incomplete.contains("inventory") && incomplete.contains("reinstall"),
            "{incomplete}"
        );
        package_shape(&pinned);
        std::fs::write(
            pinned.join("config.json"),
            br#"{"model_type":"llama","vision_config":{}}"#,
        )
        .unwrap();
        receipt_fixture(&settings, &pinned, UPSAMPLER_REVISION);
        assert!(
            attach_prompt_upsampler(spec(), "flux3_klein", &req, &settings)
                .unwrap_err()
                .to_string()
                .contains("incompatible")
        );
        let mut unpinned = request(true);
        unpinned.model_manifest_entry.get_mut("downloads").unwrap()[0]["revision"] = json!("main");
        assert!(
            attach_prompt_upsampler(spec(), "flux3_klein", &unpinned, &settings)
                .unwrap_err()
                .to_string()
                .contains("pinned optional")
        );
    }

    #[test]
    fn pup_receipt_covers_every_consumed_weight_tokenizer_and_sidecar() {
        let (_root, settings, _env) = setup();
        let pinned = settings
            .data_dir
            .join(
                "cache/huggingface/hub/models--black-forest-labs--flux-3-image-klein-pup/snapshots",
            )
            .join(UPSAMPLER_REVISION);
        let system = gen_core_flux3::pup::SYSTEM_PROMPTS_FILE;
        for name in UPSAMPLER_REQUIRED_FILES.into_iter().chain([system]) {
            package_shape(&pinned);
            std::fs::write(pinned.join(system), b"receipted system prompt fixture").unwrap();
            receipt_fixture(&settings, &pinned, UPSAMPLER_REVISION);
            assert!(
                attach_prompt_upsampler(spec(), "flux3_klein", &request(true), &settings).is_ok(),
                "{name}: positive receipt control"
            );
            std::fs::write(pinned.join(name), b"changed after verified install").unwrap();
            assert!(
                attach_prompt_upsampler(spec(), "flux3_klein", &request(true), &settings).is_err(),
                "{name}: mutated consumed member must fail before load"
            );
        }
        package_shape(&pinned);
        std::fs::remove_file(pinned.join(system)).unwrap();
        receipt_fixture(&settings, &pinned, UPSAMPLER_REVISION);
        std::fs::write(pinned.join(system), b"unreceipted override").unwrap();
        assert!(
            attach_prompt_upsampler(spec(), "flux3_klein", &request(true), &settings).is_err(),
            "a newly added system override cannot bypass the inventory stamp"
        );
    }

    #[test]
    fn pup_receipt_rejects_added_shards_generation_config_and_other_unlisted_members() {
        let (_root, settings, _env) = setup();
        let pinned = settings
            .data_dir
            .join(
                "cache/huggingface/hub/models--black-forest-labs--flux-3-image-klein-pup/snapshots",
            )
            .join(UPSAMPLER_REVISION);
        package_shape(&pinned);
        for name in [
            "z-override.safetensors",
            "generation_config.json",
            "model.safetensors.index.json",
            "processor_config.json",
            ".unlisted-sidecar",
        ] {
            receipt_fixture(&settings, &pinned, UPSAMPLER_REVISION);
            assert!(
                attach_prompt_upsampler(spec(), "flux3_klein", &request(true), &settings).is_ok()
            );
            std::fs::write(pinned.join(name), br#"{"eos_token_id":[7,17]}"#).unwrap();
            assert!(
                attach_prompt_upsampler(spec(), "flux3_klein", &request(true), &settings).is_err(),
                "{name}: an unlisted discovered input cannot bypass the receipt"
            );
            receipt_fixture(&settings, &pinned, UPSAMPLER_REVISION);
            assert!(
                attach_prompt_upsampler(spec(), "flux3_klein", &request(true), &settings).is_ok(),
                "{name}: the complete genuine fixture inventory is accepted"
            );
            std::fs::write(pinned.join(name), b"changed receipted discovered member").unwrap();
            assert!(
                attach_prompt_upsampler(spec(), "flux3_klein", &request(true), &settings).is_err(),
                "{name}: newly covered members retain stamp validation"
            );
            std::fs::remove_file(pinned.join(name)).unwrap();
        }
    }

    #[test]
    fn pup_receipt_rejects_snapshot_directory_escape_before_load() {
        let (_root, settings, _env) = setup();
        let external = tempfile::tempdir().unwrap();
        package_shape(external.path());
        let pinned = settings
            .data_dir
            .join(
                "cache/huggingface/hub/models--black-forest-labs--flux-3-image-klein-pup/snapshots",
            )
            .join(UPSAMPLER_REVISION);
        std::fs::create_dir_all(pinned.parent().unwrap()).unwrap();
        #[cfg(windows)]
        assert!(std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(pinned.to_string_lossy().replace('/', "\\"))
            .arg(external.path().to_string_lossy().replace('/', "\\"))
            .status()
            .unwrap()
            .success());
        #[cfg(unix)]
        std::os::unix::fs::symlink(external.path(), &pinned).unwrap();
        receipt_fixture(&settings, &pinned, UPSAMPLER_REVISION);
        assert!(attach_prompt_upsampler(spec(), "flux3_klein", &request(true), &settings).is_err(), "even a stamped inventory cannot authorize a snapshot redirected outside its repository");
    }

    #[test]
    fn pup_receipt_rejects_receipted_shard_through_directory_escape() {
        let (_root, settings, _env) = setup();
        let external = tempfile::tempdir().unwrap();
        std::fs::write(
            external.path().join("z-override.safetensors"),
            b"external shard fixture",
        )
        .unwrap();
        let pinned = settings
            .data_dir
            .join(
                "cache/huggingface/hub/models--black-forest-labs--flux-3-image-klein-pup/snapshots",
            )
            .join(UPSAMPLER_REVISION);
        package_shape(&pinned);
        let escape = pinned.join("escaped");
        #[cfg(windows)]
        assert!(std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(escape.to_string_lossy().replace('/', "\\"))
            .arg(external.path().to_string_lossy().replace('/', "\\"))
            .status()
            .unwrap()
            .success());
        #[cfg(unix)]
        std::os::unix::fs::symlink(external.path(), &escape).unwrap();
        receipt_fixture(&settings, &pinned, UPSAMPLER_REVISION);
        assert!(
            attach_prompt_upsampler(spec(), "flux3_klein", &request(true), &settings).is_err(),
            "a listed and stamped shard must still remain in the snapshot or its own HF blob store"
        );
    }

    #[test]
    fn caption_metadata_preserves_mode_and_exact_locked_json_without_changing_legacy_facts() {
        let rows = "[ {\"id\":\"obj_1\", \"bbox\":[1,2,3,4], \"desc\":\"locked\"} ]";
        for mode in ["t2i", "i2i", "t2i_bbox", "i2i_bbox"] {
            let report = gen_core::PromptEnhancementReport::enhanced("a fox", "a red fox <obj_1>")
                .with_mode(mode)
                .with_locked_annotations(rows);
            let fact = prompt_enhancement_fact(report, "a fox").unwrap();
            assert_eq!(fact["mode"], mode);
            assert_eq!(fact["lockedAnnotations"], rows);
            assert_eq!(fact["originalPrompt"], "a fox");
            assert_eq!(fact["effectivePrompt"], "a red fox <obj_1>");
        }
        let legacy = prompt_enhancement_fact(
            gen_core::PromptEnhancementReport::enhanced("a fox", "a red fox"),
            "a fox",
        )
        .unwrap();
        assert!(legacy.get("mode").is_none() && legacy.get("lockedAnnotations").is_none());
        assert_eq!(legacy["outcome"], "enhanced");
        for report in [
            gen_core::PromptEnhancementReport::enhanced("another prompt", "a red fox"),
            gen_core::PromptEnhancementReport::enhanced("a fox", "a fox"),
            gen_core::PromptEnhancementReport::absent("a fox"),
            gen_core::PromptEnhancementReport::enhanced("a fox", "a red fox").with_mode("unknown"),
            gen_core::PromptEnhancementReport::enhanced("a fox", "a red fox")
                .with_locked_annotations("{}"),
        ] {
            assert!(prompt_enhancement_fact(report, "a fox").is_err());
        }
        let fallback = prompt_enhancement_fact(
            gen_core::PromptEnhancementReport::fallback("a fox", "reference_aspect_ratio"),
            "a fox",
        )
        .unwrap();
        assert_eq!(fallback["effectivePrompt"], "a fox");
        assert_eq!(fallback["fallbackReason"], "reference_aspect_ratio");
    }

    #[test]
    fn request_token_limits_share_sdk_model_policy_without_clamping() {
        for (model, limit) in [
            ("flux2_dev", 2_048),
            ("ltx_2_3", 2_048),
            ("flux3_klein_alias", 2_048),
            ("flux3_klein", 3_584),
            ("flux3_klein_base", 3_584),
        ] {
            assert_eq!(crate::prompt_enhancement_max_tokens(model), limit);
            let export_limit = sceneworks_core::sga_capabilities::macos_mlx()
                .routes
                .get(model)
                .and_then(|route| route.capabilities.max_enhance_tokens)
                .unwrap_or(gen_core::generator::MAX_ENHANCE_TOKENS);
            assert_eq!(u64::from(export_limit), limit);
            for tokens in [0, 2_048, 2_049, 3_584, 3_585] {
                let advanced = json!({"enhancePrompt": true, "enhanceMaxTokens": tokens});
                let parsed = parse_prompt_enhancement_fields(model, advanced.as_object().unwrap());
                assert_eq!(
                    parsed.is_ok(),
                    tokens > 0 && tokens <= limit,
                    "{model}: {tokens}"
                );
                if let Ok((enabled, _, max_tokens)) = parsed {
                    assert!(enabled);
                    assert_eq!(
                        max_tokens,
                        Some(tokens as u32),
                        "never silently clamp a request"
                    );
                }
            }
            for enabled in [false, true] {
                let advanced = json!({"enhancePrompt": enabled});
                let parsed =
                    parse_prompt_enhancement_fields(model, advanced.as_object().unwrap()).unwrap();
                assert_eq!(parsed, (enabled, None, None));
            }
            let disabled = json!({"enhancePrompt": false, "enhanceMaxTokens": limit});
            assert!(parse_prompt_enhancement_fields(model, disabled.as_object().unwrap()).is_err());
        }
    }

    #[test]
    fn raw_absent_tuning_reaches_native_options_and_frozen_pup_budget() {
        use gen_core_flux3::pup::{self, UpsampleDecision, UpsampleOptions, UpsamplerInput};
        let root = tempfile::Builder::new()
            .prefix(&format!("sc26238-budget-{}-", std::process::id()))
            .tempdir()
            .unwrap();
        package_shape(root.path());
        // A two-token CPU-only tokenizer/template fixture exercises real package budgeting,
        // not model execution. The frozen contract suite separately tests full chat templates.
        std::fs::write(root.path().join("tokenizer.json"), serde_json::to_vec(&json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "budget": 1}, "unk_token": "[UNK]"}
        })).unwrap()).unwrap();
        std::fs::write(root.path().join("chat_template.jinja"), "budget").unwrap();
        let prompts = pup::SystemPrompts::builtin();
        std::fs::write(
            root.path().join("system_prompts.json"),
            serde_json::to_vec(&json!({
                "t2i": prompts.t2i, "i2i": prompts.i2i,
                "t2i_bbox": prompts.t2i_bbox, "i2i_bbox": prompts.i2i_bbox
            }))
            .unwrap(),
        )
        .unwrap();
        let package = pup::UpsamplePackage::open(root.path()).unwrap();
        for model in ["flux3_klein", "flux3_klein_base", "flux2_dev"] {
            for enabled in [false, true] {
                let advanced = json!({"enhancePrompt": enabled});
                let parsed =
                    PromptEnhance::from_advanced(model, advanced.as_object().unwrap()).unwrap();
                let mut native = gen_core::GenerationRequest {
                    prompt: "as typed".to_owned(),
                    ..Default::default()
                };
                parsed.apply(&mut native, gen_core::PromptEnhancementSink::default());
                let options = UpsampleOptions::from_generation_request(&native);
                assert_eq!(
                    options.max_tokens, None,
                    "{model}: preserve the model's absent default"
                );
                assert_eq!(options.temperature, None);
                assert_eq!(native.enhance_prompt, enabled);
                if model == "flux2_dev" {
                    continue;
                } // Its untouched native default is 512, not PUP.
                let input = UpsamplerInput {
                    prompt: native.prompt.clone(),
                    references: vec![],
                    boxes: None,
                    mode: UpsampleMode::Text,
                    bypass: !native.enhance_prompt,
                };
                match pup::decide(&input, &package, &options).unwrap() {
                    UpsampleDecision::Run(plan) => assert_eq!(plan.max_new_tokens, 3_584),
                    UpsampleDecision::Bypass(outcome) => assert_eq!(outcome.caption, "as typed"),
                }
                if enabled {
                    for max_tokens in [2, 3_584] {
                        let advanced =
                            json!({"enhancePrompt": true, "enhanceMaxTokens": max_tokens});
                        PromptEnhance::from_advanced(model, advanced.as_object().unwrap())
                            .unwrap()
                            .apply(&mut native, gen_core::PromptEnhancementSink::default());
                        let options = UpsampleOptions::from_generation_request(&native);
                        assert_eq!(options.max_tokens, Some(max_tokens));
                        let UpsampleDecision::Run(plan) =
                            pup::decide(&input, &package, &options).unwrap()
                        else {
                            panic!("enabled explicit request must run");
                        };
                        assert_eq!(plan.max_new_tokens, max_tokens);
                    }
                }
            }
        }
    }

    fn producer_plan(
        locked: Option<Vec<gen_core_flux3::pup::JsonValue>>,
    ) -> gen_core_flux3::pup::UpsamplePlan {
        gen_core_flux3::pup::UpsamplePlan {
            mode: if locked.is_some() {
                UpsampleMode::TextWithBoxes
            } else {
                UpsampleMode::Text
            },
            original_prompt: "already rich".to_owned(),
            system_prompt: String::new(),
            user_text: String::new(),
            locked,
            references: vec![],
            max_new_tokens: gen_core_flux3::pup::MAX_TOKENS,
        }
    }

    fn produce_then_persist(
        plan: &gen_core_flux3::pup::UpsamplePlan,
        raw: &str,
    ) -> WorkerResult<Value> {
        let outcome = plan.finish(raw).map_err(|error| {
            crate::provider_error(error, |error| {
                WorkerError::InvalidPayload(error.to_string())
            })
        })?;
        prompt_enhancement_fact(outcome.report, &plan.original_prompt)
    }

    #[test]
    fn actual_pup_producer_unchanged_success_is_accepted_by_production_persistence() {
        let plan = producer_plan(None);
        let outcome = plan.finish("already rich").unwrap();
        assert_eq!(
            outcome.report.outcome,
            gen_core::PromptEnhancementOutcome::Enhanced
        );
        assert_eq!(outcome.report.fallback_reason, None);
        let fact = prompt_enhancement_fact(outcome.report, &plan.original_prompt).unwrap();
        assert_eq!(fact["originalPrompt"], "already rich");
        assert_eq!(fact["effectivePrompt"], "already rich");
        assert_eq!(fact["outcome"], "enhanced");
        assert!(fact["fallbackReason"].is_null());
    }

    #[test]
    fn actual_pup_producer_and_persistence_share_unicode_and_complete_locked_caption_bound() {
        use gen_core_flux3::pup::{self, JsonValue, MAX_EFFECTIVE_CAPTION_CHARS};
        let plan = producer_plan(None);
        let edge = "界".repeat(MAX_EFFECTIVE_CAPTION_CHARS);
        assert_eq!(edge.len(), MAX_EFFECTIVE_CAPTION_CHARS * 3);
        assert_eq!(
            produce_then_persist(&plan, &edge).unwrap()["effectivePrompt"],
            edge
        );
        assert!(produce_then_persist(&plan, &format!("界{edge}"))
            .unwrap_err()
            .to_string()
            .contains("effective caption"));
        let locked = pup::loads(r#"[{"id":"obj_1","bbox":[10,20,30,40],"desc":"locked"}]"#)
            .unwrap()
            .as_array()
            .unwrap()
            .to_vec();
        let baseline = pup::reconcile("scene <obj_1>", &locked).unwrap();
        let padding = MAX_EFFECTIVE_CAPTION_CHARS - baseline.chars().count();
        let raw_edge = format!("{}scene <obj_1>", "界".repeat(padding));
        let plan = producer_plan(Some(locked.clone()));
        let outcome = plan.finish(&raw_edge).unwrap();
        assert_eq!(outcome.caption.chars().count(), MAX_EFFECTIVE_CAPTION_CHARS);
        let rows = pup::dumps(&JsonValue::Array(locked.clone()));
        assert!(outcome.caption.ends_with(&rows));
        let fact = prompt_enhancement_fact(outcome.report, &plan.original_prompt).unwrap();
        assert_eq!(fact["lockedAnnotations"], rows);
        assert!(produce_then_persist(&plan, &format!("界{raw_edge}"))
            .unwrap_err()
            .to_string()
            .contains("effective caption"));
        assert_eq!(
            plan.locked.as_ref().unwrap(),
            &locked,
            "no locked rows were truncated or rewritten"
        );
    }

    #[cfg(native_lane)]
    #[test]
    fn native_progress_bridge_keeps_upsampling_separate_from_denoise_steps() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(2);
        crate::image_jobs::stream::send_gen_progress(
            &tx,
            3,
            gen_core::Progress::Upsampling {
                tokens: 17,
                max_tokens: 73,
            },
        );
        match rx.try_recv().unwrap() {
            crate::image_jobs::stream::GenEvent::Upsampling {
                index: 3,
                tokens: 17,
                max_tokens: 73,
            } => {}
            _ => panic!("upsampling must not become a denoise step"),
        }
        assert!(rx.try_recv().is_err());
    }

    // Production image consumer + HTTP API seam, with tensor-free provider events.
    #[cfg(native_lane)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn flux3_saved_provenance_and_progress_use_only_the_per_image_provider_report() {
        use crate::image_jobs::*;
        for (model, backend) in [("flux3_klein", "candle"), ("flux3_klein_base", "mlx")] {
            for mode in ["t2i", "i2i", "t2i_bbox", "i2i_bbox"] {
                let dir = tempfile::tempdir().unwrap();
                let project = dir.path().join("project");
                std::fs::create_dir_all(project.join("assets/images")).unwrap();
                let payload = json!({"projectId":"p", "model":model, "mode":"text_to_image",
                    "prompt":"a fox", "width":64, "height":64, "seed":17,
                    "advanced":{"enhancePrompt":true, "promptEnhancement":{"effectivePrompt":"forged"}}});
                let request = ImageRequest::from_resolved(
                    payload.as_object().unwrap(),
                    payload.as_object().unwrap(),
                )
                .unwrap();
                let plan = ImagePlan::with_count(&request, 1, None);
                let (url, posts) = crate::tests::spawn_no_user_cancel_capture_stub().await;
                let mut settings = crate::tests::test_settings(url.clone(), None);
                settings.api_url = url.clone();
                assert_eq!(settings.api_url, url, "use only the owned API stub");
                let api = ApiClient::new(&settings);
                let job: JobSnapshot =
                    serde_json::from_value(crate::tests::job_snapshot_json("job-1", false))
                        .unwrap();
                let rows = "[ {\"id\":\"obj_1\", \"bbox\":[1,2,3,4], \"desc\":\"locked\"} ]";
                let report =
                    gen_core::PromptEnhancementReport::enhanced("a fox", "a fox in snow <obj_1>")
                        .with_mode(mode)
                        .with_locked_annotations(rows);
                let (tx, rx) = tokio::sync::mpsc::channel(8);
                let blocking = crate::load_progress::spawn_blocking(move || {
                    for event in [
                        GenEvent::Upsampling {
                            index: 0,
                            tokens: 32,
                            max_tokens: 73,
                        },
                        GenEvent::PromptEnhancement {
                            index: 0,
                            expected_prompt: "a fox".to_owned(),
                            report,
                        },
                        GenEvent::Step {
                            index: 0,
                            current: 1,
                            total: 16,
                        },
                        GenEvent::Decoding { index: 0 },
                        GenEvent::Image {
                            index: 0,
                            seed: Some(17),
                            width: 64,
                            height: 64,
                            pixels: vec![128; 64 * 64 * 3],
                            face_likeness: None,
                        },
                    ] {
                        tx.blocking_send(event).unwrap();
                    }
                    Ok(())
                });
                let mut assets = Vec::new();
                consume_gen_events(
                    &api,
                    &settings,
                    &job,
                    &plan,
                    &project,
                    backend,
                    "flux3",
                    &request.advanced,
                    1,
                    rx,
                    CancelFlag::new(),
                    blocking,
                    &mut assets,
                )
                .await
                .unwrap();
                assert_eq!(assets.len(), 1);
                let fact = &assets[0]["rawAdapterSettings"]["promptEnhancement"];
                assert_eq!(fact["originalPrompt"], "a fox");
                assert_eq!(fact["effectivePrompt"], "a fox in snow <obj_1>");
                assert_eq!(fact["mode"], mode);
                assert_eq!(fact["lockedAnnotations"], rows);
                let posts = posts.lock().unwrap();
                for detail in ["enhancing prompt (32/73 tokens)", "step 1/16", "decoding"] {
                    assert!(
                        posts.iter().any(|post| post["message"]
                            .as_str()
                            .is_some_and(|message| message.contains(detail))),
                        "missing {detail}: {posts:?}"
                    );
                }
            }
        }
    }

    #[cfg(native_lane)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_aspect_fallback_with_layout_survives_real_consumer_but_not_annotation_tampering(
    ) {
        use crate::image_jobs::*;
        use gen_core_flux3::pup::{
            self, UpsampleDecision, UpsampleOptions, UpsamplePackage, UpsamplerInput,
        };
        let package_dir = tempfile::tempdir().unwrap();
        package_shape(package_dir.path());
        std::fs::write(package_dir.path().join("tokenizer.json"), serde_json::to_vec(&json!({
            "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
            "normalizer":null, "pre_tokenizer":{"type":"Whitespace"}, "post_processor":null, "decoder":null,
            "model":{"type":"WordLevel", "vocab":{"[UNK]":0,"budget":1}, "unk_token":"[UNK]"}
        })).unwrap()).unwrap();
        std::fs::write(package_dir.path().join("chat_template.jinja"), "budget").unwrap();
        let package = UpsamplePackage::open(package_dir.path()).unwrap();
        let input = UpsamplerInput {
            prompt: "move the vase  ".to_owned(),
            references: vec![pup::ReferenceImage::Rgb8 {
                width: 16,
                height: 4096,
                pixels: vec![127; 16 * 4096 * 3],
            }],
            boxes: Some(
                pup::BoxSpec::parse_list(
                    r#"[{"id":"obj_1","desc":"locked vase","bbox":[0.1,0.2,0.3,0.4]}]"#,
                )
                .unwrap(),
            ),
            mode: UpsampleMode::EditingWithBoxes,
            bypass: false,
        };
        let UpsampleDecision::Bypass(outcome) =
            pup::decide(&input, &package, &UpsampleOptions::default()).unwrap()
        else {
            panic!("extreme valid reference aspect must use native fallback");
        };
        assert_eq!(
            outcome.report.fallback_reason.as_deref(),
            Some("reference_aspect_ratio")
        );
        assert_ne!(outcome.caption, input.prompt);
        assert!(
            prompt_enhancement_fact(outcome.report.clone(), &input.prompt).is_err(),
            "FLUX.2 fallback remains original-prompt-only"
        );
        for tamper in ["none", "caption", "locked"] {
            let dir = tempfile::tempdir().unwrap();
            let payload = json!({"projectId":"p", "model":"flux3_klein", "mode":"edit_image",
                "prompt":input.prompt, "advanced":{"enhancePrompt":true}});
            let request = ImageRequest::from_resolved(
                payload.as_object().unwrap(),
                payload.as_object().unwrap(),
            )
            .unwrap();
            let plan = ImagePlan::with_count(&request, 1, None);
            let (url, _) = crate::tests::spawn_no_user_cancel_capture_stub().await;
            let mut settings = crate::tests::test_settings(url.clone(), None);
            settings.api_url = url.clone();
            assert_eq!(settings.api_url, url, "use only the owned API stub");
            let api = ApiClient::new(&settings);
            let job: JobSnapshot =
                serde_json::from_value(crate::tests::job_snapshot_json("job-1", false)).unwrap();
            let mut report = outcome.report.clone();
            if tamper == "caption" {
                report.effective_prompt = report
                    .effective_prompt
                    .replace("locked vase", "forged vase");
            }
            if tamper == "locked" {
                report.locked_annotations = report
                    .locked_annotations
                    .map(|rows| rows.replace("locked vase", "forged vase"));
            }
            let expected_prompt = input.prompt.clone();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            let blocking = crate::load_progress::spawn_blocking(move || {
                tx.blocking_send(GenEvent::PromptEnhancement {
                    index: 0,
                    expected_prompt,
                    report,
                })
                .unwrap();
                tx.blocking_send(GenEvent::Image {
                    index: 0,
                    seed: Some(17),
                    width: 64,
                    height: 64,
                    pixels: vec![128; 64 * 64 * 3],
                    face_likeness: None,
                })
                .unwrap();
                Ok(())
            });
            let mut assets = Vec::new();
            let result = consume_gen_events(
                &api,
                &settings,
                &job,
                &plan,
                dir.path(),
                "candle",
                "flux3",
                &request.advanced,
                1,
                rx,
                CancelFlag::new(),
                blocking,
                &mut assets,
            )
            .await;
            if tamper == "none" {
                result.unwrap();
                let fact = &assets[0]["rawAdapterSettings"]["promptEnhancement"];
                assert_eq!(fact["outcome"], "fallback");
                assert_eq!(fact["originalPrompt"], input.prompt);
                assert_eq!(fact["effectivePrompt"], outcome.caption);
                assert_eq!(
                    fact["lockedAnnotations"],
                    outcome.report.locked_annotations.clone().unwrap()
                );
            } else {
                assert!(
                    result.unwrap_err().to_string().contains("canonical"),
                    "{tamper}"
                );
                assert!(
                    assets.is_empty(),
                    "tampered annotations never reach asset persistence"
                );
            }
        }
    }

    #[cfg(native_lane)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn flux3_prefill_cancellation_stops_before_denoising_or_asset_writes() {
        use crate::image_jobs::*;
        let dir = tempfile::tempdir().unwrap();
        let payload = json!({"projectId":"p", "model":"flux3_klein", "mode":"text_to_image",
            "prompt":"a fox", "advanced":{"enhancePrompt":true}});
        let request =
            ImageRequest::from_resolved(payload.as_object().unwrap(), payload.as_object().unwrap())
                .unwrap();
        let plan = ImagePlan::with_count(&request, 1, None);
        let (url, posts) = crate::tests::spawn_analysis_cancel_stub().await;
        let mut settings = crate::tests::test_settings(url.clone(), None);
        settings.api_url = url.clone();
        assert_eq!(settings.api_url, url, "use only the owned API stub");
        settings.heartbeat_seconds = 5;
        let api = ApiClient::new(&settings);
        let job: JobSnapshot =
            serde_json::from_value(crate::tests::job_snapshot_json("job-1", false)).unwrap();
        let cancel = CancelFlag::new();
        let producer_cancel = cancel.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(2);
        let blocking = crate::load_progress::spawn(async move {
            tx.send(GenEvent::Upsampling {
                index: 0,
                tokens: 0,
                max_tokens: 73,
            })
            .await
            .unwrap();
            // Quiet prefill: no denoise step is necessary to honor the API cancel.
            while !producer_cancel.is_cancelled() {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            drop(tx);
            Ok(())
        });
        let mut assets = Vec::new();
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(8),
            consume_gen_events(
                &api,
                &settings,
                &job,
                &plan,
                dir.path(),
                "candle",
                "flux3",
                &request.advanced,
                1,
                rx,
                cancel.clone(),
                blocking,
                &mut assets,
            ),
        )
        .await
        .unwrap();
        assert!(matches!(result, Err(WorkerError::Canceled(_))));
        assert!(cancel.is_cancelled());
        assert!(assets.is_empty());
        let posts = posts.lock().unwrap();
        assert!(posts.iter().any(|post| post["status"] == "canceled"));
        assert!(!posts.iter().any(|post| post["message"]
            .as_str()
            .is_some_and(|message| message.contains("step 1/"))));
    }

    #[test]
    fn progress_is_coalesced_without_fabricating_denoise_steps() {
        assert!(publish_upsampling_progress(0, 64));
        assert!(!publish_upsampling_progress(1, 64));
        assert!(!publish_upsampling_progress(31, 64));
        assert!(publish_upsampling_progress(32, 64));
        assert!(!publish_upsampling_progress(33, 64));
        assert!(publish_upsampling_progress(63, 63));
        assert!(publish_upsampling_progress(64, 64));
    }
}
