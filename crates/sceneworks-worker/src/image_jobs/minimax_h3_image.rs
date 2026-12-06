//! MiniMax-H3-Image (SW-7100, feature SW-F363): the worker's half of the `minimax_h3_image`
//! text-to-image route on both native lanes.
//!
//! The engine (`mlx-gen-minimax-h3::h3_image`, `candle-gen-minimax-h3::image_model`) loads from a
//! `MiniMaxAI/MiniMax-H3-Image` snapshot ROOT holding `vae_diffusers/` and `tokenizer/`, and takes
//! two staged components:
//!
//! * `transformer_diffusers` — the tier's DiT directory. bf16 is the root's own
//!   `transformer_diffusers/` (nothing staged); q8/q4 are `{tier}/transformer_diffusers/` of the
//!   SceneWorks re-host (SW-7093).
//! * `text_encoder` — MiniMax-H3's OWN text encoder at the same tier (the catalog's tier-scoped
//!   `text_encoder` co-requisite rows are H3's rows verbatim), never a copy in this repository.
//!
//! So the tier names a directory that is NOT the load root. [`resolve_weights_dir`] returns the
//! TIER directory (bf16: the upstream snapshot root; q8/q4: `<re-host>/{tier}`), which is what the
//! shared down-tier ladder enumerates and [`tier_of_dir`] reads back, and [`attach_components`]
//! (called from the generic `attach_required_components` seam on every lane) re-roots the spec on
//! the upstream snapshot and stages both components. Repos and revisions come from the catalog
//! rows (E29), never from constants here; a `pendingArtifact` tier resolves to nothing.

use super::ImageRequest;
#[cfg(test)]
use crate::Value;
use crate::{JsonObject, Path, PathBuf, Settings, WorkerError, WorkerResult};
use gen_core::LoadSpec;
#[cfg(test)]
use gen_core::{Quant, WeightsSource};

#[cfg(native_lane)]
pub(crate) use sceneworks_core::minimax_h3_image::is_model;
#[cfg(any(test, native_lane))]
pub(crate) use sceneworks_core::minimax_h3_image::tier_of_dir;
#[cfg(test)]
use sceneworks_core::minimax_h3_image::{
    co_requisite_rows, primary_row, DIT_COMPONENT, MODEL_ID, TEXT_ENCODER_COMPONENT,
};

fn explicit_tier(request: &ImageRequest) -> WorkerResult<Option<&'static str>> {
    sceneworks_core::minimax_h3_image::explicit_tier_in(
        request.variant.as_deref(),
        &request.advanced,
    )
    .map_err(WorkerError::InvalidPayload)
}

/// The tier directory this request renders from (see the module docs): an explicit tier is honoured
/// or refused by name, never substituted; with none, the densest installed tier. `Ok(None)` when no
/// tier is installed and none was asked for, so the caller's ordinary "install the model" path owns
/// the error.
pub(crate) fn resolve_weights_dir(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PathBuf>> {
    resolve_tier_dir(
        &request.model_manifest_entry,
        &settings.data_dir,
        explicit_tier(request)?,
    )
}

/// The tier directory a render of `payload` (an image job payload carrying its
/// `modelManifestEntry`) loads, exactly as [`resolve_weights_dir`] resolves it.
#[cfg(test)]
pub(crate) fn render_tier_dir(
    payload: &JsonObject,
    data_dir: &Path,
) -> WorkerResult<Option<PathBuf>> {
    sceneworks_core::minimax_h3_image::render_tier_dir(payload, data_dir)
        .map_err(WorkerError::InvalidPayload)
}

/// [`resolve_weights_dir`] for a caller that already knows the explicit tier (or `None`): an
/// explicit tier is honoured or refused by name, never substituted; with none, the densest
/// installed tier. Shared with the H3-Image trainer (SW-7103), so training resolves the same tier
/// directory a render of the same selection would.
pub(crate) fn resolve_tier_dir(
    entry: &JsonObject,
    data_dir: &Path,
    explicit: Option<&str>,
) -> WorkerResult<Option<PathBuf>> {
    sceneworks_core::minimax_h3_image::resolve_tier_dir(entry, data_dir, explicit)
        .map_err(WorkerError::InvalidPayload)
}

/// Re-root a spec built on a [`resolve_weights_dir`] tier directory onto the upstream snapshot, and
/// stage the tier's DiT and MiniMax-H3's text encoder. The load quant names the staged tier (the
/// engine's on-disk `quantization` marker stays authoritative).
pub(crate) fn attach_components(
    spec: LoadSpec,
    entry: &JsonObject,
    settings: &Settings,
) -> WorkerResult<LoadSpec> {
    attach_components_in(spec, entry, &settings.data_dir)
}

/// [`attach_components`] against an app data directory.
fn attach_components_in(
    spec: LoadSpec,
    entry: &JsonObject,
    data_dir: &Path,
) -> WorkerResult<LoadSpec> {
    sceneworks_core::minimax_h3_image::attach_components_in(spec, entry, data_dir)
        .map_err(WorkerError::InvalidPayload)
}

/// The trainer's [`LoadSpec`] for a MiniMax-H3-Image LoRA/LoKr run (SW-7103).
pub(crate) fn training_load_spec(
    data_dir: &Path,
    explicit: Option<&str>,
) -> WorkerResult<LoadSpec> {
    sceneworks_core::minimax_h3_image::training_load_spec(data_dir, explicit)
        .map_err(WorkerError::InvalidPayload)
}

/// [`training_load_spec`] against an already-narrowed catalog entry.
#[cfg(test)]
fn training_load_spec_in(
    entry: &JsonObject,
    data_dir: &Path,
    explicit: Option<&str>,
) -> WorkerResult<LoadSpec> {
    sceneworks_core::minimax_h3_image::training_load_spec_in(entry, data_dir, explicit)
        .map_err(WorkerError::InvalidPayload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const IMAGE_REPO: &str = "MiniMaxAI/MiniMax-H3-Image";
    const IMAGE_REV: &str = "492fd8c4eca666f1085f57e30738c1e0d86b3439";

    fn shipped_entry() -> JsonObject {
        let manifest =
            sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
        let mut entry = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == MODEL_ID)
            .unwrap()
            .clone();
        sceneworks_core::model_artifacts::artifact_selection::retain_downloads_for_os(
            &mut entry,
            std::env::consts::OS,
        );
        entry.as_object().unwrap().clone()
    }

    /// Registers a private hub cache under the test's temp dir for `data`, so no resolution or
    /// fixture write can reach the real (shared) Hugging Face cache. Asserts that before returning.
    fn isolated_cache(
        temporary: &Path,
    ) -> (
        PathBuf,
        sceneworks_core::hf_home::test_support::CacheRootGuard,
    ) {
        let data = temporary.join("data");
        let hub = temporary.join("private-hub");
        let guard =
            sceneworks_core::hf_home::test_support::CacheRootGuard::new(data.clone(), hub.clone());
        let resolved = crate::huggingface_hub_cache_dir(&data);
        assert_eq!(resolved, hub, "the guard must override HF_HOME");
        assert!(
            resolved.starts_with(temporary),
            "synthetic snapshots must stay inside the guarded temporary root"
        );
        (data, guard)
    }

    fn snapshot(data: &Path, repo: &str, revision: &str) -> PathBuf {
        let dir = crate::huggingface_hub_cache_dir(data)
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

    fn settings(data: &Path) -> Settings {
        Settings::for_test(data.to_path_buf())
    }

    fn request(entry: &JsonObject, advanced: Value) -> ImageRequest {
        ImageRequest::from_payload(
            json!({
                "projectId": "p",
                "model": MODEL_ID,
                "prompt": "a lighthouse",
                "modelManifestEntry": entry,
                "advanced": advanced,
            })
            .as_object()
            .unwrap(),
        )
    }

    /// The hub revision the shipped q8/q4 rows pin: published, so no placeholder to rewrite.
    fn published_rehost_revision(entry: &JsonObject) -> String {
        let revisions: std::collections::BTreeSet<String> = ["q8", "q4"]
            .into_iter()
            .map(|tier| {
                let row = primary_row(entry, tier).expect("packed tier is published");
                assert_eq!(row["repo"], "SceneWorks/minimax-h3-image-mlx");
                row["revision"].as_str().unwrap().to_owned()
            })
            .collect();
        assert_eq!(revisions.len(), 1, "both packed tiers pin one revision");
        revisions.into_iter().next().unwrap()
    }

    /// The bf16 tier stages H3's dense text encoder and no DiT component (the root's own
    /// `transformer_diffusers/` is the tier); the packed tiers are published but not installed, so
    /// an explicit q4 pick is refused by name rather than substituted, and a tier the catalog still
    /// marks `pendingArtifact` is refused as not published.
    #[test]
    fn bf16_resolves_the_upstream_root_and_stages_h3s_text_encoder() {
        let temporary = tempfile::tempdir().unwrap();
        let (data, _guard) = isolated_cache(temporary.path());
        let settings = settings(&data);
        let entry = shipped_entry();
        let root = snapshot(&settings.data_dir, IMAGE_REPO, IMAGE_REV);
        assert!(root.starts_with(temporary.path()));
        let resolved = resolve_weights_dir(&request(&entry, json!({})), &settings).unwrap();
        assert_eq!(resolved, None, "nothing installed yet");
        for file in [
            "transformer_diffusers/config.json",
            "pdd_fused_heads.safetensors",
            "vae_diffusers/config.json",
            "tokenizer/tokenizer.json",
        ] {
            touch(root.join(file));
        }
        let te_row = co_requisite_rows(&entry, TEXT_ENCODER_COMPONENT)
            .find(|row| row["variant"] == "bf16")
            .unwrap()
            .clone();
        let te_snapshot = snapshot(
            &settings.data_dir,
            te_row["repo"].as_str().unwrap(),
            te_row["revision"].as_str().unwrap(),
        );
        touch(te_snapshot.join("text_encoder").join("config.json"));
        let resolved = resolve_weights_dir(&request(&entry, json!({})), &settings)
            .unwrap()
            .unwrap();
        assert_eq!(resolved, root);
        assert_eq!(tier_of_dir(&entry, &resolved), Some("bf16"));
        let spec = attach_components(
            LoadSpec::new(WeightsSource::Dir(resolved)),
            &entry,
            &settings,
        )
        .unwrap();
        assert!(matches!(&spec.weights, WeightsSource::Dir(dir) if *dir == root));
        assert_eq!(spec.quantize, None);
        assert!(matches!(
            spec.components.get(TEXT_ENCODER_COMPONENT),
            Some(WeightsSource::Dir(dir)) if *dir == te_snapshot.join("text_encoder")
        ));
        assert!(!spec.components.contains_key(DIT_COMPONENT));
        let refused = resolve_weights_dir(&request(&entry, json!({"mlxQuantize": 4})), &settings);
        assert!(
            matches!(&refused, Err(WorkerError::InvalidPayload(message)) if message.contains("not installed")),
            "{refused:?}"
        );
        let mut pending = entry.clone();
        for row in pending["downloads"].as_array_mut().unwrap() {
            if row["variant"] == "q4" && row.get("coRequisite").is_none() {
                row["pendingArtifact"] = json!(true);
            }
        }
        let refused = resolve_weights_dir(&request(&pending, json!({"mlxQuantize": 4})), &settings);
        assert!(
            matches!(&refused, Err(WorkerError::InvalidPayload(message)) if message.contains("not published")),
            "{refused:?}"
        );
    }

    /// A published packed tier resolves `<re-host>/{tier}`, stages that tier's DiT and H3's
    /// packed text encoder of the SAME tier, and loads with the tier's quant.
    #[test]
    fn a_published_packed_tier_stages_its_dit_and_the_same_tier_text_encoder() {
        let temporary = tempfile::tempdir().unwrap();
        let (data, _guard) = isolated_cache(temporary.path());
        let settings = settings(&data);
        let entry = shipped_entry();
        let rehost_rev = published_rehost_revision(&entry);
        let rehost_rev = rehost_rev.as_str();
        let root = snapshot(&settings.data_dir, IMAGE_REPO, IMAGE_REV);
        assert!(root.starts_with(temporary.path()));
        touch(root.join("vae_diffusers/config.json"));
        touch(root.join("tokenizer/tokenizer.json"));
        let rehost = snapshot(
            &settings.data_dir,
            "SceneWorks/minimax-h3-image-mlx",
            rehost_rev,
        );
        touch(rehost.join("q8/transformer_diffusers/config.json"));
        let te_row = co_requisite_rows(&entry, TEXT_ENCODER_COMPONENT)
            .find(|row| row["variant"] == "q8")
            .unwrap()
            .clone();
        let te_snapshot = snapshot(
            &settings.data_dir,
            te_row["repo"].as_str().unwrap(),
            te_row["revision"].as_str().unwrap(),
        );
        touch(te_snapshot.join("q8/text_encoder/config.json"));
        let resolved = resolve_weights_dir(&request(&entry, json!({})), &settings)
            .unwrap()
            .unwrap();
        assert_eq!(resolved, rehost.join("q8"));
        assert_eq!(tier_of_dir(&entry, &resolved), Some("q8"));
        let spec = attach_components(
            LoadSpec::new(WeightsSource::Dir(resolved)),
            &entry,
            &settings,
        )
        .unwrap();
        assert!(matches!(&spec.weights, WeightsSource::Dir(dir) if *dir == root));
        assert_eq!(spec.quantize, Some(Quant::Q8));
        assert!(matches!(
            spec.components.get(DIT_COMPONENT),
            Some(WeightsSource::Dir(dir)) if *dir == rehost.join("q8/transformer_diffusers")
        ));
        assert!(matches!(
            spec.components.get(TEXT_ENCODER_COMPONENT),
            Some(WeightsSource::Dir(dir)) if *dir == te_snapshot.join("q8/text_encoder")
        ));
        // q4 is declared but not on disk: refused by name.
        assert!(
            resolve_weights_dir(&request(&entry, json!({"mlxQuantize": 4})), &settings).is_err()
        );
    }
    /// SW-7166: the loader ranks tier selections the way admission does
    /// (`requested_runtime_variant`): the job's top-level `variant` above `advanced.quantTier`
    /// above `advanced.mlxQuantize`. Only q8 is installed, so a selection that resolves q8 loads
    /// and one that names q4 is refused by name — never substituted. Both loader entry points
    /// (the render's `ImageRequest` and the API's payload probe) agree with admission.
    #[test]
    fn a_top_level_variant_outranks_the_advanced_tier_selection_as_admission_ranks_it() {
        use sceneworks_core::model_artifacts::artifact_selection::requested_runtime_variant;
        let temporary = tempfile::tempdir().unwrap();
        let (data, _guard) = isolated_cache(temporary.path());
        let settings = settings(&data);
        let entry = shipped_entry();
        let rehost_rev = published_rehost_revision(&entry);
        let rehost = snapshot(
            &settings.data_dir,
            "SceneWorks/minimax-h3-image-mlx",
            &rehost_rev,
        );
        touch(rehost.join("q8/transformer_diffusers/config.json"));
        let payload = |top: Value| {
            let mut payload = json!({
                "projectId": "p", "model": MODEL_ID, "prompt": "a lighthouse",
                "modelManifestEntry": entry,
            });
            for (key, value) in top.as_object().unwrap() {
                payload[key] = value.clone();
            }
            payload.as_object().unwrap().clone()
        };
        let cases = [
            // variant over mlxQuantize: admitted q4, so the installed q8 must not load.
            (
                json!({"variant": "q4", "advanced": {"mlxQuantize": 8}}),
                "q4",
            ),
            // variant over quantTier, case-folded as admission folds it.
            (
                json!({"variant": " Q8 ", "advanced": {"quantTier": "q4"}}),
                "q8",
            ),
            // A blank variant is absent: quantTier decides.
            (
                json!({"variant": "  ", "advanced": {"quantTier": "q4"}}),
                "q4",
            ),
        ];
        for (top, admitted) in cases {
            let payload = payload(top.clone());
            assert_eq!(
                requested_runtime_variant(&payload).as_deref(),
                Some(admitted),
                "{top}"
            );
            let from_request =
                resolve_weights_dir(&ImageRequest::from_payload(&payload), &settings);
            let from_payload = render_tier_dir(&payload, &settings.data_dir);
            for resolved in [from_request, from_payload] {
                if admitted == "q8" {
                    assert_eq!(resolved.unwrap(), Some(rehost.join("q8")), "{top}");
                } else {
                    assert!(
                        matches!(&resolved, Err(WorkerError::InvalidPayload(message))
                            if message.contains("q4") && message.contains("not installed")),
                        "{top}: {resolved:?}"
                    );
                }
            }
        }
        // A variant H3-Image does not ship is refused by name, not ignored.
        let unknown = payload(json!({"variant": "fp8", "advanced": {"mlxQuantize": 8}}));
        let refused = resolve_weights_dir(&ImageRequest::from_payload(&unknown), &settings);
        assert!(
            matches!(&refused, Err(WorkerError::InvalidPayload(message)) if message.contains("fp8")),
            "{refused:?}"
        );
    }

    /// SW-7103: the trainer's load spec is the render's for the same tier — the upstream root, the
    /// tier's staged DiT and same-tier text encoder, the tier's quant — chosen by the plan's
    /// `baseTier` (or the densest installed tier), and refused by name when nothing (or not the
    /// named tier) is installed, so a run never trains over a substituted base.
    #[test]
    fn the_training_load_spec_resolves_the_render_tier_and_refuses_an_uninstalled_one() {
        let temporary = tempfile::tempdir().unwrap();
        let (data, _guard) = isolated_cache(temporary.path());
        let entry = shipped_entry();
        let refused = training_load_spec_in(&entry, &data, None).unwrap_err();
        assert!(
            refused.to_string().contains("needs an installed tier"),
            "{refused}"
        );
        let rehost_rev = published_rehost_revision(&entry);
        let rehost_rev = rehost_rev.as_str();
        let root = snapshot(&data, IMAGE_REPO, IMAGE_REV);
        assert!(root.starts_with(temporary.path()));
        for file in [
            "transformer_diffusers/config.json",
            "pdd_fused_heads.safetensors",
            "vae_diffusers/config.json",
            "tokenizer/tokenizer.json",
        ] {
            touch(root.join(file));
        }
        let rehost = snapshot(&data, "SceneWorks/minimax-h3-image-mlx", rehost_rev);
        touch(rehost.join("q4/transformer_diffusers/config.json"));
        let te_dir = |tier: &str| {
            let row = co_requisite_rows(&entry, TEXT_ENCODER_COMPONENT)
                .find(|row| row["variant"] == tier)
                .unwrap()
                .clone();
            let snapshot = snapshot(
                &data,
                row["repo"].as_str().unwrap(),
                row["revision"].as_str().unwrap(),
            );
            snapshot.join(row["subdir"].as_str().unwrap())
        };
        // The bf16 DiT is on disk but its text encoder is not: refused, never another tier.
        let refused = training_load_spec_in(&entry, &data, None).unwrap_err();
        assert!(refused.to_string().contains("text encoder"), "{refused}");
        touch(te_dir("bf16").join("config.json"));
        let spec = training_load_spec_in(&entry, &data, None).unwrap();
        assert!(matches!(&spec.weights, WeightsSource::Dir(dir) if *dir == root));
        assert_eq!(spec.quantize, None);
        assert!(!spec.components.contains_key(DIT_COMPONENT));
        // An explicit packed tier trains that tier frozen, with its own text encoder.
        touch(te_dir("q4").join("config.json"));
        let spec = training_load_spec_in(&entry, &data, Some("q4")).unwrap();
        assert!(matches!(&spec.weights, WeightsSource::Dir(dir) if *dir == root));
        assert_eq!(spec.quantize, Some(Quant::Q4));
        assert!(matches!(
            spec.components.get(DIT_COMPONENT),
            Some(WeightsSource::Dir(dir)) if *dir == rehost.join("q4/transformer_diffusers")
        ));
        assert!(matches!(
            spec.components.get(TEXT_ENCODER_COMPONENT),
            Some(WeightsSource::Dir(dir)) if *dir == te_dir("q4")
        ));
        // q8 is declared but not installed: refused by name.
        let refused = training_load_spec_in(&entry, &data, Some("q8")).unwrap_err();
        assert!(refused.to_string().contains("q8"), "{refused}");
    }

    /// Every image model stages a resident LLM out before resolving or loading its own weights.
    /// These jobs have no weights and an unroutable API; failure must leave the LLM evicted even
    /// for a custom/imported model ID, rather than limiting this handoff to MiniMax.
    #[cfg(native_lane)]
    #[tokio::test]
    async fn image_jobs_release_resident_llms_before_generation_including_imports() {
        use crate::refine_model_cache::tests::{
            global_refiner_is_resident, seed_global_resident_stub,
        };
        let temporary = tempfile::tempdir().unwrap();
        let (data, _guard) = isolated_cache(temporary.path());
        let mut settings = crate::test_env::offline_settings();
        settings.data_dir = data.clone();
        let project = crate::ProjectStore::new(data, "worker")
            .create_project("sw-7102-expander-stage-out")
            .unwrap();
        let mut imported = crate::test_env::shipped_catalog_entry("krea_2_raw");
        imported.insert("id".to_owned(), json!("sick_ollie"));
        for (model, entry) in [
            (MODEL_ID, shipped_entry()),
            ("sdxl", crate::test_env::shipped_catalog_entry("sdxl")),
            ("sick_ollie", imported),
        ] {
            let job: crate::JobSnapshot = serde_json::from_value(json!({
            "id": "job_h3_image_stage_out", "type": "image_generate", "status": "queued",
            "payload": {
                "projectId": project.id, "model": model, "modelManifestEntry": entry,
                "prompt": "a lighthouse", "width": 2048, "height": 2048, "count": 1,
            },
            "result": {}, "requestedGpu": "auto", "progress": 0, "stage": "queued", "message": "",
            "attempts": 1, "cancelRequested": false,
            "createdAt": "2026-11-12T00:00:00Z", "updatedAt": "2026-11-12T00:00:00Z"
        }))
        .unwrap();

            seed_global_resident_stub().await;
            assert!(
                global_refiner_is_resident().await,
                "the LLM is resident before {model}"
            );
            let api = crate::ApiClient::new(&settings);
            let result = crate::image_jobs::run_image_generate_job(
                &api,
                &settings,
                &job,
                &Default::default(),
            )
            .await;
            assert!(result.is_err(), "no weights: the job cannot render");
            assert!(
                !global_refiner_is_resident().await,
                "{model} evicted the LLM before generation ({result:?})"
            );
        }
    }
}
