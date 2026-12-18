//! Shared test support: imports, fixtures, and request helpers used across the
//! per-domain rust-api test modules. Split out of the former monolithic `tests.rs`
//! (sc-11217, F-030). Behavior-preserving move — no test logic changed.
#![allow(dead_code)]

pub(crate) use crate::auth::{loopback_trusted, requires_token};

pub(crate) use crate::events::{EventHub, EventMessage};

pub(crate) use crate::training::{
    insufficient_disk_space, resolve_base_model_path, training_base_model_installed,
    training_base_model_status, training_base_unavailable_message, TrainingBaseStatus,
    LTX_GEMMA_CO_REQUISITE,
};

pub(crate) use crate::workers::person_readiness_from_workers;

pub(crate) use crate::{
    create_app, create_app_with_state, huggingface_repo_cache_path, inject_converted_model_path,
    inprocess_utility_worker_id, inprocess_worker_gpu_id, lora_artifact_paths,
    merge_model_manifest_entry, mlx_catalog_status, normalized_api_route,
    open_bind_override_enabled, parse_inprocess_utility_worker_count, safe_download_dir,
    seed_mode_for_config_dir, serialize_job_lora, should_log_api_request_duration,
    should_warn_open_bind, strip_jsonc_comments, sweep_stale_asset_uploads_before,
    sweep_stale_lora_uploads_before, sweep_stale_uploads, validate_model_id, Settings,
    WorkerCapability, WorkerSnapshot, WorkerStatus, API_MANAGED_MANIFEST_HEADER, DEFAULT_API_HOST,
    EVENT_BUFFER_SIZE, HEARTBEAT_SSE_DATA, HEARTBEAT_SSE_WIRE, TEST_MAX_LORA_UPLOAD_BYTES,
    TEST_MAX_WORKFLOW_INSPECT_BYTES,
};

pub(crate) use axum::body::{to_bytes, Body};

pub(crate) use axum::http::{Request, StatusCode};

pub(crate) use serde_json::{json, Value};

pub(crate) use std::time::{Duration, SystemTime};

pub(crate) use tokio_stream::StreamExt;

pub(crate) use tower::ServiceExt;

pub(crate) const PNG_32X32: &[u8] = include_bytes!("../../../desktop/icons/32x32.png");

/// Author the same tiny, moving source for the normal catalog CPU test and the dedicated caption proof.
pub(crate) async fn encode_motion_catalog_fixture(clip: &std::path::Path) -> Result<(), String> {
    let ffmpeg = sceneworks_core::media_process::ffmpeg_program("ffmpeg");
    let encoded = tokio::process::Command::new(&ffmpeg)
        .args([
            "-v",
            "error",
            "-nostdin",
            "-filter_complex_threads",
            "1",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x181b23:s=320x192:r=12:d=2",
            "-f",
            "lavfi",
            "-i",
            "color=c=0xf22331:s=64x64:r=12:d=2",
            "-filter_complex",
            "[0:v][1:v]overlay=x='24+96*t':y=64:eval=frame:shortest=1[out]",
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "mpeg4",
            "-g",
            "1",
            "-threads",
            "1",
            "-q:v",
            "2",
        ])
        .arg(clip)
        .output()
        .await
        .map_err(|error| format!("Could not start fixture FFmpeg {ffmpeg}: {error}"))?;
    if !encoded.status.success() {
        return Err(format!(
            "Fixture FFmpeg {ffmpeg} could not encode the clip: {}",
            String::from_utf8_lossy(&encoded.stderr)
        ));
    }
    Ok(())
}

/// Scanner idleness ends the supervisor task even when indexing failed. Check the durable result.
pub(crate) fn require_local_scan_success(
    status: &Value,
    expected_files: u64,
) -> Result<(), String> {
    let progress = &status["processing"];
    if progress["state"] != "completed"
        || progress["candidateCount"] != expected_files
        || progress["acceptedCount"] != expected_files
        || progress["errorCount"] != 0
    {
        return Err(format!(
            "Expected {expected_files} indexed source files. Catalog scan reported {progress}."
        ));
    }
    Ok(())
}

/// Match production startup in the owned temporary config before building the API.
pub(crate) fn seed_acceptance_manifests(settings: &Settings) -> Result<(), String> {
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .map_err(|error| error.to_string())
}

/// The run-owned empty hub the install writes into. Hold the guard for the whole run.
pub(crate) fn fresh_qwen4_hub(
    settings: &Settings,
) -> (
    sceneworks_core::hf_home::test_support::CacheRootGuard,
    std::path::PathBuf,
) {
    let hub = settings.data_dir.join("qwen4-fresh-hub");
    assert!(!hub.exists(), "fresh hub required");
    std::fs::create_dir_all(&hub).expect("owned hub");
    let guard = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        settings.data_dir.clone(),
        hub.clone(),
    );
    (guard, hub)
}

pub(crate) fn seed_q4_describer_without_weights(settings: &Settings, hub: &std::path::Path) {
    // Stage q4 exactly where its download leaves it: one file per selector.
    use sceneworks_core::dataset_batch_describe::QWEN4_35B_A3B_DESCRIBER;
    use sceneworks_core::model_artifacts::platform_tiers::tier_download_for_os;
    let spec =
        sceneworks_core::registry::builtin_model_spec(QWEN4_35B_A3B_DESCRIBER.model_id).unwrap();
    let entry = json!({ "downloads":spec.product.fields["downloads"] });
    let row = tier_download_for_os(&entry, "q4", std::env::consts::OS).unwrap();
    let cache =
        huggingface_repo_cache_path(&settings.data_dir, row["repo"].as_str().unwrap()).unwrap();
    assert!(cache.starts_with(hub));
    let revision = row["revision"].as_str().unwrap();
    std::fs::create_dir_all(cache.join("refs")).unwrap();
    std::fs::write(cache.join("refs/main"), revision).unwrap();
    for selector in row["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap())
    {
        let file = selector.replace('*', "fixture");
        let path = cache.join("snapshots").join(revision).join(&file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let body = if file.ends_with(".safetensors.index.json") {
            json!({ "weight_map": { "w": "model-fixture.safetensors" } }).to_string()
        } else {
            "fixture".to_owned()
        };
        std::fs::write(path, body).unwrap();
    }
}

/// Persist the same immutable plan/inventory pair admission resolves in production.
pub(crate) fn persist_checkpoint_plan_fixture(
    settings: &Settings,
    checkpoint_id: &str,
    plan: &sceneworks_core::checkpoint_import::ImportPlanV1,
) {
    use sceneworks_core::checkpoint_import::{CheckpointCatalogRecordV1, CheckpointInventoryV1};
    let record = CheckpointCatalogRecordV1::from_plan(checkpoint_id, plan).unwrap();
    let plans = settings.data_dir.join("checkpoints/plans");
    std::fs::create_dir_all(&plans).unwrap();
    std::fs::write(
        plans.join(format!("{}.json", plan.plan_id)),
        plan.canonical_json().unwrap(),
    )
    .unwrap();
    std::fs::write(
        settings.data_dir.join("checkpoints/inventory.json"),
        CheckpointInventoryV1::new(vec![record])
            .unwrap()
            .canonical_json()
            .unwrap(),
    )
    .unwrap();
}

/// E6/E8/E9 negative controls for a REAL fresh H3 fixture. Run while its scoped cache guard lives.
/// Neither missing authority nor an unavailable resident may become fresh load authority.
/// Uses production validators/capture; never writes or repairs a fixture's committed plan.
pub(crate) fn assert_h3_component_authority_required(
    data_dir: &std::path::Path,
    entry: &serde_json::Map<String, Value>,
) {
    use sceneworks_core::minimax_h3_import::verify_entry_assembly;
    use sceneworks_core::model_artifacts::provenance::{
        capture_h3_component_closure_with_check, MODEL_DECLARATION_KEY,
    };
    let checkpoint = sceneworks_core::jobs_store::checkpoint_plan_checkpoint_id(entry).unwrap();
    let plan = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(data_dir)
        .resolve(checkpoint)
        .unwrap()
        .plan;
    verify_entry_assembly(entry, &plan).expect("fresh committed fixture has complete authority");
    for empty in [false, true] {
        let mut unknown = plan.clone();
        let declaration = unknown.context.get_mut(MODEL_DECLARATION_KEY).unwrap();
        if empty {
            declaration["componentClosure"] = json!([]);
        } else {
            declaration
                .as_object_mut()
                .unwrap()
                .remove("componentClosure");
        }
        let error = verify_entry_assembly(entry, &unknown).unwrap_err();
        assert!(error.contains("component content is unknown"), "{error}");
    }
    let mut unavailable = entry.clone();
    unavailable["downloads"][0]["repo"] = json!("fixture/sc26679-unavailable-components");
    let error =
        capture_h3_component_closure_with_check(data_dir, &unavailable, &|| Ok(())).unwrap_err();
    assert!(error.contains("component unavailable"), "{error}");
    verify_entry_assembly(entry, &plan).expect("negative controls never rebind the real fixture");
}

pub(crate) use sceneworks_core::test_env::{isolate_hf_cache, EnvVars as HfCacheEnvGuard};

const MLX_MEMORY_CAP_ENV: &str = "SCENEWORKS_MLX_MEMORY_CAP_GB";

/// Full-fine-tune test environment: HF-cache isolation PLUS a deterministic
/// `SCENEWORKS_MLX_MEMORY_CAP_GB` budget.
///
/// The fixture's `transformer/` bytes are real files (the frozen source closure needs the exact
/// staged fixture bytes), so `full_finetune_memory_error` has a signal where the pre-portable
/// marker-only seed had none — and its live `sysctl hw.memsize` probe then refuses the submission
/// on a ~7 GB hosted macOS runner ("needs ~9 GB … but this machine has ~7 GB") while a big dev
/// Mac admits it, making the fixture a property of the host. The cap REPLACES the probed total
/// (`resolve_budget` in the worker crate), so pinning it makes the gate judge a deterministic
/// budget on every host.
///
/// Mirrors `iris_env` (crates/.../iris_training.rs): the cap is set directly rather than through
/// a second [`HfCacheEnvGuard`], because [`EnvVars::set`] holds the ONE shared env lock and is
/// NOT reentrant — a nested guard here would self-deadlock (the lock is already held by this
/// guard's own `isolate_hf_cache`). Restored on drop, after the cap is put back and before the
/// HF-cache guard releases the lock.
pub(crate) struct TrainingEnv {
    previous_cap: Option<String>,
    _hf: HfCacheEnvGuard,
}

pub(crate) fn training_env(cap_gb: &str) -> TrainingEnv {
    let hf = isolate_hf_cache();
    let previous_cap = std::env::var(MLX_MEMORY_CAP_ENV).ok();
    std::env::set_var(MLX_MEMORY_CAP_ENV, cap_gb);
    TrainingEnv {
        previous_cap,
        _hf: hf,
    }
}

impl Drop for TrainingEnv {
    fn drop(&mut self) {
        match &self.previous_cap {
            Some(previous) => std::env::set_var(MLX_MEMORY_CAP_ENV, previous),
            None => std::env::remove_var(MLX_MEMORY_CAP_ENV),
        }
    }
}

/// Pin the source cache under the shared test lock, clearing lower-priority overrides.
pub(crate) fn pin_hf_hub_cache(hub: &std::path::Path) -> HfCacheEnvGuard {
    sceneworks_core::test_env::EnvVars::set_os(&[
        ("HF_HUB_CACHE", Some(hub.as_os_str())),
        ("HUGGINGFACE_HUB_CACHE", None),
        ("HF_HOME", None),
    ])
}

pub(crate) fn readiness_worker(
    id: &str,
    status: WorkerStatus,
    capabilities: Vec<WorkerCapability>,
) -> WorkerSnapshot {
    WorkerSnapshot {
        id: id.to_owned(),
        gpu_id: "0".to_owned(),
        platform: None,
        gpu_name: None,
        status,
        current_job_id: None,
        capabilities,
        loaded_models: Vec::new(),
        utilization: None,
        status_reason: None,
        registered_at: "2026-05-21T00:00:00Z".to_owned(),
        last_seen_at: "2026-05-21T00:00:00Z".to_owned(),
        extra: Default::default(),
    }
}

/// The OS the production catalog, download and import paths filter a registered row's
/// per-platform downloads by. Those paths read `std::env::consts::OS`, not the pinned
/// [`Settings::host_os`] below, so a test that asserts a registered row's platform-dependent
/// layout reads it through [`registered_entry_for_api_host`] rather than naming a platform.
pub(crate) const API_HOST_OS: &str = std::env::consts::OS;

/// A REGISTERED builtin row exactly as this host's catalog serves it: the compiled registry
/// projection with its downloads retained for [`API_HOST_OS`].
pub(crate) fn registered_entry_for_api_host(model_id: &str) -> Value {
    let mut entry = Value::Object(
        sceneworks_core::builtin_manifests::builtin_model_entry(model_id)
            .unwrap_or_else(|| panic!("{model_id} is a registered builtin"))
            .clone(),
    );
    sceneworks_core::model_artifacts::artifact_selection::retain_downloads_for_os(
        &mut entry,
        API_HOST_OS,
    );
    entry
}

#[cfg(feature = "worker")]
pub(crate) type TestWorkerSettings = sceneworks_worker::Settings;

/// Settings for a real worker embedded in a test against the API built from `api_settings`.
/// Built without reading the environment, so the worker never falls back to the developer's OS
/// app-config directory: it shares the API's data dir, config dir and credential store, and the
/// worker-proof key it presents is derived from the master that API created.
#[cfg(feature = "worker")]
pub(crate) fn test_worker_settings(api_url: String, api_settings: &Settings) -> TestWorkerSettings {
    sceneworks_worker::Settings::hermetic_for_test(
        api_url,
        api_settings.data_dir.clone(),
        api_settings.config_dir.clone(),
        api_settings.credentials_dir.clone(),
    )
}

/// The worker-proof key an embedded test worker presents (derived exactly as the worker derives
/// it, from the API's credential store). A raw claim made on behalf of that worker must carry it,
/// because the API requires the proof from every worker that registered with one.
pub(crate) fn test_worker_proof_key(api_settings: &Settings, worker_id: &str) -> String {
    sceneworks_core::worker_proof::worker_key_from_env_or_file(
        &api_settings.credentials_dir,
        worker_id,
    )
    .expect("worker proof key reads")
    .expect("the API under test created its worker-proof master")
}

/// `body` with the embedded test worker's proof key added (see [`test_worker_proof_key`]).
pub(crate) fn with_test_worker_proof(
    mut body: Value,
    api_settings: &Settings,
    worker_id: &str,
) -> Value {
    body["portableProofKey"] = Value::String(test_worker_proof_key(api_settings, worker_id));
    body
}

pub(crate) fn test_settings(temp_dir: &tempfile::TempDir) -> Settings {
    Settings {
        app_version: "test".to_owned(),
        host: "127.0.0.1".to_owned(),
        port: 0,
        data_dir: temp_dir.path().join("data"),
        resolved_cache: Default::default(),
        config_dir: temp_dir.path().join("config"),
        // Pinned to the tempdir on purpose. Resolving this the way production does
        // (`credentials::credentials_dir`) would hand tests the developer's REAL OS
        // app-config dir, so a credential test would read — and `set`/`delete` would
        // overwrite — their actual tokens (sc-16540).
        credentials_dir: temp_dir.path().join("credentials"),
        access_token: String::new(),
        cors_origins: vec![
            "http://localhost:5173".to_owned(),
            "http://127.0.0.1:5173".to_owned(),
        ],
        worker_timeout_seconds: 90,
        jobs_db_path: temp_dir.path().join("jobs.db"),
        jobs_retention_days: 90,
        run_utility_inprocess: false,
        mlx_required: false,
        mlx_enforce_unsupported: false,
        candle_required: false,
        candle_enforce_unsupported: false,
        // Pinned to macOS rather than `std::env::consts::OS`, so the suite judges the SAME platform
        // on every lane. The two lanes that run it disagree — `parity-rust` is `ubuntu-latest`, the
        // hosted workspace job is macOS — and reading the runner made every video assertion here
        // mean something different depending on which one executed it.
        //
        // sc-19570's per-mode reachability verdict no longer changes a STATUS CODE (an HTTP
        // contract is not platform-dependent; the route answers 201 everywhere), so this pin is no
        // longer load-bearing for the seven admission tests it was introduced for. It still matters
        // for the JOB state those tests observe: off-Mac an MLX-only pair comes back terminal
        // `failed` rather than `queued`, which is correct behaviour and a moving target for a test
        // asserting mode admission. Pinning keeps that variable out of tests that are not about it.
        //
        // This cannot weaken the Mac lane: there `std::env::consts::OS` is already "macos", so the
        // value is unchanged. The off-Mac guards do not rely on this default — they set a FOREIGN
        // OS explicitly through `shipped_manifest_app_on_os`, which is what gives them their reach.
        host_os: "macos".to_owned(),
        trust_loopback: false,
        // Placeholder for oneshot tests (the MCP self-client never dials it);
        // the live-listener MCP tests overwrite it with the bound address.
        mcp_api_url: "http://127.0.0.1:0".to_owned(),
        mcp_job_poll_interval: sceneworks_mcp::JobWaitConfig::default().poll_interval,
        mcp_job_timeout: sceneworks_mcp::JobWaitConfig::default().timeout,
        external_model_roots: Vec::new(),
        mcp_allowed_hosts_extra: Vec::new(),
        model_verification_inline_wait: crate::server::DEFAULT_MODEL_VERIFICATION_INLINE_WAIT,
    }
}

/// Test-only publisher metadata for staged pinned snapshots. These route tests use small files
/// instead of real model weights; their metadata must describe those exact fixture bytes.
pub(crate) fn create_training_fixture_app(
    settings: Settings,
) -> Result<axum::Router, sceneworks_core::jobs_store::JobsStoreError> {
    Ok(create_training_fixture_app_with_state(settings)?.0)
}

pub(crate) fn create_training_fixture_app_with_state(
    settings: Settings,
) -> Result<(axum::Router, crate::AppState), sceneworks_core::jobs_store::JobsStoreError> {
    use sceneworks_core::model_artifacts::artifact_selection::pattern_matches;
    use sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile;

    let data_dir = settings.data_dir.clone();
    let pinned = std::sync::Mutex::new(std::collections::BTreeMap::<
        String,
        Vec<PortableArtifactFile>,
    >::new());
    let (app, state) = create_app_with_state(settings)?;
    *state.test_hooks.pinned_metadata_override.lock() = Some(std::sync::Arc::new(
        move |repo: &str, revision: &str, selectors: &[String]| {
            let key = format!("{repo}\0{revision}\0{}", selectors.join("\0"));
            if let Some(files) = pinned.lock().expect("fixture metadata lock").get(&key) {
                return files.clone();
            }
            let Some(cache) = huggingface_repo_cache_path(&data_dir, repo) else {
                return Vec::new();
            };
            let snapshot = cache.join("snapshots").join(revision);
            fn walk(
                root: &std::path::Path,
                dir: &std::path::Path,
                found: &mut Vec<std::path::PathBuf>,
            ) {
                let Ok(entries) = std::fs::read_dir(dir) else {
                    return;
                };
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        walk(root, &path, found);
                    } else if path.is_file() {
                        found.push(
                            path.strip_prefix(root)
                                .expect("snapshot relative path")
                                .to_path_buf(),
                        );
                    }
                }
            }
            let mut paths = Vec::new();
            walk(&snapshot, &snapshot, &mut paths);
            let mut selected = std::collections::BTreeSet::new();
            for selector in selectors {
                let matches = paths
                    .iter()
                    .filter(|path| pattern_matches(selector, &path.to_string_lossy()))
                    .collect::<Vec<_>>();
                if matches.is_empty() {
                    return Vec::new();
                }
                selected.extend(matches.into_iter().cloned());
            }
            let files = selected
                .into_iter()
                .map(|relative_path| {
                    let path = snapshot.join(&relative_path);
                    PortableArtifactFile {
                        relative_path,
                        size_bytes: std::fs::metadata(&path).expect("fixture metadata").len(),
                        sha256: format!(
                            "sha256:{}",
                            sceneworks_core::hashing::sha256_file(&path).expect("fixture hash")
                        ),
                    }
                })
                .collect::<Vec<_>>();
            if !files.is_empty() {
                pinned
                    .lock()
                    .expect("fixture metadata lock")
                    .insert(key, files.clone());
            }
            files
        },
    ));
    Ok((app, state))
}

pub(crate) fn write_test_safetensors(path: &std::path::Path) {
    std::fs::write(path, test_safetensors_bytes()).expect("test safetensors writes");
}

pub(crate) fn write_test_safetensors_with_keys(path: &std::path::Path, tensor_keys: &[String]) {
    std::fs::write(path, test_safetensors_bytes_with_keys(tensor_keys))
        .expect("test safetensors writes");
}

pub(crate) fn test_safetensors_bytes() -> Vec<u8> {
    test_safetensors_bytes_with_keys(&[])
}

pub(crate) fn test_safetensors_bytes_with_keys(tensor_keys: &[String]) -> Vec<u8> {
    const TENSOR_DATA_END: u64 = 32768;
    let mut object = serde_json::Map::new();
    object.insert("__metadata__".to_owned(), json!({"format": "pt"}));
    let mut data_end = 0_u64;
    for key in tensor_keys {
        object.insert(
            key.clone(),
            json!({"dtype": "F16", "shape": [16, 1024], "data_offsets": [0, TENSOR_DATA_END]}),
        );
        data_end = data_end.max(TENSOR_DATA_END);
    }
    let header = serde_json::to_vec(&Value::Object(object)).expect("header serializes");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header);
    // The data section must hold every tensor the header declares — otherwise the
    // file is rejected as incomplete (sc-6072). Pad to the largest declared
    // `data_offsets` end; empty-key fixtures keep a few bytes so the file is a
    // non-empty but still complete safetensors.
    let data_len = usize::try_from(data_end.max(12)).expect("data length fits usize");
    bytes.resize(bytes.len() + data_len, 0);
    bytes
}

/// Like [`test_safetensors_bytes_with_keys`] but with a per-tensor dtype, so a fixture can drive the
/// base-weight detector's dtype-sensitive quant classification (sc-14019): a BF16 Krea 2 DiT lands as
/// `(krea_2, Transformer, Bf16)` (importable) while an F8_E4M3 qwen DiT lands as a refused quant. Same
/// header + padded-data completeness posture as [`test_safetensors_bytes_with_keys`].
pub(crate) fn test_safetensors_bytes_with_typed_keys(entries: &[(&str, &str)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), json!({"format": "pt"}));
    let mut payload = Vec::new();
    for &(key, dtype) in entries {
        let start = payload.len();
        let shape = if let Some(base) = key.strip_suffix(".comfy_quant") {
            let weight = format!("{base}.weight");
            let descriptor = match entries
                .iter()
                .find(|(name, _)| *name == weight)
                .map(|row| row.1)
            {
                Some("I8") => json!({"format": "int8_tensorwise", "per_row": true}),
                Some("F8_E4M3") => json!({"format": "float8_e4m3fn"}),
                Some("F8_E5M2") => json!({"format": "float8_e5m2"}),
                _ => json!({"format": "mxfp4"}),
            };
            payload.extend(serde_json::to_vec(&descriptor).unwrap());
            vec![payload.len() - start]
        } else {
            match dtype {
                "F8_E4M3" | "F8_E5M2" | "U8" | "I8" => payload.push(1),
                "F16" | "BF16" => payload.extend([0; 2]),
                "F32" => payload.extend(1.0_f32.to_le_bytes()),
                other => panic!("unknown fixture dtype {other}"),
            }
            if key.ends_with(".weight") {
                vec![1, 1]
            } else {
                vec![1]
            }
        };
        header.insert(
            key.to_owned(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let json = serde_json::to_vec(&header).unwrap();
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend(json);
    bytes.extend(payload);
    bytes
}

pub(crate) fn z_image_tensor_keys() -> Vec<String> {
    mm_dit_tensor_keys(24)
}

pub(crate) fn qwen_image_tensor_keys() -> Vec<String> {
    mm_dit_tensor_keys(60)
}

pub(crate) fn mm_dit_tensor_keys(block_count: usize) -> Vec<String> {
    let mut keys = Vec::new();
    for block in 0..block_count {
        for module in [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "attn.add_q_proj",
            "attn.add_k_proj",
            "img_mlp.net.0.proj",
            "txt_mlp.net.0.proj",
        ] {
            keys.push(format!(
                "transformer.transformer_blocks.{block}.{module}.lora_A.weight"
            ));
            keys.push(format!(
                "transformer.transformer_blocks.{block}.{module}.lora_B.weight"
            ));
        }
    }
    keys
}

pub(crate) fn wan_video_tensor_keys() -> Vec<String> {
    let mut keys = Vec::new();
    for block in 0..30 {
        for module in ["self_attn.q", "self_attn.k", "cross_attn.q", "ffn.0"] {
            keys.push(format!("transformer.blocks.{block}.{module}.lora_A.weight"));
            keys.push(format!("transformer.blocks.{block}.{module}.lora_B.weight"));
        }
    }
    keys
}

/// Create the same name-only project fixture while callers retain response/status assertions.
pub(crate) async fn create_project<N: serde::Serialize + ?Sized>(
    app: axum::Router,
    name: &N,
) -> (StatusCode, Value) {
    create_project_with_request(app, name, request).await
}

/// Preserve explicit local-peer fixture transports used by catalog/Parquet tests.
pub(crate) async fn create_project_with_request<N, F, Fut>(
    app: axum::Router,
    name: &N,
    send: F,
) -> (StatusCode, Value)
where
    N: serde::Serialize + ?Sized,
    F: FnOnce(axum::Router, &'static str, &'static str, Value) -> Fut,
    Fut: std::future::Future<Output = (StatusCode, Value)>,
{
    send(app, "POST", "/api/v1/projects", json!({ "name": name })).await
}

pub(crate) async fn request(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: Value,
) -> (StatusCode, Value) {
    request_with_headers(app, method, uri, body, &[]).await
}

pub(crate) async fn request_with_headers(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: Value,
    headers: &[(&str, &str)],
) -> (StatusCode, Value) {
    let mut builder = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let request = builder
        .body(Body::from(body.to_string()))
        .expect("request builds");
    let response = app.oneshot(request).await.expect("response returns");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body buffers");
    let value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).expect("json body parses")
    };
    (status, value)
}

/// Drive a request through the router with a simulated peer `SocketAddr` in the
/// request extensions, so the `Option<ConnectInfo<SocketAddr>>` extractor in the
/// auth middleware resolves to that peer (the plain `oneshot` path has no connect
/// info and so is never loopback-trusted). Used to exercise the epic-4484
/// loopback-trust bypass end-to-end (sc-8869).
pub(crate) async fn request_with_peer(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: Value,
    peer: &str,
) -> (StatusCode, Value) {
    use axum::extract::ConnectInfo;
    use std::net::SocketAddr;
    let mut request = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("request builds");
    let addr: SocketAddr = peer.parse().expect("peer addr parses");
    request.extensions_mut().insert(ConnectInfo(addr));
    let response = app.oneshot(request).await.expect("response returns");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body buffers");
    let value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).expect("json body parses")
    };
    (status, value)
}

/// Like `request_with_peer` but also attaches request headers (e.g. an
/// `authorization` token candidate), so the per-IP auth throttle (sc-8870) can be
/// exercised against the token oracle with a simulated remote peer.
pub(crate) async fn request_with_peer_headers(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: Value,
    peer: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, Value) {
    use axum::extract::ConnectInfo;
    use std::net::SocketAddr;
    let mut builder = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let mut request = builder
        .body(Body::from(body.to_string()))
        .expect("request builds");
    let addr: SocketAddr = peer.parse().expect("peer addr parses");
    request.extensions_mut().insert(ConnectInfo(addr));
    let response = app.oneshot(request).await.expect("response returns");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body buffers");
    let value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).expect("json body parses")
    };
    (status, value)
}

pub(crate) async fn request_raw(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: impl Into<Body>,
    headers: &[(&str, &str)],
) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let response = app
        .oneshot(builder.body(body.into()).expect("request builds"))
        .await
        .expect("response returns");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body buffers")
        .to_vec();
    (status, headers, bytes)
}

pub(crate) async fn request_multipart_upload(
    app: axum::Router,
    uri: &str,
    filename: &str,
    content_type: &str,
    bytes: &[u8],
) -> (StatusCode, Value) {
    let boundary = "SCENEWORKS_BOUNDARY";
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        format!("Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n")
            .as_bytes(),
    );
    body.extend_from_slice(format!("Content-Type: {content_type}\r\n\r\n").as_bytes());
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let (status, _, bytes) = request_raw(
        app,
        "POST",
        uri,
        body,
        &[(
            "content-type",
            &format!("multipart/form-data; boundary={boundary}"),
        )],
    )
    .await;
    let value = serde_json::from_slice(&bytes).expect("json body parses");
    (status, value)
}

pub(crate) async fn request_multipart_lora_upload(
    app: axum::Router,
    fields: &[(&str, &str)],
    filename: &str,
    bytes: &[u8],
) -> (StatusCode, Value) {
    let boundary = "SCENEWORKS_LORA_BOUNDARY";
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        format!("Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n")
            .as_bytes(),
    );
    body.extend_from_slice(b"Content-Type: application/octet-stream\r\n\r\n");
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let (status, _, bytes) = request_raw(
        app,
        "POST",
        "/api/v1/loras/import",
        body,
        &[(
            "content-type",
            &format!("multipart/form-data; boundary={boundary}"),
        )],
    )
    .await;
    let value = serde_json::from_slice(&bytes).expect("json body parses");
    (status, value)
}

// Collect the event names currently buffered for a subscriber, stopping after a brief
// quiet period (handlers publish synchronously before the request future resolves, so
// everything is already buffered by the time we drain).
pub(crate) async fn drain_event_names(
    events: &mut (impl tokio_stream::Stream<Item = std::sync::Arc<EventMessage>> + Unpin),
) -> Vec<String> {
    let mut names = Vec::new();
    while let Ok(Some(message)) =
        tokio::time::timeout(Duration::from_millis(150), events.next()).await
    {
        names.push(message.event.clone());
    }
    names
}

/// Seeds the Z-Image-Turbo base model as installed (a managed-download
/// marker) so a real training run clears the missing-model guardrail.
pub(crate) fn seed_installed_base_model(data_dir: &std::path::Path) {
    // Seed the SceneWorks-managed install marker under the target's `base_model` id
    // (`models/z_image_turbo`), which `training_base_model_installed` checks as its final fallback
    // regardless of `base_model_repo`. Keying on the stable base_model (not the repo slug) keeps this
    // helper from breaking whenever a target's `base_model_repo` is re-homed — as it just was when
    // z_image_turbo moved off the flat `Tongyi-MAI/Z-Image-Turbo` upstream to its turnkey (sc-13860).
    seed_pinned_training_base_fixture(data_dir, "z_image_turbo");
}

/// Seed the installed-base marker for an arbitrary training base model id (sc-15036) — the
/// `base_model`-keyed fallback `training_base_model_installed` checks last, so it is repo-rehost
/// proof. [`seed_installed_base_model`] is the `z_image_turbo` special case of this.
pub(crate) fn seed_installed_training_base(data_dir: &std::path::Path, base_model: &str) {
    let model_dir = data_dir.join("models").join(safe_download_dir(base_model));
    std::fs::create_dir_all(&model_dir).expect("model dir creates");
    std::fs::write(model_dir.join(".sceneworks-download-complete.json"), "{}")
        .expect("model marker writes");
}

/// Stage tiny files under the catalog's pinned training tier. The route tests exercise the API
/// contract, while the per-app metadata hook above makes their exact fixture bytes authoritative.
pub(crate) fn seed_pinned_training_base_fixture(data_dir: &std::path::Path, base_model: &str) {
    seed_installed_training_base(data_dir, base_model);
    let entry = crate::models::embedded_builtin_catalog_entry(|entry| {
        entry.get("id").and_then(Value::as_str) == Some(base_model)
    })
    .expect("builtin catalog")
    .expect("training base catalog entry");
    let selected_tier = if base_model == "ltx_2_5" {
        "q4"
    } else {
        "bf16"
    };
    for download in entry["downloads"].as_array().expect("catalog downloads") {
        if download
            .get("platforms")
            .and_then(Value::as_array)
            .is_some_and(|platforms| !platforms.iter().any(|platform| platform == "macos"))
            || download
                .get("variant")
                .and_then(Value::as_str)
                .is_some_and(|variant| variant != selected_tier)
        {
            continue;
        }
        let (Some(repo), Some(revision)) = (
            download.get("repo").and_then(Value::as_str),
            download.get("revision").and_then(Value::as_str),
        ) else {
            continue;
        };
        let Some(cache) = huggingface_repo_cache_path(data_dir, repo) else {
            continue;
        };
        std::fs::create_dir_all(cache.join("refs")).expect("snapshot refs dir");
        std::fs::write(cache.join("refs/main"), revision).expect("pinned snapshot ref");
        let selectors = download["files"]
            .as_array()
            .expect("catalog file selectors");
        let files = if selectors.is_empty() {
            vec!["model.safetensors".to_owned()]
        } else {
            selectors
                .iter()
                .map(|selector| {
                    selector
                        .as_str()
                        .expect("file selector")
                        .replace('*', "fixture.safetensors")
                })
                .collect::<Vec<_>>()
        };
        for file in files {
            let path = cache.join("snapshots").join(revision).join(file);
            std::fs::create_dir_all(path.parent().expect("fixture parent")).expect("snapshot dir");
            std::fs::write(path, b"fixture").expect("pinned training fixture file");
        }
        if download.get("coRequisite").and_then(Value::as_bool) != Some(true)
            && selectors.iter().any(|file| file == "bf16/*")
        {
            let bf16 = cache.join("snapshots").join(revision).join("bf16");
            let components = ["transformer", "text_encoder", "vae"];
            let mut index = serde_json::Map::new();
            for component in components {
                let dir = bf16.join(component);
                std::fs::create_dir_all(&dir).expect("training tier component dir");
                std::fs::write(dir.join("fixture.safetensors"), b"fixture")
                    .expect("training tier component file");
                index.insert(component.to_owned(), json!(["fixture", "Fixture"]));
            }
            std::fs::write(
                bf16.join("model_index.json"),
                Value::Object(index).to_string(),
            )
            .expect("training tier index");
        }
    }
}

/// Read the worker-owned payload for assertions about paths hidden from public job responses.
pub(crate) fn private_training_payload(data_dir: &std::path::Path, job_id: &str) -> Value {
    let db = data_dir.parent().expect("test data parent").join("jobs.db");
    let job = sceneworks_core::jobs_store::JobsStore::new(db)
        .get_job(job_id)
        .expect("stored training job");
    Value::Object(job.payload)
}

pub(crate) fn private_training_output_dir(
    data_dir: &std::path::Path,
    job_id: &str,
) -> std::path::PathBuf {
    let payload = private_training_payload(data_dir, job_id);
    std::path::PathBuf::from(
        payload["plan"]["output"]["outputDir"]
            .as_str()
            .expect("stored training output directory"),
    )
}

/// Drives a project-scoped training job from submission to a completed result
/// and asserts the produced adapter is registered as a normal SceneWorks LoRA.
/// Seeds the base model so the real-run guardrails pass.
pub(crate) async fn submit_real_training_job(
    app: axum::Router,
    project_id: &str,
    data_dir: &std::path::Path,
) -> (String, std::path::PathBuf, std::path::PathBuf) {
    seed_installed_base_model(data_dir);
    let (_, asset) = request_multipart_upload(
        app.clone(),
        &format!("/api/v1/projects/{project_id}/assets"),
        "Portrait.PNG",
        "image/png",
        b"png-bytes",
    )
    .await;
    let asset_id = asset["id"].as_str().expect("asset id").to_owned();

    let (_, dataset) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/datasets"),
        json!({
            "name": "Aurora set",
            "items": [{ "assetId": asset_id, "caption": { "text": "auroraStyle portrait" } }]
        }),
    )
    .await;
    let dataset_id = dataset["id"].as_str().expect("dataset id").to_owned();

    let (_, registry) = request(app.clone(), "GET", "/api/v1/training/targets", Value::Null).await;
    let target_id = registry["targets"][0]["id"]
        .as_str()
        .expect("target id")
        .to_owned();
    let mut config = registry["targets"][0]["defaults"].clone();
    // A trigger word flows from the config into the plan and the LoRA entry.
    config["triggerWord"] = json!("auroraStyle");

    let (status, job) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/projects/{project_id}/training/jobs"),
        json!({
            "targetId": target_id,
            "datasetId": dataset_id,
            "config": config,
            "outputName": "Aurora Style",
            "dryRun": false
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let job_id = job["id"].as_str().expect("job id").to_owned();
    let payload = private_training_payload(data_dir, &job_id);
    let output_dir =
        std::path::PathBuf::from(payload["plan"]["output"]["outputDir"].as_str().unwrap());
    let file_name = payload["plan"]["output"]["fileName"]
        .as_str()
        .unwrap()
        .to_owned();
    let adapter_path = output_dir.join(file_name);
    (job_id, output_dir, adapter_path)
}

/// Writes the final trained adapter into a training job's resolved output dir so
/// that — absent a gate — a `completed` report *would* register a LoRA. Returns
/// the adapter file name the registration would use.
pub(crate) fn stage_trained_adapter(output_dir: &std::path::Path, adapter_path: &std::path::Path) {
    std::fs::create_dir_all(output_dir).expect("output dir creates");
    write_test_safetensors(adapter_path);
}

/// Poll the job list until an Ideogram magic-prompt expansion (`prompt_refine`) job other than
/// `exclude` appears, and return its id. The image-job POST returns immediately (fully async,
/// sc-9120) and a background watcher enqueues this job, so it materializes promptly. `exclude` lets a
/// test wait for a *re-sampled* second job after completing the first.
pub(crate) async fn wait_for_prompt_refine_job_excluding(
    app: &axum::Router,
    exclude: Option<&str>,
) -> String {
    for _ in 0..250 {
        let (_, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
        if let Some(id) = jobs.as_array().and_then(|items| {
            items
                .iter()
                .filter(|job| job["type"] == "prompt_refine" && job["status"] == "queued")
                .find_map(|job| job["id"].as_str().filter(|id| Some(*id) != exclude))
        }) {
            return id.to_owned();
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("the Ideogram magic-prompt prompt_refine job was never created");
}

/// Wait for the first Ideogram magic-prompt expansion job.
pub(crate) async fn wait_for_prompt_refine_job(app: &axum::Router) -> String {
    wait_for_prompt_refine_job_excluding(app, None).await
}

/// The portable route a fake worker advertises in both registration and claim.
#[derive(Clone, Copy)]
pub(crate) enum TestPortableRoute {
    MlxMacos,
    CandleLinux,
    CandleWindows,
}

impl TestPortableRoute {
    fn parts(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::MlxMacos => ("mlx", "macos", "mlx"),
            Self::CandleLinux => ("candle", "linux", "0"),
            Self::CandleWindows => ("candle", "windows", "0"),
        }
    }
}

pub(crate) fn portable_test_worker_registration(
    worker_id: &str,
    capabilities: &[&str],
    route: TestPortableRoute,
) -> Value {
    let (_, platform, gpu_id) = route.parts();
    json!({
        "workerId": worker_id, "gpuId": gpu_id, "platform": platform,
        "gpuName": "Test worker", "capabilities": capabilities, "loadedModels": []
    })
}

pub(crate) fn portable_test_worker_claim(worker_id: &str, route: TestPortableRoute) -> Value {
    let (backend, platform, _) = route.parts();
    json!({
        "workerId": worker_id,
        "portableModelBindingVersion": sceneworks_core::model_artifacts::portable_binding::PORTABLE_MODEL_BINDING_VERSION,
        "portableBackend": backend,
        "portablePlatform": platform,
    })
}

fn test_attempt_claims() -> &'static std::sync::Mutex<
    std::collections::HashMap<String, sceneworks_core::attempt_staging::AttemptClaim>,
> {
    static CLAIMS: std::sync::OnceLock<
        std::sync::Mutex<
            std::collections::HashMap<String, sceneworks_core::attempt_staging::AttemptClaim>,
        >,
    > = std::sync::OnceLock::new();
    CLAIMS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

pub(crate) fn remember_attempt_claim(
    job_id: &str,
    claim: &sceneworks_core::attempt_staging::AttemptClaim,
) {
    test_attempt_claims()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .insert(job_id.to_owned(), claim.clone());
}

pub(crate) fn attempt_claim_for(
    job_id: &str,
) -> Option<sceneworks_core::attempt_staging::AttemptClaim> {
    test_attempt_claims()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .get(job_id)
        .cloned()
}

pub(crate) fn extract_attempt_claim(
    claimed: &Value,
) -> sceneworks_core::attempt_staging::AttemptClaim {
    let claim = sceneworks_core::attempt_staging::AttemptClaim {
        attempt_id: claimed["attemptId"]
            .as_str()
            .expect("claim response includes attemptId")
            .to_owned(),
        attempt_token: claimed["attemptToken"]
            .as_str()
            .expect("claim response includes attemptToken")
            .to_owned(),
    };
    if let Some(job_id) = claimed["job"]["id"].as_str() {
        remember_attempt_claim(job_id, &claim);
    }
    claim
}

pub(crate) fn with_attempt_claim(
    mut body: Value,
    claim: &sceneworks_core::attempt_staging::AttemptClaim,
) -> Value {
    if let Some(obj) = body.as_object_mut() {
        obj.entry("attemptId")
            .or_insert_with(|| json!(claim.attempt_id));
        obj.entry("attemptToken")
            .or_insert_with(|| json!(claim.attempt_token));
    }
    body
}

pub(crate) fn with_remembered_attempt_claim(body: Value, job_id: &str) -> Value {
    if let Some(claim) = attempt_claim_for(job_id) {
        with_attempt_claim(body, &claim)
    } else {
        body
    }
}

/// Register a production-shaped worker and claim the expected portable job.
pub(crate) async fn claim_job_as_worker_on_route(
    app: &axum::Router,
    job_id: &str,
    worker_id: &str,
    capabilities: &[&str],
    route: TestPortableRoute,
) -> sceneworks_core::attempt_staging::AttemptClaim {
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(worker_id, capabilities, route),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, claimed) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim(worker_id, route),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(claimed["job"]["id"], job_id, "{claimed}");
    extract_attempt_claim(&claimed)
}

/// For tests that insert a job directly into JobsStore (a legacy unbound carrier): install a
/// pinned-revision portable binding through the store's production historical-upgrade seam
/// (`bind_historical_queued_job`), then claim it with the shipped worker's portable protocol on
/// this host's native route. An unbound model job is unclaimable for every protocol version, so a
/// versionless claim can no longer reach it.
pub(crate) async fn claim_job_as_worker(
    app: &axum::Router,
    state: &crate::AppState,
    job_id: &str,
    worker_id: &str,
    capabilities: &[&str],
) -> sceneworks_core::attempt_staging::AttemptClaim {
    let route = if cfg!(target_os = "macos") {
        TestPortableRoute::MlxMacos
    } else {
        TestPortableRoute::CandleLinux
    };
    bind_inserted_test_job(state, job_id, route);
    claim_job_as_worker_on_route(app, job_id, worker_id, capabilities, route).await
}

/// Install a pinned-revision portable binding for one directly inserted (unbound) job on `route`
/// through the store's production historical-upgrade seam (`bind_historical_queued_job`).
pub(crate) fn bind_inserted_test_job(
    state: &crate::AppState,
    job_id: &str,
    route: TestPortableRoute,
) {
    use sceneworks_core::model_artifacts::portable_binding::{
        canonical_authored_options_sha256, PortableArtifactFile, PortableArtifactMember,
        PortableJobBinding, PortableModelBinding, PortableRouteBinding, PortableSourceIdentity,
    };
    use sceneworks_core::model_artifacts::{ArtifactIdentity, ArtifactMemberRole};
    let (backend, platform, _) = route.parts();
    let job = state.jobs_store.get_job(job_id).expect("fixture job loads");
    let model_id = job
        .payload
        .get("model")
        .and_then(Value::as_str)
        .expect("fixture job names its model")
        .to_owned();
    let authored = json!({ "model": model_id });
    let member = PortableArtifactMember {
        role: ArtifactMemberRole::Primary,
        component_id: None,
        source: PortableSourceIdentity::Revision {
            identity: ArtifactIdentity::pinned("fixture/model", "1".repeat(40), "default")
                .expect("pinned fixture identity"),
        },
        tier: None,
        files: vec![PortableArtifactFile {
            relative_path: "weights.safetensors".into(),
            size_bytes: 1,
            sha256: format!("sha256:{}", "a".repeat(64)),
        }],
    };
    let model = PortableModelBinding::new(
        "modelManifestEntry",
        model_id,
        backend,
        "default",
        None,
        canonical_authored_options_sha256(&authored).expect("authored digest"),
        vec![member],
    )
    .expect("fixture model binding");
    let route_binding =
        PortableRouteBinding::new(backend, platform, vec![model]).expect("fixture route");
    let binding = serde_json::to_value(
        PortableJobBinding::new(
            authored,
            std::collections::BTreeMap::from([(route_binding.key(), route_binding)]),
        )
        .expect("fixture binding"),
    )
    .expect("fixture binding serializes");
    assert!(state
        .jobs_store
        .bind_historical_queued_job(&job, &job.payload, &binding)
        .expect("fixture binding installs"));
}

pub(crate) const TEST_TRAINING_WORKER_ID: &str = "test-training-worker";

pub(crate) async fn claim_training_job(
    app: &axum::Router,
    job_id: &str,
) -> sceneworks_core::attempt_staging::AttemptClaim {
    claim_job_as_worker_on_route(
        app,
        job_id,
        TEST_TRAINING_WORKER_ID,
        &["gpu", "lora_train", "lora_train_execute"],
        TestPortableRoute::MlxMacos,
    )
    .await
}

/// Claim a training job as the **mlx** worker (sc-15036). A Mage training kernel is MLX-only and
/// MLX-routed, so a generic `test-gpu` worker correctly defers it — the gpu id is what marks the
/// worker as the MLX lane, exactly as `register_gpu_worker(&store, "worker-mlx", "mlx", …)` does in
/// the jobs-store suite.
pub(crate) async fn claim_training_job_as_mlx_worker(
    app: &axum::Router,
    job_id: &str,
) -> sceneworks_core::attempt_staging::AttemptClaim {
    let (status, _) = request(
        app.clone(),
        "POST",
        "/api/v1/workers/register",
        portable_test_worker_registration(
            TEST_TRAINING_WORKER_ID,
            &["gpu", "mlx", "lora_train", "lora_train_execute"],
            TestPortableRoute::MlxMacos,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, claimed) = request(
        app.clone(),
        "POST",
        "/api/v1/jobs/claim",
        portable_test_worker_claim(TEST_TRAINING_WORKER_ID, TestPortableRoute::MlxMacos),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(claimed["job"]["id"], job_id);
    extract_attempt_claim(&claimed)
}

/// Complete a magic-prompt job through the same claim + worker-owned progress
/// shape production uses; `result` carries the model reply.
pub(crate) async fn complete_prompt_refine_job(app: &axum::Router, job_id: &str, result: Value) {
    const WORKER_ID: &str = "test-prompt-refine-worker";
    let claim = claim_job_as_worker_on_route(
        app,
        job_id,
        WORKER_ID,
        &["gpu", "prompt_refine"],
        TestPortableRoute::MlxMacos,
    )
    .await;
    let (status, _) = request(
        app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/progress"),
        with_attempt_claim(
            json!({
                "status": "completed",
                "stage": "completed",
                "progress": 1,
                "message": "Caption ready.",
                "workerId": WORKER_ID,
                "result": result
            }),
            &claim,
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

/// Either the image job left `pending_caption` (the watcher promoted it) or a new `prompt_refine`
/// re-sample appeared first. Lets a test drive the bounded re-sample loop without racing the two
/// async events (sc-9120).
pub(crate) enum PendingOrRefine {
    Promoted(Value),
    Refine(String),
}

/// Poll until EITHER the image job leaves `pending_caption` OR a `prompt_refine` job other than
/// `exclude_refine` appears — whichever happens first. Used by the bounded-resample degrade test to
/// feed each attempt a prose reply and then observe the eventual degrade to `queued` (sc-9120).
pub(crate) async fn wait_for_job_out_of_pending_caption_or_refine(
    app: &axum::Router,
    job_id: &str,
    exclude_refine: Option<&str>,
) -> PendingOrRefine {
    for _ in 0..250 {
        let (_, jobs) = request(app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
        let items = jobs.as_array().expect("jobs is an array");
        // Prefer promotion when the image job has already left pending_caption.
        if let Some(job) = items.iter().find(|job| job["id"] == job_id) {
            if job["status"] != "pending_caption" {
                return PendingOrRefine::Promoted(job.clone());
            }
        }
        if let Some(id) = items
            .iter()
            .filter(|job| job["type"] == "prompt_refine" && job["status"] == "queued")
            .find_map(|job| job["id"].as_str().filter(|id| Some(*id) != exclude_refine))
        {
            return PendingOrRefine::Refine(id.to_owned());
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("neither a promotion nor a new refine job appeared for {job_id}");
}

/// Poll a job by id until it leaves `pending_caption` (the background caption watcher promoted it),
/// and return its final snapshot. Used by the fully-async Ideogram tests (sc-9120): the POST returns
/// immediately in `pending_caption`, and the prompt rewrite lands on a later async promotion.
pub(crate) async fn wait_for_job_out_of_pending_caption(app: &axum::Router, job_id: &str) -> Value {
    for _ in 0..250 {
        let (status, job) = request(
            app.clone(),
            "GET",
            &format!("/api/v1/jobs/{job_id}"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        if job["status"] != "pending_caption" {
            return job;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("the pending_caption job {job_id} was never promoted out of pending_caption");
}

pub(crate) async fn request_multipart_lora_pair_upload(
    app: axum::Router,
    fields: &[(&str, &str)],
    primary: (&str, &[u8]),
    secondary: (&str, &[u8]),
) -> (StatusCode, Value) {
    let boundary = "SCENEWORKS_LORA_PAIR_BOUNDARY";
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    for (part_name, (filename, bytes)) in [("file", primary), ("secondaryFile", secondary)] {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"{part_name}\"; filename=\"{filename}\"\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(b"Content-Type: application/octet-stream\r\n\r\n");
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    let (status, _, bytes) = request_raw(
        app,
        "POST",
        "/api/v1/loras/import",
        body,
        &[(
            "content-type",
            &format!("multipart/form-data; boundary={boundary}"),
        )],
    )
    .await;
    let value = serde_json::from_slice(&bytes).expect("json body parses");
    (status, value)
}

pub(crate) async fn request_multipart_model_upload(
    app: axum::Router,
    fields: &[(&str, &str)],
    filename: &str,
    bytes: &[u8],
) -> (StatusCode, Value) {
    let boundary = "SCENEWORKS_MODEL_BOUNDARY";
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        format!("Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n")
            .as_bytes(),
    );
    body.extend_from_slice(b"Content-Type: application/octet-stream\r\n\r\n");
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let (status, _, bytes) = request_raw(
        app,
        "POST",
        "/api/v1/models/import",
        body,
        &[(
            "content-type",
            &format!("multipart/form-data; boundary={boundary}"),
        )],
    )
    .await;
    let value = serde_json::from_slice(&bytes).expect("json body parses");
    (status, value)
}

// Helper: write a minimal but COMPLETE set of weight-bearing components
// (text_encoder / transformer / vae, each with config.json + a weight file) into
// a diffusers snapshot dir, so a test can focus on a single weightless component.
pub(crate) fn write_complete_weight_bearing_components(cache_dir: &std::path::Path) {
    for dir in ["text_encoder", "transformer", "vae"] {
        let component_dir = cache_dir.join(dir);
        std::fs::create_dir_all(&component_dir).expect("component dir creates");
        std::fs::write(component_dir.join("config.json"), "{}").expect("config writes");
        std::fs::write(
            component_dir.join("diffusion_pytorch_model.safetensors"),
            "weights",
        )
        .expect("weights write");
    }
}

pub(crate) fn single_model_manifest(config_dir: &std::path::Path, id: &str, repo: &str) {
    std::fs::create_dir_all(config_dir).expect("manifest dir creates");
    std::fs::write(
        config_dir.join("builtin.models.jsonc"),
        format!(
            r#"{{ "schemaVersion": 1, "models": [{{
                "id": "{id}", "name": "{id}", "type": "image", "family": "test",
                "downloads": [{{ "provider": "huggingface", "repo": "{repo}" }}]
            }}] }}"#
        ),
    )
    .expect("builtin models writes");
    for file in [
        "user.models.jsonc",
        "builtin.loras.jsonc",
        "user.loras.jsonc",
        "builtin.recipe-presets.jsonc",
        "user.recipe-presets.jsonc",
    ] {
        let key = if file.contains("preset") {
            "presets"
        } else if file.contains("lora") {
            "loras"
        } else {
            "models"
        };
        std::fs::write(
            config_dir.join(file),
            format!(r#"{{ "schemaVersion": 1, "{key}": [] }}"#),
        )
        .expect("empty manifest writes");
    }
}

#[cfg(windows)]
pub(crate) fn create_test_symlink_file(
    target: &std::path::Path,
    link: &std::path::Path,
) -> std::io::Result<()> {
    std::os::windows::fs::symlink_file(target, link)
}

#[cfg(unix)]
pub(crate) fn create_test_symlink_file(
    target: &std::path::Path,
    link: &std::path::Path,
) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

/// Write the empty sibling manifests a `model_catalog` build requires, so a co-requisite test
/// (sc-9696) only has to author its own `builtin.models.jsonc`.
pub(crate) fn write_empty_sibling_manifests(config_dir: &std::path::Path) {
    for (name, key) in [
        ("user.models.jsonc", "models"),
        ("builtin.loras.jsonc", "loras"),
        ("user.loras.jsonc", "loras"),
        ("builtin.recipe-presets.jsonc", "presets"),
        ("user.recipe-presets.jsonc", "presets"),
    ] {
        std::fs::write(
            config_dir.join(name),
            format!("{{ \"schemaVersion\": 1, \"{key}\": [] }}"),
        )
        .expect("sibling manifest writes");
    }
}

/// Drive a request but read only the status line, dropping the body. Needed for the
/// SSE stream endpoint whose successful response body never ends (buffering it would
/// hang the test).
pub(crate) async fn request_status_only(app: axum::Router, method: &str, uri: &str) -> StatusCode {
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .expect("request builds");
    app.oneshot(request)
        .await
        .expect("response returns")
        .status()
}

/// Connect to the never-ending SSE endpoint and collect its first `event_count`
/// complete event blocks. This exercises the real router/body framing without
/// waiting for the stream to close.
pub(crate) async fn request_sse_prefix(
    app: axum::Router,
    uri: &str,
    event_count: usize,
) -> (StatusCode, Vec<(String, Value)>) {
    let (status, detailed) = request_sse_prefix_with_ids(app, uri, event_count).await;
    (
        status,
        detailed
            .into_iter()
            .map(|(event, _id, data)| (event, data))
            .collect(),
    )
}

pub(crate) async fn request_sse_prefix_with_ids(
    app: axum::Router,
    uri: &str,
    event_count: usize,
) -> (StatusCode, Vec<(String, Option<u64>, Value)>) {
    let request = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .expect("request builds");
    let response = app.oneshot(request).await.expect("response returns");
    let status = response.status();
    let mut stream = response.into_body().into_data_stream();
    let mut wire = String::new();
    while wire.matches("\n\n").count() < event_count {
        let chunk = tokio::time::timeout(Duration::from_secs(2), stream.next())
            .await
            .expect("SSE prefix arrives before timeout")
            .expect("SSE stream remains open")
            .expect("SSE body chunk reads");
        wire.push_str(std::str::from_utf8(&chunk).expect("SSE is UTF-8"));
        assert!(
            wire.len() < 1024 * 1024,
            "SSE prefix must stay bounded while collecting initial events"
        );
    }
    let events = wire
        .split("\n\n")
        .filter(|block| !block.is_empty())
        .take(event_count)
        .map(|block| {
            let mut event = None;
            let mut id = None;
            let mut data = None;
            for line in block.lines() {
                if let Some(value) = line.strip_prefix("event: ") {
                    event = Some(value.to_owned());
                } else if let Some(value) = line.strip_prefix("id: ") {
                    id = Some(value.parse().expect("SSE id is an integer revision"));
                } else if let Some(value) = line.strip_prefix("data: ") {
                    data = Some(serde_json::from_str(value).expect("SSE event data is valid JSON"));
                }
            }
            (
                event.expect("SSE block has an event name"),
                id,
                data.expect("SSE block has event data"),
            )
        })
        .collect();
    (status, events)
}

/// Status-only variant of `request_with_peer_headers`: rmcp's non-auth error
/// bodies (e.g. the 406 below) are plain text, so the JSON-parsing helpers
/// don't apply.
pub(crate) async fn mcp_status_with_peer(
    app: axum::Router,
    peer: &str,
    headers: &[(&str, &str)],
) -> StatusCode {
    use axum::extract::ConnectInfo;
    use std::net::SocketAddr;
    let mut builder = Request::builder()
        .method("POST")
        .uri("/mcp")
        .header("content-type", "application/json")
        // Real HTTP/1.1 clients always send Host; the raw oneshot path doesn't,
        // and rmcp 400s a host-less request before the Accept check.
        .header("host", "127.0.0.1");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let mut request = builder
        .body(Body::from(json!({}).to_string()))
        .expect("request builds");
    let addr: SocketAddr = peer.parse().expect("peer addr parses");
    request.extensions_mut().insert(ConnectInfo(addr));
    let response = app.oneshot(request).await.expect("response returns");
    response.status()
}

pub(crate) fn mcp_tool_content_json(result: &rmcp::model::CallToolResult) -> Value {
    let text = result
        .content
        .first()
        .and_then(|block| block.as_text())
        .map(|text| text.text.as_str())
        .expect("tool result has one text content block");
    serde_json::from_str(text).expect("tool content is JSON")
}

/// A ComfyUI-style Wan adapter (keys taken from a real
/// `wan2.2_t2v_lightx2v_*.safetensors`) written at `path`, parent dirs included.
pub(crate) fn write_comfy_wan_adapter(path: &std::path::Path) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("adapter parent dir");
    }
    let keys: Vec<String> = [
        "diffusion_model.blocks.0.cross_attn.k.lora_down.weight",
        "diffusion_model.blocks.0.cross_attn.k.lora_up.weight",
        "diffusion_model.blocks.0.cross_attn.v.lora_down.weight",
        "diffusion_model.blocks.0.cross_attn.v.lora_up.weight",
        "diffusion_model.blocks.0.self_attn.q.lora_down.weight",
        "diffusion_model.blocks.0.self_attn.q.lora_up.weight",
        "diffusion_model.blocks.0.ffn.0.lora_down.weight",
        "diffusion_model.blocks.0.ffn.0.lora_up.weight",
    ]
    .iter()
    .map(|key| (*key).to_owned())
    .collect();
    write_test_safetensors_with_keys(path, &keys);
}

/// Poll interval used while waiting on a [`TestSerializationLock`].
const TEST_SERIALIZATION_POLL: Duration = Duration::from_secs(5);

/// Default bound on how long a SINGLE holder may own a
/// [`TestSerializationLock`] before waiters declare it wedged. Right for locks
/// whose holders only perform short, fixed-bound waits. A lock whose holders
/// legitimately hold across work-proportional budgets (sc-19801: the catalog
/// scan-idle budget is derived from the row count and exceeds this for the
/// heavy scans) must pass its own derived bound via
/// [`TestSerializationLock::with_max_hold`] — otherwise the wedge detector
/// fires on a merely slow, still-progressing holder, which is exactly the
/// false-failure class the derived budgets exist to remove.
const TEST_SERIALIZATION_MAX_HOLD: Duration = Duration::from_secs(300);

/// A process-global lock that serializes tests sharing mutable global state,
/// with a wedge detector attached.
///
/// `tokio::sync::Mutex` is the right primitive for the mutual exclusion itself:
/// the guard is held across `.await`, so a blocking mutex would trip
/// `clippy::await_holding_lock`, and tokio's semaphore hands the permit on
/// through a `Waker` that simply unparks the next test's thread, which works
/// fine across the dozens of independent per-test runtimes in this crate.
///
/// What it does NOT give you is any signal when a holder never releases. libtest
/// prints no line at all for a test that never returns, so one wedged holder
/// silently takes every later user of the lock with it and the whole binary just
/// goes quiet — which is how sc-19764 reached CI, as a CANCELLED 30-minute
/// `parity-rust` job that named no failing test (PR #2346: 594 of 597 tests
/// printed, then 21 idle minutes).
///
/// The detector deliberately bounds the **hold**, not the acquire. These locks
/// serialize ~19 tests apiece, so a bound on the acquire would scale with the
/// queue and fire on a merely slow runner — measured here: a loaded host took
/// 303 s for the module, which a 300 s acquire bound turned into a false
/// failure. A single holder that has owned the lock for five minutes, on the
/// other hand, is wedged by definition however slow the host is.
pub(crate) struct TestSerializationLock {
    name: &'static str,
    max_hold: Duration,
    lock: tokio::sync::Mutex<()>,
    held_since: std::sync::Mutex<Option<std::time::Instant>>,
}

impl TestSerializationLock {
    pub(crate) fn new(name: &'static str) -> Self {
        Self::with_max_hold(name, TEST_SERIALIZATION_MAX_HOLD)
    }

    /// A lock whose holders legitimately hold across long, work-derived waits
    /// declares its own hold bound, derived the same way as those waits — see
    /// [`TEST_SERIALIZATION_MAX_HOLD`] for why the default would misfire there.
    pub(crate) fn with_max_hold(name: &'static str, max_hold: Duration) -> Self {
        Self {
            name,
            max_hold,
            lock: tokio::sync::Mutex::new(()),
            held_since: std::sync::Mutex::new(None),
        }
    }

    pub(crate) async fn acquire(&self) -> TestSerializationGuard<'_> {
        // ONE acquire future, pinned and re-polled. Wrapping `lock()` in a
        // `timeout` per tick would instead DROP and rebuild it every tick, and a
        // dropped `tokio::sync::Mutex` acquire loses its place in the semaphore's
        // FIFO queue — which would trade a wedge detector for a starvation
        // source. `select!` re-polls the pinned future without dropping it, so
        // the queue position survives every tick.
        let acquire = self.lock.lock();
        tokio::pin!(acquire);
        loop {
            tokio::select! {
                guard = &mut acquire => {
                    *self
                        .held_since
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        Some(std::time::Instant::now());
                    return TestSerializationGuard {
                        owner: self,
                        guard: Some(guard),
                    };
                }
                () = tokio::time::sleep(TEST_SERIALIZATION_POLL) => {
                    let held_for = self
                        .held_since
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .map(|since| since.elapsed());
                    if let Some(held_for) = held_for {
                        assert!(
                            held_for <= self.max_hold,
                            "test serialization lock `{}` has been held by one test for {held_for:?} \
                             (limit {:?}) — that holder is wedged, and \
                             every later user of the lock is stuck behind it",
                            self.name,
                            self.max_hold
                        );
                    }
                }
            }
        }
    }
}

pub(crate) struct TestSerializationGuard<'a> {
    owner: &'a TestSerializationLock,
    guard: Option<tokio::sync::MutexGuard<'a, ()>>,
}

impl Drop for TestSerializationGuard<'_> {
    fn drop(&mut self) {
        // Clear the hold stamp BEFORE releasing, so the next holder's stamp
        // cannot be wiped by this drop.
        *self
            .owner
            .held_since
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        drop(self.guard.take());
    }
}

#[tokio::test]
async fn project_builder_preserves_transport_and_response() {
    let name = String::from("quoted \"project\"\nname");
    let expected_name = name.clone();
    let (status, body) = create_project_with_request(
        axum::Router::new(),
        &name,
        |_, method, uri, payload| async move {
            assert_eq!(method, "POST");
            assert_eq!(uri, "/api/v1/projects");
            assert_eq!(payload, json!({ "name": expected_name }));
            (
                StatusCode::CONFLICT,
                json!({ "detail": "transport response" }),
            )
        },
    )
    .await;
    assert_eq!(name, "quoted \"project\"\nname");
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body, json!({ "detail": "transport response" }));
}
