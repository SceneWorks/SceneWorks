#[tokio::test]
async fn lora_file_and_directory_import_preserve_copy_semantics() {
    let temp = tempdir().expect("tempdir creates");
    let source_file = temp.path().join("mira.safetensors");
    tokio::fs::write(&source_file, b"lora").await.unwrap();
    let file_target = temp.path().join("file-target");

    copy_lora_source(&source_file, &file_target).await.unwrap();

    assert_eq!(
        tokio::fs::read(file_target.join("mira.safetensors"))
            .await
            .unwrap(),
        b"lora"
    );

    let source_dir = temp.path().join("source-dir");
    tokio::fs::create_dir_all(source_dir.join("nested"))
        .await
        .unwrap();
    tokio::fs::write(source_dir.join("nested/adapter.safetensors"), b"adapter")
        .await
        .unwrap();
    let dir_target = temp.path().join("dir-target");

    copy_lora_source(&source_dir, &dir_target).await.unwrap();

    assert_eq!(
        tokio::fs::read(dir_target.join("nested/adapter.safetensors"))
            .await
            .unwrap(),
        b"adapter"
    );
}

#[tokio::test]
async fn uploaded_lora_source_cleanup_removes_staged_file_and_parent() {
    let temp = tempdir().expect("tempdir creates");
    let mut settings = test_settings("http://127.0.0.1:9".to_owned(), None);
    settings.data_dir = temp.path().join("data");
    let upload_dir = settings.data_dir.join("cache/lora-uploads/upload-1");
    tokio::fs::create_dir_all(&upload_dir).await.unwrap();
    let source_file = upload_dir.join("detail.safetensors");
    tokio::fs::write(&source_file, b"lora").await.unwrap();
    let mut payload = serde_json::Map::new();
    payload.insert(
        "sourcePath".to_owned(),
        json!(source_file.display().to_string()),
    );
    payload.insert("uploadedSourcePath".to_owned(), json!(true));

    cleanup_uploaded_import_source(&settings, &payload)
        .await
        .unwrap();

    assert!(!source_file.exists());
    assert!(!upload_dir.exists());
}

#[tokio::test]
async fn uploaded_lora_source_cleanup_rejects_paths_outside_upload_cache() {
    let temp = tempdir().expect("tempdir creates");
    let mut settings = test_settings("http://127.0.0.1:9".to_owned(), None);
    settings.data_dir = temp.path().join("data");
    let outside_file = temp.path().join("outside.safetensors");
    tokio::fs::write(&outside_file, b"lora").await.unwrap();
    let mut payload = serde_json::Map::new();
    payload.insert(
        "sourcePath".to_owned(),
        json!(outside_file.display().to_string()),
    );
    payload.insert("uploadedSourcePath".to_owned(), json!(true));

    let error = cleanup_uploaded_import_source(&settings, &payload)
        .await
        .expect_err("outside path is rejected");

    assert!(matches!(error, WorkerError::InvalidPayload(_)));
    assert!(outside_file.exists());
}

#[tokio::test]
async fn uploaded_lora_file_import_prefers_move_over_copy() {
    let temp = tempdir().expect("tempdir creates");
    let source_file = temp.path().join("uploaded.safetensors");
    tokio::fs::write(&source_file, b"lora").await.unwrap();
    let target_dir = temp.path().join("target");

    import_lora_source_path(&source_file, &target_dir, true)
        .await
        .unwrap();

    assert!(!source_file.exists());
    assert_eq!(
        tokio::fs::read(target_dir.join("uploaded.safetensors"))
            .await
            .unwrap(),
        b"lora"
    );
}

#[tokio::test]
async fn paired_moe_upload_writes_high_low_convention_files() {
    // sc-1991: a bring-your-own Wan A14B MoE pair must land in one record under the
    // dot-delimited high/low_noise convention (off-convention upload names are
    // normalized), so the Python resolver detects the pair and resolves the high
    // half as the primary. Both halves are written into the same target dir.
    let temp = tempdir().expect("tempdir creates");
    let high_upload = temp.path().join("upload-hi").join("HighNoise.safetensors");
    let low_upload = temp.path().join("upload-lo").join("low-noise.safetensors");
    tokio::fs::create_dir_all(high_upload.parent().unwrap())
        .await
        .unwrap();
    tokio::fs::create_dir_all(low_upload.parent().unwrap())
        .await
        .unwrap();
    tokio::fs::write(&high_upload, b"high").await.unwrap();
    tokio::fs::write(&low_upload, b"low").await.unwrap();
    let target_dir = temp.path().join("loras").join("my_moe");

    let (high_name, low_name) = wan_moe_pair_filenames("my_moe");
    assert_eq!(high_name, "my_moe.high_noise.safetensors");
    assert_eq!(low_name, "my_moe.low_noise.safetensors");

    import_lora_source_file_as(&high_upload, &target_dir, &high_name, true)
        .await
        .unwrap();
    import_lora_source_file_as(&low_upload, &target_dir, &low_name, true)
        .await
        .unwrap();

    assert_eq!(
        tokio::fs::read(target_dir.join(&high_name)).await.unwrap(),
        b"high"
    );
    assert_eq!(
        tokio::fs::read(target_dir.join(&low_name)).await.unwrap(),
        b"low"
    );
    // The high-noise file sorts first, so directory resolution picks it as primary.
    assert!(high_name < low_name);
    // prefer_move consumed both staged uploads.
    assert!(!high_upload.exists());
    assert!(!low_upload.exists());
}

#[tokio::test]
async fn paired_moe_upload_rejects_single_digest_before_network_or_file_move() {
    use sha2::{Digest, Sha256};

    let temp = tempdir().expect("tempdir creates");
    let mut settings = test_settings("http://127.0.0.1:1".to_owned(), None);
    settings.data_dir = temp.path().join("data");
    settings.api_url = "http://127.0.0.1:1".to_owned();
    let upload_dir = settings.data_dir.join("cache/lora-uploads/upload-1");
    tokio::fs::create_dir_all(&upload_dir).await.unwrap();
    let high_upload = upload_dir.join("high.safetensors");
    let low_upload = upload_dir.join("low.safetensors");
    tokio::fs::write(&high_upload, b"high").await.unwrap();
    tokio::fs::write(&low_upload, b"low").await.unwrap();
    // This digest matches the lexicographically first/high file, the exact case the old
    // enumeration-first verification incorrectly accepted while leaving the low half unchecked.
    let first_digest = format!("{:x}", Sha256::digest(b"high"));

    let mut job_json = job_snapshot_json("job-1", false);
    job_json["type"] = json!("lora_import");
    job_json["payload"] = json!({
        "loraId": "my_moe",
        "sourcePath": high_upload.display().to_string(),
        "secondarySourcePath": low_upload.display().to_string(),
        "uploadedSourcePath": true,
        "expectedSha256": first_digest,
    });
    let job: JobSnapshot = serde_json::from_value(job_json).expect("job deserializes");
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let error = super::model_jobs::run_lora_import_job(&api, &settings, &client, &job)
        .await
        .expect_err("one digest cannot verify a two-file upload");
    assert!(
        error
            .to_string()
            .contains("ambiguous with secondarySourcePath"),
        "digest contract rejection must win before the unreachable heartbeat: {error:?}"
    );
    assert!(high_upload.is_file(), "high staged source was not moved");
    assert!(low_upload.is_file(), "low staged source was not moved");
    assert!(
        !settings.data_dir.join("loras/my_moe").exists(),
        "no target directory is created for a rejected contract"
    );
}

#[test]
fn lora_import_digest_contract_allows_unambiguous_single_or_pair_inputs() {
    let mut payload = JsonObject::new();
    payload.insert("expectedSha256".to_owned(), json!("a".repeat(64)));
    super::model_jobs::validate_lora_import_digest_contract(&payload)
        .expect("single-file digest remains supported");

    payload.remove("expectedSha256");
    payload.insert(
        "secondarySourcePath".to_owned(),
        json!("/staged/low.safetensors"),
    );
    super::model_jobs::validate_lora_import_digest_contract(&payload)
        .expect("paired upload without one ambiguous digest remains supported");
}

#[tokio::test]
async fn lora_url_import_downloads_to_named_file() {
    let temp = tempdir().expect("tempdir creates");
    let source_url = spawn_binary_stub(b"url-lora".to_vec()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = source_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let target_dir = temp.path().join("url-target");

    download_lora_source_url(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &format!("{source_url}/loras/style.safetensors"),
        &target_dir,
    )
    .await
    .expect("url LoRA downloads");

    assert_eq!(
        tokio::fs::read(target_dir.join("style.safetensors"))
            .await
            .unwrap(),
        b"url-lora"
    );
}

/// A minimal valid safetensors adapter: 8-byte LE header length + JSON header + tensor bytes.
fn safetensors_adapter_bytes(metadata: Value, keys: &[&str]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), metadata);
    for key in keys {
        header.insert(
            (*key).to_owned(),
            json!({"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}),
        );
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("serialize header");
    let mut buffer = (header_bytes.len() as u64).to_le_bytes().to_vec();
    buffer.extend_from_slice(&header_bytes);
    buffer.extend_from_slice(&[0u8; 4]);
    buffer
}

/// 🔴 sc-14057: the URL/repo import route has **no file on disk when the API queues the job**, so
/// the API's pre-flight `read_adapter_metadata` — which fills `networkType` / `rank` / `alpha` for a
/// local or uploaded source — records nothing. Without a post-download read, two identical adapters
/// would be described differently purely by how they were ingested.
///
/// End-to-end through `run_lora_import_job`: the queued `manifestEntry` carries no declared
/// metadata, and the manifest actually written to disk carries exactly what the downloaded file
/// states. Remove the `apply_adapter_metadata_to_manifest_entry` call in `run_lora_import_job` and
/// this goes red.
#[tokio::test]
async fn lora_url_import_records_the_downloaded_adapters_declared_metadata() {
    let temp = tempdir().expect("tempdir creates");
    // Declares a network type and rank but NO alpha — the common third-party shape, and the case
    // that must not be back-filled from `rank`.
    let adapter = safetensors_adapter_bytes(
        json!({ "networkType": "lokr", "rank": "16" }),
        &["transformer_blocks.0.attn.to_q.lokr_w1"],
    );
    let base_url = spawn_binary_stub(adapter).await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url.clone();
    settings.data_dir = temp.path().join("data");
    settings.config_dir = temp.path().join("config");
    let manifest_path = settings
        .config_dir
        .join("manifests")
        .join("user.loras.jsonc");
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let mut job_json = job_snapshot_json("job-1", false);
    job_json["type"] = json!("lora_import");
    // Exactly what `queue_lora_import_job` emits for a `sourceUrl` import: a manifest entry with
    // no `networkType` / `rank` / `alpha`, because there was no file to inspect.
    job_json["payload"] = json!({
        "loraId": "mage_flow_realism",
        "sourceUrl": format!("{base_url}/loras/realism.safetensors"),
        "manifestPath": manifest_path.display().to_string(),
        "manifestEntry": {
            "id": "mage_flow_realism",
            "name": "Realism",
            "scope": "global",
            "source": {
                "provider": "url",
                "url": format!("{base_url}/loras/realism.safetensors"),
                "path": "loras/mage_flow_realism",
            },
            "files": ["realism.safetensors"],
            "triggerWords": [],
        },
    });
    let job: JobSnapshot = serde_json::from_value(job_json).expect("job deserializes");

    super::model_jobs::run_lora_import_job(&api, &settings, &client, &job)
        .await
        .expect("url LoRA import completes");

    let written = tokio::fs::read_to_string(&manifest_path)
        .await
        .expect("manifest written");
    let manifest: Value =
        serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(&written))
            .expect("manifest parses as JSON");
    let entry = manifest["loras"]
        .as_array()
        .and_then(|entries| {
            entries
                .iter()
                .find(|entry| entry["id"] == "mage_flow_realism")
        })
        .expect("the imported entry is in the manifest");

    assert_eq!(entry["networkType"], json!("lokr"));
    assert_eq!(entry["rank"], json!(16));
    // 🔴 The file declares no alpha, so none is recorded — `alpha` must NOT inherit `rank`.
    assert!(
        entry.get("alpha").is_none(),
        "alpha must stay absent, not inherit rank: {entry}"
    );
    // The family reconcile this rides alongside still works: a 1-block LoKr proves no architecture,
    // so the entry stays family-less rather than being mislabelled.
    assert!(
        entry.get("family").is_none(),
        "an inconclusive adapter must not gain a family: {entry}"
    );
}

/// A URL import declared `minimax-h3` whose file is a community LoRA in the flattened H3 key space
/// without the trainer stamps — the `MMH3-CelShadingStyle-V1` layout: MLP-only blocks 30..40,
/// rank 16, fused FC1. The post-download header check must route it as generic kohya (as
/// inference's installs do, SW-7096) and complete the import, not demand the trainer stamp.
#[tokio::test]
async fn lora_url_import_accepts_an_unstamped_partial_minimax_h3_kohya_adapter() {
    let temp = tempdir().expect("tempdir creates");
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), json!({ "comment": "filler" }));
    for block in 30..=40 {
        for (leaf, input, output) in [("mlp_fc1", 5_376, 28_672), ("mlp_fc2", 14_336, 5_376)] {
            let target = format!("lora_unet_blocks_{block}_{leaf}");
            for (suffix, shape) in [
                ("lora_down.weight", json!([16, input])),
                ("lora_up.weight", json!([output, 16])),
                ("alpha", json!([])),
            ] {
                header.insert(
                    format!("{target}.{suffix}"),
                    json!({"dtype": "F32", "shape": shape, "data_offsets": [0, 0]}),
                );
            }
        }
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("serialize header");
    let mut adapter = (header_bytes.len() as u64).to_le_bytes().to_vec();
    adapter.extend_from_slice(&header_bytes);
    let base_url = spawn_binary_stub(adapter).await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url.clone();
    settings.data_dir = temp.path().join("data");
    settings.config_dir = temp.path().join("config");
    let manifest_path = settings
        .config_dir
        .join("manifests")
        .join("user.loras.jsonc");
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let mut job_json = job_snapshot_json("job-1", false);
    job_json["type"] = json!("lora_import");
    job_json["payload"] = json!({
        "loraId": "mmh3_cel_shading",
        "family": "minimax-h3",
        "sourceUrl": format!("{base_url}/loras/cel.safetensors"),
        "manifestPath": manifest_path.display().to_string(),
        "manifestEntry": {
            "id": "mmh3_cel_shading",
            "name": "Cel shading",
            "scope": "global",
            "family": "minimax-h3",
            "source": {
                "provider": "url",
                "url": format!("{base_url}/loras/cel.safetensors"),
                "path": "loras/mmh3_cel_shading",
            },
            "files": ["cel.safetensors"],
            "triggerWords": [],
        },
    });
    let job: JobSnapshot = serde_json::from_value(job_json).expect("job deserializes");

    super::model_jobs::run_lora_import_job(&api, &settings, &client, &job)
        .await
        .expect("an unstamped partial MiniMax-H3 kohya LoRA imports");

    let written = tokio::fs::read_to_string(&manifest_path)
        .await
        .expect("manifest written: the import completed instead of failing the job");
    assert!(written.contains("mmh3_cel_shading"), "{written}");
}

#[tokio::test]
async fn lora_url_import_skips_existing_matching_file() {
    let temp = tempdir().expect("tempdir creates");
    let source_url = spawn_binary_stub(b"new-lora".to_vec()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = source_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let target_dir = temp.path().join("url-target");
    tokio::fs::create_dir_all(&target_dir).await.unwrap();
    tokio::fs::write(target_dir.join("style.safetensors"), b"old-lora")
        .await
        .unwrap();

    download_lora_source_url(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &format!("{source_url}/loras/style.safetensors"),
        &target_dir,
    )
    .await
    .expect("existing LoRA is accepted");

    assert_eq!(
        tokio::fs::read(target_dir.join("style.safetensors"))
            .await
            .unwrap(),
        b"old-lora"
    );
}

#[tokio::test]
async fn download_snapshot_rejects_truncated_file() {
    let temp = tempdir().expect("tempdir creates");
    // The stub serves 4 bytes, but the snapshot claims the shard is 64 —
    // a truncated transfer that must not be accepted as complete.
    let base_url = spawn_binary_stub(b"trun".to_vec()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let repo_dir = temp.path().join("models--owner--model");

    let snapshot = HuggingFaceSnapshot {
        files: vec![SnapshotFile {
            path: "shard.safetensors".to_owned(),
            size: Some(64),
            download_url: format!("{base_url}/owner/model/resolve/main/shard.safetensors"),
            sha256: None,
        }],
    };
    let mut progress = DownloadProgress::new(
        "owner/model",
        0,
        snapshot.total_bytes(),
        Duration::from_secs(3600),
    );

    let error = download_snapshot_into_cache(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &repo_dir,
        "main",
        &snapshot,
        &mut progress,
    )
    .await
    .expect_err("truncated shard is rejected");

    assert!(error.to_string().contains("expected"));
    // The partial blob is preserved so a retry can resume it, and the snapshot is
    // never materialized over a corrupt blob.
    assert_eq!(
        tokio::fs::read(repo_dir.join("blobs").join("etag-shard.safetensors"))
            .await
            .unwrap(),
        b"trun"
    );
    assert!(!repo_dir.join("snapshots").exists());
}

#[test]
fn normalize_sha256_accepts_only_real_digests() {
    let hex = "a".repeat(64);
    // Bare 64-hex, a `sha256:` prefix, and uppercase all normalize to lowercase hex.
    assert_eq!(normalize_sha256(&hex).as_deref(), Some(hex.as_str()));
    assert_eq!(
        normalize_sha256(&format!("  sha256:{hex}  ")).as_deref(),
        Some(hex.as_str())
    );
    assert_eq!(
        normalize_sha256(&"A".repeat(64)).as_deref(),
        Some(hex.as_str())
    );
    // A git blob SHA-1 (40 hex), a non-hex string, and empty are not content digests.
    assert_eq!(normalize_sha256(&"a".repeat(40)), None);
    assert_eq!(normalize_sha256(&"z".repeat(64)), None);
    assert_eq!(normalize_sha256(""), None);
}

#[tokio::test]
async fn download_snapshot_rejects_digest_mismatch() {
    let temp = tempdir().expect("tempdir creates");
    let base_url = spawn_binary_stub(b"weights!!".to_vec()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let repo_dir = temp.path().join("models--owner--model");

    // The transfer is complete (size matches) but the source-declared sha256 does
    // not — a corrupted download that must be rejected and discarded (sc-6137).
    let snapshot = HuggingFaceSnapshot {
        files: vec![SnapshotFile {
            path: "model.safetensors".to_owned(),
            size: Some(9),
            download_url: format!("{base_url}/owner/model/resolve/main/model.safetensors"),
            sha256: Some("0".repeat(64)),
        }],
    };
    let mut progress = DownloadProgress::new(
        "owner/model",
        0,
        snapshot.total_bytes(),
        Duration::from_secs(3600),
    );

    let error = download_snapshot_into_cache(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &repo_dir,
        "main",
        &snapshot,
        &mut progress,
    )
    .await
    .expect_err("a digest mismatch is rejected");

    assert!(error
        .to_string()
        .to_ascii_lowercase()
        .contains("integrity check"));
    // The corrupt blob is removed and the snapshot is never materialized.
    assert!(!repo_dir
        .join("blobs")
        .join("etag-model.safetensors")
        .exists());
    assert!(!repo_dir.join("snapshots").exists());
}

#[tokio::test]
async fn download_snapshot_accepts_matching_digest() {
    use sha2::{Digest, Sha256};
    let temp = tempdir().expect("tempdir creates");
    let base_url = spawn_binary_stub(b"weights!!".to_vec()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let repo_dir = temp.path().join("models--owner--model");

    let digest = format!("{:x}", Sha256::digest(b"weights!!"));
    let snapshot = HuggingFaceSnapshot {
        files: vec![SnapshotFile {
            path: "model.safetensors".to_owned(),
            size: Some(9),
            download_url: format!("{base_url}/owner/model/resolve/main/model.safetensors"),
            sha256: Some(digest),
        }],
    };
    let mut progress = DownloadProgress::new(
        "owner/model",
        0,
        snapshot.total_bytes(),
        Duration::from_secs(3600),
    );

    download_snapshot_into_cache(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &repo_dir,
        "main",
        &snapshot,
        &mut progress,
    )
    .await
    .expect("a matching digest is accepted");

    assert_eq!(
        tokio::fs::read(repo_dir.join("blobs").join("etag-model.safetensors"))
            .await
            .unwrap(),
        b"weights!!"
    );
}

/// A snapshot download reads each file back exactly once — the blob's verification, which is what
/// catches bytes replaced on disk mid-transfer — and that one read is the only proof needed: the
/// snapshot entry (a Windows hard link) is not hashed again, and the first load's seal redeems the
/// proof instead of hashing the entry.
#[tokio::test]
async fn download_snapshot_verifies_once_and_its_first_load_seal_hashes_nothing() {
    use sha2::{Digest, Sha256};
    let temp = tempdir().expect("tempdir creates");
    let base_url = spawn_binary_stub(b"weights!!".to_vec()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let repo_dir = temp.path().join("models--owner--model");

    let digest = Sha256::digest(b"weights!!");
    let snapshot = HuggingFaceSnapshot {
        files: vec![SnapshotFile {
            path: "model.safetensors".to_owned(),
            size: Some(9),
            download_url: format!("{base_url}/owner/model/resolve/main/model.safetensors"),
            sha256: Some(format!("{digest:x}")),
        }],
    };
    let mut progress = DownloadProgress::new(
        "owner/model",
        0,
        snapshot.total_bytes(),
        Duration::from_secs(3600),
    );
    let commit = download_snapshot_into_cache(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &repo_dir,
        "main",
        &snapshot,
        &mut progress,
    )
    .await
    .expect("a matching digest is accepted");

    let marker = temp
        .path()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let reread: Vec<_> = crate::downloads::VERIFY_FILE_HASHES
        .lock()
        .unwrap()
        .iter()
        .filter(|path| path.to_string_lossy().contains(&marker))
        .cloned()
        .collect();
    assert_eq!(
        reread.len(),
        1,
        "only the blob's verification reads it back: {reread:?}"
    );
    assert!(
        reread[0].to_string_lossy().contains("blobs"),
        "the snapshot entry is never re-hashed: {reread:?}"
    );

    let entry = repo_dir
        .join("snapshots")
        .join(&commit)
        .join("model.safetensors");
    assert_eq!(tokio::fs::read(&entry).await.unwrap(), b"weights!!");
    let mut work = Vec::new();
    let pin = gen_core::PinnedWeightsFile::pin_with_progress(
        &entry,
        || Ok(()),
        |progress| work.push((progress.acquisition, progress.hashed_bytes)),
    )
    .expect("the snapshot entry pins");
    assert_eq!(
        pin.require_content_sha256()
            .expect("download pin carries content sha256")
            .as_slice(),
        digest.as_slice()
    );
    assert!(
        work.iter().all(|(acquisition, hashed)| {
            *hashed == 0 && *acquisition != gen_core::runtime::ArtifactSealAcquisition::ColdContentRead
        }),
        "the first load seal redeems the download's proof instead of hashing: {work:?}"
    );
}

/// Admission's hash-once record describes the SEALED snapshot entry, never whatever occupies its
/// path when the record is stamped: a different file swapped in before the stamp — even one with an
/// older mtime, which the record's own racy rule would trust — records nothing.
#[test]
fn an_entry_replaced_before_admission_stamps_it_is_never_recorded() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    let entry = temp.path().join("model.safetensors");
    std::fs::write(&entry, b"proven-bytes").unwrap();
    let seal = gen_core::PinnedWeightsFile::pin(&entry).expect("the proven entry seals");

    let forged = temp.path().join("forged.safetensors");
    std::fs::write(&forged, b"forged-bytes").unwrap();
    std::fs::File::options()
        .write(true)
        .open(&forged)
        .unwrap()
        .set_modified(std::time::SystemTime::now() - Duration::from_secs(86_400))
        .unwrap();
    std::fs::rename(&forged, &entry).unwrap();

    assert!(
        !crate::downloads::record_sealed_entry_for_admission(&data_dir, &entry, &seal),
        "a replaced entry must not inherit the sealed file's digest"
    );
    let cache = sceneworks_core::verified_source_cache::VerifiedSourceCache::for_data_dir(&data_dir);
    assert_eq!(cache.recorded(&std::fs::canonicalize(&entry).unwrap()), None);

    // The same entry, sealed as it now is, records normally.
    let resealed = gen_core::PinnedWeightsFile::pin(&entry).unwrap();
    assert!(crate::downloads::record_sealed_entry_for_admission(
        &data_dir, &entry, &resealed
    ));
}

#[tokio::test]
async fn download_snapshot_resumes_existing_partial_blob() {
    let temp = tempdir().expect("tempdir creates");
    let base_url = spawn_binary_stub(b"weights!!".to_vec()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let repo_dir = temp.path().join("models--owner--model");
    let blob_path = repo_dir.join("blobs").join("etag-model.safetensors");
    tokio::fs::create_dir_all(blob_path.parent().unwrap())
        .await
        .unwrap();
    tokio::fs::write(&blob_path, b"weig").await.unwrap();

    let snapshot = HuggingFaceSnapshot {
        files: vec![SnapshotFile {
            path: "model.safetensors".to_owned(),
            size: Some(9),
            download_url: format!("{base_url}/owner/model/resolve/main/model.safetensors"),
            sha256: None,
        }],
    };
    let mut progress = DownloadProgress::new(
        "owner/model",
        0,
        snapshot.total_bytes(),
        Duration::from_secs(3600),
    );

    download_snapshot_into_cache(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &repo_dir,
        "main",
        &snapshot,
        &mut progress,
    )
    .await
    .expect("partial blob resumes");

    assert_eq!(tokio::fs::read(&blob_path).await.unwrap(), b"weights!!");
}

#[tokio::test]
async fn download_snapshot_fresh_retry_discards_partial_blob() {
    let temp = tempdir().expect("tempdir creates");
    let base_url = spawn_binary_stub(b"weights!!".to_vec()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let repo_dir = temp.path().join("models--owner--model");
    let blob_path = repo_dir.join("blobs").join("etag-model.safetensors");
    tokio::fs::create_dir_all(blob_path.parent().unwrap())
        .await
        .unwrap();
    tokio::fs::write(&blob_path, b"bad").await.unwrap();

    let snapshot = HuggingFaceSnapshot {
        files: vec![SnapshotFile {
            path: "model.safetensors".to_owned(),
            size: Some(9),
            download_url: format!("{base_url}/owner/model/resolve/main/model.safetensors"),
            sha256: None,
        }],
    };
    let mut progress = DownloadProgress::new(
        "owner/model",
        0,
        snapshot.total_bytes(),
        Duration::from_secs(3600),
    );

    download_snapshot_into_cache(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: true,
        },
        &repo_dir,
        "main",
        &snapshot,
        &mut progress,
    )
    .await
    .expect("fresh retry redownloads from the beginning");

    assert_eq!(tokio::fs::read(&blob_path).await.unwrap(), b"weights!!");
}

// --- Derived fast-tokenizer overlay (Kolors sc-4764, Qwen-Image sc-6570) --------------------

#[test]
fn derived_tokenizer_overlay_targets_only_known_base_repos() {
    let snap = std::path::Path::new("/snap");
    let want = PathBuf::from("/snap/tokenizer/tokenizer.json");
    // Kolors → its SceneWorks tokenizer repo + pinned revision + the snapshot's tokenizer/tokenizer.json.
    assert_eq!(
        derived_tokenizer_overlay("Kwai-Kolors/Kolors-diffusers", snap),
        Some((
            "SceneWorks/kolors-chatglm3-tokenizer",
            "4001e09f10ef05845457b976bbf1d28d54319886",
            want.clone()
        ))
    );
    // Qwen-Image (sc-6570) → its SceneWorks tokenizer repo + pinned revision, same dest.
    assert_eq!(
        derived_tokenizer_overlay("Qwen/Qwen-Image", snap),
        Some((
            "SceneWorks/qwen-image-tokenizer",
            "b0178292f0f4b1be9b5bfdda2b6e97fda0e195c3",
            want.clone()
        ))
    );
    // Qwen-Image-2512 (sc-8271) reuses the same hosted overlay repo → the SAME pinned revision.
    assert_eq!(
        derived_tokenizer_overlay("Qwen/Qwen-Image-2512", snap),
        Some((
            "SceneWorks/qwen-image-tokenizer",
            "b0178292f0f4b1be9b5bfdda2b6e97fda0e195c3",
            want.clone()
        ))
    );
    // Whitespace from a manifest field is tolerated.
    assert_eq!(
        derived_tokenizer_overlay("  Qwen/Qwen-Image  ", snap),
        Some((
            "SceneWorks/qwen-image-tokenizer",
            "b0178292f0f4b1be9b5bfdda2b6e97fda0e195c3",
            want
        ))
    );
    // Every other model is a no-op — including sibling repos that must NOT match.
    assert_eq!(derived_tokenizer_overlay("owner/model", snap), None);
    assert_eq!(
        derived_tokenizer_overlay("Kwai-Kolors/Kolors-IP-Adapter-Plus", snap),
        None
    );
    // Qwen-Image-Edit-2511 ships its own tokenizer.json upstream → no overlay.
    assert_eq!(
        derived_tokenizer_overlay("Qwen/Qwen-Image-Edit-2511", snap),
        None
    );
}

/// sc-9879 (F-077 follow-up): every derived-tokenizer overlay must pin an exact 40-hex lowercase commit
/// (not the mutable `main` branch) so an upstream re-push can't silently swap the derived `tokenizer.json`
/// the in-process generator/trainer constructs from. Mirrors the `_REVISION` format tests in this PR.
#[test]
fn derived_tokenizer_overlay_revisions_are_pinned_commits_not_main() {
    let snap = std::path::Path::new("/snap");
    for base in [
        "Kwai-Kolors/Kolors-diffusers",
        "Qwen/Qwen-Image",
        "Qwen/Qwen-Image-2512",
    ] {
        let (_, revision, _) =
            derived_tokenizer_overlay(base, snap).expect("known base has an overlay");
        assert_ne!(
            revision, "main",
            "{base} tokenizer must pin a fixed revision"
        );
        assert_eq!(
            revision.len(),
            40,
            "a pinned HF revision is a 40-char commit sha ({base})"
        );
        assert!(
            revision
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "the pinned revision must be lowercase hex ({base})"
        );
    }
}

/// A single stub that serves both the HF tree resolve (for the SceneWorks tokenizer repo) and the
/// file bytes (the catch-all), plus the job/progress routes `check_cancel`/progress need. The tree
/// advertises one `tokenizer.json` file sized to `bytes`.
async fn spawn_overlay_stub(bytes: Vec<u8>) -> String {
    let state = BinaryStubState {
        bytes,
        status: AxumStatusCode::OK,
        cancel_requested: false,
    };
    let app = Router::new()
        .route(
            "/api/models/:owner/:repo/tree/:revision",
            get(overlay_tree_stub),
        )
        .merge(crate::test_api_stub::job_progress_routes(job_stub, progress_stub))
        .route("/*path", get(binary_stub).head(binary_head_stub))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let address = listener.local_addr().expect("listener has address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    format!("http://{address}")
}

async fn overlay_tree_stub(State(state): State<BinaryStubState>) -> Response {
    Json(json!([
        { "type": "file", "path": "tokenizer.json", "size": state.bytes.len() }
    ]))
    .into_response()
}

#[tokio::test]
async fn overlay_derived_tokenizer_fetches_and_places_the_kolors_json() {
    let temp = tempdir().expect("tempdir creates");
    let bytes = br#"{"version":"1.0","model":{"type":"BPE"}}"#.to_vec();
    let base_url = spawn_overlay_stub(bytes.clone()).await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    // A real snapshot already has a `tokenizer/` dir (with the slow SP files); the overlay adds the
    // fast json next to them.
    let snapshot_dir = temp.path().join("snapshots").join("abc123");
    tokio::fs::create_dir_all(snapshot_dir.join("tokenizer"))
        .await
        .unwrap();

    overlay_derived_tokenizer(
        &api,
        &settings,
        &client,
        "job-1",
        "Kwai-Kolors/Kolors-diffusers",
        &snapshot_dir,
    )
    .await
    .expect("overlay fetches and places the tokenizer");

    let placed = tokio::fs::read(snapshot_dir.join("tokenizer").join("tokenizer.json"))
        .await
        .expect("tokenizer.json was written");
    assert_eq!(placed, bytes);
}

#[tokio::test]
async fn overlay_derived_tokenizer_overlays_qwen_image() {
    // The Qwen-Image base repo (sc-6570) is overlaid exactly like Kolors — same dest, its own repo.
    let temp = tempdir().expect("tempdir creates");
    let bytes = br#"{"version":"1.0","model":{"type":"BPE"},"qwen":true}"#.to_vec();
    let base_url = spawn_overlay_stub(bytes.clone()).await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let snapshot_dir = temp.path().join("snapshots").join("75e0b4b");
    tokio::fs::create_dir_all(snapshot_dir.join("tokenizer"))
        .await
        .unwrap();

    overlay_derived_tokenizer(
        &api,
        &settings,
        &client,
        "job-1",
        "Qwen/Qwen-Image",
        &snapshot_dir,
    )
    .await
    .expect("qwen-image overlay fetches and places the tokenizer");

    let placed = tokio::fs::read(snapshot_dir.join("tokenizer").join("tokenizer.json"))
        .await
        .expect("tokenizer.json was written");
    assert_eq!(placed, bytes);
}

#[tokio::test]
async fn overlay_derived_tokenizer_is_noop_for_other_repos() {
    // An unreachable base URL: if the guard failed to short-circuit, the resolve would error.
    let temp = tempdir().expect("tempdir creates");
    let settings = test_settings("http://127.0.0.1:1".to_owned(), None);
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    overlay_derived_tokenizer(
        &api,
        &settings,
        &client,
        "job-1",
        "owner/model",
        temp.path(),
    )
    .await
    .expect("unlisted repo is a no-op");
}

#[tokio::test]
async fn overlay_derived_tokenizer_skips_when_already_present() {
    // dest exists → return Ok before any network (unreachable URL proves no download is attempted).
    let temp = tempdir().expect("tempdir creates");
    let tokenizer_dir = temp.path().join("tokenizer");
    tokio::fs::create_dir_all(&tokenizer_dir).await.unwrap();
    tokio::fs::write(tokenizer_dir.join("tokenizer.json"), b"existing")
        .await
        .unwrap();
    let settings = test_settings("http://127.0.0.1:1".to_owned(), None);
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    overlay_derived_tokenizer(
        &api,
        &settings,
        &client,
        "job-1",
        "Qwen/Qwen-Image",
        temp.path(),
    )
    .await
    .expect("present tokenizer is left untouched");
    assert_eq!(
        tokio::fs::read(tokenizer_dir.join("tokenizer.json"))
            .await
            .unwrap(),
        b"existing"
    );
}

#[tokio::test]
async fn download_snapshot_writes_hugging_face_cache_layout() {
    let temp = tempdir().expect("tempdir creates");
    let base_url = spawn_binary_stub(b"weights!!".to_vec()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let repo_dir = temp.path().join("models--owner--model");

    let snapshot = HuggingFaceSnapshot {
        files: vec![SnapshotFile {
            path: "model.safetensors".to_owned(),
            size: Some(9),
            download_url: format!("{base_url}/owner/model/resolve/main/model.safetensors"),
            sha256: None,
        }],
    };
    let mut progress = DownloadProgress::new(
        "owner/model",
        0,
        snapshot.total_bytes(),
        Duration::from_secs(3600),
    );

    download_snapshot_into_cache(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &repo_dir,
        "main",
        &snapshot,
        &mut progress,
    )
    .await
    .expect("snapshot downloads into the hub cache layout");

    // refs/<rev> records the commit reported by the resolve metadata.
    assert_eq!(
        tokio::fs::read_to_string(repo_dir.join("refs").join("main"))
            .await
            .unwrap(),
        "stubcommit"
    );
    // Content lands in a blob named by etag.
    assert_eq!(
        tokio::fs::read(repo_dir.join("blobs").join("etag-model.safetensors"))
            .await
            .unwrap(),
        b"weights!!"
    );
    // The snapshot entry resolves to that content (symlink on unix, copy otherwise).
    assert_eq!(
        tokio::fs::read(
            repo_dir
                .join("snapshots")
                .join("stubcommit")
                .join("model.safetensors")
        )
        .await
        .unwrap(),
        b"weights!!"
    );
}

/// Opt-in: hits the real huggingface.co to confirm the cache layout we write
/// matches what huggingface_hub expects — exercising the live resolve tree, the
/// metadata HEAD (`ETag` for regular files, `X-Linked-Etag` + a CDN redirect for
/// LFS files), and `X-Repo-Commit`. Ignored by default so CI/offline runs never
/// hit the network. Run it with:
///   cargo test -p sceneworks-worker -- --ignored real_huggingface
#[tokio::test]
#[ignore = "network: downloads a tiny public repo from huggingface.co"]
async fn download_snapshot_into_cache_matches_real_huggingface_layout() {
    let temp = tempdir().expect("tempdir creates");
    // Cancel/heartbeat checks go to a benign local stub; the files download from the
    // real huggingface.co set as the HF base URL.
    let api_base = spawn_binary_stub(b"ignored".to_vec()).await;
    let mut settings = test_settings("https://huggingface.co".to_owned(), None);
    settings.api_url = api_base;
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let repo = "hf-internal-testing/tiny-random-bert";
    let repo_dir = temp
        .path()
        .join("models--hf-internal-testing--tiny-random-bert");

    // A small regular file (config.json, ETag path) plus any safetensors weights
    // (LFS path) so both header behaviors are exercised.
    let snapshot = HuggingFaceSnapshot::resolve(
        &client,
        &settings,
        repo,
        "main",
        &["config.json".to_owned(), "*.safetensors".to_owned()],
    )
    .await
    .expect("resolves the live repo tree");
    assert!(
        snapshot.files.iter().any(|file| file.path == "config.json"),
        "expected config.json in the resolved tree"
    );

    let mut progress =
        DownloadProgress::new(repo, 0, snapshot.total_bytes(), Duration::from_secs(3600));
    download_snapshot_into_cache(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "real",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &repo_dir,
        "main",
        &snapshot,
        &mut progress,
    )
    .await
    .expect("downloads the live repo into the hub cache layout");

    // refs/main records the real git commit sha (40 hex chars).
    let commit = tokio::fs::read_to_string(repo_dir.join("refs").join("main"))
        .await
        .expect("refs/main written");
    let commit = commit.trim();
    assert_eq!(
        commit.len(),
        40,
        "commit should be a 40-char git sha: {commit}"
    );

    // Every resolved file materializes under snapshots/<commit>/ with its exact
    // declared size — confirming both the ETag and X-Linked-Etag (LFS) paths.
    let snapshot_dir = repo_dir.join("snapshots").join(commit);
    for file in &snapshot.files {
        let path = snapshot_dir.join(&file.path);
        let bytes = tokio::fs::read(&path)
            .await
            .unwrap_or_else(|_| panic!("{} present in snapshot", file.path));
        assert!(!bytes.is_empty(), "{} is empty", file.path);
        if let Some(size) = file.size {
            assert_eq!(bytes.len() as u64, size, "{} size mismatch", file.path);
        }
    }
    // The blob store is populated (the snapshot entries point into it).
    assert!(
        repo_dir
            .join("blobs")
            .read_dir()
            .map(|mut entries| entries.next().is_some())
            .unwrap_or(false),
        "blobs/ should hold the downloaded content"
    );
}

#[tokio::test]
async fn lora_url_import_rejects_failed_and_oversized_downloads() {
    let temp = tempdir().expect("tempdir creates");
    let missing_url =
        spawn_binary_stub_with_options(b"missing".to_vec(), AxumStatusCode::NOT_FOUND, false).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = missing_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let error = download_lora_source_url(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &format!("{missing_url}/loras/missing.safetensors"),
        &temp.path().join("missing-target"),
    )
    .await
    .expect_err("failed URL returns an error");
    assert!(error.to_string().contains("404"));

    let large_url = spawn_binary_stub(b"too-large".to_vec()).await;
    settings.api_url = large_url.clone();
    settings.max_lora_url_bytes = 4;
    let api = ApiClient::new(&settings);
    let error = download_lora_source_url(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &format!("{large_url}/loras/large.safetensors"),
        &temp.path().join("large-target"),
    )
    .await
    .expect_err("oversized URL returns an error");
    assert!(error.to_string().contains("exceeds"));
}

/// sc-8806 — the source-URL chunk loop no longer polls the cancel endpoint per
/// received HTTP chunk (that issued one `GET /api/v1/jobs/{id}` per chunk on a
/// multi-GB download and serialized the transfer on API round-trips). A user
/// cancel is observed on the progress-report tick instead — exactly like
/// `download_file_inner` — and the decision is read from the `JobSnapshot` the
/// progress POST already returns, never a separate GET. The stub's binary body
/// stalls after the first chunk so ONLY the interval tick can trip this cancel;
/// the GET counter proves the loop never fell back to polling.
#[tokio::test]
async fn lora_url_import_honors_cancel_on_progress_tick() {
    let temp = tempdir().expect("tempdir creates");
    let job_gets = Arc::new(AtomicUsize::new(0));
    let source_url = spawn_cancel_tick_stub(CancelTickStubState {
        job_gets: job_gets.clone(),
        progress_cancel_requested: true,
        stall_after_first_chunk: true,
    })
    .await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = source_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let error = download_lora_source_url(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "LoRA import canceled by user.",
            fresh_download: false,
        },
        &format!("{source_url}/loras/style.safetensors"),
        &temp.path().join("cancel-target"),
    )
    .await
    .expect_err("cancel request interrupts the URL import on the report tick");

    assert!(matches!(error, WorkerError::Canceled(_)));
    assert!(!temp.path().join("cancel-target/style.safetensors").exists());
    assert!(temp.path().join("cancel-target/style.safetensors.partial").is_file());
    assert_eq!(
        job_gets.load(Ordering::SeqCst),
        0,
        "the chunk loop must not poll the job endpoint; cancel comes from the progress POST snapshot"
    );
}

/// sc-8806 — a successful source-URL download must not touch the job endpoint
/// while streaming: no per-chunk cancel GETs (the regression this story removes).
#[tokio::test]
async fn lora_url_import_streams_chunks_without_cancel_polls() {
    let temp = tempdir().expect("tempdir creates");
    let job_gets = Arc::new(AtomicUsize::new(0));
    let source_url = spawn_cancel_tick_stub(CancelTickStubState {
        job_gets: job_gets.clone(),
        progress_cancel_requested: false,
        stall_after_first_chunk: false,
    })
    .await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = source_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let target_dir = temp.path().join("url-target");

    download_lora_source_url(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &format!("{source_url}/loras/style.safetensors"),
        &target_dir,
    )
    .await
    .expect("url LoRA downloads");

    assert_eq!(
        tokio::fs::read(target_dir.join("style.safetensors"))
            .await
            .unwrap(),
        b"url-lora"
    );
    assert_eq!(
        job_gets.load(Ordering::SeqCst),
        0,
        "a multi-chunk transfer must issue zero cancel GETs"
    );
}

/// sc-8806 (snapshot reuse) — the download report tick reads `cancel_requested`
/// off the `JobSnapshot` the progress POST already returns instead of issuing a
/// third GET per tick. The stub's GET route reports NOT-canceled (and counts
/// hits) while the POST snapshot says canceled: the tick must trip the cancel
/// purely off the POST response, with zero GETs — the pre-fix code (POST result
/// discarded, decision from a fresh GET) would have returned Ok here.
#[tokio::test]
async fn download_progress_tick_cancels_from_progress_post_snapshot() {
    let job_gets = Arc::new(AtomicUsize::new(0));
    let base_url = spawn_cancel_tick_stub(CancelTickStubState {
        job_gets: job_gets.clone(),
        progress_cancel_requested: true,
        stall_after_first_chunk: false,
    })
    .await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let progress = DownloadProgress::new("owner/model", 0, Some(64), Duration::from_secs(5));

    let error = report_download_progress(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &progress,
    )
    .await
    .expect_err("a cancel-requested progress snapshot trips the tick cancel");

    assert!(matches!(error, WorkerError::Canceled(_)));
    assert_eq!(
        job_gets.load(Ordering::SeqCst),
        0,
        "the tick must not GET the job for its cancel decision"
    );
}

/// A stub whose HF tree resolve returns an EMPTY file list, plus the job/progress/heartbeat routes a
/// download job touches. Progress POSTs are recorded so the test can assert the job was FAILED.
async fn spawn_empty_tree_stub() -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
    // No files at this revision under any filter — the unpublished-tier case.
    spawn_tree_stub_with_files(Vec::new()).await
}

/// [`spawn_empty_tree_stub`], but the tree resolve serves `files` (path, size) — so a test can model a
/// repo that satisfies SOME declared patterns and not others (sc-12283, the torn-tier case).
async fn spawn_tree_stub_with_files(
    files: Vec<(&'static str, u64)>,
) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
    spawn_tree_stub_with_bodies(
        files
            .into_iter()
            .map(|(path, size)| (path.to_owned(), vec![b'x'; size as usize]))
            .collect(),
    )
    .await
}

async fn spawn_tree_stub_with_bodies(
    files: Vec<(String, Vec<u8>)>,
) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
    use std::sync::{Arc, Mutex};
    type Posts = Arc<Mutex<Vec<Value>>>;
    type ClaimedRows =
        Arc<Mutex<Option<(tempfile::TempDir, sceneworks_core::jobs_store::JobsStore)>>>;
    type StubState = (Posts, ClaimedRows);
    let bodies: Arc<std::collections::HashMap<String, Vec<u8>>> =
        Arc::new(files.into_iter().collect());
    let tree = Arc::new(Value::Array(
        bodies
            .iter()
            .map(|(path, bytes)| json!({"type":"file","path":path,"size":bytes.len()}))
            .collect(),
    ));
    let tree_route = {
        let tree = tree.clone();
        move || {
            let tree = tree.clone();
            async move { Json((*tree).clone()).into_response() }
        }
    };
    // Serve exactly the byte count the tree declared for this path, so the transfer isn't rejected as
    // truncated (see `download_snapshot_rejects_truncated_file`).
    let blob_route = {
        let bodies = bodies.clone();
        move |axum::extract::Path((_owner, _repo, _revision, path)): axum::extract::Path<(
            String,
            String,
            String,
            String,
        )>| {
            let bodies = bodies.clone();
            async move {
                match bodies.get(&path) {
                    Some(bytes) => bytes.clone().into_response(),
                    None => axum::http::StatusCode::NOT_FOUND.into_response(),
                }
            }
        }
    };
    async fn job_route(
        State((_, claims)): State<StubState>,
        axum::extract::Path(job_id): axum::extract::Path<String>,
    ) -> Response {
        if let Some((_, store)) = claims.lock().unwrap().as_ref() {
            if let Ok(job) = store.get_job(&job_id) { return Json(job).into_response(); }
        }
        Json(job_snapshot_json(&job_id, false)).into_response()
    }
    async fn claim_fixture_job(
        State((_, claims)): State<StubState>,
        Json(job): Json<JobSnapshot>,
    ) -> Response {
        use sceneworks_core::jobs_store::{CreateJob, JobsStore, RegisterWorker};
        assert_eq!(job.job_type, super::JobType::ModelImport);
        let mut claims = claims.lock().unwrap();
        // A new retry ID needs its prior claimed row for ancestry verification. A deliberate
        // same-ID rerun in another fixture assertion starts a fresh mock store instead.
        if claims
            .as_ref()
            .is_none_or(|(_, store)| store.get_job(&job.id).is_ok())
        {
            let temp = tempfile::tempdir().unwrap();
            let store = JobsStore::new(temp.path().join("claims.db"));
            store.initialize().unwrap();
            *claims = Some((temp, store));
        }
        let (_, store) = claims.as_ref().unwrap();
        store
            .create_job_with_id(
                job.id.clone(),
                CreateJob {
                    job_type: job.job_type,
                    project_id: job.project_id,
                    project_name: job.project_name,
                    payload: job.payload,
                    requested_gpu: job.requested_gpu,
                    source_job_id: job.source_job_id,
                    duplicate_of_job_id: job.duplicate_of_job_id,
                    attempts: job.attempts,
                    initial_status: None,
                    memory_warning: None,
                },
            )
            .unwrap();
        let worker_id = job.worker_id.expect("fixture worker owns its claim");
        store
            .register_worker(RegisterWorker {
                worker_id: worker_id.clone(),
                gpu_id: "cpu".into(),
                gpu_name: None,
                capabilities: vec![super::WorkerCapability::ModelImport],
                loaded_models: vec![],
                utilization: None,
            })
            .unwrap();
        let claimed = store
            .claim_next_job(&worker_id)
            .unwrap()
            .expect("actual fixture row is claimable");
        assert_eq!(claimed.id, job.id);
        Json(claimed).into_response()
    }
    async fn progress_route(
        State((posts, _)): State<StubState>,
        axum::extract::Path(job_id): axum::extract::Path<String>,
        Json(body): Json<Value>,
    ) -> Response {
        posts.lock().expect("posts lock").push(body);
        Json(job_snapshot_json(&job_id, false)).into_response()
    }
    async fn import_claim_route(
        State((_, claims)): State<StubState>,
        axum::extract::Path(claimed_job_id): axum::extract::Path<String>,
        Json(request): Json<Value>,
    ) -> Response {
        use sceneworks_core::jobs_store::IMPORT_CLAIM_CAPABILITY_KEY;
        let claims = claims.lock().unwrap();
        let Some((_, store)) = claims.as_ref() else {
            return axum::http::StatusCode::FORBIDDEN.into_response();
        };
        let Ok(mut current) = store.get_job(&claimed_job_id) else {
            return axum::http::StatusCode::FORBIDDEN.into_response();
        };
        let worker_id = request["workerId"].as_str();
        let capability = request["capability"].as_str();
        let target_id = request["targetJobId"].as_str();
        if current.job_type != super::JobType::ModelImport
            || current.worker_id.as_deref() != worker_id
            || !sceneworks_core::jobs_store::ACTIVE_STATUSES.contains(&current.status.as_str())
            || current.payload.get(IMPORT_CLAIM_CAPABILITY_KEY).and_then(Value::as_str) != capability
            || capability.is_none_or(|value| value.len() != 64)
        {
            return axum::http::StatusCode::FORBIDDEN.into_response();
        }
        let mut target_found = false;
        for _ in 0..64 {
            if Some(current.id.as_str()) == target_id {
                target_found = true;
                break;
            }
            let Some(parent) = current.source_job_id.as_deref() else {
                break;
            };
            let Ok(parent_row) = store.get_job(parent) else {
                break;
            };
            current = parent_row;
        }
        if !target_found {
            return axum::http::StatusCode::FORBIDDEN.into_response();
        }
        let payload_matches = request["commitment"].as_str()
            == Some(crate::imports::model_import_commitment(&current.payload).as_str());
        current.payload.remove(IMPORT_CLAIM_CAPABILITY_KEY);
        Json(json!({"job": current, "payloadMatches": payload_matches})).into_response()
    }
    async fn heartbeat_route(
        axum::extract::Path(worker_id): axum::extract::Path<String>,
    ) -> Response {
        Json(worker_snapshot_json(&worker_id)).into_response()
    }
    let posts: Posts = Arc::new(Mutex::new(Vec::new()));
    let app = Router::new()
        .route("/api/models/:owner/:repo/tree/:revision", get(tree_route))
        // Serve the blobs too, so a test that DISABLES the pattern check fails on its own assertions
        // (a torn tier installed + a completion marker written) rather than on an unrelated 404 from a
        // stub that simply can't serve the download. Without this the test would pass for the wrong
        // reason and would not actually guard the regression.
        .route("/:owner/:repo/resolve/:revision/*path", get(blob_route))
        .merge(crate::test_api_stub::job_progress_routes(job_route, progress_route))
        .route("/fixture/claimed-model-import", post(claim_fixture_job))
        .route("/api/v1/jobs/:job_id/import-claim", post(import_claim_route))
        .route(
            "/api/v1/workers/:worker_id/heartbeat",
            post(heartbeat_route),
        )
        .with_state((posts.clone(), Arc::new(Mutex::new(None))));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let address = listener.local_addr().expect("listener has address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    (format!("http://{address}"), posts)
}

/// Neutralize the ambient HF-cache env so a download job's `ensure_hf_files_cached` writes under the
/// test's tempdir `data_dir`, not a developer's real `HF_HOME` (sc-13834). `huggingface_hub_cache_dir`
/// reads `HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` / `HF_HOME` BEFORE `data_dir`, so `run_model_download_job`
/// / `run_lora_download_job` (which fetch into `snapshots/main` via `ensure_hf_files_cached(…, "main", …)`)
/// otherwise land in the real cache — this is what wrote the krea-2-raw-mlx `snapshots/main` dummy
/// weights. Mirrors the model_jobs / audio_jobs co-requisite seam tests' `isolate_hf_cache`.


#[tokio::test]
async fn model_download_fails_when_the_tier_resolves_no_files() {
    // sc-9909: installing a quant tier whose weights aren't published yet (sc-8513 rollout) resolves
    // ZERO files. That must FAIL with a clear message rather than silently "succeed" and leave an
    // empty cache + a stale completion marker.
    let _env = crate::test_env::isolate_hf_cache(); // keep the stubbed download in the tempdir, off the real cache (sc-13834)
    let temp = tempdir().expect("tempdir creates");
    let (base_url, posts) = spawn_empty_tree_stub().await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url.clone();
    settings.data_dir = temp.path().to_path_buf();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let mut job_json = job_snapshot_json("job-1", false);
    job_json["type"] = json!("model_download");
    job_json["payload"] = json!({
        "modelId": "sdxl",
        "repo": "SceneWorks/sdxl-base-mlx",
        "files": ["q8/*"],
    });
    let job: JobSnapshot = serde_json::from_value(job_json).expect("job deserializes");

    super::model_jobs::run_model_download_job(&api, &settings, &client, &job)
        .await
        .expect("returns Ok — the failure is reported via a progress post, not an Err");

    // The completion marker must NOT have been written for an empty download.
    let marker = temp
        .path()
        .join("models")
        .join(safe_download_dir("SceneWorks/sdxl-base-mlx"))
        .join(INSTALL_MARKER);
    assert!(
        !marker.exists(),
        "no completion marker for a zero-file download"
    );

    // A Failed progress post naming the empty tier was recorded.
    let posts = posts.lock().expect("posts lock");
    let failed = posts.iter().any(|post| {
        post.get("status").and_then(Value::as_str) == Some("failed")
            && post
                .get("message")
                .and_then(Value::as_str)
                .is_some_and(|message| message.contains("No files to download"))
    });
    assert!(failed, "expected a failed progress post, got {posts:?}");
}

#[tokio::test]
async fn model_download_fails_when_one_declared_pattern_matches_nothing() {
    // sc-12283: `allow_pattern_matches` ORs across the filter, so a tier whose transformer matched but
    // whose `tokenizer/*` matched NOTHING passed the aggregate zero-file check, downloaded, completed
    // and wrote an install marker — an "installed" tier that cannot load. This is the #850 shape.
    let _env = crate::test_env::isolate_hf_cache(); // keep the stubbed download in the tempdir, off the real cache (sc-13834)
    let temp = tempdir().expect("tempdir creates");
    // The repo satisfies q8/transformer/* and q8/vae/* but has NO q8/tokenizer/* at all. Sizes are
    // token — the stub serves them verbatim, and this test is about the filter, not the transfer.
    let (base_url, posts) = spawn_tree_stub_with_files(vec![
        ("q8/transformer/diffusion_pytorch_model.safetensors", 8),
        ("q8/vae/diffusion_pytorch_model.safetensors", 4),
    ])
    .await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url.clone();
    settings.data_dir = temp.path().to_path_buf();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let mut job_json = job_snapshot_json("job-1", false);
    job_json["type"] = json!("model_download");
    job_json["payload"] = json!({
        "modelId": "krea_2_raw",
        "repo": "SceneWorks/krea-2-raw-mlx",
        "files": ["q8/transformer/*", "q8/vae/*", "q8/tokenizer/*"],
    });
    let job: JobSnapshot = serde_json::from_value(job_json).expect("job deserializes");

    super::model_jobs::run_model_download_job(&api, &settings, &client, &job)
        .await
        .expect("returns Ok — the failure is reported via a progress post, not an Err");

    // No completion marker: a torn tier must never read as installed.
    let marker = temp
        .path()
        .join("models")
        .join(safe_download_dir("SceneWorks/krea-2-raw-mlx"))
        .join(INSTALL_MARKER);
    assert!(
        !marker.exists(),
        "no completion marker for a partial download"
    );

    let posts = posts.lock().expect("posts lock");
    let failed = posts.iter().any(|post| {
        post.get("status").and_then(Value::as_str) == Some("failed")
            && post
                .get("message")
                .and_then(Value::as_str)
                .is_some_and(|message| {
                    // The message must NAME the pattern that matched nothing — "something is missing"
                    // is not actionable, "q8/tokenizer/* matched nothing" is.
                    message.contains("Incomplete download") && message.contains("q8/tokenizer/*")
                })
    });
    assert!(
        failed,
        "expected a failed post naming the unmatched pattern, got {posts:?}"
    );
    // The patterns that DID match must not be blamed.
    let blames_matched = posts.iter().any(|post| {
        post.get("message")
            .and_then(Value::as_str)
            .is_some_and(|message| message.contains("q8/transformer/*"))
    });
    assert!(
        !blames_matched,
        "only the unmatched pattern should be named"
    );
}

#[tokio::test]
async fn lora_download_fails_when_the_declared_adapter_is_absent() {
    // sc-12288: this path had NO zero-file check. A LoRA whose declared `source.file` is gone from
    // the repo (renamed upstream / typo'd entry / unpublished) resolved zero files, downloaded
    // nothing, and reported the job COMPLETED — while the catalog still read "not installed", because
    // the install probe finds an empty cache. A success post for a fetch of nothing is the bug.
    let _env = crate::test_env::isolate_hf_cache(); // keep the stubbed download in the tempdir, off the real cache (sc-13834)
    let temp = tempdir().expect("tempdir creates");
    // The repo exists but holds a DIFFERENT adapter than the one declared.
    let (base_url, posts) =
        spawn_tree_stub_with_files(vec![("some-other-adapter.safetensors", 8)]).await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url.clone();
    settings.data_dir = temp.path().to_path_buf();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let mut job_json = job_snapshot_json("job-1", false);
    job_json["type"] = json!("lora_download");
    job_json["payload"] = json!({
        "loraId": "ltx_2_3_ic_union_control",
        "repo": "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control",
        "files": ["ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"],
    });
    let job: JobSnapshot = serde_json::from_value(job_json).expect("job deserializes");

    super::model_jobs::run_lora_download_job(&api, &settings, &client, &job)
        .await
        .expect("returns Ok — the failure is reported via a progress post, not an Err");

    let posts = posts.lock().expect("posts lock");
    let failed = posts.iter().any(|post| {
        post.get("status").and_then(Value::as_str) == Some("failed")
            && post
                .get("message")
                .and_then(Value::as_str)
                .is_some_and(|message| message.contains("No files to download for LoRA"))
    });
    assert!(failed, "expected a failed progress post, got {posts:?}");
    // The job must NOT also report success — that is the whole defect.
    let completed = posts
        .iter()
        .any(|post| post.get("status").and_then(Value::as_str) == Some("completed"));
    assert!(!completed, "a fetch of nothing must never report completed");
}

#[tokio::test]
async fn lora_download_fails_when_one_of_several_declared_files_is_absent() {
    // sc-12288: `create_lora_download_job` accepts an explicit `files` LIST and the filter ORs across
    // it, so a multi-file adapter that landed one half and not the other passes the aggregate
    // zero-file check and completes as a torn install. Same gap as sc-12283, LoRA side.
    let _env = crate::test_env::isolate_hf_cache(); // keep the stubbed download in the tempdir, off the real cache (sc-13834)
    let temp = tempdir().expect("tempdir creates");
    let (base_url, posts) = spawn_tree_stub_with_files(vec![("high_noise.safetensors", 8)]).await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url.clone();
    settings.data_dir = temp.path().to_path_buf();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let mut job_json = job_snapshot_json("job-1", false);
    job_json["type"] = json!("lora_download");
    job_json["payload"] = json!({
        "loraId": "pair",
        "repo": "owner/pair",
        "files": ["high_noise.safetensors", "low_noise.safetensors"],
    });
    let job: JobSnapshot = serde_json::from_value(job_json).expect("job deserializes");

    super::model_jobs::run_lora_download_job(&api, &settings, &client, &job)
        .await
        .expect("returns Ok — the failure is reported via a progress post, not an Err");

    let posts = posts.lock().expect("posts lock");
    let failed = posts.iter().any(|post| {
        post.get("status").and_then(Value::as_str) == Some("failed")
            && post
                .get("message")
                .and_then(Value::as_str)
                .is_some_and(|message| {
                    message.contains("Incomplete download for LoRA")
                        && message.contains("low_noise.safetensors")
                })
    });
    assert!(
        failed,
        "expected a failed post naming the absent half, got {posts:?}"
    );
    // The half that DID resolve must not be blamed.
    let blames_present = posts.iter().any(|post| {
        post.get("message")
            .and_then(Value::as_str)
            .is_some_and(|message| {
                message.contains("nothing matches") && message.contains("high_noise")
            })
    });
    assert!(!blames_present, "only the absent file should be named");
}

// ---------------------------------------------------------------------------
// sc-13583 / F-002: HF repo/revision/pattern validation on the user-facing jobs
// ---------------------------------------------------------------------------
//
// `validate_hf_download_inputs` was called from ONLY `ensure_hf_files_cached` (the on-demand tier
// fetch). The four user-facing entry points — model/LoRA download and model/LoRA import — passed a
// payload `repo`/`revision`/`files` straight to the HF URL builder and, for the downloads, to the
// `refs/<rev>` / `snapshots/<rev>` cache joins with no validation, giving a LAN-API caller (epic
// 4484) an arbitrary-path write/read primitive. Each entry point must now reject a path-escaping
// revision UP FRONT. Every assertion below pins the validator's own "traversal components are not
// allowed" message, so a test stays RED if ONLY the entry-point call is removed — the downstream
// `safe_join` join-guard would otherwise still error, but with a distinct "Unsafe snapshot path"
// message, masking the entry-point regression (the false-green trap).

#[tokio::test]
async fn model_download_rejects_a_path_escaping_revision_before_any_network() {
    let _env = crate::test_env::isolate_hf_cache();
    let temp = tempdir().expect("tempdir creates");
    // An unreachable API proves validation fires BEFORE any heartbeat / tree-resolve I/O: with the
    // guard the job errors on the revision; without it, the first thing that happens is a heartbeat
    // that can't connect — never the traversal message.
    let mut settings = test_settings("http://127.0.0.1:1".to_owned(), None);
    settings.data_dir = temp.path().to_path_buf();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let mut job_json = job_snapshot_json("job-1", false);
    job_json["type"] = json!("model_download");
    job_json["payload"] = json!({
        "modelId": "sdxl",
        "repo": "SceneWorks/sdxl-base-mlx",
        "revision": "../../evil",
        "files": ["*.safetensors"],
    });
    let job: JobSnapshot = serde_json::from_value(job_json).expect("job deserializes");

    let error = super::model_jobs::run_model_download_job(&api, &settings, &client, &job)
        .await
        .expect_err("a path-escaping revision is rejected at the entry point");
    assert!(
        error
            .to_string()
            .contains("traversal components are not allowed"),
        "expected the revision validator to fire, got {error:?}"
    );
}

#[tokio::test]
async fn lora_download_rejects_a_path_escaping_revision_before_any_network() {
    let _env = crate::test_env::isolate_hf_cache();
    let temp = tempdir().expect("tempdir creates");
    let mut settings = test_settings("http://127.0.0.1:1".to_owned(), None);
    settings.data_dir = temp.path().to_path_buf();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let mut job_json = job_snapshot_json("job-1", false);
    job_json["type"] = json!("lora_download");
    job_json["payload"] = json!({
        "loraId": "probe",
        "repo": "owner/adapter",
        "revision": "../../evil",
        "files": ["*.safetensors"],
    });
    let job: JobSnapshot = serde_json::from_value(job_json).expect("job deserializes");

    let error = super::model_jobs::run_lora_download_job(&api, &settings, &client, &job)
        .await
        .expect_err("a path-escaping revision is rejected at the entry point");
    assert!(
        error
            .to_string()
            .contains("traversal components are not allowed"),
        "expected the revision validator to fire, got {error:?}"
    );
}

#[tokio::test]
async fn lora_import_rejects_a_path_escaping_revision() {
    let _env = crate::test_env::isolate_hf_cache();
    let temp = tempdir().expect("tempdir creates");
    // Imports heartbeat / post progress BEFORE the HF branch validates, so give them a live stub; the
    // rejection must still come from the revision validator, not a transport error.
    let (base_url, _posts) = spawn_tree_stub_with_files(vec![("model.safetensors", 8)]).await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url.clone();
    settings.data_dir = temp.path().to_path_buf();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let mut job_json = job_snapshot_json("job-1", false);
    job_json["type"] = json!("lora_import");
    job_json["payload"] = json!({
        "loraId": "probe",
        "repo": "owner/adapter",
        "revision": "../../evil",
        "files": ["*.safetensors"],
    });
    let job: JobSnapshot = serde_json::from_value(job_json).expect("job deserializes");

    let error = super::model_jobs::run_lora_import_job(&api, &settings, &client, &job)
        .await
        .expect_err("a path-escaping revision is rejected in the HF import branch");
    assert!(
        error
            .to_string()
            .contains("traversal components are not allowed"),
        "expected the revision validator to fire, got {error:?}"
    );
}

#[tokio::test]
async fn model_import_rejects_a_path_escaping_revision() {
    let _env = crate::test_env::isolate_hf_cache();
    let temp = tempdir().expect("tempdir creates");
    let (base_url, _posts) = spawn_tree_stub_with_files(vec![("model.safetensors", 8)]).await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url.clone();
    settings.data_dir = temp.path().to_path_buf();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();

    let mut job_json = job_snapshot_json("job-1", false);
    job_json["type"] = json!("model_import");
    job_json["payload"] = json!({
        "modelId": "probe",
        "repo": "owner/model",
        "revision": "../../evil",
        "files": ["*.safetensors"],
    });
    let job: JobSnapshot = serde_json::from_value(job_json).expect("job deserializes");

    let error = super::model_jobs::run_model_import_job(&api, &settings, &client, &job)
        .await
        .expect_err("a path-escaping revision is rejected in the HF import branch");
    assert!(
        error
            .to_string()
            .contains("traversal components are not allowed"),
        "expected the revision validator to fire, got {error:?}"
    );
}

/// The join-level twin of the entry-point guards: `download_snapshot_into_cache` joins `revision`
/// into `refs/<rev>` (and, via the `commit` fallback, `snapshots/<rev>`). A `..` revision must be
/// confined by `safe_join`, so the receipt pointer can never be written ABOVE the repo cache dir —
/// defense in depth for any caller that reaches this without the entry validator.
#[tokio::test]
async fn download_snapshot_into_cache_confines_a_path_escaping_revision() {
    let temp = tempdir().expect("tempdir creates");
    let base_url = spawn_binary_stub(b"weights!!".to_vec()).await;
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.api_url = base_url.clone();
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    // Nest the repo dir two levels deep so an un-guarded `../../` revision would land at
    // `temp/cache/pwned` — outside the repo cache dir.
    let repo_dir = temp.path().join("cache").join("models--owner--model");

    let snapshot = HuggingFaceSnapshot {
        files: vec![SnapshotFile {
            path: "model.safetensors".to_owned(),
            size: Some(9),
            download_url: format!("{base_url}/owner/model/resolve/main/model.safetensors"),
            sha256: None,
        }],
    };
    let mut progress = DownloadProgress::new(
        "owner/model",
        0,
        snapshot.total_bytes(),
        Duration::from_secs(3600),
    );

    let error = download_snapshot_into_cache(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &repo_dir,
        "../../pwned",
        &snapshot,
        &mut progress,
    )
    .await
    .expect_err("a path-escaping revision is rejected");
    assert!(
        error.to_string().contains("Unsafe snapshot path"),
        "expected a safe_join rejection, got {error:?}"
    );
    // The escaped `refs/<rev>` pointer must never have been written above the cache dir.
    assert!(
        !temp.path().join("cache").join("pwned").exists(),
        "the refs/<rev> write must stay confined to the repo cache dir"
    );
}

/// sc-13810 (item 3) — **network-free, cross-platform** proof of the pinned-revision hub layout.
///
/// The live `whisper_base_fresh_install_pinned_layout_smoke` (sc-13797) is confined to the
/// self-hosted macOS lane: it pulls ~279 MiB from the real hub, so spreading it onto hosted Windows
/// and fork PRs would amplify exactly the transient flakiness its transport-skip already works
/// around. The consequence was that `downloads.rs`'s layout contract — which is entirely
/// platform-agnostic code — had NO coverage on the platforms where its filesystem behavior actually
/// differs (Windows has no symlinks for the blob→snapshot placement and falls back to a copy).
///
/// This test closes that hole with zero internet: a local stub serves the HF tree API and the file
/// bytes, and the REAL seam (`HuggingFaceSnapshot::resolve` + `download_snapshot_into_cache`) runs
/// against it. It therefore runs on EVERY lane — hosted Windows, Linux, fork PRs — and cannot flake
/// on hub availability.
///
/// The pin comes from the builtin manifest (sc-13810 item 2), so an allow-list or revision edit is
/// carried into the assertions rather than mirrored beside them.
#[tokio::test]
async fn pinned_snapshot_layout_materializes_without_network() {
    assert_pinned_snapshot_layout(false).await;
}

/// The same pinned-layout download, with a worker keepalive heartbeat forced to land while a
/// post-download verify hash is running.
///
/// Every post-download hash runs under `heartbeat_while_blocking`, whose clock is the
/// PROCESS-WIDE last-heartbeat time for the worker id. Under the full parallel suite another test
/// heartbeating as the shared `test-worker` id, or a hash slowed past one 5 s interval on a loaded
/// runner, makes that keepalive POST mid-download. The stub used to answer only the HF GET/HEAD
/// routes, so that POST got a 405 and failed the download (`Api { status: 405 }`), a flake on the
/// candle-worker lane unrelated to the PRs it failed. This variant holds the first verify hash open
/// until the stub has received a heartbeat, so the keepalive tick is certain rather than
/// load-dependent, and the download must still materialize the exact layout.
#[tokio::test]
async fn pinned_snapshot_layout_survives_a_keepalive_heartbeat_mid_verify() {
    assert_pinned_snapshot_layout(true).await;
}

async fn assert_pinned_snapshot_layout(force_keepalive_tick: bool) {
    let pin = crate::manifest_pins::builtin_model_pin("whisper_base");
    let temp = tempdir().expect("tempdir creates");
    // A file the manifest does NOT allow-list. whisper-base really does ship many more files
    // upstream, so serving one here makes "only the allow-listed files materialize" a
    // DISCRIMINATING assertion rather than a tautology over a stub that offered nothing else.
    let decoy = "pytorch_model.bin";
    let (base_url, contents, beats) = spawn_pinned_repo_stub(&pin, decoy).await;

    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    let gate_marker = temp
        .path()
        .file_name()
        .expect("tempdir has a name")
        .to_string_lossy()
        .into_owned();
    if force_keepalive_tick {
        // The last-heartbeat clock is process-wide per worker id; keep this test's clock its own
        // so the tick below comes from this download's keepalive, not another test's heartbeat.
        settings.worker_id = "worker-pinned-snapshot-keepalive".to_owned();
        let gate_beats = beats.clone();
        crate::downloads::VERIFY_HASH_GATES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((
                gate_marker.clone(),
                Box::new(move || {
                    // Bounded so a regression that never heartbeats fails the assertion below
                    // instead of hanging the suite.
                    let deadline = std::time::Instant::now() + Duration::from_secs(30);
                    while gate_beats.load(Ordering::SeqCst) == 0
                        && std::time::Instant::now() < deadline
                    {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                }),
            ));
    }
    let api = ApiClient::new(&settings);
    let client = reqwest::Client::new();
    let repo_dir = temp.path().join(pin.repo_slug());

    let snapshot =
        HuggingFaceSnapshot::resolve(&client, &settings, &pin.repo, &pin.revision, &pin.files)
            .await
            .expect("resolves the stubbed tree");
    assert_eq!(
        snapshot.files.len(),
        pin.files.len(),
        "the allow-list must filter the tree down to exactly the manifest's files, got {:?}",
        snapshot
            .files
            .iter()
            .map(|file| file.path.as_str())
            .collect::<Vec<_>>()
    );

    let mut progress = DownloadProgress::new(
        &pin.repo,
        0,
        snapshot.total_bytes(),
        Duration::from_secs(3600),
    );
    let commit = download_snapshot_into_cache(
        &DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "sc-13810",
            cancel_message: "canceled",
            fresh_download: false,
        },
        &repo_dir,
        &pin.revision,
        &snapshot,
        &mut progress,
    )
    .await
    .expect("materializes the pinned layout");

    // A pinned commit-SHA revision resolves to itself, so the snapshot dir the OFFLINE resolver
    // reads (`snapshots/<sha>/`) is the one written here.
    assert_eq!(
        commit, pin.revision,
        "a pinned commit revision must resolve to itself"
    );
    let refs_pointer = repo_dir.join("refs").join(&pin.revision);
    assert_eq!(
        tokio::fs::read_to_string(&refs_pointer)
            .await
            .expect("refs/<sha> pointer written")
            .trim(),
        pin.revision,
        "refs/<rev> must record the resolved commit (the layout's rev→commit link)"
    );

    // Every allow-listed file resolves to its exact content through the snapshot placement —
    // symlink on unix, copy on Windows. Reading the bytes back (rather than checking existence)
    // is what makes this meaningful on the copy path.
    let snapshot_dir = repo_dir.join("snapshots").join(&commit);
    for file in &pin.files {
        let placed = tokio::fs::read(snapshot_dir.join(file))
            .await
            .unwrap_or_else(|error| panic!("{file} must materialize in the snapshot: {error}"));
        assert_eq!(
            placed,
            contents[file.as_str()],
            "{file} must resolve to its downloaded content"
        );
    }

    // ONLY the allow-listed files materialized — the manifest allow-list, not the repo, decides
    // what is fetched. A regression that ignored the filter would drag the decoy in.
    let mut installed: Vec<String> = std::fs::read_dir(&snapshot_dir)
        .expect("read pinned snapshot dir")
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    installed.sort();
    let mut expected = pin.files.clone();
    expected.sort();
    assert_eq!(
        installed, expected,
        "only the manifest's allow-listed files may materialize (the whole repo is NOT pulled)"
    );
    assert!(
        !snapshot_dir.join(decoy).exists(),
        "the non-allow-listed {decoy} must never be fetched"
    );

    if force_keepalive_tick {
        assert!(
            !crate::downloads::VERIFY_HASH_GATES
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .any(|(marker, _)| marker == &gate_marker),
            "a verify hash of this download must have run through the gate"
        );
        assert!(
            beats.load(Ordering::SeqCst) >= 1,
            "the keepalive must have heartbeated mid-verify (got {})",
            beats.load(Ordering::SeqCst)
        );
    }
}

/// Serve one pinned HF repo — the tree listing plus the file bytes — from a local socket, so the
/// real download seam can run with no internet. Returns the base URL, the exact bytes served for
/// each allow-listed file (so the caller can assert content round-trips through the placement),
/// and a count of the worker heartbeats it answered.
///
/// The HEAD mirrors the metadata `download_snapshot_into_cache` reads: `x-repo-commit` (set to the
/// PINNED sha, so the layout is asserted against the pin) and an `ETag` that names the blob.
///
/// The same socket is the worker's `api_url`, so it also answers the worker API routes a download
/// can reach: the job snapshot/progress routes and the worker heartbeat the verify keepalive
/// (`heartbeat_while_blocking`) posts whenever a hash outlasts the heartbeat interval.
async fn spawn_pinned_repo_stub(
    pin: &crate::manifest_pins::ManifestPin,
    decoy: &str,
) -> (String, HashMap<String, Vec<u8>>, Arc<AtomicUsize>) {
    // Deterministic per-file content, distinct per name so a mixed-up placement is detectable.
    let mut contents: HashMap<String, Vec<u8>> = pin
        .files
        .iter()
        .map(|file| (file.clone(), format!("content of {file}").into_bytes()))
        .collect();
    contents.insert(decoy.to_owned(), format!("content of {decoy}").into_bytes());

    #[derive(Clone)]
    struct PinnedRepoState {
        contents: HashMap<String, Vec<u8>>,
        revision: String,
        beats: Arc<AtomicUsize>,
    }

    // The tree API lists the allow-listed files AND the decoy; `resolve` applies the filter.
    async fn tree(State(state): State<PinnedRepoState>) -> Response {
        let mut entries: Vec<Value> = state
            .contents
            .iter()
            .map(|(path, bytes)| json!({ "type": "file", "path": path, "size": bytes.len() }))
            .collect();
        // Stable order so a failure message reads the same way twice.
        entries.sort_by_key(|entry| {
            entry
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        });
        Json(entries).into_response()
    }

    // `resolve` builds `<base>/<repo>/resolve/<revision>/<path>`, so the trailing segment after the
    // revision is the repo-relative file path.
    fn requested_file(state: &PinnedRepoState, path: &str) -> Option<Vec<u8>> {
        let marker = format!("/resolve/{}/", state.revision);
        let relative = path.split_once(&marker).map(|(_, tail)| tail)?;
        state.contents.get(relative).cloned()
    }

    async fn file_get(
        State(state): State<PinnedRepoState>,
        axum::extract::Path(path): axum::extract::Path<String>,
    ) -> Response {
        match requested_file(&state, &format!("/{path}")) {
            Some(bytes) => bytes.into_response(),
            None => (AxumStatusCode::NOT_FOUND, "no such file").into_response(),
        }
    }

    async fn file_head(
        State(state): State<PinnedRepoState>,
        axum::extract::Path(path): axum::extract::Path<String>,
    ) -> Response {
        let Some(bytes) = requested_file(&state, &format!("/{path}")) else {
            return (AxumStatusCode::NOT_FOUND, "no such file").into_response();
        };
        let mut response = Response::new(Body::empty());
        let headers = response.headers_mut();
        headers.insert(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from_str(&bytes.len().to_string())
                .expect("content length header"),
        );
        let last_segment = path.rsplit('/').next().unwrap_or("blob");
        headers.insert(
            axum::http::header::ETAG,
            axum::http::HeaderValue::from_str(&format!("\"etag-{last_segment}\""))
                .expect("etag header"),
        );
        // The pinned sha, so `refs/<rev>` and `snapshots/<commit>` are asserted against the pin.
        headers.insert(
            "x-repo-commit",
            axum::http::HeaderValue::from_str(&state.revision).expect("commit header"),
        );
        response
    }

    let beats = Arc::new(AtomicUsize::new(0));
    let state = PinnedRepoState {
        contents: contents.clone(),
        revision: pin.revision.clone(),
        beats: beats.clone(),
    };
    let app = crate::test_api_stub::routes(
        |_: &PinnedRepoState, id, _| job_snapshot_json(id, false),
        |_, _, _| {},
        |state, id| {
            state.beats.fetch_add(1, Ordering::SeqCst);
            worker_snapshot_json(id)
        },
    )
    .route("/api/models/:owner/:repo/tree/:revision", get(tree))
    .route("/*path", get(file_get).head(file_head))
    .with_state(state);
    (crate::test_api_stub::serve(app).await, contents, beats)
}

/// A tree stub that paginates: page 1 (no cursor) returns bf16/q4 files plus a `Link: rel="next"`
/// header pointing at page 2; page 2 (cursor=next) returns the q8 file and no further link.
async fn spawn_paginated_tree_stub() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let address = listener.local_addr().expect("listener has address");
    let base = format!("http://{address}");
    let base_for_handler = base.clone();
    async fn page(
        base: String,
        axum::extract::RawQuery(query): axum::extract::RawQuery,
    ) -> Response {
        let on_page_two = query.as_deref().is_some_and(|q| q.contains("cursor=next"));
        if on_page_two {
            // The later tier — only visible if pagination is followed.
            Json(json!([
                { "type": "file", "path": "q8/unet/model.safetensors", "size": 3_000_000_000u64 }
            ]))
            .into_response()
        } else {
            let mut response = Json(json!([
                { "type": "file", "path": "bf16/model_index.json", "size": 600 },
                { "type": "file", "path": "q4/model_index.json", "size": 600 }
            ]))
            .into_response();
            let link = format!("<{base}/api/models/owner/repo/tree/main?recursive=true&expand=true&limit=50&cursor=next>; rel=\"next\"");
            response.headers_mut().insert(
                reqwest::header::LINK,
                axum::http::HeaderValue::from_str(&link).expect("valid link header"),
            );
            response
        }
    }
    let app = Router::new().route(
        "/api/models/:owner/:repo/tree/:revision",
        get(move |raw| page(base_for_handler.clone(), raw)),
    );
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    base
}

#[tokio::test]
async fn resolve_follows_tree_pagination_across_pages() {
    // sc-9909: the HF tree `expand=1` view is paginated (limit 50). A later tier's files land on a
    // subsequent page, so resolve MUST follow `Link: rel="next"` — otherwise a `q8/*` filter matches
    // nothing (the q8 files are on page 2) and the tier silently "downloads" empty.
    let base_url = spawn_paginated_tree_stub().await;
    let settings = test_settings(base_url, None);
    let client = reqwest::Client::new();

    let snapshot = HuggingFaceSnapshot::resolve(
        &client,
        &settings,
        "owner/repo",
        "main",
        &["q8/*".to_owned()],
    )
    .await
    .expect("resolves across pages");

    let paths: Vec<&str> = snapshot
        .files
        .iter()
        .map(|file| file.path.as_str())
        .collect();
    assert_eq!(
        paths,
        vec!["q8/unet/model.safetensors"],
        "the q8 file from page 2 must be resolved (pagination followed)"
    );
}

// ---- sc-20636: managed model import is transactional end to end -----------------------------

/// An API stub that always reports the job as cancelled, so `check_cancel` trips on the import
/// job's first poll.
async fn spawn_cancelling_job_stub() -> String {
    async fn job_route(axum::extract::Path(job_id): axum::extract::Path<String>) -> Response {
        Json(job_snapshot_json(&job_id, true)).into_response()
    }
    async fn progress_route(
        axum::extract::Path(job_id): axum::extract::Path<String>,
        Json(_body): Json<Value>,
    ) -> Response {
        Json(job_snapshot_json(&job_id, true)).into_response()
    }
    async fn heartbeat_route(
        axum::extract::Path(worker_id): axum::extract::Path<String>,
    ) -> Response {
        Json(worker_snapshot_json(&worker_id)).into_response()
    }
    let app = crate::test_api_stub::job_progress_heartbeat_routes(job_route, progress_route, heartbeat_route);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let address = listener.local_addr().expect("listener has address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    format!("http://{address}")
}

/// A minimal single-file Krea 2 native DiT the base-weight detector and the checkpoint inspector
/// both recognise, with deterministic bytes.
fn write_krea_native_safetensors(path: &std::path::Path, fill: u8) {
    let entries = [
        ("model.diffusion_model.txtfusion.projector.weight", "BF16"),
        ("model.diffusion_model.blocks.0.attn.wq.weight", "BF16"),
        ("model.diffusion_model.first.weight", "BF16"),
    ];
    let mut header = serde_json::Map::new();
    let mut offset = 0_u64;
    for (name, dtype) in entries {
        header.insert(
            name.to_owned(),
            json!({"dtype": dtype, "shape": [1], "data_offsets": [offset, offset + 2]}),
        );
        offset += 2;
    }
    let encoded = serde_json::to_vec(&Value::Object(header)).expect("header serializes");
    let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
    bytes.extend(encoded);
    bytes.resize(bytes.len() + offset as usize, fill);
    std::fs::create_dir_all(path.parent().expect("parent")).expect("dir creates");
    std::fs::write(path, bytes).expect("fixture writes");
}

fn sha256_hex(path: &std::path::Path) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(std::fs::read(path).expect("fixture reads"));
    format!("{:x}", hasher.finalize())
}

/// Hosted HTTP-fixture setup: create and claim a REAL JobsStore row before exercising the worker.
/// The job GET route then returns that exact row, not a permissive generic lora-import snapshot.
async fn run_claimed_model_import_fixture(
    api: &ApiClient,
    settings: &Settings,
    client: &reqwest::Client,
    job: &JobSnapshot,
) -> super::WorkerResult<()> {
    let claimed = claim_model_import_fixture(api, job).await?;
    super::model_jobs::run_model_import_job(api, settings, client, &claimed).await
}

async fn claim_model_import_fixture(
    api: &ApiClient,
    job: &JobSnapshot,
) -> super::WorkerResult<JobSnapshot> {
    let claimed: JobSnapshot = api.post_json("/fixture/claimed-model-import", job).await?;
    super::model_jobs::validate_import_publication_claim(&api.worker_id, job, &claimed)?;
    Ok(claimed)
}

struct ManagedImportFixture {
    _temp: tempfile::TempDir,
    _cache: sceneworks_core::hf_home::test_support::CacheRootGuard,
    settings: Settings,
    source: PathBuf,
    install_dir: PathBuf,
    manifest_path: PathBuf,
    model_id: String,
}

async fn managed_import_fixture(base_url: String) -> ManagedImportFixture {
    managed_import_fixture_with_id(base_url, "managed_krea").await
}

async fn managed_import_fixture_with_id(base_url: String, model_id: &str) -> ManagedImportFixture {
    let temp = tempdir().expect("tempdir creates");
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    settings.data_dir = temp.path().join("data");
    settings.config_dir = temp.path().join("config");
    let manifests = settings.config_dir.join("manifests");
    std::fs::create_dir_all(&manifests).expect("manifest dir creates");
    let manifest_path = manifests.join("user.models.jsonc");
    std::fs::write(&manifest_path, r#"{ "schemaVersion": 1, "models": [] }"#)
        .expect("manifest writes");
    let source = settings
        .data_dir
        .join("models/incoming/kreamania.safetensors");
    write_krea_native_safetensors(&source, 0x5a);
    let install_dir = settings.data_dir.join("models/imports").join(model_id);
    let cache = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        settings.data_dir.clone(),
        settings.data_dir.join("cache/fixture-hub"),
    );
    ManagedImportFixture {
        _temp: temp,
        _cache: cache,
        settings,
        source,
        install_dir,
        manifest_path,
        model_id: model_id.to_owned(),
    }
}

impl ManagedImportFixture {
    fn job(&self, expected_sha256: Option<&str>) -> JobSnapshot {
        let mut job_json = job_snapshot_json("job-1", false);
        job_json["type"] = json!("model_import");
        job_json["payload"] = json!({
            "modelId": self.model_id,
            "modelName": "Managed Krea",
            "sourcePath": self.source.to_str().expect("utf-8 source"),
            "targetDir": self.install_dir.to_str().expect("utf-8 target"),
            "manifestPath": self.manifest_path.to_str().expect("utf-8 manifest"),
            "expectedSha256": expected_sha256,
            "ownershipMode": "managed",
            "importProvenance": {
                "source": "civitai",
                "reference": "modelVersion/9931",
                "url": "https://civitai.com/api/download/models/9931?type=Model",
                "versionId": "9931",
                "fileId": "40277",
                "credentialHost": "civitai.com"
            },
            "manifestEntry": {
                "id": self.model_id,
                "name": "Managed Krea",
                "type": "image",
                "family": "krea_2",
                "source": {
                    "provider": "civitai",
                    "path": format!("models/imports/{}", self.model_id),
                },
            },
        });
        serde_json::from_value(job_json).expect("job deserializes")
    }

    fn manifest_entry(&self) -> Option<Value> {
        let raw = std::fs::read_to_string(&self.manifest_path).expect("manifest reads");
        let parsed: Value =
            serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(&raw))
                .expect("manifest parses");
        parsed
            .get("models")?
            .as_array()?
            .iter()
            .find(|entry| entry.get("id").and_then(Value::as_str) == Some(self.model_id.as_str()))
            .cloned()
    }

    /// The invariant a refused import must satisfy: nothing installed, nothing in the manifest,
    /// nothing in the checkpoint store, and no staging left behind.
    fn assert_nothing_installed(&self, context: &str) {
        assert!(
            !self.install_dir.exists(),
            "{context}: a partial install survived at {}",
            self.install_dir.display()
        );
        assert!(
            self.manifest_entry().is_none(),
            "{context}: a manifest entry was written for a refused import"
        );
        let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
            &self.settings.data_dir,
        );
        assert!(
            store.record(&format!("managed/{}", self.model_id)).is_err(),
            "{context}"
        );
        assert_eq!(
            store.inventory().map(|inventory| inventory.records.len()),
            Ok(0),
            "{context}"
        );
        let staging = store.staging_root().join(&self.model_id);
        assert!(!staging.exists(), "{context}: staging survived");
        assert!(
            self.source.is_file(),
            "{context}: the user's own source file must never be touched"
        );
    }
}

/// AC1 + AC2 + AC3: a legacy-shaped local-copy import runs through the transactional managed path,
/// commits atomically, publishes a resolvable plan, and stamps the manifest entry so the install is
/// selectable through the plan route.
#[tokio::test]
async fn managed_model_import_commits_atomically_and_stamps_the_plan_binding() {
    let _env = crate::test_env::isolate_hf_cache();
    let (base_url, posts) = spawn_tree_stub_with_files(vec![("model.safetensors", 8)]).await;
    let fixture = managed_import_fixture(base_url).await;
    let expected = sha256_hex(&fixture.source);
    let api = ApiClient::new(&fixture.settings);
    let client = reqwest::Client::new();

    // A LINKED twin of the very bytes about to be imported, compiled before the import runs. The
    // compile reports it as a duplicate; neither copy is ever deleted, because keeping both is a
    // legitimate choice. Which makes it the user's decision — so it has to reach the user, and a
    // `tracing::info!` never does (sc-20636 review).
    let library = fixture.source.parent().expect("source has a parent");
    let twin_store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
        &fixture.settings.data_dir,
    );
    let root = twin_store
        .approve_root(library)
        .expect("the incoming dir approves as a library root");
    let twin = twin_store
        .compile_linked(&root.root_id, "kreamania.safetensors")
        .expect("a linked twin compiles");

    run_claimed_model_import_fixture(
        &api,
        &fixture.settings,
        &client,
        &fixture.job(Some(&expected)),
    )
    .await
    .expect("a valid managed import succeeds");

    // The duplicate is on the JOB RESULT, naming the checkpoint the user already has.
    let completed = posts
        .lock()
        .expect("posts lock")
        .iter()
        .rev()
        .find(|post| post.get("status").and_then(Value::as_str) == Some("completed"))
        .cloned()
        .expect("the import posts a completed update");
    assert_eq!(
        completed["result"]["duplicateCheckpointIds"],
        json!([twin.checkpoint_id]),
        "the import must report the checkpoint the user already has: {completed}"
    );
    // ...and both copies survive: reporting is never acting.
    assert!(fixture.install_dir.join("kreamania.safetensors").is_file());
    assert!(twin_store.resolve(&twin.checkpoint_id).is_ok());

    // Committed: the install is at the path imported models have always occupied.
    assert!(fixture.install_dir.join("kreamania.safetensors").is_file());
    assert_eq!(
        sha256_hex(&fixture.install_dir.join("kreamania.safetensors")),
        expected
    );
    assert!(
        fixture.source.is_file(),
        "a local copy never moves the user's file"
    );

    // Published: the plan resolves and re-verifies, and its locator is MANAGED with provenance.
    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
        &fixture.settings.data_dir,
    );
    let resolved = store
        .resolve("managed/managed_krea")
        .expect("the published plan resolves");
    assert_eq!(resolved.family(), "krea_2");
    let sceneworks_core::checkpoint_import::SourceLocatorV1::Managed {
        install_id,
        sha256,
        provenance,
        ..
    } = &resolved.plan.layers[0].source
    else {
        panic!("a managed import must compile managed locators");
    };
    assert_eq!(install_id, "managed_krea");
    assert_eq!(sha256, &expected);
    assert_eq!(provenance.source, "civitai");
    assert_eq!(provenance.version_id.as_deref(), Some("9931"));
    assert_eq!(provenance.credential_host.as_deref(), Some("civitai.com"));

    // Bound: the manifest entry carries the checkpoint identity the plan route resolves through,
    // beside the installed path its family's bespoke lane still uses.
    let entry = fixture
        .manifest_entry()
        .expect("the import writes a manifest entry");
    assert_eq!(
        entry["importPlan"]["checkpointId"],
        json!("managed/managed_krea")
    );
    assert_eq!(entry["importSourceShape"], json!("transformer_file"));
    assert_eq!(
        entry["paths"]["model"],
        json!(std::fs::canonicalize(&fixture.install_dir)
            .expect("install dir canonicalizes")
            .display()
            .to_string()),
        "the entry keeps the installed path its family's bespoke lane loads from"
    );
    assert_eq!(
        sceneworks_core::jobs_store::checkpoint_plan_checkpoint_id(
            entry.as_object().expect("entry is an object")
        ),
        Some("managed/managed_krea")
    );

    // Nothing is left staged.
    assert!(!store.staging_root().join("managed_krea").exists());
}

/// sc-11045 (minor f): an install committed under a REGISTERED managed variant's id is confirmed
/// against that registration, and a mismatch fails the job.
///
/// `ManagedCheckpointVariantV1::confirm_installed` — including the `size_bytes` comparison its own
/// doc comment calls the reason the field is not decorative — had no production caller at all. The
/// registered size is what a client renders as "how much will this download"; with nothing reading
/// it, it could drift arbitrarily far from the pinned artifact with nothing red anywhere.
///
/// The fixture's bytes are a few hundred, not the pinned 7.6 GB, so both the digest and the size
/// disagree with the registration. The import's OWN integrity check passes (the job declares the
/// digest of the bytes it is actually importing), so the refusal below can only come from the
/// registration confirmation.
///
/// Failing mutation (run): delete the `if let Some(variant) = managed_nvfp4_variant(...)` block
/// after the commit in `run_model_import_job`. The job then completes and records a curated
/// variant's identity over bytes the registration does not describe.
#[tokio::test]
async fn an_install_under_a_registered_variant_id_is_confirmed_against_its_registration() {
    let _env = crate::test_env::isolate_hf_cache();
    let (base_url, posts) = spawn_tree_stub_with_files(vec![("model.safetensors", 8)]).await;
    let variant_id = "nvfp4-krea-2-turbo";
    assert!(
        sceneworks_core::managed_checkpoint_variants::managed_nvfp4_variant(variant_id).is_some(),
        "fixture check: the id under test is a registered variant"
    );
    let fixture = managed_import_fixture_with_id(base_url, variant_id).await;
    // The digest of the bytes actually being imported, so the ingest's own verification PASSES and
    // the only thing left to refuse is the registration mismatch.
    let expected = sha256_hex(&fixture.source);
    let api = ApiClient::new(&fixture.settings);
    let client = reqwest::Client::new();

    run_claimed_model_import_fixture(
        &api,
        &fixture.settings,
        &client,
        &fixture.job(Some(&expected)),
    )
    .await
    .expect("a registration mismatch fails the job rather than erroring the worker");

    let posts = posts.lock().expect("posts lock");
    let failure = posts
        .iter()
        .find(|post| post.get("status").and_then(Value::as_str) == Some("failed"))
        .unwrap_or_else(|| panic!("expected a failed progress post, got {posts:?}"));
    let detail = failure
        .get("error")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("a failed import must carry an error detail: {failure:?}"));
    assert!(
        detail.contains("managed variant's registration"),
        "the failure must name the registration confirmation, got {detail:?}"
    );
    assert!(
        detail.contains("[managed-variant]"),
        "and carry the registry's typed diagnostic, got {detail:?}"
    );
    // The manifest never records the curated identity over bytes the registration does not describe.
    assert!(
        fixture.manifest_entry().is_none(),
        "a refused confirmation must not leave a manifest entry: {detail:?}"
    );
}

/// AC1: a hash-mismatched ingest leaves no runnable partial install — no install directory, no
/// manifest entry, no plan, no catalog record — AND the terminal failure it reports NAMES the
/// digest mismatch. "Nothing installed" alone is satisfied by any failure whatsoever (a 404, a
/// panic in the compiler, a disk error), so without the message assertions this test would pass
/// for a refusal that never checked a digest at all.
#[tokio::test]
async fn a_hash_mismatched_managed_import_leaves_no_partial_install() {
    let _env = crate::test_env::isolate_hf_cache();
    let (base_url, posts) = spawn_tree_stub_with_files(vec![("model.safetensors", 8)]).await;
    let fixture = managed_import_fixture(base_url).await;
    // The digest the ingest will actually compute over the bytes it staged, derived here from the
    // source file itself rather than restated — the declared digest below is deliberately not it.
    let actual = sha256_hex(&fixture.source);
    let declared = "a".repeat(64);
    assert_ne!(actual, declared, "the fixture must really mismatch");
    let api = ApiClient::new(&fixture.settings);
    let client = reqwest::Client::new();

    run_claimed_model_import_fixture(
        &api,
        &fixture.settings,
        &client,
        &fixture.job(Some(&declared)),
    )
    .await
    .expect("a hash mismatch fails the job rather than erroring the worker");

    fixture.assert_nothing_installed("hash mismatch");

    let posts = posts.lock().expect("posts lock");
    let failure = posts
        .iter()
        .find(|post| post.get("status").and_then(Value::as_str) == Some("failed"))
        .unwrap_or_else(|| panic!("expected a failed progress post, got {posts:?}"));
    let detail = failure
        .get("error")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("a failed import must carry an error detail: {failure:?}"));
    assert!(
        detail.contains("integrity check"),
        "the failure must name the integrity check, got {detail:?}"
    );
    // Both digests, so the operator can see WHICH bytes arrived and what was expected.
    assert!(
        detail.contains(&actual),
        "the failure must name the digest actually computed ({actual}), got {detail:?}"
    );
    assert!(
        detail.contains(&declared),
        "the failure must name the declared digest ({declared}), got {detail:?}"
    );
}

/// AC1: a cancelled ingest leaves no runnable partial install. The cancel arrives through the same
/// `check_cancel` the transfer already polls, and the staging session's destructor is what makes it
/// leave nothing behind.
#[tokio::test]
async fn a_cancelled_managed_import_leaves_no_partial_install() {
    let _env = crate::test_env::isolate_hf_cache();
    let base_url = spawn_cancelling_job_stub().await;
    let fixture = managed_import_fixture(base_url).await;
    let api = ApiClient::new(&fixture.settings);
    let client = reqwest::Client::new();

    let error = super::model_jobs::run_model_import_job(
        &api,
        &fixture.settings,
        &client,
        &fixture.job(None),
    )
    .await
    .expect_err("a cancelled import stops the job");
    assert!(
        matches!(error, WorkerError::Canceled(_)),
        "expected a cancellation, got {error:?}"
    );

    fixture.assert_nothing_installed("cancel");
}

/// The managed import job for a dense MiniMax-H3 DiT DIRECTORY (sc-26680), with the request
/// guessing `type: "image"` — content decides.
fn h3_import_job(fixture: &ManagedImportFixture, source: &std::path::Path) -> JobSnapshot {
    h3_import_job_for_partition(fixture, source, "fl2va")
}

/// Choose the task and its complete component declaration together, BEFORE immutable capture.
fn h3_import_job_for_partition(
    fixture: &ManagedImportFixture,
    source: &std::path::Path,
    partition: &str,
) -> JobSnapshot {
    assert!(matches!(partition, "fl2va" | "ref2va" | "hybrid"));
    crate::minimax_h3_import_fixture::stage_component_snapshots(&fixture.settings.data_dir);
    let mut job = fixture.job(None);
    job.payload.insert(
        "sourcePath".to_owned(),
        json!(source.to_str().expect("utf-8 source")),
    );
    let entry = job
        .payload
        .get_mut("manifestEntry")
        .and_then(Value::as_object_mut)
        .expect("manifest entry");
    // What the API's synchronous gate resolved the family to from the same bytes.
    entry.insert("family".to_owned(), json!("minimax-h3"));
    entry.insert(
        "baseModel".to_owned(),
        json!(if partition == "ref2va" {
            "minimax_h3_ref"
        } else {
            "minimax_h3"
        }),
    );
    entry.insert("minimaxH3Partition".to_owned(), json!(partition));
    entry.insert("importComponentTier".to_owned(), json!("q4"));
    entry.insert(
        "downloads".to_owned(),
        json!(crate::minimax_h3_import_fixture::component_downloads(
            "q4", partition
        )),
    );
    job
}

/// sc-26680 AC1: a dense H3 DiT component directory imported through the existing managed import
/// job persists a plan the H3 assembly binds and becomes a selectable VIDEO entry carrying the
/// validated binding — the shape `minimax_h3_import_fixture::stage_managed_minimax_h3_import`
/// builds for the arm tests, pinned here against the real job.
#[tokio::test]
async fn managed_h3_dit_import_stamps_a_selectable_video_entry() {
    let _env = crate::test_env::isolate_hf_cache();
    let (base_url, _posts) = spawn_tree_stub_with_files(vec![("model.safetensors", 8)]).await;
    let fixture = managed_import_fixture_with_id(base_url, "my_h3_finetune").await;
    let source = fixture.settings.data_dir.join("models/incoming/my-h3");
    crate::minimax_h3_import_fixture::write_minimax_h3_dit_dir(&source);
    let api = ApiClient::new(&fixture.settings);
    let client = reqwest::Client::new();

    run_claimed_model_import_fixture(
        &api,
        &fixture.settings,
        &client,
        &h3_import_job(&fixture, &source),
    )
    .await
    .expect("a dense H3 DiT directory imports");

    let entry = fixture
        .manifest_entry()
        .expect("the import writes a manifest entry");
    let entry = entry.as_object().expect("entry object");
    assert_eq!(entry["type"], json!("video"), "content decides the type");
    assert_eq!(entry["family"], json!("minimax-h3"));
    assert_eq!(entry["importSourceShape"], json!("transformer_directory"));
    assert_eq!(entry["importQuantFormat"], json!("bf16"));
    assert_eq!(
        entry["importPlan"]["checkpointId"],
        json!("managed/my_h3_finetune")
    );
    assert!(
        sceneworks_core::minimax_h3_import::entry_is_imported_minimax_h3(entry),
        "the job must stamp the binding every consumer keys on: {entry:?}"
    );
    assert_eq!(
        entry["capabilities"],
        json!(["text_to_video", "image_to_video", "first_last_frame"])
    );
    // The stamped entry advertises exactly the H3 family the native imported route serves
    // (terminal finding 1): a withdrawn advertisement (missing/empty families) or a family no
    // imported-H3 lane can claim must fail here, not pass silently.
    assert_eq!(
        entry["loraCompatibility"]["families"],
        json!(["minimax-h3"]),
        "the imported H3 entry advertises its servable LoRA family: {entry:?}"
    );

    // The binding is the persisted plan's own, re-derived through the store.
    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
        &fixture.settings.data_dir,
    );
    let resolved = store
        .resolve("managed/my_h3_finetune")
        .expect("the persisted plan resolves");
    assert_eq!(resolved.family(), "minimax-h3");
    sceneworks_core::minimax_h3_import::verify_entry_assembly(entry, &resolved.plan)
        .expect("the stamped binding is the plan's");
    assert_eq!(entry["importPlan"]["planId"], json!(resolved.plan.plan_id));
    assert!(
        sceneworks_core::base_weights::is_minimax_h3_transformer_dir(&fixture.install_dir),
        "the install is the complete DiT directory the provider opens"
    );

    // And the arm-test fixture builds the same discriminating fields the job wrote.
    let data = tempdir().expect("tempdir");
    let staged =
        crate::minimax_h3_import_fixture::stage_managed_minimax_h3_import(data.path(), "twin");
    for key in [
        "type",
        "family",
        "importSourceShape",
        "capabilities",
        "limits",
    ] {
        assert_eq!(staged.entry[key], entry[key], "{key}");
    }
    assert_eq!(
        staged.entry["importPlan"]["assembly"],
        entry["importPlan"]["assembly"]
    );
}

/// sc-26680 E6: an H3 directory carrying a second weight file is an ambiguous assembly — the
/// provider would map it unbound — so the job refuses and nothing is installed or registered.
#[tokio::test]
async fn an_h3_directory_with_a_stray_weight_file_is_refused_and_nothing_is_installed() {
    let _env = crate::test_env::isolate_hf_cache();
    let (base_url, _posts) = spawn_tree_stub_with_files(vec![("model.safetensors", 8)]).await;
    let fixture = managed_import_fixture_with_id(base_url, "stray_h3").await;
    let source = fixture.settings.data_dir.join("models/incoming/stray-h3");
    crate::minimax_h3_import_fixture::write_minimax_h3_dit_dir(&source);
    crate::minimax_h3_import_fixture::write_safetensors(
        &source.join("extra.safetensors"),
        &[("token_refiner.refiner_blocks.0.x.weight", "BF16")],
        0x01,
    );
    let api = ApiClient::new(&fixture.settings);
    let client = reqwest::Client::new();

    let _ = super::model_jobs::run_model_import_job(
        &api,
        &fixture.settings,
        &client,
        &h3_import_job(&fixture, &source),
    )
    .await;

    assert!(
        fixture.manifest_entry().is_none(),
        "an ambiguous H3 assembly must never become a catalog entry"
    );
    assert!(!fixture.install_dir.exists(), "nothing may stay installed");
}

#[tokio::test]
async fn h3_import_registration_requires_exact_task_compatibility() {
    let _env = crate::test_env::isolate_hf_cache();
    let (base_url, posts) = spawn_tree_stub_with_files(vec![("model.safetensors", 8)]).await;
    for (index, declaration, accepted) in [
        (0, json!({}), false),
        (
            1,
            json!({"baseModel":"wan_2_2","minimaxH3Partition":"fl2va"}),
            false,
        ),
        (
            2,
            json!({"baseModel":"minimax_h3","minimaxH3Partition":"ref2va"}),
            false,
        ),
        (
            3,
            json!({"baseModel":"minimax_h3_ref","minimaxH3Partition":"ref2va"}),
            true,
        ),
        (
            4,
            json!({"baseModel":"minimax_h3","minimaxH3Partition":"hybrid"}),
            true,
        ),
    ] {
        let id = format!("declared_h3_{index}");
        let fixture = managed_import_fixture_with_id(base_url.clone(), &id).await;
        let source = fixture.settings.data_dir.join("models/incoming/declared");
        crate::minimax_h3_import_fixture::write_minimax_h3_dit_dir(&source);
        let partition = declaration["minimaxH3Partition"].as_str().unwrap_or("fl2va");
        let mut job = h3_import_job_for_partition(&fixture, &source, partition);
        let entry = job.payload["manifestEntry"].as_object_mut().unwrap();
        entry.remove("baseModel");
        entry.remove("minimaxH3Partition");
        entry.extend(declaration.as_object().unwrap().clone());
        posts.lock().unwrap().clear();
        run_claimed_model_import_fixture(
            &ApiClient::new(&fixture.settings),
            &fixture.settings,
            &reqwest::Client::new(),
            &job,
        )
        .await.expect("the worker reports declaration refusal or completes the actual claimed import");
        let updates = posts.lock().unwrap().clone();
        assert_eq!(updates.iter().any(|post| post["status"] == "completed"), accepted, "{declaration}: {updates:?}");
        assert_eq!(updates.iter().any(|post| post["status"] == "failed"), !accepted, "{declaration}: {updates:?}");
        let registered = fixture.manifest_entry();
        assert_eq!(registered.is_some(), accepted, "{declaration}");
        if let Some(entry) = registered {
            assert_eq!(
                entry["minimaxH3Partition"],
                declaration["minimaxH3Partition"]
            );
            assert_eq!(
                entry["importPlan"]["assembly"]["partition"],
                declaration["minimaxH3Partition"]
            );
            assert!(entry["capabilities"]
                .as_array()
                .unwrap()
                .contains(&json!("reference_to_video")));
        } else {
            assert!(
                !fixture.install_dir.exists(),
                "ambiguous/incompatible assembly must roll back"
            );
        }
    }
}

fn write_sdxl_negative_source(path: &std::path::Path) {
    crate::minimax_h3_import_fixture::write_safetensors(
        path,
        &[
            (
                "model.diffusion_model.input_blocks.7.0.out_layers.3.weight",
                "F16",
            ),
            (
                "model.diffusion_model.middle_block.1.transformer_blocks.0.attn1.to_q.weight",
                "F16",
            ),
            (
                "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight",
                "F16",
            ),
            (
                "conditioner.embedders.1.model.transformer.resblocks.9.attn.in_proj_weight",
                "F16",
            ),
            ("first_stage_model.encoder.conv_in.weight", "F16"),
            ("first_stage_model.decoder.conv_out.weight", "F16"),
        ],
        0x31,
    );
}

#[tokio::test]
async fn h3_declarations_refuse_non_h3_bytes_in_every_ownership_and_transfer_path() {
    let _env = crate::test_env::isolate_hf_cache();
    let (api_url, posts) = spawn_tree_stub_with_files(vec![("model.safetensors", 8)]).await;
    for kind in ["managed", "remote", "linked"] {
        for declaration_on_entry in [false, true] {
            let fixture = managed_import_fixture_with_id(
                api_url.clone(),
                &format!("foreign_{kind}_{declaration_on_entry}"),
            )
            .await;
            write_sdxl_negative_source(&fixture.source);
            let original = std::fs::read(&fixture.source).unwrap();
            let mut job = fixture.job(None);
            job.payload.remove("family");
            let entry = job.payload["manifestEntry"].as_object_mut().unwrap();
            entry.remove("family");
            entry.insert("type".to_owned(), json!("video"));
            let declaration = json!({"baseModel":"minimax_h3","minimaxH3Partition":"fl2va"})
                .as_object()
                .unwrap()
                .clone();
            if declaration_on_entry {
                entry.extend(declaration);
            } else {
                job.payload.extend(declaration);
            }
            let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
                &fixture.settings.data_dir,
            );
            let linked_id = if kind == "linked" {
                let root = store
                    .approve_root(fixture.source.parent().unwrap())
                    .unwrap();
                // Prove the negative control from bounded content evidence, not by publishing a
                // runnable SDXL plan that the refused H3 alias would then be expected to destroy.
                let sceneworks_core::base_weights::BaseWeightDetection::Recognized(verdict) =
                    sceneworks_core::base_weights::detect_base_weight_file(&fixture.source)
                        .unwrap()
                else {
                    panic!("negative source must have a recognized family");
                };
                assert_eq!(
                    verdict.family.as_deref(),
                    Some("sdxl"),
                    "the negative control must contain a supported, different architecture"
                );
                let checkpoint_id = sceneworks_core::checkpoint_plan_store::linked_checkpoint_id(
                    &root.root_id,
                    "kreamania.safetensors",
                );
                assert!(
                    store.record(&checkpoint_id).is_err(),
                    "preflight starts without a published target plan"
                );
                job.payload.remove("sourcePath");
                job.payload
                    .insert("ownershipMode".to_owned(), json!("linked"));
                job.payload
                    .insert("linkedRootId".to_owned(), json!(root.root_id));
                job.payload.insert(
                    "linkedRelativePath".to_owned(),
                    json!("kreamania.safetensors"),
                );
                Some(checkpoint_id)
            } else {
                None
            };
            if kind == "remote" {
                let source_url = spawn_binary_stub(original.clone()).await;
                job.payload.remove("sourcePath");
                job.payload.insert(
                    "sourceUrl".to_owned(),
                    json!(format!("{source_url}/sdxl.safetensors")),
                );
            }
            posts.lock().unwrap().clear();
            let _ = super::model_jobs::run_model_import_job(
                &ApiClient::new(&fixture.settings),
                &fixture.settings,
                &reqwest::Client::new(),
                &job,
            )
            .await;
            assert!(posts.lock().unwrap().iter().any(|post| post.get("status").and_then(Value::as_str) == Some("failed") && post.get("error").and_then(Value::as_str).is_some_and(|error| error.contains("family-mismatch") && error.contains("sdxl"))), "must fail for source compatibility, not for incidental setup: {kind}, entry={declaration_on_entry}");
            fixture.assert_nothing_installed(kind);
            assert!(
                !posts
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|post| post["status"] == "completed"),
                "family refusal cannot report completion"
            );
            if let Some(id) = linked_id {
                assert!(
                    store.record(&id).is_err(),
                    "family preflight must not create a target plan"
                );
                assert!(
                    store.resolve(&id).is_err(),
                    "refused linked plan must not remain ready"
                );
            }
            assert_eq!(
                std::fs::read(&fixture.source).unwrap(),
                original,
                "library/source bytes are untouched"
            );
        }
    }
}

#[tokio::test]
async fn linked_family_preflight_refuses_before_components_without_invalidating_an_existing_owner() {
    let _env = crate::test_env::isolate_hf_cache();
    let (url,posts) = spawn_tree_stub_with_files(vec![]).await;
    let fixture = managed_import_fixture_with_id(url,"refused_h3_alias").await;
    write_sdxl_negative_source(&fixture.source);
    let original = std::fs::read(&fixture.source).unwrap();
    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
        &fixture.settings.data_dir,
    );
    let root = store
        .approve_root(fixture.source.parent().unwrap())
        .unwrap();
    let compiled = store
        .compile_linked(&root.root_id, "kreamania.safetensors")
        .unwrap();
    assert_eq!(compiled.plan.family, "sdxl");
    let owner = json!({"id":"existing_sdxl_owner","family":"sdxl","type":"image",
        "source":{"provider":"linked-library","rootId":root.root_id,"relativePath":"kreamania.safetensors"},
        "importPlan":{"checkpointId":compiled.checkpoint_id,"planId":compiled.plan.plan_id,"semanticDigest":compiled.record.plan.semantic_digest}});
    std::fs::write(
        &fixture.manifest_path,
        json!({"schemaVersion":1,"models":[owner]}).to_string(),
    )
    .unwrap();
    let manifest_before = std::fs::read(&fixture.manifest_path).unwrap();
    let inventory_before = store.inventory().unwrap();
    let mut job = fixture.job(None);
    job.payload.remove("sourcePath");
    job.payload
        .insert("linkedRootId".into(), json!(root.root_id));
    job.payload
        .insert("linkedRelativePath".into(), json!("kreamania.safetensors"));
    let entry = job.payload["manifestEntry"].as_object_mut().unwrap();
    entry.remove("family");
    entry.insert("baseModel".into(), json!("minimax_h3"));
    entry.insert("minimaxH3Partition".into(), json!("fl2va"));
    // No resident/config rows: source mismatch must be conclusive BEFORE any component work.
    run_claimed_model_import_fixture(
        &ApiClient::new(&fixture.settings),
        &fixture.settings,
        &reqwest::Client::new(),
        &job,
    )
    .await
    .unwrap();
    let updates = posts.lock().unwrap();
    assert!(
        updates.iter().any(|update| update["status"] == "failed"
            && update["error"]
                .as_str()
                .is_some_and(|error| error.contains("family-mismatch") && error.contains("sdxl"))),
        "{updates:?}"
    );
    assert!(!updates.iter().any(|update| update["status"] == "completed"));
    assert!(
        fixture.manifest_entry().is_none(),
        "refused alias must not publish a model selection"
    );
    assert_eq!(
        std::fs::read(&fixture.manifest_path).unwrap(),
        manifest_before
    );
    assert_eq!(
        store.inventory().unwrap(),
        inventory_before,
        "no new persisted plan or invalidation of another owner"
    );
    assert_eq!(
        store
            .plan(&compiled.checkpoint_id, &compiled.plan.plan_id)
            .unwrap(),
        compiled.plan
    );
    assert_eq!(std::fs::read(&fixture.source).unwrap(), original);
    assert!(
        store.resolve(&compiled.checkpoint_id).is_ok(),
        "the existing linked SDXL owner remains ready"
    );
}

#[tokio::test]
async fn all_h3_ingestion_workers_produce_equivalent_assemblies_and_original_bytes() {
    let _env = crate::test_env::isolate_hf_cache();
    let seed = tempdir().unwrap();
    let native = crate::minimax_h3_import_fixture::stage_managed_minimax_h3_import_source(
        seed.path(),
        "seed",
        "native",
        "fl2va",
    );
    let original = std::fs::read(
        native
            .install_dir
            .join("renamed-user-checkpoint.safetensors"),
    )
    .unwrap();
    let (hf_url, _) =
        spawn_tree_stub_with_bodies(vec![("community.safetensors".into(), original.clone())]).await;
    let binary_url = spawn_binary_stub(original.clone()).await;
    let mut assembly = None;
    let mut semantic = None;
    for transport in ["copy", "upload", "url", "civitai", "huggingface", "linked"] {
        let fixture =
            managed_import_fixture_with_id(hf_url.clone(), &format!("h3_{transport}")).await;
        let source = fixture
            .settings
            .data_dir
            .join("models/incoming/community.safetensors");
        std::fs::write(&source, &original).unwrap();
        let mut job = h3_import_job(&fixture, &source);
        job.payload
            .insert("importProvenance".into(), json!({"source":transport}));
        let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
            &fixture.settings.data_dir,
        );
        if transport == "upload" {
            let upload = fixture
                .settings
                .data_dir
                .join("cache/model-uploads/fixture/community.safetensors");
            std::fs::create_dir_all(upload.parent().unwrap()).unwrap();
            std::fs::write(&upload, &original).unwrap();
            job.payload
                .insert("sourcePath".into(), json!(upload.display().to_string()));
            job.payload.insert("uploadedSourcePath".into(), json!(true));
        } else if matches!(transport, "url" | "civitai") {
            job.payload.remove("sourcePath");
            job.payload.insert(
                "sourceUrl".into(),
                json!(format!("{binary_url}/community.safetensors")),
            );
            if transport == "civitai" {
                job.payload.insert(
                    "importProvenance".into(),
                    json!({"source":"civitai","versionId":"71","fileId":"9"}),
                );
            }
        } else if transport == "huggingface" {
            job.payload.remove("sourcePath");
            job.payload.insert("repo".into(), json!("fixture/h3"));
            job.payload.insert("revision".into(), json!("fixture-sha"));
            job.payload
                .insert("files".into(), json!(["community.safetensors"]));
        } else if transport == "linked" {
            let root = store.approve_root(source.parent().unwrap()).unwrap();
            job.payload.remove("sourcePath");
            job.payload.insert("ownershipMode".into(), json!("linked"));
            job.payload
                .insert("linkedRootId".into(), json!(root.root_id));
            job.payload
                .insert("linkedRelativePath".into(), json!("community.safetensors"));
        }
        run_claimed_model_import_fixture(
            &ApiClient::new(&fixture.settings),
            &fixture.settings,
            &reqwest::Client::new(),
            &job,
        )
        .await
        .unwrap();
        let entry = fixture
            .manifest_entry()
            .unwrap_or_else(|| panic!("{transport} was not published"));
        let checkpoint = entry["importPlan"]["checkpointId"].as_str().unwrap();
        let resolved = store.resolve(checkpoint).unwrap();
        sceneworks_core::minimax_h3_import::verify_entry_assembly(
            entry.as_object().unwrap(),
            &resolved.plan,
        )
        .unwrap();
        let digest = resolved.plan.semantic_digest().unwrap();
        if let Some(expected) = &semantic {
            assert_eq!(&digest, expected, "{transport}");
        } else {
            semantic = Some(digest);
        }
        let components = entry["importPlan"]["assembly"].clone();
        if let Some(expected) = &assembly {
            assert_eq!(&components, expected, "{transport}");
        } else {
            assembly = Some(components);
        }
        assert_eq!(
            std::fs::read(&source).unwrap(),
            original,
            "the user's {transport} original is immutable"
        );
        assert_eq!(
            resolved
                .layers
                .iter()
                .find(|layer| layer.layer.role == "transformer")
                .map(|layer| std::fs::read(&layer.path).unwrap()),
            Some(original.clone())
        );
        assert_eq!(entry["baseModel"], "minimax_h3");
        assert_eq!(entry["minimaxH3Partition"], "fl2va");
    }
}

#[tokio::test]
async fn weight_only_h3_imports_bind_exact_config_only_across_public_transports() {
    let _env = crate::test_env::isolate_hf_cache();
    let seed = tempdir().unwrap();
    crate::minimax_h3_import_fixture::write_minimax_h3_dit_dir(seed.path());
    let original = std::fs::read(seed.path().join("diffusion_pytorch_model.safetensors")).unwrap();
    let mut config: Value =
        serde_json::from_slice(&std::fs::read(seed.path().join("config.json")).unwrap()).unwrap();
    config["rope_theta"] = json!(123456.0);
    config["provider_extension"] = json!({"trained_schedule":[0.125,0.75],"precision":"bf16"});
    let (hf_url, posts) = spawn_tree_stub_with_bodies(vec![
        ("community.safetensors".into(), original.clone()),
        (
            "bf16/transformer/config.json".into(),
            serde_json::to_vec(&config).unwrap(),
        ),
    ])
    .await;
    let binary_url = spawn_binary_stub(original.clone()).await;
    let mut semantic = None;
    for transport in ["copy", "upload", "url", "civitai", "huggingface", "linked"] {
        let fixture =
            managed_import_fixture_with_id(hf_url.clone(), &format!("weight_only_{transport}"))
                .await;
        let source = fixture
            .settings
            .data_dir
            .join("models/incoming/community.safetensors");
        std::fs::write(&source, &original).unwrap();
        let mut job = h3_import_job(&fixture, &source);
        // Match the typed API: complete resident assembly PLUS the optional config-only row.
        // Replacing residents with the config row correctly fails the immutable closure capture.
        let residents = crate::minimax_h3_import_fixture::component_downloads("bf16", "fl2va");
        let mut downloads = residents.clone();
        downloads.push(json!({"provider":"huggingface","repo":"fixture/base-config","revision":"1111111111111111111111111111111111111111","files":["bf16/transformer/config.json"],"coRequisite":true,"componentId":"import_transformer_config","variant":"bf16"}));
        job.payload["manifestEntry"]["downloads"] = json!(downloads);
        job.payload["manifestEntry"]["importComponentTier"] = json!("bf16");
        posts.lock().unwrap().clear();
        let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
            &fixture.settings.data_dir,
        );
        if transport == "upload" {
            let upload = fixture
                .settings
                .data_dir
                .join("cache/model-uploads/fixture/community.safetensors");
            std::fs::create_dir_all(upload.parent().unwrap()).unwrap();
            std::fs::write(&upload, &original).unwrap();
            job.payload
                .insert("sourcePath".into(), json!(upload.display().to_string()));
            job.payload.insert("uploadedSourcePath".into(), json!(true));
        } else if matches!(transport, "url" | "civitai") {
            job.payload.remove("sourcePath");
            job.payload.insert(
                "sourceUrl".into(),
                json!(format!("{binary_url}/community.safetensors")),
            );
            if transport == "civitai" {
                job.payload.insert(
                    "importProvenance".into(),
                    json!({"source":"civitai","versionId":"71","fileId":"9"}),
                );
            }
        } else if transport == "huggingface" {
            job.payload.remove("sourcePath");
            job.payload.insert("repo".into(), json!("fixture/weights"));
            job.payload.insert("revision".into(), json!("fixture-sha"));
            job.payload
                .insert("files".into(), json!(["community.safetensors"]));
        } else if transport == "linked" {
            let root = store.approve_root(source.parent().unwrap()).unwrap();
            job.payload.remove("sourcePath");
            job.payload.insert("ownershipMode".into(), json!("linked"));
            job.payload
                .insert("linkedRootId".into(), json!(root.root_id));
            job.payload
                .insert("linkedRelativePath".into(), json!("community.safetensors"));
        }
        run_claimed_model_import_fixture(
            &ApiClient::new(&fixture.settings),
            &fixture.settings,
            &reqwest::Client::new(),
            &job,
        )
        .await
        .unwrap();
        {
            let updates = posts.lock().unwrap();
            assert!(
                !updates.iter().any(|update| update["status"] == "failed"),
                "{transport}: failure was reported, not successful publication: {updates:?}"
            );
            assert!(
                updates.iter().any(|update| update["status"] == "completed"),
                "{transport}: successful import must emit completed progress: {updates:?}"
            );
        }
        let entry = fixture.manifest_entry().unwrap_or_else(|| {
            panic!(
                "{transport} was not published; progress={:?}",
                posts.lock().unwrap()
            )
        });
        let restarted = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
            &fixture.settings.data_dir,
        );
        let resolved = restarted
            .resolve(entry["importPlan"]["checkpointId"].as_str().unwrap())
            .unwrap();
        assert_eq!(resolved.plan.context["transformerConfig"]["config"], config);
        assert_eq!(
            resolved.plan.context["transformerConfig"]["provenance"]["revision"],
            "1111111111111111111111111111111111111111"
        );
        assert_eq!(
            entry["downloads"],
            json!(residents),
            "the complete resident assembly remains bound after config-only provisioning"
        );
        assert!(
            entry["downloads"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row.get("componentId").and_then(Value::as_str)
                    != Some("import_transformer_config")),
            "config-only provisioning is not a resident component"
        );
        let digest = resolved.plan.semantic_digest().unwrap();
        if let Some(expected) = &semantic {
            assert_eq!(&digest, expected, "{transport}");
        } else {
            semantic = Some(digest);
        }
        assert_eq!(std::fs::read(&source).unwrap(), original);
    }
}

#[tokio::test]
async fn h3_import_reports_missing_or_unresolvable_residents_without_publication() {
    let _env = crate::test_env::isolate_hf_cache();
    let (url,posts) = spawn_tree_stub_with_files(vec![]).await;
    for missing in [false,true] {
        let fixture = managed_import_fixture_with_id(url.clone(),&format!("missing_h3_residents_{missing}")).await;
        let source = fixture.settings.data_dir.join("models/incoming/real-h3-headers");
        crate::minimax_h3_import_fixture::write_minimax_h3_dit_dir(&source);
        let original = std::fs::read(source.join("diffusion_pytorch_model.safetensors")).unwrap();
        let mut job = h3_import_job(&fixture, &source);
        job.payload["manifestEntry"]["downloads"] = if missing {
            json!([{"provider":"huggingface","repo":"fixture/unavailable-components","revision":"1".repeat(40),
                "coRequisite":true,"variant":"q4","componentId":"text_encoder","subdir":"q4/text_encoder","files":["q4/text_encoder/model.safetensors"]}])
        } else {
            json!([{"provider":"huggingface","repo":"fixture/config-only","revision":"1".repeat(40),
                "coRequisite":true,"variant":"q4","componentId":"import_transformer_config","files":["transformer/config.json"]}])
        };
        posts.lock().unwrap().clear();
        // Ok means the failure report was accepted, NOT that the import completed/published.
        run_claimed_model_import_fixture(
            &ApiClient::new(&fixture.settings),
            &fixture.settings,
            &reqwest::Client::new(),
            &job,
        )
        .await
        .unwrap();
        let updates = posts.lock().unwrap();
        let reason = if missing {
            "component unavailable"
        } else {
            "component closure is missing"
        };
        assert!(
            updates.iter().any(|update| update["status"] == "failed"
                && update["error"]
                    .as_str()
                    .is_some_and(|error| error.contains(reason))),
            "{updates:?}"
        );
        assert!(
            !updates.iter().any(|update| update["status"] == "completed"),
            "incomplete authority must never report completion"
        );
        fixture.assert_nothing_installed(reason);
        assert_eq!(
            std::fs::read(source.join("diffusion_pytorch_model.safetensors")).unwrap(),
            original
        );
    }
}

#[tokio::test]
async fn manually_rerunning_a_snapshot_is_not_authenticated_import_recovery() {
    let _env = crate::test_env::isolate_hf_cache();
    // This generic control-plane stub deliberately has no server-stored ModelImport ancestry.
    // Real new-ID/multihop success is exercised by rust-api tests::import_repair against mounted
    // retry routes and the actual utility worker, not by manually rerunning this snapshot.
    let (url, posts) = spawn_tree_stub_with_files(vec![]).await;
    let fixture = managed_import_fixture_with_id(url, "recover_h3").await;
    let staged = crate::minimax_h3_import_fixture::stage_managed_minimax_h3_import(
        &fixture.settings.data_dir,
        "recover_h3",
    );
    let source = fixture.settings.data_dir.join("models/incoming/recover_h3");
    let job = h3_import_job(&fixture, &source);
    super::imports::seal_import_recovery_fixture(
        &fixture.settings.data_dir,
        &staged.install_dir,
        &job.payload,
        &job.id,
    )
    .await
    .unwrap();
    let bytes = std::fs::read(
        staged
            .install_dir
            .join("diffusion_pytorch_model.safetensors"),
    )
    .unwrap();
    std::fs::remove_dir_all(&source).unwrap();
    let error = super::model_jobs::run_model_import_job(
        &ApiClient::new(&fixture.settings),
        &fixture.settings,
        &reqwest::Client::new(),
        &job,
    )
    .await
    .expect_err("an unclaimed snapshot cannot authenticate import recovery");
    assert!(
        matches!(&error, WorkerError::InvalidPayload(message) if message.contains("private worker proof")),
        "{error:?}"
    );
    assert!(
        fixture.manifest_entry().is_none(),
        "a client-side old snapshot cannot authenticate recovery"
    );
    assert!(!posts
        .lock()
        .unwrap()
        .iter()
        .any(|post| post["status"] == "completed"));
    assert_eq!(
        std::fs::read(
            staged
                .install_dir
                .join("diffusion_pytorch_model.safetensors")
        )
        .unwrap(),
        bytes,
        "unrelated installs must not be deleted"
    );
}

#[tokio::test]
async fn h3_manifest_publication_failure_rolls_back_and_can_retry() {
    let _env = crate::test_env::isolate_hf_cache();
    let (url, _) = spawn_tree_stub_with_files(vec![]).await;
    let fixture = managed_import_fixture_with_id(url, "publish_retry_h3").await;
    let source = fixture.settings.data_dir.join("models/incoming/h3");
    crate::minimax_h3_import_fixture::write_minimax_h3_dit_dir(&source);
    let job = h3_import_job(&fixture, &source);
    std::fs::remove_file(&fixture.manifest_path).unwrap();
    std::fs::create_dir(&fixture.manifest_path).unwrap();
    let api = ApiClient::new(&fixture.settings);
    let client = reqwest::Client::new();
    let error = super::model_jobs::run_model_import_job(&api, &fixture.settings, &client, &job)
        .await
        .unwrap_err();
    assert!(
        matches!(error, WorkerError::Io(_)),
        "the deliberately unwritable manifest must fail IO, not source detection: {error}"
    );
    assert!(
        !fixture.install_dir.exists(),
        "unpublished bytes must roll back"
    );
    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
        &fixture.settings.data_dir,
    );
    assert!(store.record("managed/publish_retry_h3").is_err());
    assert!(source.join("diffusion_pytorch_model.safetensors").is_file());
    std::fs::remove_dir(&fixture.manifest_path).unwrap();
    std::fs::write(&fixture.manifest_path, r#"{"schemaVersion":1,"models":[]}"#).unwrap();
    run_claimed_model_import_fixture(&api, &fixture.settings, &client, &job)
        .await
        .unwrap();
    assert!(fixture.manifest_entry().is_some());
}

#[tokio::test]
async fn a_refused_linked_h3_alias_cannot_invalidate_an_existing_models_unchanged_plan() {
    let _env = crate::test_env::isolate_hf_cache();
    let (url, posts) = spawn_tree_stub_with_files(vec![]).await;
    let fixture = managed_import_fixture_with_id(url, "linked_h3_owner").await;
    let source = fixture.settings.data_dir.join("models/incoming/shared_h3");
    crate::minimax_h3_import_fixture::write_minimax_h3_dit_dir(&source);
    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
        &fixture.settings.data_dir,
    );
    let root = store.approve_root(source.parent().unwrap()).unwrap();
    let mut job = h3_import_job(&fixture, &source);
    job.payload.remove("sourcePath");
    job.payload
        .insert("linkedRootId".into(), json!(root.root_id));
    job.payload
        .insert("linkedRelativePath".into(), json!("shared_h3"));
    let api = ApiClient::new(&fixture.settings);
    let client = reqwest::Client::new();
    run_claimed_model_import_fixture(&api, &fixture.settings, &client, &job)
        .await
        .unwrap();
    let original = fixture.manifest_entry().unwrap();
    let checkpoint_id = original["importPlan"]["checkpointId"].as_str().unwrap();
    let original_plan = store.resolve(checkpoint_id).unwrap().plan;
    posts.lock().unwrap().clear();
    job.payload.insert("modelId".into(), json!("bad_alias"));
    job.payload["manifestEntry"]["id"] = json!("bad_alias");
    job.payload["manifestEntry"]
        .as_object_mut()
        .unwrap()
        .remove("minimaxH3Partition");
    run_claimed_model_import_fixture(&api, &fixture.settings, &client, &job)
        .await
        .unwrap();
    {
        let updates = posts.lock().unwrap();
        let failed = updates
            .iter()
            .find(|post| post["status"] == "failed")
            .expect("declaration refusal must use the established failed-job update");
        assert!(
            failed.to_string().contains("minimaxH3Partition"),
            "{failed}"
        );
        assert!(!updates.iter().any(|post| post["status"] == "completed"));
    }
    let resolved = store
        .resolve(checkpoint_id)
        .expect("the registered owner's source binding must survive");
    assert_eq!(
        resolved.plan, original_plan,
        "refusal cannot replace the owner's immutable plan"
    );
    sceneworks_core::minimax_h3_import::verify_entry_assembly(
        original.as_object().unwrap(),
        &resolved.plan,
    )
    .unwrap();
    assert_eq!(fixture.manifest_entry(), Some(original));
}

#[test]
fn uploaded_h3_retry_survives_real_dispatch_failure_then_releases_input_on_success() {
    // The full utility dispatcher embeds every handler future; isolate this end-to-end harness
    // from Rust test threads' small default stack without changing any production runtime policy.
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async {
                    let _env = crate::test_env::isolate_hf_cache();
                    let (url, posts) = spawn_tree_stub_with_files(vec![]).await;
                    let fixture = managed_import_fixture_with_id(url, "upload_retry_h3").await;
                    let seed = tempdir().unwrap();
                    let native =
                        crate::minimax_h3_import_fixture::stage_managed_minimax_h3_import_source(
                            seed.path(),
                            "seed",
                            "native",
                            "fl2va",
                        );
                    let bytes = std::fs::read(
                        native
                            .install_dir
                            .join("renamed-user-checkpoint.safetensors"),
                    )
                    .unwrap();
                    let upload = fixture
                        .settings
                        .data_dir
                        .join("cache/model-uploads/upload-retry/community.safetensors");
                    std::fs::create_dir_all(upload.parent().unwrap()).unwrap();
                    std::fs::write(&upload, &bytes).unwrap();
                    let mut job = h3_import_job(&fixture, &upload);
                    let base = Value::Object(sceneworks_core::builtin_manifests::builtin_model_entry("minimax_h3").unwrap().clone());
                    let config_row = sceneworks_core::minimax_h3_import::import_config_download(&base, "q4", std::env::consts::OS).unwrap();
                    let config_cache = sceneworks_core::hf_home::huggingface_repo_cache_path(&fixture.settings.data_dir, config_row["repo"].as_str().unwrap()).unwrap()
                        .join("snapshots").join(config_row["revision"].as_str().unwrap())
                        .join(config_row["files"][0].as_str().unwrap());
                    assert!(config_cache.starts_with(&fixture.settings.data_dir));
                    std::fs::create_dir_all(config_cache.parent().unwrap()).unwrap();
                    // Native fixture metadata embeds this exact config; its install has no sidecar.
                    let config_bytes = serde_json::to_vec(&crate::minimax_h3_import_fixture::h3_fixture_config()).unwrap();
                    std::fs::write(&config_cache, &config_bytes).unwrap();
                    job.payload["manifestEntry"]["downloads"].as_array_mut().unwrap().push(config_row.clone());
                    job.payload.insert("uploadedSourcePath".into(), json!(true));
                    job.payload
                        .insert("importProvenance".into(), json!({"source":"upload"}));
                    std::fs::remove_file(&fixture.manifest_path).unwrap();
                    std::fs::create_dir(&fixture.manifest_path).unwrap();
                    let api = ApiClient::new(&fixture.settings);
                    let client = reqwest::Client::new();
                    let claimed = claim_model_import_fixture(&api, &job).await.unwrap();
                    super::run_utility_job(
                        &api,
                        &fixture.settings,
                        &client,
                        claimed,
                        None,
                        gen_core::CancelFlag::new(),
                    )
                    .await;
                    let failed_updates = posts.lock().unwrap().clone();
                    let failure = failed_updates.iter().find(|post| post["status"] == "failed")
                        .unwrap_or_else(|| panic!("unwritable publication must report failure: {failed_updates:?}"));
                    let error = failure["error"].as_str().unwrap();
                    assert!(error.contains("directory") || error.contains("denied") || error.contains("os error"), "the deliberate manifest I/O fault, not component setup, must fail: {failure}");
                    assert!(!failed_updates.iter().any(|post| post["status"] == "completed"), "{failed_updates:?}");
                    assert_eq!(
                        std::fs::read(&upload).unwrap(),
                        bytes,
                        "dispatch must retain the exact retry input"
                    );
                    assert!(!fixture.install_dir.exists());
                    std::fs::remove_dir(&fixture.manifest_path).unwrap();
                    std::fs::write(&fixture.manifest_path, r#"{"schemaVersion":1,"models":[]}"#)
                        .unwrap();
                    let mut retry = job.clone();
                    retry.id = "job-upload-retry".into();
                    retry.source_job_id = Some(job.id.clone());
                    retry.attempts = job.attempts.checked_add(1).unwrap();
                    let claimed_retry = claim_model_import_fixture(&api, &retry).await.unwrap();
                    posts.lock().unwrap().clear();
                    super::run_utility_job(
                        &api,
                        &fixture.settings,
                        &client,
                        claimed_retry,
                        None,
                        gen_core::CancelFlag::new(),
                    )
                    .await;
                    let completed = posts.lock().unwrap().clone();
                    assert!(!completed.iter().any(|post| post["status"] == "failed"), "{completed:?}");
                    assert!(completed.iter().any(|post| post["status"] == "completed"), "{completed:?}");
                    let published = fixture.manifest_entry().unwrap_or_else(|| panic!("successful retry must publish: {completed:?}"));
                    assert!(!published["downloads"].as_array().unwrap().iter().any(|row| row["componentId"] == "import_transformer_config"));
                    let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&fixture.settings.data_dir);
                    let resolved = store.resolve(published["importPlan"]["checkpointId"].as_str().unwrap()).unwrap();
                    // This retry source embeds h3_config: the pinned fallback must not replace
                    // its exact source-owned config, digest, or provenance. Weight-only fallback
                    // is covered separately by the public-transport config-binding test.
                    assert_eq!(
                        resolved.plan.context["transformerConfig"],
                        sceneworks_core::minimax_h3_import::config_binding(
                            crate::minimax_h3_import_fixture::h3_fixture_config(),
                            json!({"kind":"source"}),
                        ),
                        "retry must retain the exact embedded source configuration, not selected-base authority"
                    );
                    assert_eq!(std::fs::read(&config_cache).unwrap(), config_bytes, "repair never changes the pinned configuration source");
                    assert_eq!(
                        std::fs::read(fixture.install_dir.join("community.safetensors")).unwrap(),
                        bytes
                    );
                    assert!(
                        !upload.exists(),
                        "completed publication releases the owned upload cache"
                    );
                });
        })
        .unwrap()
        .join()
        .unwrap();
}

#[tokio::test]
async fn convrot_h3_worker_import_stamps_only_inventory_proven_native_precision() {
    let _env = crate::test_env::isolate_hf_cache();
    let seed = tempdir().unwrap();
    let native = crate::minimax_h3_import_fixture::stage_managed_minimax_h3_import_source(
        seed.path(),
        "seed",
        "convrot",
        "fl2va",
    );
    let original = std::fs::read(
        native
            .install_dir
            .join("renamed-user-checkpoint.safetensors"),
    )
    .unwrap();
    let (url, _) = spawn_tree_stub_with_files(vec![]).await;
    for transport in ["copy", "linked"] {
        let fixture =
            managed_import_fixture_with_id(url.clone(), &format!("convrot_{transport}")).await;
        let source = fixture
            .settings
            .data_dir
            .join("models/incoming/community.safetensors");
        std::fs::write(&source, &original).unwrap();
        assert_eq!(
            super::model_jobs::base_weight_manifest_classification(&source),
            Some(("transformer_file", "int8_tensorwise_per_row"))
        );
        let mut job = h3_import_job(&fixture, &source);
        let store = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
            &fixture.settings.data_dir,
        );
        if transport == "linked" {
            let root = store.approve_root(source.parent().unwrap()).unwrap();
            job.payload.remove("sourcePath");
            job.payload.insert("ownershipMode".into(), json!("linked"));
            job.payload
                .insert("linkedRootId".into(), json!(root.root_id));
            job.payload
                .insert("linkedRelativePath".into(), json!("community.safetensors"));
        }
        run_claimed_model_import_fixture(
            &ApiClient::new(&fixture.settings),
            &fixture.settings,
            &reqwest::Client::new(),
            &job,
        )
        .await
        .unwrap();
        let entry = fixture
            .manifest_entry()
            .expect("validated native checkpoint publishes");
        let resolved = store
            .resolve(entry["importPlan"]["checkpointId"].as_str().unwrap())
            .unwrap();
        assert_eq!(resolved.plan.context["sourceEncoding"], "convrot_int8");
        assert_eq!(
            entry["importPlan"]["assembly"]["sourceEncoding"],
            "convrot_int8"
        );
        assert_eq!(entry["importQuantFormat"], "convrot_int8");
        assert_eq!(std::fs::read(&source).unwrap(), original);
    }
}

/// A Hugging Face hub install: the downloader verifies the blob, and the snapshot file admission
/// resolves is a link to that blob.
#[cfg(unix)]
#[tokio::test]
async fn a_downloaded_blob_verdict_serves_the_first_admission_check() {
    use sceneworks_core::verified_source_cache::{SourceVerification, VerifiedSourceCache};
    use sha2::{Digest, Sha256};

    let temp = tempdir().expect("tempdir creates");
    let mut settings = test_settings("http://127.0.0.1:1".to_owned(), None);
    settings.data_dir = temp.path().join("data");
    let repo = temp.path().join("hub/models--owner--model");
    let blob = repo.join("blobs/etag");
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(&blob, b"weights").unwrap();
    // A multi-GB download's last write is long past by the time its hash ends; a fixture this
    // small needs its mtime aged to stand outside the stamp's racy window.
    let settle = |path: &Path| {
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - Duration::from_secs(10))
            .unwrap();
    };
    settle(&blob);
    let snapshot = repo.join("snapshots/rev/model.safetensors");
    std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink("../../blobs/etag", &snapshot).unwrap();
    let digest = format!("{:x}", Sha256::digest(b"weights"));
    let api = ApiClient::new(&settings);

    crate::downloads::verify_file_sha256(&api, &settings, "job-1", &blob, &digest, "model.safetensors")
        .await
        .expect("the downloaded blob matches its declared digest");

    // Admission checks the snapshot file's real path against the pinned digest: it reads nothing.
    let cache = VerifiedSourceCache::for_data_dir(&settings.data_dir);
    let real = std::fs::canonicalize(&snapshot).unwrap();
    let pinned = format!("sha256:{digest}");
    assert_eq!(
        cache.verify(&real, &pinned, &|| Ok(())).unwrap(),
        SourceVerification::Reused
    );

    // Modified after the download: hashed again and refused.
    std::fs::write(&blob, b"WEIGHTS").unwrap();
    settle(&blob);
    assert_eq!(
        cache.verify(&real, &pinned, &|| Ok(())).unwrap_err().kind(),
        std::io::ErrorKind::InvalidData
    );
}

/// A settled blob and the path its hub snapshot entry will take. A hard link moves `ctime` on
/// Unix just as it moves the NTFS change time on Windows, so these tests run on every platform,
/// including the Windows lane.
fn snapshot_entry_fixture(temp: &Path) -> (Settings, PathBuf, PathBuf, String) {
    use sha2::{Digest, Sha256};
    let mut settings = test_settings("http://127.0.0.1:1".to_owned(), None);
    settings.data_dir = temp.join("data");
    let repo = temp.join("hub/models--owner--model");
    let blob = repo.join("blobs/etag");
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(&blob, b"weights").unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&blob)
        .unwrap()
        .set_modified(std::time::SystemTime::now() - Duration::from_secs(10))
        .unwrap();
    let entry = repo.join("snapshots/rev/model.safetensors");
    std::fs::create_dir_all(entry.parent().unwrap()).unwrap();
    let digest = format!("{:x}", Sha256::digest(b"weights"));
    (settings, blob, entry, digest)
}

/// Verify the hard-linked `entry` the way the downloader does after linking it.
async fn verify_linked_entry(
    settings: &Settings,
    blob: &Path,
    entry: &Path,
    digest: &str,
) -> crate::error::WorkerResult<()> {
    let api = ApiClient::new(settings);
    let client = reqwest::Client::new();
    let context = crate::downloads::DownloadContext {
        api: &api,
        client: &client,
        settings,
        job_id: "job-1",
        cancel_message: "canceled",
        fresh_download: false,
    };
    let progress = crate::downloads::DownloadProgress::new(
        "model.safetensors",
        0,
        Some(7),
        Duration::from_secs(5),
    );
    crate::downloads::verify_snapshot_entry(
        &context,
        blob,
        entry,
        Some(digest),
        "model.safetensors",
        &progress,
    )
    .await
}

/// A snapshot entry that is its own directory entry for the blob (a Windows hard link, or the
/// copy fallback) is verified again at download time and recorded under the entry's own path, the
/// path admission resolves, so the first admission after the download reads no bytes.
#[tokio::test]
async fn a_hard_linked_snapshot_entry_is_verified_at_download_time() {
    use sceneworks_core::verified_source_cache::{SourceVerification, VerifiedSourceCache};
    let temp = tempdir().expect("tempdir creates");
    let (settings, blob, entry, digest) = snapshot_entry_fixture(temp.path());
    let api = ApiClient::new(&settings);
    crate::downloads::verify_file_sha256(&api, &settings, "job-1", &blob, &digest, "model.safetensors")
        .await
        .expect("the downloaded blob matches its declared digest");
    std::fs::hard_link(&blob, &entry).unwrap();
    verify_linked_entry(&settings, &blob, &entry, &digest)
        .await
        .expect("the linked entry holds the downloaded bytes");
    assert_eq!(
        VerifiedSourceCache::for_data_dir(&settings.data_dir)
            .verify(
                &std::fs::canonicalize(&entry).unwrap(),
                &format!("sha256:{digest}"),
                &|| Ok(())
            )
            .unwrap(),
        SourceVerification::Reused,
        "the first admission after the download reads no bytes"
    );
}

/// A blob rewritten between its verification and its link — same length, modified time restored
/// — fails the download, and the old digest is never recorded against the rewritten bytes.
#[tokio::test]
async fn a_blob_rewritten_before_its_link_fails_the_download() {
    use sceneworks_core::verified_source_cache::VerifiedSourceCache;
    let temp = tempdir().expect("tempdir creates");
    let (settings, blob, entry, digest) = snapshot_entry_fixture(temp.path());
    let api = ApiClient::new(&settings);
    crate::downloads::verify_file_sha256(&api, &settings, "job-1", &blob, &digest, "model.safetensors")
        .await
        .expect("the downloaded blob matches its declared digest");
    let modified = std::fs::metadata(&blob).unwrap().modified().unwrap();
    std::fs::write(&blob, b"WEIGHTS").unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&blob)
        .unwrap()
        .set_modified(modified)
        .unwrap();
    std::fs::hard_link(&blob, &entry).unwrap();
    let error = verify_linked_entry(&settings, &blob, &entry, &digest)
        .await
        .expect_err("substituted bytes fail the download");
    assert!(
        error.to_string().contains("failed its integrity check"),
        "{error}"
    );
    let store = VerifiedSourceCache::for_data_dir(&settings.data_dir);
    let pinned = format!("sha256:{digest}");
    for path in [&blob, &entry] {
        if let Ok(real) = std::fs::canonicalize(path) {
            assert_ne!(
                store.recorded(&real).as_deref(),
                Some(pinned.as_str()),
                "{} is never recorded as the old digest",
                path.display()
            );
        }
    }
}
