use super::*;

use sceneworks_core::file_lock::FileLock;

const MANIFEST_CACHE_LIMIT: usize = 16;
/// Max time to block on the cross-process manifest lock before erroring. Mirrors the
/// worker's `MANIFEST_LOCK_TIMEOUT` (sc-8843): the API and the utility-worker pool
/// (separate processes) write the SAME `user.*.jsonc` files, so both take the same
/// `<manifest>.lock` sibling to serialize cross-writer read→merge→rename.
const MANIFEST_LOCK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
const MANIFEST_LOCK_POLL: std::time::Duration = std::time::Duration::from_millis(25);

/// RAII holder for the cross-process advisory exclusive lock on a `<manifest>.lock`
/// sibling. Released with an explicit `LOCK_UN`, not by `close(2)` alone, which leaves the
/// lock held while any forked child still references the same open file description
/// (sc-22738). Acquired on a blocking thread since flock is synchronous (see
/// [`acquire_manifest_file_lock`]).
pub(crate) struct ManifestFileLock {
    _lock: FileLock,
}

fn manifest_lock_path(manifest_path: &FsPath) -> PathBuf {
    let mut name = manifest_path
        .file_name()
        .map(std::ffi::OsString::from)
        .unwrap_or_default();
    name.push(".lock");
    manifest_path.with_file_name(name)
}

/// Acquire the cross-process manifest lock, off the async runtime (flock blocks).
pub(crate) async fn acquire_manifest_file_lock(
    path: &FsPath,
) -> Result<ManifestFileLock, ApiError> {
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent).await.map_err(|error| {
            ApiError::internal(format!(
                "Failed to create manifest directory {}: {error}",
                parent.display()
            ))
        })?;
    }
    let lock_path = manifest_lock_path(path);
    tokio::task::spawn_blocking(move || {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|error| {
                ApiError::internal(format!(
                    "Failed to open manifest lock {}: {error}",
                    lock_path.display()
                ))
            })?;
        let deadline = std::time::Instant::now() + MANIFEST_LOCK_TIMEOUT;
        // fs2 signals lock contention with a platform-specific error: `EWOULDBLOCK`
        // (`ErrorKind::WouldBlock`) on Unix, but `ERROR_LOCK_VIOLATION` (raw OS 33,
        // `ErrorKind::Uncategorized`) on Windows. Matching on `ErrorKind` misses the
        // Windows case and would mis-propagate a real, retryable contention as a hard
        // error (sc-8843). Compare by RAW OS CODE against fs2's own contention error,
        // which is correct on every platform.
        let contended = fs2::lock_contended_error().raw_os_error();
        loop {
            match FileLock::try_exclusive_retryable(file) {
                Ok(lock) => return Ok(ManifestFileLock { _lock: lock }),
                Err((handle, error)) if error.raw_os_error() == contended => {
                    file = handle;
                    if std::time::Instant::now() >= deadline {
                        return Err(ApiError::internal(format!(
                            "Timed out after {MANIFEST_LOCK_TIMEOUT:?} waiting for manifest lock {}",
                            lock_path.display()
                        )));
                    }
                    std::thread::sleep(MANIFEST_LOCK_POLL);
                }
                Err((_handle, error)) => {
                    return Err(ApiError::internal(format!(
                        "Failed to acquire manifest lock {}: {error}",
                        lock_path.display()
                    )))
                }
            }
        }
    })
    .await
    .map_err(|error| ApiError::internal(format!("Manifest lock task failed: {error}")))?
}
pub(crate) const API_MANAGED_MANIFEST_HEADER: &str = "// This file is rewritten by the SceneWorks API. Inline JSONC comments are not preserved across writes.";

#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub(crate) struct ManifestCacheKey {
    path: PathBuf,
    field: String,
    modified_ns: u128,
    size: u64,
}

#[derive(Debug, Default)]
pub(crate) struct ManifestCache {
    entries: HashMap<ManifestCacheKey, Arc<Vec<Value>>>,
    order: VecDeque<ManifestCacheKey>,
}

impl ManifestCache {
    fn get(&mut self, key: &ManifestCacheKey) -> Option<Arc<Vec<Value>>> {
        let entries = self.entries.get(key)?.clone();
        self.touch(key);
        Some(entries)
    }

    fn insert(&mut self, key: ManifestCacheKey, value: Arc<Vec<Value>>) {
        self.order.retain(|existing| existing != &key);
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
        while self.order.len() > MANIFEST_CACHE_LIMIT {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
    }

    fn touch(&mut self, key: &ManifestCacheKey) {
        self.order.retain(|existing| existing != key);
        self.order.push_back(key.clone());
    }
}

pub(crate) async fn mutate_manifest_entries<F, R>(
    state: &AppState,
    path: &FsPath,
    field: &str,
    operation: F,
) -> Result<R, ApiError>
where
    F: FnOnce(Vec<Value>) -> Result<(Vec<Value>, R), ApiError>,
{
    let lock = manifest_write_lock(state, path);
    let _guard = lock.lock().await;
    // Cross-process lock (sc-8843): the utility-worker pool writes the same
    // `user.*.jsonc` files from separate processes, so the in-process mutex above is
    // not enough — hold the shared `<manifest>.lock` across the whole read→merge→save.
    let _file_lock = acquire_manifest_file_lock(path).await?;
    let entries = load_manifest_entries(state, path, field).await?;
    let (entries, result) = operation(entries)?;
    save_manifest_entries(path, field, entries).await?;
    // A model-manifest mutation changes both catalog membership and the inputs
    // to install-state resolution. Invalidate only after the atomic write
    // succeeds so failed CRUD leaves the last known-good snapshot reusable.
    if field == "models" {
        state.model_catalog_cache.invalidate();
    }
    Ok(result)
}

pub(crate) async fn remove_catalog_manifest_entry(
    state: &AppState,
    path: &FsPath,
    field: &str,
    id: &str,
) -> Result<Option<Value>, ApiError> {
    mutate_manifest_entries(state, path, field, |entries| {
        let mut removed = None;
        let entries = entries
            .into_iter()
            .filter(|entry| {
                if entry.get("id").and_then(Value::as_str) == Some(id) {
                    removed = Some(entry.clone());
                    false
                } else {
                    true
                }
            })
            .collect::<Vec<_>>();
        Ok((entries, removed))
    })
    .await
}

pub(crate) fn manifest_write_lock(state: &AppState, path: &FsPath) -> Arc<AsyncMutex<()>> {
    let mut locks = state.manifest_write_locks.lock();
    locks
        .entry(path.to_path_buf())
        .or_insert_with(|| Arc::new(AsyncMutex::new(())))
        .clone()
}

pub(crate) async fn save_manifest_entries(
    path: &FsPath,
    field: &str,
    entries: Vec<Value>,
) -> Result<(), ApiError> {
    let Some(parent) = path.parent() else {
        return Err(ApiError::internal("Manifest path has no parent directory"));
    };
    tokio::fs::create_dir_all(parent).await.map_err(|error| {
        ApiError::internal(format!(
            "Failed to create manifest directory {}: {error}",
            parent.display()
        ))
    })?;
    let mut manifest = load_manifest_root(path).await?;
    if field == "models" {
        sceneworks_core::model_manifest_version::normalize_user_model_manifest_object(
            &mut manifest,
        )
        .map_err(ApiError::bad_request)?;
        manifest.insert(
            "$schema".to_owned(),
            Value::String(
                sceneworks_core::model_manifest_version::MODEL_MANIFEST_SCHEMA_URL.to_owned(),
            ),
        );
    } else {
        manifest.entry("$schema".to_owned()).or_insert_with(|| {
            Value::String("https://sceneworks.local/schemas/recipe-preset.schema.json".to_owned())
        });
        manifest
            .entry("schemaVersion".to_owned())
            .or_insert_with(|| json!(1));
    }
    manifest.insert(field.to_owned(), Value::Array(entries));
    let payload = serde_json::to_string_pretty(&Value::Object(manifest))
        .map_err(|error| ApiError::internal(format!("Failed to encode manifest: {error}")))?;
    write_manifest_atomic(path, &format!("{API_MANAGED_MANIFEST_HEADER}\n{payload}\n")).await
}

pub(crate) async fn load_manifest_root(path: &FsPath) -> Result<JsonObject, ApiError> {
    let payload = match tokio::fs::read_to_string(path).await {
        Ok(payload) => payload,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(JsonObject::new()),
        Err(error) => {
            return Err(ApiError::internal(format!(
                "Failed to load manifest {}: {error}",
                path.display()
            )))
        }
    };
    serde_json::from_str::<Value>(&strip_jsonc_comments(&payload))
        .map_err(|error| {
            ApiError::internal(format!(
                "Failed to parse manifest {}: {error}",
                path.display()
            ))
        })?
        .as_object()
        .cloned()
        .ok_or_else(|| {
            ApiError::internal(format!("Manifest {} must be a JSON object", path.display()))
        })
}

pub(crate) async fn write_manifest_atomic(path: &FsPath, payload: &str) -> Result<(), ApiError> {
    let path = path.to_path_buf();
    let payload = payload.as_bytes().to_vec();
    tokio::task::spawn_blocking(move || sceneworks_core::fsutil::write_atomic(&path, &payload))
        .await
        .map_err(|error| ApiError::internal(format!("Manifest write task failed: {error}")))?
        .map_err(|error| ApiError::internal(format!("Failed to replace manifest: {error}")))
}

pub(crate) async fn load_manifest_entries(
    state: &AppState,
    path: &FsPath,
    field: &str,
) -> Result<Vec<Value>, ApiError> {
    // Callers that normalize, merge or mutate a catalog need their own entries.
    // Copy outside the cache lock; read-only callers can use the snapshot directly.
    Ok(Arc::unwrap_or_clone(
        load_manifest_snapshot(state, path, field).await?,
    ))
}

pub(crate) async fn load_manifest_snapshot(
    state: &AppState,
    path: &FsPath,
    field: &str,
) -> Result<Arc<Vec<Value>>, ApiError> {
    let metadata = match tokio::fs::metadata(path).await {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Arc::new(Vec::new()))
        }
        Err(error) => {
            return Err(ApiError::internal(format!(
                "Failed to stat manifest {}: {error}",
                path.display()
            )))
        }
    };
    let cache_key = ManifestCacheKey {
        path: path.to_path_buf(),
        field: field.to_owned(),
        modified_ns: metadata_modified_ns(&metadata),
        size: metadata.len(),
    };
    if let Some(entries) = state.manifest_cache.lock().get(&cache_key) {
        return Ok(entries);
    }

    let payload = tokio::fs::read_to_string(path).await.map_err(|error| {
        ApiError::internal(format!(
            "Failed to load manifest {}: {error}",
            path.display()
        ))
    })?;
    let entries = Arc::new(parse_manifest_entries(path, &payload, field)?);
    state
        .manifest_cache
        .lock()
        .insert(cache_key, entries.clone());
    Ok(entries)
}

/// A manifest's raw text, or `None` when the file does not exist (which
/// [`load_manifest_entries`] reads as no entries).
pub(crate) async fn read_manifest_payload(path: &FsPath) -> Result<Option<String>, ApiError> {
    match tokio::fs::read_to_string(path).await {
        Ok(payload) => Ok(Some(payload)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(ApiError::internal(format!(
            "Failed to load manifest {}: {error}",
            path.display()
        ))),
    }
}

/// The entries under `field` of a manifest's raw text, exactly as [`load_manifest_entries`] reads
/// them (model manifests are version-normalized first).
pub(crate) fn parse_manifest_entries(
    path: &FsPath,
    payload: &str,
    field: &str,
) -> Result<Vec<Value>, ApiError> {
    let mut manifest: Value =
        serde_json::from_str(&strip_jsonc_comments(payload)).map_err(|error| {
            ApiError::internal(format!(
                "Failed to parse manifest {}: {error}",
                path.display()
            ))
        })?;
    if field == "models" {
        sceneworks_core::model_manifest_version::normalize_user_model_manifest(&mut manifest)
            .map_err(ApiError::bad_request)?;
    }
    Ok(manifest
        .get(field)
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default())
}

pub(crate) fn metadata_modified_ns(metadata: &std::fs::Metadata) -> u128 {
    metadata
        .modified()
        .ok()
        .and_then(|modified| modified.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos())
        .unwrap_or(0)
}

pub(crate) fn merge_entries_by_id(builtin: Vec<Value>, user: Vec<Value>) -> Vec<Value> {
    let mut entries = Vec::<Value>::new();
    let mut indexes = HashMap::<String, usize>::new();
    for entry in builtin {
        if let Some(id) = entry.get("id").and_then(Value::as_str) {
            // Preserve the existing first-match override behavior for a malformed
            // manifest containing duplicate built-in ids.
            indexes.entry(id.to_owned()).or_insert(entries.len());
            entries.push(entry);
        }
    }
    for entry in user {
        let Some(id) = entry.get("id").and_then(Value::as_str) else {
            continue;
        };
        if let Some(index) = indexes.get(id).copied() {
            merge_object(&mut entries[index], entry);
        } else {
            indexes.insert(id.to_owned(), entries.len());
            entries.push(entry);
        }
    }
    entries
}

pub(crate) fn merge_object(base: &mut Value, override_value: Value) {
    if let (Some(base_object), Some(override_object)) =
        (base.as_object_mut(), override_value.as_object())
    {
        for (key, value) in override_object {
            base_object.insert(key.clone(), value.clone());
        }
    } else {
        *base = override_value;
    }
}

// Shared JSONC comment stripper, moved to sceneworks-core (sc-4279 / F-MLXW-15).
// Re-exported `pub(crate)` so the crate-root `use manifest::*` keeps it available
// to the rest of the api (and tests) under the same path as before.
pub(crate) use sceneworks_core::jsonc::strip_jsonc_comments;

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn manifest_cache_hits_share_entries_and_refresh_lru() {
        let mut cache = ManifestCache::default();
        let key = |index: usize| ManifestCacheKey {
            path: PathBuf::from(format!("manifest-{index}.jsonc")),
            field: "loras".to_owned(),
            modified_ns: 0,
            size: 0,
        };
        let entries = Arc::new(vec![json!({"id": "first"})]);
        cache.insert(key(0), entries.clone());
        for index in 1..MANIFEST_CACHE_LIMIT {
            cache.insert(key(index), Arc::new(Vec::new()));
        }
        assert!(Arc::ptr_eq(&entries, &cache.get(&key(0)).unwrap()));
        cache.insert(key(MANIFEST_CACHE_LIMIT), Arc::new(Vec::new()));
        assert!(cache.get(&key(1)).is_none());
        assert!(Arc::ptr_eq(&entries, &cache.get(&key(0)).unwrap()));
    }

    #[tokio::test]
    async fn manifest_snapshot_is_shared_and_owned_changes_are_isolated() {
        let temp = tempfile::tempdir().unwrap();
        let (_, state) =
            create_app_with_state(crate::tests::support::test_settings(&temp)).unwrap();
        let path = temp.path().join("manifest.jsonc");
        tokio::fs::write(&path, r#"{"loras":[{"id":"one"}]}"#)
            .await
            .unwrap();
        let first = load_manifest_snapshot(&state, &path, "loras")
            .await
            .unwrap();
        let hit = load_manifest_snapshot(&state, &path, "loras")
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&first, &hit));
        let mut owned = load_manifest_entries(&state, &path, "loras").await.unwrap();
        owned[0]["id"] = json!("changed");
        assert_eq!(first[0]["id"], "one");

        tokio::fs::write(&path, r#"{"loras":[{"id":"new-and-longer"}]}"#)
            .await
            .unwrap();
        let fresh = load_manifest_snapshot(&state, &path, "loras")
            .await
            .unwrap();
        assert!(!Arc::ptr_eq(&first, &fresh));
        assert_eq!(fresh[0]["id"], "new-and-longer");
        assert_eq!(first[0]["id"], "one");
    }
}

#[cfg(test)]
mod version_tests {
    use super::*;

    #[tokio::test]
    async fn model_writer_upgrades_v1_jsonc_and_preserves_user_rows() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("user.models.jsonc");
        tokio::fs::write(
            &path,
            r#"// old user file
{ "schemaVersion": 1, "models": [{"id":"imported","hidden":true}], "extension":{"keep":1} }"#,
        )
        .await
        .unwrap();
        save_manifest_entries(
            &path,
            "models",
            vec![json!({"id":"imported","hidden":true})],
        )
        .await
        .unwrap();
        let root = load_manifest_root(&path).await.unwrap();
        assert_eq!(root["schemaVersion"], json!(2));
        assert_eq!(root["models"], json!([{"id":"imported","hidden":true}]));
        assert_eq!(root["extension"], json!({"keep":1}));
        assert_eq!(
            root["$schema"],
            json!(sceneworks_core::model_manifest_version::MODEL_MANIFEST_SCHEMA_URL)
        );
    }

    #[tokio::test]
    async fn model_writer_refuses_future_version_without_replacing_file() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("user.models.jsonc");
        let before = r#"{"schemaVersion":3,"models":[{"id":"future"}]}"#;
        tokio::fs::write(&path, before).await.unwrap();
        assert!(save_manifest_entries(&path, "models", Vec::new())
            .await
            .is_err());
        assert_eq!(tokio::fs::read_to_string(&path).await.unwrap(), before);
    }
}

#[cfg(test)]
mod file_lock_tests {
    use super::*;
    use fs2::FileExt as _;

    /// sc-22738: a released manifest lock must be free IMMEDIATELY, even while a descriptor this
    /// process handed to a child still references the same open file description. `flock(2)` locks
    /// live on the open file description, and `fork(2)` gives the child a reference to it, so a
    /// close-only release only takes effect once every such reference is gone — and this process
    /// forks constantly (media conversion spawns `sips`/`ffmpeg`, the worker binaries). The
    /// assertion uses the non-blocking primitive so a regression is an assertion rather than a
    /// 30-second spin-wait.
    #[tokio::test]
    async fn a_released_manifest_lock_is_free_even_while_an_inherited_descriptor_survives() {
        let directory = tempfile::tempdir().expect("temp directory");
        let manifest = directory.path().join("user.loras.jsonc");

        let held = acquire_manifest_file_lock(&manifest)
            .await
            .expect("manifest lock acquires");
        let inherited = held
            ._lock
            .inherited_descriptor()
            .expect("descriptor duplicates");
        drop(held);

        let probe = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(manifest_lock_path(&manifest))
            .expect("probe opens lock file");
        assert!(
            probe.try_lock_exclusive().is_ok(),
            "a manifest lock released by its owner must not stay held by an inherited descriptor"
        );
        drop(inherited);
    }
}
