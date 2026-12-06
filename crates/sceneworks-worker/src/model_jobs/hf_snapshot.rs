pub(crate) use sceneworks_core::hf_snapshot::{
    huggingface_pinned_snapshot_dir, huggingface_snapshot_dir, is_pinned_hf_revision,
};
pub use sceneworks_core::hf_snapshot::{
    convert_source_state, huggingface_pinned_tier_snapshot_dir, ConvertSourceState,
};

/// Resolve the one immutable file whose Hugging Face repository was renamed upstream.
///
/// HF's cache namespace includes the repository id, so correcting a manifest from a dead alias to
/// its canonical id would otherwise strand already-downloaded multi-GB blobs under the old cache
/// directory. The shared core declaration is deliberately exact (old id, new id, revision, and
/// files): this is a cache-only migration, never a network fallback and never permission to borrow
/// bytes from a different revision. The shared validator returns the confined plain blob path behind
/// a normal HF snapshot symlink. Returning that file path, rather than the snapshot directory, is
/// important on Windows: opening the snapshot reparse point can fail with
/// `ERROR_UNTRUSTED_MOUNT_POINT` even after the link target was independently validated.
///
/// The preferred result is a hard-linked canonical entry with no duplicate storage. If that
/// cache-only materialization cannot be completed safely (for example, the filesystem does not
/// support hardlinks or a pre-existing destination escapes the canonical cache namespace), return
/// the already-validated plain legacy source directly. Never repair or copy the legacy snapshot:
/// this exact single-file seam must not duplicate the ~3.95 GB blob on a no-hardlink filesystem.
fn resolve_renamed_hf_single_file(
    data_dir: &Path,
    repo: &str,
    revision: &str,
    files: &[String],
) -> Option<PathBuf> {
    resolve_renamed_hf_single_file_using(data_dir, repo, revision, files, |source, destination| {
        std::fs::hard_link(source, destination)
    })
}

/// Create or resolve a relative directory below an already-canonical cache root without following
/// a pre-existing component symlink outside that root. Components are handled one at a time so no
/// `create_dir_all` call can write through an unvalidated parent.
fn ensure_confined_subdirectory(canonical_root: &Path, relative: &Path) -> Option<PathBuf> {
    let mut current = canonical_root.to_path_buf();
    for component in relative.components() {
        let std::path::Component::Normal(component) = component else {
            return None;
        };
        let next = current.join(component);
        match std::fs::symlink_metadata(&next) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match std::fs::create_dir(&next) {
                    Ok(()) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(_) => return None,
                }
            }
            Err(_) => return None,
        }
        let canonical_next = std::fs::canonicalize(&next).ok()?;
        if !canonical_next.is_dir() || !canonical_next.starts_with(canonical_root) {
            return None;
        }
        current = canonical_next;
    }
    Some(current)
}

fn resolve_renamed_hf_single_file_using(
    data_dir: &Path,
    repo: &str,
    revision: &str,
    files: &[String],
    hard_link: impl Fn(&Path, &Path) -> std::io::Result<()>,
) -> Option<PathBuf> {
    let rename =
        sceneworks_core::hf_repo_renames::exact_huggingface_repo_rename(repo, revision, files)?;
    let [file] = rename.files else {
        return None;
    };
    let hub_cache_root = huggingface_hub_cache_dir(data_dir);

    // Prefer an already-complete canonical cache, but use the validator-returned plain source path
    // rather than joining through its snapshot entry. This is both the fast path and the Windows
    // reparse-safe path.
    if let Some(source) = confined_renamed_hf_single_file(data_dir, rename.current_repo, rename) {
        return Some(source);
    }

    let legacy_repo_dir = huggingface_repo_cache_path(data_dir, rename.legacy_repo)?;
    let legacy_snapshot = safe_join(&legacy_repo_dir.join("snapshots"), revision).ok()?;
    let (_legacy_snapshot, sources) =
        sceneworks_core::hf_repo_renames::validate_exact_huggingface_repo_rename_snapshot(
            &hub_cache_root,
            &legacy_repo_dir,
            &legacy_snapshot,
            rename,
        )?;
    let [legacy_source] = sources.as_slice() else {
        return None;
    };
    let legacy_source = legacy_source.to_path_buf();

    // Build the canonical destination only after proving both its repository root and snapshot
    // remain inside the configured Hub cache. `safe_join` prevents lexical traversal, while the
    // canonical checks also reject pre-existing directory symlinks that redirect writes outside
    // the cache.
    let current_source = (|| {
        std::fs::create_dir_all(&hub_cache_root).ok()?;
        let canonical_hub_root = std::fs::canonicalize(&hub_cache_root).ok()?;
        let current_repo_dir = huggingface_repo_cache_path(data_dir, repo)?;
        std::fs::create_dir_all(&current_repo_dir).ok()?;
        let canonical_current_root = std::fs::canonicalize(&current_repo_dir).ok()?;
        if !canonical_current_root.starts_with(&canonical_hub_root) {
            return None;
        }
        let current_snapshot = ensure_confined_subdirectory(
            &canonical_current_root,
            &Path::new("snapshots").join(revision),
        )?;

        let relative = Path::new(file);
        let relative_parent = relative.parent()?;
        let canonical_parent = ensure_confined_subdirectory(&current_snapshot, relative_parent)?;
        let destination = canonical_parent.join(relative.file_name()?);
        match std::fs::symlink_metadata(&destination) {
            Ok(_) => {
                // A racing writer or pre-existing entry is accepted only through the same exact
                // confinement validator used by the API. Do not traverse it here.
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match hard_link(&legacy_source, &destination) {
                    Ok(()) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(_) => return None,
                }
            }
            Err(_) => return None,
        }
        confined_renamed_hf_single_file(data_dir, rename.current_repo, rename)
    })();

    if let Some(current_source) = current_source {
        tracing::info!(
            event = "hf_renamed_repo_cache_relinked",
            legacy_repo = rename.legacy_repo,
            repo,
            revision,
            source = %current_source.display(),
            "re-linked a renamed Hugging Face repository file from the existing cache"
        );
        Some(current_source)
    } else {
        tracing::info!(
            event = "hf_renamed_repo_cache_legacy_fallback",
            legacy_repo = rename.legacy_repo,
            repo,
            revision,
            source = %legacy_source.display(),
            "using the validated plain legacy Hugging Face file because canonical cache materialization is unavailable"
        );
        Some(legacy_source)
    }
}

/// Resolve the validator-proven plain file behind one side of an exact repository rename. The
/// returned path is confined to that repository cache and never requires the caller to traverse the
/// snapshot's final symlink/reparse point.
fn confined_renamed_hf_single_file(
    data_dir: &Path,
    repo: &str,
    rename: &sceneworks_core::hf_repo_renames::HuggingFaceRepoRename,
) -> Option<PathBuf> {
    let [_file] = rename.files else {
        return None;
    };
    let repo_root = huggingface_repo_cache_path(data_dir, repo)?;
    let snapshot = safe_join(&repo_root.join("snapshots"), rename.revision).ok()?;
    sceneworks_core::hf_repo_renames::validate_exact_huggingface_repo_rename_snapshot(
        &huggingface_hub_cache_dir(data_dir),
        &repo_root,
        &snapshot,
        rename,
    )
    .and_then(|(_, sources)| match sources.as_slice() {
        [source] => Some(source.to_path_buf()),
        _ => None,
    })
}


/// Stage a superseded legacy tier in the Hugging Face cache layout: every carried file at its
/// exact declared size (sparse, so multi-GB weights cost no disk), either as `../blobs/<id>`
/// symlinks (`symlinked`) or as plain snapshot files. `contents` overrides the leading bytes of
/// named files (padded with spaces to the declared size) so a loader probe can read them.
#[cfg(all(test, unix))]
pub(crate) fn stage_superseded_legacy_tier_for_test(
    data_dir: &Path,
    supersession: &sceneworks_core::hf_revision_supersessions::HuggingFaceRevisionSupersession,
    symlinked: bool,
    contents: &[(&str, &[u8])],
) -> PathBuf {
    let repo_root = huggingface_repo_cache_path(data_dir, supersession.repo).expect("repo cache");
    let snapshot = repo_root
        .join("snapshots")
        .join(supersession.legacy_revision);
    let blobs = repo_root.join("blobs");
    std::fs::create_dir_all(&blobs).expect("blobs dir");
    for (index, file) in supersession.carried.iter().enumerate() {
        let entry = snapshot.join(file.path);
        let parent = entry.parent().expect("entry parent");
        std::fs::create_dir_all(parent).expect("snapshot dirs");
        let blob_name = format!("legacy-blob-{index:02}-{}", file.path.replace('/', "-"));
        let target = if symlinked {
            blobs.join(&blob_name)
        } else {
            entry.clone()
        };
        let mut bytes = contents
            .iter()
            .find(|(path, _)| *path == file.path)
            .map(|(_, bytes)| bytes.to_vec())
            .unwrap_or_default();
        assert!(
            bytes.len() as u64 <= file.size,
            "{} override too large",
            file.path
        );
        if file.size <= 1 << 20 {
            bytes.resize(file.size as usize, b' ');
        }
        std::fs::write(&target, &bytes).expect("write staged blob");
        std::fs::OpenOptions::new()
            .write(true)
            .open(&target)
            .and_then(|handle| handle.set_len(file.size))
            .expect("size staged blob");
        if symlinked {
            let depth = parent
                .strip_prefix(&repo_root)
                .expect("under repo")
                .components()
                .count();
            let mut relative = PathBuf::new();
            for _ in 0..depth {
                relative.push("..");
            }
            std::os::unix::fs::symlink(relative.join("blobs").join(&blob_name), &entry)
                .expect("snapshot symlink");
        }
    }
    snapshot
}

/// Resolve a model's **caller-provisioned components** (epic 13657, sc-13679) — the generic worker
/// seam that turns a provider's [`gen_core::ModelDescriptor::required_components`] advertisement into
/// the resolved local paths a caller stages in [`gen_core::LoadSpec::components`] (via
/// `LoadSpec::with_component`). It is the SceneWorks-side complement of the engine's own load-time
/// [`gen_core::require_component`] gate: the descriptor advertises which component ids a model needs,
/// the manifest declares WHERE each comes from (a `coRequisite` download tagged with an explicit
/// `componentId`), and this resolves each to a local [`gen_core::WeightsSource`].
///
/// Driven PURELY by `descriptor.required_components`: for each declared id it finds the manifest
/// hard `coRequisite` download whose `componentId` matches (never inferred from repo names,
/// sc-13679), then resolves that repo's cached snapshot ENV-CORRECTLY, cache-only. A soft component
/// is request-specific and must use [`resolve_optional_component`] or a stricter dedicated route;
/// it can never satisfy a provider's unconditional `required_components` advertisement. A
/// co-requisite that pins an immutable `revision` (F-029) reads that exact `snapshots/<sha>/` via
/// [`huggingface_pinned_snapshot_dir`]; an unpinned one falls back to the `refs/main`-preferring
/// [`huggingface_snapshot_dir`] — the same seams the PiD-gemma / Wan-Lightning co-requisites use, so
/// a custom `HF_HOME`/hub is honored and nothing is fetched here.
///
/// All-or-nothing: a declared component whose co-requisite is not installed (snapshot absent, or the
/// named file missing) returns a caller-actionable [`WorkerError::InvalidPayload`] naming the
/// component id + repo, so the JOB fails BEFORE the engine load — never a mid-render hub fetch. An
/// empty `required_components` (every image/video model and every single-file audio model except
/// chatterbox today) returns an empty map with no filesystem access, so every existing lane is a
/// no-op. A single-file co-requisite (`files: ["x.safetensors"]`, e.g. chatterbox
/// `perth`/`voice_embedding`) resolves to `WeightsSource::File(<snapshot>/x.safetensors)`; a
/// multi-file / whole-repo co-requisite resolves to `WeightsSource::Dir(<snapshot>)`.
pub(crate) fn resolve_co_requisites(
    descriptor: &gen_core::ModelDescriptor,
    manifest_entry: &Value,
    settings: &Settings,
) -> WorkerResult<BTreeMap<String, gen_core::WeightsSource>> {
    resolve_co_requisites_for_tier(descriptor, manifest_entry, settings, None)
}

/// [`resolve_co_requisites`], for a model whose co-requisites are themselves **per-tier** (sc-14980).
///
/// Mage-Flow hosts its shared Qwen3-VL text encoder and Mage-VAE once, as `q4/`+`q8/`+`bf16/`
/// subtrees of one components mirror, so a component id maps to THREE `coRequisite` rows that differ
/// only by `variant`. `tier` selects among them, and each row's `subdir` addresses the component dir
/// inside the shared snapshot (`resolve_co_requisites` otherwise resolves whole-snapshot dirs, which
/// cannot express "the `q4/text_encoder/` subtree").
///
/// Behavior is unchanged wherever a component id maps to exactly ONE row — every audio co-requisite
/// today — so this is additive. When a component id maps to several rows, a `tier` is REQUIRED: a
/// first-wins pick would silently serve a bf16 text encoder to a q4 request, which is precisely the
/// class of silent tier mismatch physical per-tier artifacts exist to eliminate.
pub(crate) fn resolve_co_requisites_for_tier(
    descriptor: &gen_core::ModelDescriptor,
    manifest_entry: &Value,
    settings: &Settings,
    tier: Option<&str>,
) -> WorkerResult<BTreeMap<String, gen_core::WeightsSource>> {
    resolve_co_requisites_for_tier_with_prebound(
        descriptor,
        manifest_entry,
        settings,
        tier,
        &BTreeMap::new(),
    )
}

/// Same as [`resolve_co_requisites_for_tier`], skipping any component the
/// portable guard already verified and staged into `prebound` (SW-7030, review
/// 4533885136): those bytes are already proven and leased on disk, so a
/// disconnected or changed HF cache must not abort resolution before the bound
/// path is used.
pub(crate) fn resolve_co_requisites_for_tier_with_prebound(
    descriptor: &gen_core::ModelDescriptor,
    manifest_entry: &Value,
    settings: &Settings,
    tier: Option<&str>,
    prebound: &BTreeMap<String, gen_core::WeightsSource>,
) -> WorkerResult<BTreeMap<String, gen_core::WeightsSource>> {
    let mut components = prebound.clone();
    if descriptor.required_components.is_empty() {
        return Ok(components);
    }
    let model_id = descriptor.id;
    let downloads: &[Value] = manifest_entry
        .get("downloads")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    for &component_id in descriptor.required_components {
        if components.contains_key(component_id) {
            continue;
        }
        // The `coRequisite` download(s) that PROVISION this component id — matched on the explicit
        // `componentId` field the manifest sets (never inferred from repo names, sc-13679).
        let candidates: Vec<&Value> = downloads
            .iter()
            .filter(|download| {
                download.get("coRequisite").and_then(Value::as_bool) == Some(true)
                    && download.get("componentId").and_then(Value::as_str) == Some(component_id)
                    && download.get("required").and_then(Value::as_str) != Some("soft")
            })
            .collect();
        let download = match candidates.as_slice() {
            [] => {
                if downloads.iter().any(|download| {
                    download.get("coRequisite").and_then(Value::as_bool) == Some(true)
                        && download.get("componentId").and_then(Value::as_str) == Some(component_id)
                        && download.get("required").and_then(Value::as_str) == Some("soft")
                }) {
                    return Err(WorkerError::InvalidPayload(format!(
                        "{model_id} requires the model component '{component_id}', but its catalog \
                         row is `required: soft` — optional components cannot satisfy \
                         descriptor.required_components and must be resolved only by the \
                         request-specific route"
                    )));
                }
                return Err(WorkerError::InvalidPayload(format!(
                "{model_id} requires the model component '{component_id}', but its catalog entry \
                     declares no `coRequisite` download tagged `componentId: \"{component_id}\"` — \
                     the model manifest entry is misconfigured"
            )));
            }
            [only] => *only,
            many => {
                let tier = tier.ok_or_else(|| {
                    WorkerError::InvalidPayload(format!(
                        "{model_id}: the '{component_id}' component declares {} per-tier \
                         `coRequisite` rows but no tier was resolved for this request — refusing to \
                         guess, because picking the wrong one would silently serve another tier's \
                         weights",
                        many.len()
                    ))
                })?;
                many.iter()
                    .copied()
                    .find(|download| {
                        download
                            .get("variant")
                            .and_then(Value::as_str)
                            .is_some_and(|variant| variant.eq_ignore_ascii_case(tier))
                    })
                    .ok_or_else(|| {
                        WorkerError::InvalidPayload(format!(
                            "{model_id}: the '{component_id}' component declares no `coRequisite` row \
                             for the resolved {tier} tier — install {model_id}'s {tier} tier, or the \
                             model manifest entry is misconfigured"
                        ))
                    })?
            }
        };
        let repo = download
            .get("repo")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                WorkerError::InvalidPayload(format!(
                    "{model_id}: the '{component_id}' co-requisite download declares no `repo`"
                ))
            })?;
        let files: Vec<String> = download
            .get("files")
            .and_then(Value::as_array)
            .map(|files| {
                files
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        // Resolve the co-requisite's cache location cache-only. A co-requisite pins an immutable `revision`
        // (F-029, required by sc-13659) — read THAT exact `snapshots/<sha>/` (like the inference-side
        // `hf_get_pinned`), never `refs/main`, so a companion weight pinned to a non-main commit in a
        // SHARED repo (chatterbox's `ve.safetensors` @ 5bb1f6ee, alongside the primary `refs/main`
        // snapshot) resolves correctly. An unpinned co-requisite falls back to the `refs/main`-preferring
        // resolver.
        enum ComponentCacheLocation {
            ExactRenamedFile(PathBuf),
            Snapshot(PathBuf),
        }
        let location = match download.get("revision").and_then(Value::as_str) {
            Some(revision)
                if sceneworks_core::hf_repo_renames::exact_huggingface_repo_rename(
                    repo, revision, &files,
                )
                .is_some() =>
            {
                resolve_renamed_hf_single_file(&settings.data_dir, repo, revision, &files)
                    .map(ComponentCacheLocation::ExactRenamedFile)
            }
            Some(revision) => huggingface_pinned_snapshot_dir(&settings.data_dir, repo, revision)
                .map(ComponentCacheLocation::Snapshot),
            None => huggingface_snapshot_dir(&settings.data_dir, repo)
                .map(ComponentCacheLocation::Snapshot),
        }
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "{model_id}: the '{component_id}' component ({repo}) is not installed — install \
                 {model_id} from the Model Manager (installing it pulls this co-requisite), or \
                 predownload {repo} for an offline install"
            ))
        })?;
        let source = match location {
            // The exact rename validator already proved this plain path is the one declared file,
            // readable and confined to the current or legacy repository cache. Do not join back
            // through the snapshot symlink: Windows may reject that reparse point at open time.
            ComponentCacheLocation::ExactRenamedFile(path) => gen_core::WeightsSource::File(path),
            ComponentCacheLocation::Snapshot(snapshot) => match files.as_slice() {
                // A single LITERAL filename resolves to that file (chatterbox's `ve.safetensors`). A
                // single GLOB does not: it names a set, so it must take the directory arm below like any
                // other multi-entry predicate (sc-14980 — Mage's `["q4/text_encoder/*"]`). Without this
                // guard the pattern is `safe_join`ed verbatim, `is_file()` is false for a path with a
                // literal `*` in it, and a correctly-installed component reports as missing.
                [file] if !file.contains(['*', '?', '[']) => {
                    // `file` comes from the payload `modelManifestEntry`; confine it under the snapshot so
                    // a `..`/absolute entry can't stage an arbitrary host file as this component's weights
                    // (on Windows `join` with an absolute path replaces the base entirely) (sc-13583).
                    let path = safe_join(&snapshot, file)?;
                    if !path.is_file() {
                        return Err(WorkerError::InvalidPayload(format!(
                        "{model_id}: the '{component_id}' component file {repo}/{file} is missing \
                         from the cached snapshot — reinstall {model_id} to repair it"
                    )));
                    }
                    gen_core::WeightsSource::File(path)
                }
                [] => gen_core::WeightsSource::Dir(component_dir(&snapshot, download, model_id)?),
                _ => {
                    // Multi-file components are staged as directories because providers join their own
                    // internal paths, but the pre-load all-or-nothing contract still requires every
                    // manifest-declared file or pattern to be present. The declared patterns are
                    // SNAPSHOT-relative (they are what the downloader fetched), while `subdir` narrows
                    // what the provider is handed — so check against the snapshot, stage the subdir.
                    for file in &files {
                        if !snapshot_contains_declared_file(&snapshot, file)? {
                            return Err(WorkerError::InvalidPayload(format!(
                            "{model_id}: the '{component_id}' component file {repo}/{file} is missing \
                             from the cached snapshot — reinstall {model_id} to repair it"
                        )));
                        }
                    }
                    gen_core::WeightsSource::Dir(component_dir(&snapshot, download, model_id)?)
                }
            },
        };
        components.insert(component_id.to_owned(), source);
    }
    Ok(components)
}

/// The directory a co-requisite download stages: the cached snapshot, narrowed by an optional
/// `subdir` (sc-14980).
///
/// A shared components mirror hosts several components AND several tiers in one repo
/// (`<tier>/text_encoder/`, `<tier>/vae/`), so "the snapshot" is not the thing a provider should be
/// handed. `subdir` names the exact component dir. It arrives from the payload `modelManifestEntry`
/// — unvalidated over the LAN jobs API — so it is confined under the snapshot with [`safe_join`] for
/// the same reason `files` and `revision` are (sc-13583 / sc-13842): a `..`/absolute entry would
/// otherwise stage an arbitrary host directory as this component's weights.
fn component_dir(snapshot: &Path, download: &Value, model_id: &str) -> WorkerResult<PathBuf> {
    let Some(subdir) = crate::payload::trimmed_string(download.get("subdir")) else {
        return Ok(snapshot.to_path_buf());
    };
    let dir = safe_join(snapshot, subdir)?;
    if !dir.is_dir() {
        return Err(WorkerError::InvalidPayload(format!(
            "{model_id}: the co-requisite subdirectory `{subdir}` is missing from the cached \
             snapshot — reinstall {model_id} to repair it"
        )));
    }
    Ok(dir)
}

fn snapshot_contains_declared_file(snapshot: &Path, declared: &str) -> WorkerResult<bool> {
    if !declared.contains(['*', '?', '[']) {
        return Ok(safe_join(snapshot, declared)?.is_file());
    }
    let relative = Path::new(declared);
    if relative.is_absolute()
        || relative.components().any(|component| {
            matches!(
                component,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        return Err(WorkerError::InvalidPayload(format!(
            "model component file pattern `{declared}` must stay within its cached snapshot"
        )));
    }
    let pattern = glob::Pattern::new(declared).map_err(|error| {
        WorkerError::InvalidPayload(format!(
            "invalid model component file pattern `{declared}`: {error}"
        ))
    })?;
    Ok(snapshot_tree_contains(snapshot, &|path| {
        path.strip_prefix(snapshot)
            .is_ok_and(|relative| pattern.matches_path(relative))
    }))
}

fn snapshot_tree_contains(dir: &Path, predicate: &impl Fn(&Path) -> bool) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        match entry.file_type() {
            Ok(file_type) if file_type.is_dir() => {
                if snapshot_tree_contains(&path, predicate) {
                    return true;
                }
            }
            Ok(_) if predicate(&path) => return true,
            Ok(_) | Err(_) => {}
        }
    }
    false
}

/// Resolve an OPTIONAL, on-demand model component the caller stages only for specific requests — the
/// counterpart to [`resolve_co_requisites`] for a component deliberately kept OUT of the descriptor's
/// `required_components` so the generic seam never stages it. The motivating case is acestep's
/// `sft_cover` Cover snapshot (sc-13821): a ~8.76 GB checkpoint read only for a Cover restyle, Cover-only
/// and lazy, mirroring LTX's `uncensored_enhancer` / sensenova's `distill_lora`.
///
/// Returns `Some(source)` when the manifest declares a `coRequisite` download tagged
/// `componentId: <component_id>` AND its pinned snapshot is installed on disk; `None` when the manifest
/// declares no such component (an older inference pin, or a different model) OR its snapshot is not
/// installed. `None` is a deliberate no-op: an optional component is never install-gating (a `soft`
/// co-requisite leaves text2music + the region edit modes usable), and the engine surfaces its own
/// actionable "component not staged" error on the one request that actually needs the component — so
/// the worker does not pre-empt that with a hard error here (which on the pre-adoption inference pin,
/// whose Cover path still self-fetches, would be a regression). Snapshot resolution mirrors
/// [`resolve_co_requisites`]: a pinned `revision` reads the exact `snapshots/<sha>/` (never `refs/main`).
pub(crate) fn resolve_optional_component(
    manifest_entry: &Value,
    component_id: &str,
    settings: &Settings,
) -> Option<gen_core::WeightsSource> {
    let downloads = manifest_entry.get("downloads").and_then(Value::as_array)?;
    let download = downloads.iter().find(|download| {
        download.get("coRequisite").and_then(Value::as_bool) == Some(true)
            && download.get("componentId").and_then(Value::as_str) == Some(component_id)
    })?;
    let repo = download.get("repo").and_then(Value::as_str)?;
    let snapshot = match download.get("revision").and_then(Value::as_str) {
        Some(revision) => huggingface_pinned_snapshot_dir(&settings.data_dir, repo, revision),
        None => huggingface_snapshot_dir(&settings.data_dir, repo),
    }?;
    let files: Vec<&str> = download
        .get("files")
        .and_then(Value::as_array)
        .map(|files| files.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    // A single concrete file resolves to that file; a multi-file / glob component (sft_cover's
    // `transformer/*` + the two FSQ dirs) resolves to the snapshot ROOT — the provider joins its own
    // internal subpaths (candle-audio-acestep reads `transformer/`, `audio_tokenizer/`,
    // `audio_token_detokenizer/` under the staged dir).
    match files.as_slice() {
        [file] if !file.contains('*') => {
            // Confine the payload-supplied file under the snapshot (sc-13583) — the optional-component
            // twin of the `resolve_co_requisites` guard above; a `..`/absolute entry yields `None`
            // (component simply not staged), never an out-of-snapshot host file.
            let path = safe_join(&snapshot, file).ok()?;
            match sceneworks_core::managed_file::ManagedFileIdentity::from_download(download) {
                // Proves the bytes each load; an unchanged file is read once per host.
                Ok(Some(identity))
                    if identity
                        .verify(
                            &sceneworks_core::verified_source_cache::VerifiedSourceCache::for_data_dir(
                                &settings.data_dir,
                            ),
                            &path,
                        )
                        .is_err() =>
                {
                    return None
                }
                Err(_) => return None,
                _ => {}
            }
            path.is_file()
                .then_some(gen_core::WeightsSource::File(path))
        }
        _ => Some(gen_core::WeightsSource::Dir(snapshot)),
    }
}

/// Resolve the exact snapshot/tier recorded by a completed model-download receipt.
///
/// A manifest may rename files after an install.  In that case the catalog deliberately keeps the
/// install usable (sc-13076), and generation must use the receipt's *entire* resolved file set rather
/// than combining files from the receipt with current-manifest names.  A receipt is accepted only
/// when every recorded file exists in one snapshot directory; a torn set returns `None` atomically.
/// `model_id` narrows primary-model receipts, while the repo-wide fallback also covers co-requisite
/// downloads whose marker directory is not known to the loader.
pub(crate) type ResolvedArtifactIdentity = sceneworks_core::model_artifacts::ArtifactIdentity;
pub(crate) type ResolvedArtifactProvenance = sceneworks_core::model_artifacts::ArtifactProvenance;
pub(crate) use sceneworks_core::produced_artifacts::ResolvedWeights;
