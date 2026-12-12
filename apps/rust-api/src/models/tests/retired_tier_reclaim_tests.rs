//! SW-7285: a RETIRED repository's tier (Wan 2.2's MLX-affine `-candle` re-hosts, superseded by
//! their GGML `-candle-ggml` successors) is reclaimed at its exact declared revision only — after
//! the superseding tier is installed (download completion), or with the model / tier the user
//! deletes — and never while a catalog row still names the legacy repository.

use super::*;
use crate::tests::support::isolate_hf_cache;

const LEGACY: &str = "SceneWorks/wan2.2-t2v-a14b-candle";
const LEGACY_REV: &str = "da1909b66b360e1ea8cdeb3e39e40dca172cfa32";
const CURRENT: &str = "SceneWorks/wan2.2-t2v-a14b-candle-ggml";
const CURRENT_REV: &str = "4593ce24df61a6232754725187f2a4087ba3e43d";

fn cache_root(data_dir: &FsPath) -> sceneworks_core::hf_home::test_support::CacheRootGuard {
    let hub = data_dir.join("cache/huggingface/hub");
    let guard = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        data_dir.to_path_buf(),
        hub.clone(),
    );
    assert_eq!(huggingface_hub_cache_dir(data_dir), hub);
    guard
}

/// Plain files (the Windows / managed layout), so the fixture runs on every host.
fn seed(data_dir: &FsPath, repo: &str, revision: &str, rel: &str, size: usize) -> PathBuf {
    let path = huggingface_repo_cache_path(data_dir, repo)
        .unwrap()
        .join("snapshots")
        .join(revision)
        .join(rel);
    assert!(path.starts_with(data_dir), "fixture stays in its temp dir");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, vec![0u8; size]).unwrap();
    path
}

fn linux_entry(id: &str) -> Value {
    let mut entry = Value::Object(
        sceneworks_core::builtin_manifests::builtin_model_entry(id)
            .unwrap()
            .clone(),
    );
    sceneworks_core::model_artifacts::artifact_selection::retain_downloads_for_os(
        &mut entry, "linux",
    );
    entry
}

fn row(entry: &Value, repo: &str, variant: &str) -> Value {
    entry["downloads"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["repo"] == repo && row["variant"] == variant)
        .unwrap_or_else(|| panic!("{repo} {variant} row"))
        .clone()
}

fn roots(data_dir: &FsPath) -> Vec<PathBuf> {
    vec![data_dir.join("models"), huggingface_hub_cache_dir(data_dir)]
}

/// The hub-cache layout a fixture seeds: plain files (Windows / managed), or the macOS/Linux HF
/// layout where every snapshot entry is a relative symlink into `blobs/<etag>`.
#[derive(Clone, Copy, Debug)]
enum Layout {
    PlainFiles,
    SharedBlobSymlinks,
}

/// Seed `rel` at `revision` as a relative symlink to `blobs/<etag>`, writing the blob when it is
/// new. `Ok(None)` when this host cannot create symlinks (Windows without Developer Mode).
fn seed_linked(
    data_dir: &FsPath,
    repo: &str,
    revision: &str,
    rel: &str,
    etag: &str,
    size: usize,
) -> Option<(PathBuf, PathBuf)> {
    let repo_root = huggingface_repo_cache_path(data_dir, repo).unwrap();
    assert!(
        repo_root.starts_with(data_dir),
        "fixture stays in its temp dir"
    );
    let blob = repo_root.join("blobs").join(etag);
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    if !blob.exists() {
        std::fs::write(&blob, vec![0u8; size]).unwrap();
    }
    let link = repo_root.join("snapshots").join(revision).join(rel);
    std::fs::create_dir_all(link.parent().unwrap()).unwrap();
    // snapshots/<rev>/<rel> -> ../(one per rel component)../../blobs/<etag>
    let mut target = PathBuf::new();
    for _ in 0..rel.split('/').count() + 1 {
        target.push("..");
    }
    target.push("blobs");
    target.push(etag);
    match crate::tests::support::create_test_symlink_file(&target, &link) {
        Ok(()) => Some((link, blob)),
        Err(error) if cfg!(windows) => {
            eprintln!("SKIP SharedBlobSymlinks: this Windows host cannot create symlinks ({error}); the layout runs on Linux/macOS CI");
            None
        }
        Err(error) => panic!("create test symlink {}: {error}", link.display()),
    }
}

#[tokio::test]
async fn a_completed_replacement_reclaims_only_the_exact_legacy_tier() {
    exact_legacy_tier_reclaim(Layout::PlainFiles).await;
}

/// PR #3542 review: on macOS/Linux another revision of the retired repository can symlink to the
/// SAME blob as the legacy tier. Reclaiming the legacy revision removes only its own entry; the
/// blob another snapshot still resolves to survives.
#[tokio::test]
async fn a_completed_replacement_keeps_a_blob_another_revision_shares() {
    exact_legacy_tier_reclaim(Layout::SharedBlobSymlinks).await;
}

async fn exact_legacy_tier_reclaim(layout: Layout) {
    let _env = isolate_hf_cache();
    let tmp = tempfile::tempdir().unwrap();
    let data_dir = tmp.path();
    let _root = cache_root(data_dir);
    let entry = linux_entry("wan_2_2_t2v_14b");
    let catalog = vec![entry.clone()];
    let q4 = row(&entry, CURRENT, "q4");
    const OTHER_REV: &str = "0123456789abcdef0123456789abcdef01234567";
    const WEIGHTS: &str = "q4/transformer/model.safetensors";

    // Plain files: three independent payloads. Shared blobs: the legacy q4 weights and the other
    // revision's q4 weights are two snapshot symlinks to ONE blob, beside an exclusive q4 blob.
    let mut shared_blob = None;
    let mut exclusive_blob = None;
    let (legacy_q4, legacy_q8, other_revision) = match layout {
        Layout::PlainFiles => (
            seed(data_dir, LEGACY, LEGACY_REV, WEIGHTS, 300),
            seed(
                data_dir,
                LEGACY,
                LEGACY_REV,
                "q8/transformer/model.safetensors",
                500,
            ),
            seed(data_dir, LEGACY, OTHER_REV, WEIGHTS, 70),
        ),
        Layout::SharedBlobSymlinks => {
            let Some((legacy_q4, blob)) =
                seed_linked(data_dir, LEGACY, LEGACY_REV, WEIGHTS, "shared-etag", 300)
            else {
                return;
            };
            let (other_revision, same_blob) =
                seed_linked(data_dir, LEGACY, OTHER_REV, WEIGHTS, "shared-etag", 300).unwrap();
            assert_eq!(blob, same_blob, "both revisions reference one blob");
            let (_, exclusive) = seed_linked(
                data_dir,
                LEGACY,
                LEGACY_REV,
                "q4/transformer/extra.safetensors",
                "exclusive-etag",
                40,
            )
            .unwrap();
            let (legacy_q8, _) = seed_linked(
                data_dir,
                LEGACY,
                LEGACY_REV,
                "q8/transformer/model.safetensors",
                "q8-etag",
                500,
            )
            .unwrap();
            shared_blob = Some(blob);
            exclusive_blob = Some(exclusive);
            (legacy_q4, legacy_q8, other_revision)
        }
    };

    // The superseding tier is not on disk yet: the user's only copy is kept.
    let kept = reclaim_retired_repo_tiers(&catalog, [&q4], data_dir, &roots(data_dir), true)
        .await
        .unwrap();
    assert!(kept.removed_paths.is_empty());
    assert!(legacy_q4.is_file());

    seed(data_dir, CURRENT, CURRENT_REV, WEIGHTS, 320);
    let reclaimed = reclaim_retired_repo_tiers(&catalog, [&q4], data_dir, &roots(data_dir), true)
        .await
        .unwrap();
    assert!(
        std::fs::symlink_metadata(&legacy_q4).is_err(),
        "the superseded legacy q4 entry is reclaimed ({layout:?})"
    );
    assert!(
        legacy_q8.is_file(),
        "a legacy tier with no installed successor is kept ({layout:?})"
    );
    assert!(
        other_revision.is_file(),
        "another revision of the legacy repo is never touched and still resolves ({layout:?})"
    );
    match layout {
        Layout::PlainFiles => assert_eq!(reclaimed.reclaimed_bytes, 300),
        Layout::SharedBlobSymlinks => {
            let shared = shared_blob.unwrap();
            assert!(
                shared.is_file(),
                "a blob another snapshot references is never deleted"
            );
            assert_eq!(std::fs::metadata(&other_revision).unwrap().len(), 300);
            assert!(
                !exclusive_blob.unwrap().exists(),
                "a blob only the legacy tier referenced is reclaimed"
            );
            assert_eq!(
                reclaimed.reclaimed_bytes, 40,
                "only the exclusive blob's bytes left disk"
            );
        }
    }
    assert!(
        huggingface_repo_cache_path(data_dir, CURRENT)
            .unwrap()
            .join("snapshots")
            .join(CURRENT_REV)
            .join(WEIGHTS)
            .is_file(),
        "the superseding tier is untouched"
    );
}

#[tokio::test]
async fn a_row_that_still_names_the_legacy_repo_blocks_reclaim() {
    let _env = isolate_hf_cache();
    let tmp = tempfile::tempdir().unwrap();
    let data_dir = tmp.path();
    let _root = cache_root(data_dir);
    let entry = linux_entry("wan_2_2_t2v_14b");
    let q4 = row(&entry, CURRENT, "q4");
    let user_row = json!({"id": "my_wan", "downloads": [
        {"provider": "huggingface", "repo": LEGACY, "revision": LEGACY_REV, "variant": "q4", "files": ["q4/*"]}
    ]});
    let catalog = vec![entry, user_row];
    let legacy_q4 = seed(
        data_dir,
        LEGACY,
        LEGACY_REV,
        "q4/transformer/model.safetensors",
        300,
    );
    seed(
        data_dir,
        CURRENT,
        CURRENT_REV,
        "q4/transformer/model.safetensors",
        320,
    );
    for require_replacement in [true, false] {
        let removal = reclaim_retired_repo_tiers(
            &catalog,
            [&q4],
            data_dir,
            &roots(data_dir),
            require_replacement,
        )
        .await
        .unwrap();
        assert!(removal.removed_paths.is_empty());
    }
    assert!(
        legacy_q4.is_file(),
        "a bound legacy repository is never reclaimed"
    );
}

#[tokio::test]
async fn rows_without_a_retirement_reclaim_nothing() {
    let _env = isolate_hf_cache();
    let tmp = tempfile::tempdir().unwrap();
    let data_dir = tmp.path();
    let _root = cache_root(data_dir);
    let mac = {
        let mut entry = Value::Object(
            sceneworks_core::builtin_manifests::builtin_model_entry("wan_2_2_t2v_14b")
                .unwrap()
                .clone(),
        );
        sceneworks_core::model_artifacts::artifact_selection::retain_downloads_for_os(
            &mut entry, "macos",
        );
        entry
    };
    let legacy_q4 = seed(
        data_dir,
        LEGACY,
        LEGACY_REV,
        "q4/transformer/model.safetensors",
        300,
    );
    let rows = mac["downloads"].as_array().unwrap().clone();
    let removal = reclaim_retired_repo_tiers(
        std::slice::from_ref(&mac),
        rows.iter(),
        data_dir,
        &roots(data_dir),
        false,
    )
    .await
    .unwrap();
    assert!(removal.removed_paths.is_empty());
    assert!(legacy_q4.is_file());
}

#[tokio::test]
async fn deleting_the_model_reclaims_its_retired_tiers_too() {
    let _env = isolate_hf_cache();
    let tmp = tempfile::tempdir().unwrap();
    let data_dir = tmp.path();
    let _root = cache_root(data_dir);
    let entry = linux_entry("wan_2_2_t2v_14b");
    let catalog = vec![entry.clone()];
    let legacy_q4 = seed(
        data_dir,
        LEGACY,
        LEGACY_REV,
        "q4/transformer/model.safetensors",
        300,
    );
    let legacy_q8 = seed(
        data_dir,
        LEGACY,
        LEGACY_REV,
        "q8/transformer/model.safetensors",
        500,
    );
    let current = seed(
        data_dir,
        CURRENT,
        CURRENT_REV,
        "q4/transformer/model.safetensors",
        320,
    );
    remove_whole_model_artifacts(
        &catalog,
        "wan_2_2_t2v_14b",
        &entry,
        data_dir,
        &roots(data_dir),
        true,
    )
    .await
    .unwrap();
    assert!(!current.exists(), "the model's own tier is deleted");
    assert!(
        !legacy_q4.exists(),
        "its retired q4 predecessor is reclaimed"
    );
    assert!(
        !legacy_q8.exists(),
        "its retired q8 predecessor is reclaimed"
    );
}

#[tokio::test]
async fn the_revision_scoped_removal_refuses_a_mutable_revision() {
    let _env = isolate_hf_cache();
    let tmp = tempfile::tempdir().unwrap();
    let data_dir = tmp.path();
    let _root = cache_root(data_dir);
    let file = seed(
        data_dir,
        LEGACY,
        "main",
        "q4/transformer/model.safetensors",
        10,
    );
    let removal = remove_tier_artifacts_at_revision(
        huggingface_repo_cache_path(data_dir, LEGACY),
        "main",
        &["q4/*".to_owned()],
        &roots(data_dir),
        true,
    )
    .await
    .unwrap();
    assert!(removal.removed_paths.is_empty());
    assert!(file.is_file());
}
