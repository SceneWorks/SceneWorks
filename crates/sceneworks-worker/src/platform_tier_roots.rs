//! Worker-side snapshot roots for OS-row-driven packed tiers (SW-7285).
//!
//! The catalog decides where a packed `q4`/`q8` tier lives on this OS
//! ([`sceneworks_core::model_artifacts::platform_tiers`]): a family with a Candle-native twin
//! installs its Windows/Linux q4/q8 from `SceneWorks/<x>-candle` while macOS (and bf16 everywhere)
//! keep the MLX re-host. A tier resolver that used to join `<one repo root>/<tier>` asks a
//! [`TierRoots`] for `<root of this tier>/<tier>` instead, so the loader reads exactly the snapshot
//! the API installed for this OS. A family without a twin builds a [`TierRoots`] whose every tier
//! maps to the resolver's existing root, which is byte-identical to the previous behaviour.

use crate::Path;
use crate::PathBuf;
use crate::Value;
use sceneworks_core::model_artifacts::platform_tiers::{
    builtin_platform_tier_source, platform_tier_source, PlatformTierSource, PLATFORM_SPLIT_TIERS,
};

/// This worker's key in the manifest `platforms` vocabulary (`macos` | `windows` | `linux`).
pub(crate) fn worker_os() -> &'static str {
    std::env::consts::OS
}

/// The platform-split source of `tier` on this OS for `model_id`: read off the job's own manifest
/// entry when it carries `downloads` (the API's resolved catalog row — the pin authority), else off
/// the shipped builtin entry. `None` keeps the caller's `base_repo` binding.
pub(crate) fn tier_source(
    entry: &crate::JsonObject,
    model_id: &str,
    tier: &str,
    base_repo: &str,
) -> Option<PlatformTierSource> {
    if entry.contains_key("downloads") {
        let entry = Value::Object(entry.clone());
        platform_tier_source(&entry, tier, worker_os(), base_repo)
    } else {
        builtin_platform_tier_source(model_id, tier, worker_os(), base_repo)
    }
}

/// The cache-only snapshot ROOT of a platform-split tier's source: the exact pinned snapshot, carried
/// forward from a superseded revision when the shared core declares one (the same lookup the
/// split-repo Qwen-Image 2.1 tiers use). `None` when that pinned snapshot is not installed.
pub(crate) fn platform_tier_snapshot_root(
    data_dir: &Path,
    source: &PlatformTierSource,
) -> Option<PathBuf> {
    crate::model_jobs::huggingface_pinned_tier_snapshot_dir(
        data_dir,
        &source.repo,
        &source.revision,
        &source.files,
    )
}

/// Per-tier snapshot roots for one model on this OS.
///
/// `default` is the root the resolver computed before SW-7285 (the MLX re-host's receipt/pinned/HEAD
/// snapshot). A tier the catalog platform-splits gets its own entry in `split` — `Some(root)` when
/// that twin is installed, `None` when it is declared but absent, which makes the tier absent rather
/// than silently reading the other OS's packed blocks out of `default`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TierRoots {
    default: Option<PathBuf>,
    split: Vec<(&'static str, Option<PathBuf>, PlatformTierSource)>,
}

impl TierRoots {
    /// Every tier under one root: the pre-SW-7285 shape.
    pub(crate) fn single(root: PathBuf) -> Self {
        Self {
            default: Some(root),
            split: Vec::new(),
        }
    }

    /// Roots for a request's own manifest entry. `base_repo` is the repo the resolver reads today;
    /// only rows that redirect away from it on `os` are honoured.
    pub(crate) fn for_entry(
        data_dir: &Path,
        entry: &Value,
        os: &str,
        base_repo: &str,
        default: Option<PathBuf>,
    ) -> Self {
        Self::from_sources(data_dir, default, |tier| {
            platform_tier_source(entry, tier, os, base_repo)
        })
    }

    /// Roots for a constant-bound consumer, read off the shipped builtin entry for `model_id`
    /// (the Candle ComfyUI lanes, which carry no catalog entry of their own, and the native-lane
    /// FLUX.2 VAE anchor, which on macOS resolves the MLX rows and never the twin).
    #[cfg(native_lane)]
    pub(crate) fn for_builtin(
        data_dir: &Path,
        model_id: &str,
        os: &str,
        base_repo: &str,
        default: Option<PathBuf>,
    ) -> Self {
        Self::from_sources(data_dir, default, |tier| {
            builtin_platform_tier_source(model_id, tier, os, base_repo)
        })
    }

    fn from_sources(
        data_dir: &Path,
        default: Option<PathBuf>,
        source_of: impl Fn(&str) -> Option<PlatformTierSource>,
    ) -> Self {
        let split = PLATFORM_SPLIT_TIERS
            .into_iter()
            .filter_map(|tier| {
                let source = source_of(tier)?;
                Some((tier, platform_tier_snapshot_root(data_dir, &source), source))
            })
            .collect();
        Self { default, split }
    }

    /// The snapshot root holding `tier` (`None` = not installed for this OS).
    pub(crate) fn root(&self, tier: &str) -> Option<&Path> {
        match self.split.iter().find(|(name, _, _)| *name == tier) {
            Some((_, root, _)) => root.as_deref(),
            None => self.default.as_deref(),
        }
    }

    /// `<root of tier>/<folder>`: the directory a resolver probes for `tier` laid out as `folder`
    /// (the folder is the tier name for the standard layout, a variant folder for Boogu).
    pub(crate) fn dir(&self, tier: &str, folder: &str) -> Option<PathBuf> {
        self.root(tier).map(|root| root.join(folder))
    }

    /// The root a resolver falls back to when no tier is loadable: the pre-SW-7285 root when it
    /// exists, else the first installed platform-split root (so a Windows install holding only the
    /// Candle twin still surfaces as that snapshot rather than as "not installed").
    pub(crate) fn fallback_root(&self) -> Option<PathBuf> {
        self.default
            .clone()
            .or_else(|| self.split.iter().find_map(|(_, root, _)| root.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn single_root_maps_every_tier_to_that_root() {
        let roots = TierRoots::single(PathBuf::from("root"));
        for tier in ["q4", "q8", "bf16", "nvfp4"] {
            assert_eq!(
                roots.dir(tier, tier),
                Some(PathBuf::from("root").join(tier))
            );
        }
        assert_eq!(roots.fallback_root(), Some(PathBuf::from("root")));
    }

    #[test]
    fn an_entry_without_a_twin_is_the_single_root_shape() {
        let entry = json!({"downloads": [
            {"provider": "huggingface", "variant": "q4", "repo": "SceneWorks/x-mlx",
             "revision": "1111111111111111111111111111111111111111", "files": ["q4/*"]},
        ]});
        let temporary = tempfile::tempdir().unwrap();
        for os in ["macos", "windows", "linux"] {
            assert_eq!(
                TierRoots::for_entry(
                    temporary.path(),
                    &entry,
                    os,
                    "SceneWorks/x-mlx",
                    Some(PathBuf::from("root"))
                ),
                TierRoots::single(PathBuf::from("root"))
            );
        }
    }
}
