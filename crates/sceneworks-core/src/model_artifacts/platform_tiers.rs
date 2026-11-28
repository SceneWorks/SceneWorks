//! OS-row-driven source of a packed `q4`/`q8` tier (SW-7285).
//!
//! A family whose MLX-affine packed tiers have a Candle-native GGML twin declares it in the
//! catalog, never in code: the MLX `q4`/`q8` rows are narrowed to `"platforms": ["macos"]` and a
//! twin row with the same `variant`/`files`/`subdir`/`componentId`/`coRequisite`/`default` points
//! at the `SceneWorks/<x>-candle` re-host with `"platforms": ["windows", "linux"]`. The API
//! installs the rows for its own OS ([`super::artifact_selection::retain_downloads_for_os`]); this
//! module is the ONE place every runtime consumer (worker resolvers, certified-artifact paths,
//! turnkey/bundle bindings, the memory adapter) asks which repo and revision that installed row
//! names, so the loader reads exactly the snapshot the installer wrote.
//!
//! The answer is deliberately narrow so that families without a twin resolve exactly as before:
//! [`platform_tier_source`] is `Some` only for a packed tier whose row on this OS is
//! **platform-scoped** (declares `platforms`) and names a repo **other than** the consumer's own
//! base repo. An unscoped row, an all-OS row, a row from the base repo itself, a bf16 row and a
//! pending (null-SHA) row all answer `None`, and the caller keeps its existing resolution.

use serde_json::Value;

use super::artifact_selection::{
    is_co_requisite_download, is_pending_artifact_download, is_supported_model_download,
};

/// The packed tiers a Candle-native twin may replace. `bf16` is dense in both layouts and keeps
/// whatever source its family already declares.
pub const PLATFORM_SPLIT_TIERS: [&str; 2] = ["q4", "q8"];

/// The source of one packed tier on one OS, read off the catalog row that installs it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlatformTierSource {
    /// Hugging Face repo id of the twin re-host (e.g. `SceneWorks/qwen-image-candle`).
    pub repo: String,
    /// The row's immutable revision (40-hex; pending rows never produce a source).
    pub revision: String,
    /// The row's `files` patterns (`["q4/*"]`), which name the tier subdir.
    pub files: Vec<String>,
}

/// Whether `download` is visible on `os`: rows without `platforms` apply everywhere.
pub fn download_visible_on_os(download: &Value, os: &str) -> bool {
    download
        .get("platforms")
        .and_then(Value::as_array)
        .is_none_or(|platforms| {
            platforms
                .iter()
                .any(|platform| platform.as_str() == Some(os))
        })
}

fn variant_matches(download: &Value, tier: &str) -> bool {
    download
        .get("variant")
        .and_then(Value::as_str)
        .map(|value| value.trim().eq_ignore_ascii_case(tier))
        .unwrap_or(false)
}

fn visible_tier_rows<'a>(
    entry: &'a Value,
    tier: &'a str,
    os: &'a str,
) -> impl Iterator<Item = &'a Value> + 'a {
    entry
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(move |download| {
            is_supported_model_download(download)
                && variant_matches(download, tier)
                && download_visible_on_os(download, os)
        })
}

/// The PRIMARY download row that installs `tier` on `os` — the OS-aware
/// [`super::artifact_selection::model_download_for_variant`]. It never returns a row the API would
/// drop for `os`, so it is correct on an entry that was NOT narrowed by
/// [`super::artifact_selection::retain_downloads_for_os`] as well as on one that was; on an entry
/// with no platform-scoped row it is exactly `model_download_for_variant`.
pub fn tier_download_for_os(entry: &Value, tier: &str, os: &str) -> Option<Value> {
    visible_tier_rows(entry, tier, os)
        .find(|download| !is_co_requisite_download(download))
        .cloned()
}

/// The repo + revision `tier` resolves from on `os` when the catalog platform-splits it away from
/// `base_repo` (the consumer's existing repo: the manifest `repo`, `MODEL_TABLE.default_repo`, or a
/// pinned turnkey constant). `None` keeps the consumer's existing resolution; see the module docs
/// for exactly which rows qualify.
pub fn platform_tier_source(
    entry: &Value,
    tier: &str,
    os: &str,
    base_repo: &str,
) -> Option<PlatformTierSource> {
    let tier = tier.trim().to_ascii_lowercase();
    if !PLATFORM_SPLIT_TIERS.contains(&tier.as_str()) {
        return None;
    }
    // The primary row; a family whose tier rows are all co-requisite components (a split
    // DiT/encoder tier) is read off its first component row instead.
    let download = tier_download_for_os(entry, &tier, os)
        .or_else(|| visible_tier_rows(entry, &tier, os).next().cloned())?;
    // Unscoped and every-OS rows are the pre-twin shape; only a row that EXCLUDES some OS is a
    // declared per-OS split that may redirect the loader.
    let platforms = download.get("platforms").and_then(Value::as_array)?;
    let covers_every_os = ["macos", "windows", "linux"].iter().all(|os| {
        platforms
            .iter()
            .any(|platform| platform.as_str() == Some(os))
    });
    if covers_every_os {
        return None;
    }
    if is_pending_artifact_download(&download) {
        return None;
    }
    let repo = download
        .get("repo")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|repo| !repo.is_empty())?;
    if repo == base_repo {
        return None;
    }
    let revision = download
        .get("revision")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|revision| !revision.is_empty())?;
    let files = download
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
    Some(PlatformTierSource {
        repo: repo.to_owned(),
        revision: revision.to_owned(),
        files,
    })
}

/// [`platform_tier_source`] against the shipped builtin catalog entry for `model_id`, for the
/// consumers that bind a constant repo/revision with no request entry in hand (certified-artifact
/// paths, turnkey/bundle constants, the memory adapter). `None` for an unknown id.
pub fn builtin_platform_tier_source(
    model_id: &str,
    tier: &str,
    os: &str,
    base_repo: &str,
) -> Option<PlatformTierSource> {
    let spec = crate::registry::builtin_model_spec(model_id)?;
    let downloads = spec.product.fields.get("downloads")?;
    let entry = serde_json::json!({ "downloads": downloads });
    platform_tier_source(&entry, tier, os, base_repo)
}

/// The `(repo, revision)` a constant-bound consumer should use for `tier` on `os`: the builtin
/// twin row's when [`builtin_platform_tier_source`] answers, else `(base_repo, base_revision)`
/// unchanged.
pub fn builtin_tier_repo_revision(
    model_id: &str,
    tier: &str,
    os: &str,
    base_repo: &str,
    base_revision: &str,
) -> (String, String) {
    builtin_platform_tier_source(model_id, tier, os, base_repo)
        .map(|source| (source.repo, source.revision))
        .unwrap_or_else(|| (base_repo.to_owned(), base_revision.to_owned()))
}

/// The `(MLX re-host, Candle twin)` repo pairs an entry platform-splits: every packed-tier row whose
/// repo is `<stem>-candle` while a packed-tier row of the same entry comes from `<stem>-mlx`. Sorted,
/// deduplicated. Empty for an entry with no twin (including Candle-only families such as YuE, whose
/// `-candle` rows have no MLX counterpart).
pub fn candle_twin_repo_pairs(entry: &Value) -> Vec<(String, String)> {
    let Some(downloads) = entry.get("downloads").and_then(Value::as_array) else {
        return Vec::new();
    };
    let packed_repos: std::collections::BTreeSet<&str> = downloads
        .iter()
        .filter(|row| {
            PLATFORM_SPLIT_TIERS
                .iter()
                .any(|tier| variant_matches(row, tier))
        })
        .filter_map(|row| row.get("repo").and_then(Value::as_str))
        .collect();
    packed_repos
        .iter()
        .filter_map(|repo| {
            let stem = repo.strip_suffix("-candle")?;
            let mlx = format!("{stem}-mlx");
            packed_repos
                .contains(mlx.as_str())
                .then(|| (mlx, (*repo).to_owned()))
        })
        .collect()
}

/// The directory a row's `files` install: the single pattern itself, else the longest common
/// leading directory of every pattern (`["q4-full/config.json", "q4-full/model-*.safetensors"]` ⇒
/// `q4-full`). Two rows with the same key install the same component of the same tier.
fn row_pattern_key(row: &Value) -> String {
    let files: Vec<&str> = row
        .get("files")
        .and_then(Value::as_array)
        .map(|files| files.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    match files.as_slice() {
        [] => String::new(),
        [only] => (*only).to_owned(),
        [first, rest @ ..] => {
            let mut common: Vec<&str> = first.split('/').collect();
            common.pop();
            for file in rest {
                let segments: Vec<&str> = file.split('/').collect();
                let directories = &segments[..segments.len().saturating_sub(1)];
                let shared = common
                    .iter()
                    .zip(directories)
                    .take_while(|(left, right)| left == right)
                    .count();
                common.truncate(shared);
            }
            common.join("/")
        }
    }
}

/// Whether a row's `files` are all directory globs (`q4/*`, `q4/transformer/*`): a MIRRORED tier
/// tree, whose twin must declare the identical list. An enumerated file list (an LLM twin that
/// re-shards `model.safetensors` into `model-0000N.safetensors`) is compared by its
/// [`row_pattern_key`] instead.
fn row_is_mirrored_tree(row: &Value) -> bool {
    row.get("files")
        .and_then(Value::as_array)
        .is_some_and(|files| {
            !files.is_empty()
                && files
                    .iter()
                    .all(|file| file.as_str().is_some_and(|file| file.ends_with("/*")))
        })
}

/// What a twin row must share with its MLX counterpart.
type TwinShape = (String, Value, Value, bool, bool, Option<Value>);

fn twin_shape(row: &Value) -> TwinShape {
    (
        row_pattern_key(row),
        row.get("subdir").cloned().unwrap_or(Value::Null),
        row.get("componentId").cloned().unwrap_or(Value::Null),
        is_co_requisite_download(row),
        row.get("default").and_then(Value::as_bool) == Some(true),
        row_is_mirrored_tree(row).then(|| row.get("files").cloned().unwrap_or(Value::Null)),
    )
}

/// The SW-7285 platform-split contract for one catalog entry, as human-readable violations (empty =
/// the entry is sound). For every [`candle_twin_repo_pairs`] pair and every packed tier:
///
/// * per OS, every packed-tier row of either repo that the OS sees comes from the expected one
///   (macOS: the MLX re-host; Windows/Linux: the Candle twin) — an MLX row left visible off-Mac makes
///   Candle repack every projection on first load, a GGML row visible on macOS hands MLX blocks it
///   cannot read;
/// * per OS, exactly one such row per tier/component pattern;
/// * each MLX row has a Candle twin (and vice versa) sharing `variant`, `subdir`, `componentId`,
///   `coRequisite`, `default` and the pattern — and the exact `files` list when the tree is mirrored.
pub fn candle_twin_violations(entry: &Value) -> Vec<String> {
    let id = entry.get("id").and_then(Value::as_str).unwrap_or("<entry>");
    let Some(downloads) = entry.get("downloads").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut violations = Vec::new();
    for (mlx, candle) in candle_twin_repo_pairs(entry) {
        for tier in PLATFORM_SPLIT_TIERS {
            let tier_rows: Vec<&Value> = downloads
                .iter()
                .filter(|row| variant_matches(row, tier))
                .filter(|row| {
                    row.get("repo")
                        .and_then(Value::as_str)
                        .is_some_and(|repo| repo == mlx || repo == candle)
                })
                .collect();
            for os in ["macos", "windows", "linux"] {
                let expected = if os == "macos" { &mlx } else { &candle };
                let visible: Vec<&Value> = tier_rows
                    .iter()
                    .copied()
                    .filter(|row| download_visible_on_os(row, os))
                    .collect();
                for row in &visible {
                    if row.get("repo").and_then(Value::as_str) != Some(expected.as_str()) {
                        violations.push(format!(
                            "{id} {tier} on {os} must come from {expected}: {row}"
                        ));
                    }
                }
                let mut keys: Vec<String> =
                    visible.iter().map(|row| row_pattern_key(row)).collect();
                keys.sort();
                keys.windows(2)
                    .filter(|pair| pair[0] == pair[1])
                    .for_each(|pair| {
                        violations.push(format!(
                            "{id} {tier} on {os}: more than one `{}` row",
                            pair[0]
                        ));
                    });
            }
            let of_repo = |repo: &str| -> Vec<TwinShape> {
                tier_rows
                    .iter()
                    .filter(|row| row.get("repo").and_then(Value::as_str) == Some(repo))
                    .map(|row| twin_shape(row))
                    .collect()
            };
            let (mlx_shapes, candle_shapes) = (of_repo(&mlx), of_repo(&candle));
            for (shapes, others, side, other) in [
                (&mlx_shapes, &candle_shapes, &mlx, &candle),
                (&candle_shapes, &mlx_shapes, &candle, &mlx),
            ] {
                for shape in shapes.iter().filter(|shape| !others.contains(shape)) {
                    violations.push(format!(
                        "{id} {tier}: the {side} `{}` row has no {other} twin with the same \
                         variant/files/subdir/componentId/coRequisite/default",
                        shape.0
                    ));
                }
            }
        }
    }
    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const MLX: &str = "SceneWorks/fam-mlx";
    const CANDLE: &str = "SceneWorks/fam-candle";
    const MLX_REV: &str = "1111111111111111111111111111111111111111";
    const CANDLE_REV: &str = "2222222222222222222222222222222222222222";

    /// The SW-7285 twin shape: MLX q4/q8 macOS-only, Candle twin windows/linux, bf16 unscoped.
    fn twinned() -> Value {
        json!({"downloads": [
            {"provider": "huggingface", "variant": "q4", "repo": MLX, "revision": MLX_REV, "files": ["q4/*"],
             "default": true, "platforms": ["macos"]},
            {"provider": "huggingface", "variant": "q4", "repo": CANDLE, "revision": CANDLE_REV, "files": ["q4/*"],
             "default": true, "platforms": ["windows", "linux"]},
            {"provider": "huggingface", "variant": "q8", "repo": MLX, "revision": MLX_REV, "files": ["q8/*"],
             "platforms": ["macos"]},
            {"provider": "huggingface", "variant": "q8", "repo": CANDLE, "revision": CANDLE_REV, "files": ["q8/*"],
             "platforms": ["windows", "linux"]},
            {"provider": "huggingface", "variant": "bf16", "repo": MLX, "revision": MLX_REV, "files": ["bf16/*"]},
        ]})
    }

    #[test]
    fn twinned_packed_tiers_resolve_to_the_candle_row_off_mac_and_stay_mlx_on_mac() {
        let entry = twinned();
        for os in ["windows", "linux"] {
            for tier in ["q4", "q8", "Q4"] {
                let source = platform_tier_source(&entry, tier, os, MLX).expect("twin");
                assert_eq!(source.repo, CANDLE);
                assert_eq!(source.revision, CANDLE_REV);
                assert_eq!(
                    source.files,
                    vec![format!("{}/*", tier.to_ascii_lowercase())]
                );
            }
            assert_eq!(platform_tier_source(&entry, "bf16", os, MLX), None);
        }
        for tier in ["q4", "q8", "bf16"] {
            assert_eq!(platform_tier_source(&entry, tier, "macos", MLX), None);
        }
    }

    #[test]
    fn a_narrowed_entry_resolves_the_same_as_the_full_one() {
        for os in ["macos", "windows", "linux"] {
            let mut narrowed = twinned();
            crate::model_artifacts::artifact_selection::retain_downloads_for_os(&mut narrowed, os);
            for tier in ["q4", "q8", "bf16"] {
                assert_eq!(
                    platform_tier_source(&narrowed, tier, os, MLX),
                    platform_tier_source(&twinned(), tier, os, MLX),
                    "{os} {tier}"
                );
            }
        }
    }

    #[test]
    fn untwinned_shapes_never_redirect() {
        // Unscoped, all-OS and same-repo per-OS rows are today's shapes and must keep resolving
        // through the consumer's own repo.
        let unscoped = json!({"downloads": [
            {"provider": "huggingface", "variant": "q4", "repo": "SceneWorks/other-mlx", "revision": MLX_REV, "files": ["q4/*"]},
        ]});
        let all_os = json!({"downloads": [
            {"provider": "huggingface", "variant": "q4", "repo": "SceneWorks/other-mlx", "revision": MLX_REV, "files": ["q4/*"],
             "platforms": ["macos", "windows", "linux"]},
        ]});
        let same_repo_split = json!({"downloads": [
            {"provider": "huggingface", "variant": "q4", "repo": MLX, "revision": MLX_REV, "files": ["q4/*"], "platforms": ["macos"]},
            {"provider": "huggingface", "variant": "q4", "repo": MLX, "revision": CANDLE_REV, "files": ["q4/*"],
             "platforms": ["windows", "linux"]},
        ]});
        let pending = json!({"downloads": [
            {"provider": "huggingface", "variant": "q4", "repo": CANDLE, "revision": "0000000000000000000000000000000000000000",
             "files": ["q4/*"], "platforms": ["windows", "linux"], "pendingArtifact": true},
        ]});
        for os in ["macos", "windows", "linux"] {
            assert_eq!(platform_tier_source(&unscoped, "q4", os, MLX), None);
            assert_eq!(platform_tier_source(&same_repo_split, "q4", os, MLX), None);
            assert_eq!(platform_tier_source(&pending, "q4", os, MLX), None);
        }
        // An every-OS row is not a per-OS declaration even when it names another repo than the
        // consumer's base (a stale `MODEL_TABLE` default must not start redirecting).
        for os in ["macos", "windows", "linux"] {
            assert_eq!(platform_tier_source(&all_os, "q4", os, MLX), None);
        }
    }

    #[test]
    fn a_co_requisite_only_tier_resolves_from_its_os_component_row() {
        let entry = json!({"downloads": [
            {"provider": "huggingface", "variant": "q4", "repo": MLX, "revision": MLX_REV, "files": ["q4/text_encoder/*"],
             "coRequisite": true, "platforms": ["macos"]},
            {"provider": "huggingface", "variant": "q4", "repo": CANDLE, "revision": CANDLE_REV, "files": ["q4/text_encoder/*"],
             "coRequisite": true, "platforms": ["windows", "linux"]},
        ]});
        assert_eq!(
            platform_tier_source(&entry, "q4", "windows", MLX).map(|source| source.repo),
            Some(CANDLE.to_owned())
        );
        assert_eq!(platform_tier_source(&entry, "q4", "macos", MLX), None);
    }

    #[test]
    fn builtin_sources_follow_the_shipped_twins_and_leave_untwinned_families_alone() {
        // MiniMax-H3 ships the twin today (PR #3523).
        let source = builtin_platform_tier_source(
            "minimax_h3",
            "q4",
            "windows",
            "SceneWorks/minimax-h3-mlx",
        )
        .expect("minimax_h3 q4 has a Candle twin");
        assert_eq!(source.repo, "SceneWorks/minimax-h3-candle");
        assert_eq!(
            builtin_platform_tier_source("minimax_h3", "q4", "macos", "SceneWorks/minimax-h3-mlx"),
            None
        );
        // SW-7285's fourteen published twins: off-Mac q4/q8 bind the `-candle` re-host at its exact
        // pin; macOS and bf16 keep the constant binding.
        let twins = [
            (
                "flux2_dev",
                "flux2-dev",
                "99294f2180f9c30e1976188ea26084e08e7c9065",
            ),
            (
                "qwen_image",
                "qwen-image",
                "ba0e083dd818df564d2b5eb56f775858d512f094",
            ),
            (
                "qwen_image_edit_2511",
                "qwen-image-edit-2511",
                "decd173ca654ae367231e3f08cadcad62a0d0d7f",
            ),
            (
                "qwen_image_edit_2511_lightning",
                "qwen-image-edit-2511",
                "decd173ca654ae367231e3f08cadcad62a0d0d7f",
            ),
            (
                "flux_dev",
                "flux1-dev",
                "e5143de7ae08d6d9d16639d376c862b0bb731aaa",
            ),
            (
                "pulid_flux_dev",
                "flux1-dev",
                "e5143de7ae08d6d9d16639d376c862b0bb731aaa",
            ),
            (
                "flux_schnell",
                "flux1-schnell",
                "dfe21c043c813ae79662c2ca7e5434f599015dfd",
            ),
            (
                "flux2_klein_9b_kv",
                "flux2-klein-9b-kv",
                "c86c6e1cd7d9b4d5d6783c0680c61061ddd44527",
            ),
            (
                "krea_2_turbo",
                "krea-2-turbo",
                "fcbf32a0956b5c7d3e4785e537177c7519be20b1",
            ),
            (
                "krea_2_raw",
                "krea-2-raw",
                "9c623a2cb4bca8f9e21e1f0f2406d15320e918a6",
            ),
            (
                "scail2_14b",
                "scail2",
                "b813a5922619c768fd84226143d481ea20657ce2",
            ),
            ("lens", "lens", "42447b435b780d1f19ee65809afc530b8b62405b"),
            (
                "lens_turbo",
                "lens-turbo",
                "838b0b3122783071ca77d1e16f54f5f3c30987ea",
            ),
            (
                "sd3_5_large",
                "sd3.5-large",
                "dcd575d1e360cba23a41d097297d287192476edc",
            ),
            (
                "sd3_5_large_turbo",
                "sd3.5-large-turbo",
                "7aedbd5e4f9b4f81e0aacb533b201c9c5c767d66",
            ),
            (
                "sd3_5_medium",
                "sd3.5-medium",
                "098bb70d214dc5060d4180e46a8308db2c55463a",
            ),
        ];
        for (model_id, stem, revision) in twins {
            let mlx = format!("SceneWorks/{stem}-mlx");
            let candle = format!("SceneWorks/{stem}-candle");
            for tier in ["q4", "q8"] {
                for os in ["windows", "linux"] {
                    assert_eq!(
                        builtin_tier_repo_revision(model_id, tier, os, &mlx, "rev"),
                        (candle.clone(), revision.to_owned()),
                        "{model_id} {tier} {os}"
                    );
                }
                assert_eq!(
                    builtin_tier_repo_revision(model_id, tier, "macos", &mlx, "rev"),
                    (mlx.clone(), "rev".to_owned()),
                    "{model_id} {tier} macos"
                );
            }
            for os in ["macos", "windows", "linux"] {
                assert_eq!(
                    builtin_platform_tier_source(model_id, "bf16", os, &mlx),
                    None,
                    "{model_id} bf16 {os}"
                );
            }
        }
        // An untwinned family: its constant binding is returned unchanged on every OS.
        for os in ["macos", "windows", "linux"] {
            assert_eq!(
                builtin_tier_repo_revision("z_image", "q4", os, "SceneWorks/z-image-mlx", "rev"),
                ("SceneWorks/z-image-mlx".to_owned(), "rev".to_owned())
            );
        }
        assert_eq!(
            builtin_platform_tier_source("not_a_model", "q4", "windows", MLX),
            None
        );
    }

    #[test]
    fn the_twin_guard_accepts_the_twin_shape_and_names_each_broken_variant() {
        let mut entry = twinned();
        entry["id"] = json!("fam");
        assert_eq!(
            candle_twin_repo_pairs(&entry),
            vec![(MLX.to_owned(), CANDLE.to_owned())]
        );
        assert_eq!(candle_twin_violations(&entry), Vec::<String>::new());

        // MLX q4 left unscoped: visible (and wrong) off-Mac, and two `q4/*` rows there.
        let mut unscoped = entry.clone();
        unscoped["downloads"][0]
            .as_object_mut()
            .unwrap()
            .remove("platforms");
        let violations = candle_twin_violations(&unscoped);
        assert!(
            violations
                .iter()
                .any(|v| v.contains("q4 on windows must come from SceneWorks/fam-candle")),
            "{violations:?}"
        );
        assert!(
            violations
                .iter()
                .any(|v| v.contains("q4 on linux: more than one `q4/*` row")),
            "{violations:?}"
        );

        // The Candle twin visible on macOS.
        let mut leaked = entry.clone();
        leaked["downloads"][3]["platforms"] = json!(["macos", "windows", "linux"]);
        assert!(candle_twin_violations(&leaked)
            .iter()
            .any(|v| v.contains("q8 on macos must come from SceneWorks/fam-mlx")));

        // A twin that drifted from its MLX row (default flag, then files).
        let mut drifted = entry.clone();
        drifted["downloads"][1]["default"] = json!(false);
        assert!(candle_twin_violations(&drifted)
            .iter()
            .any(|v| v.contains("has no SceneWorks/fam-candle twin")));
        let mut moved = entry.clone();
        moved["downloads"][3]["files"] = json!(["q8/transformer/*"]);
        assert!(!candle_twin_violations(&moved).is_empty());
    }

    #[test]
    fn re_sharded_llm_twins_are_matched_by_their_tier_directory() {
        let entry = json!({"id": "llm", "downloads": [
            {"provider": "huggingface", "variant": "q4", "repo": MLX, "revision": MLX_REV,
             "files": ["q4-full/config.json", "q4-full/model.safetensors"], "default": true,
             "platforms": ["macos"]},
            {"provider": "huggingface", "variant": "q4", "repo": CANDLE, "revision": CANDLE_REV,
             "files": ["q4-full/config.json", "q4-full/model.safetensors.index.json",
                       "q4-full/model-*.safetensors"], "default": true,
             "platforms": ["windows", "linux"]},
        ]});
        assert_eq!(candle_twin_violations(&entry), Vec::<String>::new());
    }

    #[test]
    fn candle_only_families_are_not_twins() {
        let entry = json!({"id": "yue", "downloads": [
            {"provider": "huggingface", "variant": "q4", "repo": "SceneWorks/yue-s1-candle",
             "revision": CANDLE_REV, "files": ["q4/*"], "platforms": ["macos", "windows", "linux"]},
        ]});
        assert!(candle_twin_repo_pairs(&entry).is_empty());
    }
}
