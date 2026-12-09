//! Backend-neutral MiniMax-H3-Image tier discovery, installed-ness, and training base helpers
//! shared between `sceneworks-rust-api` and `sceneworks-worker`.

use std::path::{Path, PathBuf};

use gen_core::{LoadSpec, Quant, WeightsSource};
use serde_json::Value;

use crate::builtin_manifests::builtin_model_entry;
use crate::contracts::JsonObject;
use crate::hf_snapshot::{huggingface_pinned_snapshot_dir, snapshot_tree_contains};
use crate::model_artifacts::artifact_selection::{
    is_pending_artifact_download, model_download_for_variant, pattern_matches,
    retain_downloads_for_os,
};
use crate::model_artifacts::platform_tiers::download_visible_on_os;
use crate::training::{
    minimax_h3_image_base_tier, TrainingConfig, MINIMAX_H3_IMAGE_BASE_TIERS as TIERS,
};
use crate::training_paths::safe_join;

/// The catalog and engine id.
pub const MODEL_ID: &str = "minimax_h3_image";
/// The staged DiT component (the tier's `transformer_diffusers/`).
pub const DIT_COMPONENT: &str = "transformer_diffusers";
/// The staged text-encoder component (MiniMax-H3's tier directory).
pub const TEXT_ENCODER_COMPONENT: &str = "text_encoder";
/// The tier-agnostic co-requisite whose snapshot is the load root (`vae_diffusers/`).
const ROOT_COMPONENT: &str = "image_vae";

pub fn is_model(model: &str) -> bool {
    model == MODEL_ID
}

pub fn tier_quant(tier: &str) -> Option<Quant> {
    match tier {
        "q8" => Some(Quant::Q8),
        "q4" => Some(Quant::Q4),
        _ => None,
    }
}

fn entry_value(entry: &JsonObject) -> Value {
    Value::Object(entry.clone())
}

/// `tier`'s DiT row on this host's OS. No DiT tier is platform-split today, but a lookup by
/// `variant` alone would take the first of a macOS/Windows pair, as the text encoder's did.
#[doc(hidden)]
pub fn primary_row(entry: &JsonObject, tier: &str) -> Option<Value> {
    let mut entry = entry_value(entry);
    retain_downloads_for_os(&mut entry, std::env::consts::OS);
    model_download_for_variant(&entry, tier).filter(|row| !is_pending_artifact_download(row))
}

fn row_identity(row: &Value) -> Option<(&str, &str)> {
    Some((
        row.get("repo").and_then(Value::as_str)?,
        row.get("revision").and_then(Value::as_str)?,
    ))
}

fn row_tier_subdir(row: &Value) -> Option<String> {
    let first = row.get("files")?.as_array()?.first()?.as_str()?;
    let (head, _) = first.split_once('/')?;
    (head != DIT_COMPONENT && crate::ids::is_safe_id(head)).then(|| head.to_owned())
}

pub fn tier_dir(data_dir: &Path, entry: &JsonObject, tier: &str) -> Option<PathBuf> {
    let row = primary_row(entry, tier)?;
    let (repo, revision) = row_identity(&row)?;
    let snapshot = huggingface_pinned_snapshot_dir(data_dir, repo, revision)?;
    Some(match row_tier_subdir(&row) {
        Some(subdir) => snapshot.join(subdir),
        None => snapshot,
    })
}

fn installed_tier_dir(data_dir: &Path, entry: &JsonObject, tier: &str) -> Option<PathBuf> {
    let row = primary_row(entry, tier)?;
    let dir = tier_dir(data_dir, entry, tier)?;
    if !dir.join(DIT_COMPONENT).join("config.json").is_file() {
        return None;
    }
    let (repo, revision) = row_identity(&row)?;
    let snapshot = huggingface_pinned_snapshot_dir(data_dir, repo, revision)?;
    let complete = row
        .get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .all(|selector| {
            // Canonical Windows snapshots carry a verbatim (`\\?\`) prefix, which
            // filesystem globs cannot traverse. Match catalog selectors against relative
            // filenames, as Model Manager does, and keep the native path for file access.
            snapshot_tree_contains(&snapshot, &|path| {
                path.is_file()
                    && path.strip_prefix(&snapshot).is_ok_and(|relative| {
                        pattern_matches(selector, &relative.to_string_lossy().replace('\\', "/"))
                    })
            })
        });
    complete.then_some(dir)
}

/// The tier an unselected render loads on this host: the densest installed one.
pub fn installed_render_tier(entry: &JsonObject, data_dir: &Path) -> Option<&'static str> {
    TIERS
        .into_iter()
        .find(|tier| installed_tier_dir(data_dir, entry, tier).is_some())
}

pub fn minimax_h3_image_installed_render_tier(
    data_dir: &Path,
    entry: &Value,
) -> Option<&'static str> {
    installed_render_tier(entry.as_object()?, data_dir)
}

pub fn tier_of_dir(entry: &JsonObject, dir: &Path) -> Option<&'static str> {
    if entry.get("id").and_then(Value::as_str) != Some(MODEL_ID) {
        return None;
    }
    TIERS.into_iter().find(|tier| {
        let Some(row) = primary_row(entry, tier) else {
            return false;
        };
        let Some((repo, revision)) = row_identity(&row) else {
            return false;
        };
        let snapshot = match row_tier_subdir(&row) {
            Some(subdir) => {
                if dir.file_name().and_then(|name| name.to_str()) != Some(subdir.as_str()) {
                    return false;
                }
                dir.parent()
            }
            None => Some(dir),
        };
        snapshot.is_some_and(|snapshot| snapshot_names(snapshot, repo, revision))
    })
}

fn snapshot_names(snapshot: &Path, repo: &str, revision: &str) -> bool {
    let named = |path: Option<&Path>, want: &str| {
        path.and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .is_some_and(|name| name == want)
    };
    named(Some(snapshot), revision)
        && named(snapshot.parent(), "snapshots")
        && named(
            snapshot.parent().and_then(Path::parent),
            &format!("models--{}", repo.replace('/', "--")),
        )
}

pub fn explicit_tier_in(
    variant: Option<&str>,
    advanced: &JsonObject,
) -> Result<Option<&'static str>, String> {
    use crate::model_artifacts::artifact_selection::requested_runtime_variant_typed;
    use crate::payload_util::QuantSelection;
    let named = requested_runtime_variant_typed(
        variant,
        crate::image_request::authored_quant_tier(advanced),
        None,
    );
    if let Some(name) = named {
        return TIERS
            .into_iter()
            .find(|tier| *tier == name)
            .map(Some)
            .ok_or_else(|| {
                format!(
                    "{MODEL_ID} has no `{name}` tier; its tiers are {}",
                    TIERS.join(", ")
                )
            });
    }
    let bits = match crate::payload_util::quant_selection(advanced) {
        QuantSelection::Explicit(bits) | QuantSelection::Bound(bits) => bits,
        QuantSelection::Unselected | QuantSelection::Null => return Ok(None),
        QuantSelection::Malformed(value) => {
            return Err(format!(
                "{MODEL_ID} advanced.mlxQuantize must be an integer bit count, got {value}"
            ))
        }
    };
    let tier = requested_runtime_variant_typed(None, None, Some(bits));
    Ok(TIERS
        .into_iter()
        .find(|name| Some(*name) == tier.as_deref()))
}

pub fn render_tier_dir(payload: &JsonObject, data_dir: &Path) -> Result<Option<PathBuf>, String> {
    let entry = payload
        .get("modelManifestEntry")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{MODEL_ID} request has no catalog entry"))?;
    let empty = JsonObject::new();
    let advanced = payload
        .get("advanced")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    let variant = payload.get("variant").and_then(Value::as_str);
    resolve_tier_dir(entry, data_dir, explicit_tier_in(variant, advanced)?)
}

pub fn minimax_h3_image_render_tier_dir(
    data_dir: &Path,
    payload: &JsonObject,
) -> Result<Option<PathBuf>, String> {
    render_tier_dir(payload, data_dir)
}

pub fn resolve_tier_dir(
    entry: &JsonObject,
    data_dir: &Path,
    explicit: Option<&str>,
) -> Result<Option<PathBuf>, String> {
    let installed_dir = |tier: &str| installed_tier_dir(data_dir, entry, tier);
    if let Some(tier) = explicit {
        if let Some(dir) = installed_dir(tier) {
            return Ok(Some(dir));
        }
        let declared = primary_row(entry, tier).is_some();
        return Err(if declared {
            format!(
                "{MODEL_ID} tier {tier} is not installed; install it in Model Manager or pick an \
                 installed tier (an explicit tier selection is never substituted with another)"
            )
        } else {
            format!(
                "{MODEL_ID} tier {tier} is not published yet; pick an installed tier (an explicit \
                 tier selection is never substituted with another)"
            )
        });
    }
    Ok(TIERS.into_iter().find_map(installed_dir))
}

/// `component`'s co-requisite rows that install on THIS host's OS.
#[doc(hidden)]
pub fn co_requisite_rows<'a>(
    entry: &'a JsonObject,
    component: &'a str,
) -> impl Iterator<Item = &'a Value> + 'a {
    co_requisite_rows_for_os(entry, component, std::env::consts::OS)
}

/// `component`'s co-requisite rows visible on `os` (an `std::env::consts::OS` spelling).
///
/// The packed `q4`/`q8` text-encoder rows are platform-split: an MLX-affine row scoped to
/// `macos` and a Candle-native GGML twin scoped to `windows`/`linux`, with the same `variant`. The
/// job's catalog entry carries BOTH, so a lookup by `variant` alone takes whichever row is listed
/// first — the macOS one — and a CUDA worker loaded the MLX encoder the installer never fetches
/// for it. Rows without `platforms` apply everywhere.
#[doc(hidden)]
pub fn co_requisite_rows_for_os<'a>(
    entry: &'a JsonObject,
    component: &'a str,
    os: &'a str,
) -> impl Iterator<Item = &'a Value> + 'a {
    entry
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(move |row| {
            row.get("coRequisite").and_then(Value::as_bool) == Some(true)
                && row.get("componentId").and_then(Value::as_str) == Some(component)
                && download_visible_on_os(row, os)
        })
}

fn load_root(data_dir: &Path, entry: &JsonObject) -> Result<PathBuf, String> {
    let row = co_requisite_rows(entry, ROOT_COMPONENT)
        .next()
        .ok_or_else(|| {
            format!(
                "{MODEL_ID}: the catalog entry declares no `{ROOT_COMPONENT}` co-requisite — the \
                 model manifest entry is misconfigured"
            )
        })?;
    let (repo, revision) = row_identity(row).ok_or_else(|| {
        format!("{MODEL_ID}: the `{ROOT_COMPONENT}` co-requisite declares no repo/revision")
    })?;
    let root = huggingface_pinned_snapshot_dir(data_dir, repo, revision)
        .filter(|root| {
            root.join("vae_diffusers").join("config.json").is_file()
                && root.join("tokenizer").join("tokenizer.json").is_file()
        })
        .ok_or_else(|| {
            format!(
                "{MODEL_ID}: its image VAE and tokenizer ({repo}) are not installed — install \
                 {MODEL_ID} from the Model Manager"
            )
        })?;
    Ok(root)
}

fn text_encoder_dir(data_dir: &Path, entry: &JsonObject, tier: &str) -> Result<PathBuf, String> {
    text_encoder_dir_for_os(data_dir, entry, tier, std::env::consts::OS)
}

fn text_encoder_dir_for_os(
    data_dir: &Path,
    entry: &JsonObject,
    tier: &str,
    os: &str,
) -> Result<PathBuf, String> {
    let row = co_requisite_rows_for_os(entry, TEXT_ENCODER_COMPONENT, os)
        .find(|row| {
            row.get("variant")
                .and_then(Value::as_str)
                .is_some_and(|variant| variant.eq_ignore_ascii_case(tier))
        })
        .ok_or_else(|| {
            format!(
                "{MODEL_ID}: no `text_encoder` co-requisite is declared for the {tier} tier — the \
                 model manifest entry is misconfigured"
            )
        })?;
    let (repo, revision) = row_identity(row).ok_or_else(|| {
        format!("{MODEL_ID}: the {tier} `text_encoder` co-requisite declares no repo/revision")
    })?;
    let subdir = row
        .get("subdir")
        .and_then(Value::as_str)
        .unwrap_or(TEXT_ENCODER_COMPONENT);
    let dir = huggingface_pinned_snapshot_dir(data_dir, repo, revision)
        .map(|snapshot| safe_join(&snapshot, subdir))
        .transpose()?
        .filter(|dir| dir.join("config.json").is_file())
        .ok_or_else(|| {
            format!(
                "{MODEL_ID}: its {tier} text encoder ({repo}/{subdir}, shared with MiniMax-H3) is \
                 not installed — install {MODEL_ID}'s {tier} tier from the Model Manager"
            )
        })?;
    Ok(dir)
}

pub fn attach_components_in(
    mut spec: LoadSpec,
    entry: &JsonObject,
    data_dir: &Path,
) -> Result<LoadSpec, String> {
    let WeightsSource::Dir(dir) = &spec.weights else {
        return Err(format!(
            "{MODEL_ID}: expected a resolved tier directory, not a single file"
        ));
    };
    let tier_directory = dir.clone();
    let tier = tier_of_dir(entry, &tier_directory).ok_or_else(|| {
        format!(
            "{MODEL_ID}: {} is not one of this model's declared tier directories",
            tier_directory.display()
        )
    })?;
    let root = load_root(data_dir, entry)?;
    let text_encoder = text_encoder_dir(data_dir, entry, tier)?;
    spec.weights = WeightsSource::Dir(root);
    spec.quantize = tier_quant(tier);
    let mut spec = spec.with_component(TEXT_ENCODER_COMPONENT, WeightsSource::Dir(text_encoder));
    if tier != "bf16" {
        spec = spec.with_component(
            DIT_COMPONENT,
            WeightsSource::Dir(tier_directory.join(DIT_COMPONENT)),
        );
    }
    Ok(spec)
}

fn builtin_entry_for_os() -> Result<JsonObject, String> {
    let mut entry = builtin_model_entry(MODEL_ID)
        .cloned()
        .map(Value::Object)
        .ok_or_else(|| format!("{MODEL_ID} has no builtin catalog entry"))?;
    retain_downloads_for_os(&mut entry, std::env::consts::OS);
    entry
        .as_object()
        .cloned()
        .ok_or_else(|| format!("{MODEL_ID} catalog entry is not an object"))
}

pub fn training_load_spec(data_dir: &Path, explicit: Option<&str>) -> Result<LoadSpec, String> {
    let entry = builtin_entry_for_os()?;
    training_load_spec_in(&entry, data_dir, explicit)
}

pub fn training_load_spec_in(
    entry: &JsonObject,
    data_dir: &Path,
    explicit: Option<&str>,
) -> Result<LoadSpec, String> {
    let tier_directory = resolve_tier_dir(entry, data_dir, explicit)?.ok_or_else(|| {
        format!(
            "{MODEL_ID} training needs an installed tier — install {MODEL_ID} from the Model \
             Manager"
        )
    })?;
    attach_components_in(
        LoadSpec::new(WeightsSource::Dir(tier_directory)),
        entry,
        data_dir,
    )
}

pub fn training_base(
    data_dir: &Path,
    explicit: Option<&str>,
) -> Result<(&'static str, PathBuf), String> {
    let entry = builtin_entry_for_os()?;
    training_base_in(&entry, data_dir, explicit)
}

pub fn training_base_in(
    entry: &JsonObject,
    data_dir: &Path,
    explicit: Option<&str>,
) -> Result<(&'static str, PathBuf), String> {
    training_load_spec_in(entry, data_dir, explicit)?;
    let dir = resolve_tier_dir(entry, data_dir, explicit)?.ok_or_else(|| {
        format!(
            "{MODEL_ID} training needs an installed tier — install {MODEL_ID} from the Model \
             Manager"
        )
    })?;
    let tier = tier_of_dir(entry, &dir).ok_or_else(|| {
        format!(
            "{MODEL_ID}: {} is not one of this model's declared tier directories",
            dir.display()
        )
    })?;
    Ok((tier, dir))
}

pub fn minimax_h3_image_training_base(
    data_dir: &Path,
    config: &TrainingConfig,
) -> Result<(&'static str, PathBuf), String> {
    let tier = minimax_h3_image_base_tier(&config.advanced)?;
    training_base(data_dir, tier)
}

pub fn minimax_h3_image_training_install_refusal(
    data_dir: &Path,
    config: &TrainingConfig,
) -> Option<String> {
    minimax_h3_image_training_base(data_dir, config).err()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_snapshot_paths_resolve_installed_tiers_without_substitution() {
        let temp = tempfile::tempdir().unwrap();
        // Literal glob metacharacters in the cache root must not become selectors.
        let hub = temp.path().join("cache [models]");
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let snapshot = hub
            .join("models--fixture--h3-image/snapshots")
            .join(revision);
        for file in [
            "q8/transformer_diffusers/config.json",
            "q8/transformer_diffusers/model.safetensors",
            "transformer_diffusers/config.json",
        ] {
            let path = snapshot.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"fixture").unwrap();
        }
        // On Windows this is the verbatim path returned by confined source discovery.
        let hub = std::fs::canonicalize(hub).unwrap();
        let snapshot = std::fs::canonicalize(snapshot).unwrap();
        let _cache =
            crate::hf_home::test_support::CacheRootGuard::new(temp.path().to_path_buf(), hub);
        let entry = json!({"id": MODEL_ID, "downloads": [
            {"provider":"huggingface", "repo":"fixture/h3-image", "revision":revision,
             "variant":"bf16", "files":["transformer_diffusers/*", "pdd_fused_heads.safetensors"]},
            {"provider":"huggingface", "repo":"fixture/h3-image", "revision":revision,
             "variant":"q8", "files":["q8/transformer_diffusers/*"]},
            {"provider":"huggingface", "repo":"fixture/h3-image", "revision":revision,
             "variant":"q4", "files":["q4/transformer_diffusers/*"]}
        ]});
        let entry = entry.as_object().unwrap();
        assert_eq!(
            resolve_tier_dir(entry, temp.path(), Some("q8")).unwrap(),
            Some(snapshot.join("q8"))
        );
        assert_eq!(installed_render_tier(entry, temp.path()), Some("q8"));
        assert!(resolve_tier_dir(entry, temp.path(), Some("q4"))
            .unwrap_err()
            .contains("q4 is not installed"));
        // Q4 must remain loadable after source discovery starts returning canonical
        // app-owned cache paths, just like Q8. Both tiers share the same resolver.
        let q4 = snapshot.join("q4/transformer_diffusers");
        std::fs::create_dir_all(&q4).unwrap();
        std::fs::write(q4.join("config.json"), b"fixture").unwrap();
        std::fs::write(q4.join("model.safetensors"), b"fixture").unwrap();
        assert_eq!(
            resolve_tier_dir(entry, temp.path(), Some("q4")).unwrap(),
            Some(snapshot.join("q4"))
        );
        // A partial bf16 install must not displace q8; exact-file selectors still apply.
        assert!(resolve_tier_dir(entry, temp.path(), Some("bf16")).is_err());
        std::fs::write(snapshot.join("pdd_fused_heads.safetensors"), b"fixture").unwrap();
        assert_eq!(installed_render_tier(entry, temp.path()), Some("bf16"));
        std::fs::remove_file(snapshot.join("q8/transformer_diffusers/config.json")).unwrap();
        assert!(resolve_tier_dir(entry, temp.path(), Some("q8")).is_err());
    }

    /// The packed text encoder is platform-split: the shipped entry declares an MLX-affine row for
    /// macOS and a Candle-native GGML twin for Windows/Linux under the SAME `variant`, and the job
    /// carries both. Each OS must load its own row, never the other's, even when only the other
    /// OS's encoder happens to be on disk.
    #[test]
    fn the_packed_text_encoder_resolves_this_oss_row() {
        fn te_rows<'a>(entry: &'a JsonObject, tier: &str, os: &'static str) -> Vec<&'a Value> {
            co_requisite_rows_for_os(entry, TEXT_ENCODER_COMPONENT, os)
                .filter(|row| row["variant"] == tier)
                .collect()
        }
        let entry = builtin_model_entry(MODEL_ID).unwrap().clone();
        let te_row = |tier: &str, os: &'static str| te_rows(&entry, tier, os);
        for tier in ["q8", "q4"] {
            let [mac] = te_row(tier, "macos")[..] else {
                panic!("one macOS {tier} text-encoder row")
            };
            let [windows] = te_row(tier, "windows")[..] else {
                panic!("one Windows {tier} text-encoder row")
            };
            assert_eq!(te_row(tier, "linux"), vec![windows]);
            assert_eq!(mac["repo"], "SceneWorks/minimax-h3-mlx");
            assert_eq!(windows["repo"], "SceneWorks/minimax-h3-candle");
        }

        let temp = tempfile::tempdir().unwrap();
        let hub = temp.path().join("hub");
        std::fs::create_dir_all(&hub).unwrap();
        // Snapshot discovery answers canonical (verbatim on Windows) paths; build the same form.
        let hub = std::fs::canonicalize(hub).unwrap();
        let _cache = crate::hf_home::test_support::CacheRootGuard::new(
            temp.path().to_path_buf(),
            hub.clone(),
        );
        let install = |row: &Value| {
            let (repo, revision) = row_identity(row).unwrap();
            let dir = hub
                .join(format!("models--{}", repo.replace('/', "--")))
                .join("snapshots")
                .join(revision)
                .join(row["subdir"].as_str().unwrap());
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), b"{}").unwrap();
            dir
        };
        let resolve = |os: &str| text_encoder_dir_for_os(temp.path(), &entry, "q8", os);

        // Only the macOS (MLX) encoder on disk: macOS loads it; Windows refuses rather than
        // loading the other platform's format, and names the repo it needs.
        let mlx = install(te_row("q8", "macos")[0]);
        assert_eq!(resolve("macos").unwrap(), mlx);
        let refused = resolve("windows").unwrap_err();
        assert!(
            refused.contains("SceneWorks/minimax-h3-candle") && refused.contains("not installed"),
            "{refused}"
        );

        // Both on disk (a box that has installed on both OSes): each OS takes its own.
        let candle = install(te_row("q8", "windows")[0]);
        assert_eq!(resolve("windows").unwrap(), candle);
        assert_eq!(resolve("linux").unwrap(), candle);
        assert_eq!(resolve("macos").unwrap(), mlx);
    }
}
