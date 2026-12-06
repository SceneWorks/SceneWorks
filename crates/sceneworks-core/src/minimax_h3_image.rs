//! Backend-neutral MiniMax-H3-Image tier discovery, installed-ness, and training base helpers
//! shared between `sceneworks-rust-api` and `sceneworks-worker`.

use std::path::{Path, PathBuf};

use gen_core::{LoadSpec, Quant, WeightsSource};
use serde_json::Value;

use crate::builtin_manifests::builtin_model_entry;
use crate::contracts::JsonObject;
use crate::hf_snapshot::huggingface_pinned_snapshot_dir;
use crate::model_artifacts::artifact_selection::{
    is_pending_artifact_download, model_download_for_variant, retain_downloads_for_os,
};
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

#[doc(hidden)]
pub fn primary_row(entry: &JsonObject, tier: &str) -> Option<Value> {
    model_download_for_variant(&entry_value(entry), tier)
        .filter(|row| !is_pending_artifact_download(row))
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
    let root = glob::Pattern::escape(&snapshot.to_string_lossy());
    let complete = row
        .get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .all(|selector| {
            glob::glob(&format!("{root}/{selector}"))
                .is_ok_and(|mut paths| paths.any(|path| path.is_ok_and(|path| path.is_file())))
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

#[doc(hidden)]
pub fn co_requisite_rows<'a>(
    entry: &'a JsonObject,
    component: &'a str,
) -> impl Iterator<Item = &'a Value> + 'a {
    entry
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(move |row| {
            row.get("coRequisite").and_then(Value::as_bool) == Some(true)
                && row.get("componentId").and_then(Value::as_str) == Some(component)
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
    let row = co_requisite_rows(entry, TEXT_ENCODER_COMPONENT)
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
