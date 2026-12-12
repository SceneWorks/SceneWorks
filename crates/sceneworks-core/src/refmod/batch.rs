//! Batch RefMod creation (SW-6061): one `ref_mod_batch_create` job builds one RefMod per selected
//! training dataset, with a shared recipe and per-item names.
//!
//! Every layer shares the rules here: the request shape the API validates and the worker re-checks,
//! the per-item state the worker records in the job's per-item results (`job_result_items`, keyed
//! by the item's RefMod id), and the item fingerprint that decides whether a retried batch may keep
//! an item a previous attempt already published.
//!
//! An item's RefMod id is minted by the API when the batch is queued and rides the payload, so a
//! retry (which replays the payload) re-publishes and re-registers every item under the same id —
//! never a second catalog entry. A retry keeps an earlier attempt's output only when the item's
//! fingerprint ([`refmod_extract_fingerprint`]: the source and mask file digests, the mask layout,
//! the load caps, the effective recipe, the VAE, the backend and the engine revision) is unchanged
//! and the artifact on disk still has the digest that attempt recorded; anything else is extracted
//! again from scratch.

use super::sources::RefModMaskSpec;
use super::{validate_refmod_id, RefModError, RefModExtractRequest, RefModRecipe};
use crate::contracts::JobStatus;
use gen_core::refmod::RefModFolderOptions;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Most datasets one batch may turn into RefMods.
pub const REFMOD_BATCH_MAX_ITEMS: usize = 64;

/// The fingerprint scheme; bump it when the fingerprinted fields change so an older record never
/// matches a newer computation.
const FINGERPRINT_VERSION: u32 = 1;

const ITEMS_FIELD: &str = "items";
const MASK_FIELD: &str = "mask";

/// One item's state in the job's per-item results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RefModBatchItemStatus {
    /// Not started yet.
    Pending,
    /// Being prepared, decoded or extracted.
    Running,
    /// Published and registered in the catalog (`refModId`, `artifactSha256`, `fingerprint`).
    Succeeded,
    /// Refused or failed (`error`); the other items still run.
    Failed,
    /// Not finished because the batch was canceled.
    Canceled,
    /// Not finished because the batch stopped (worker lost, batch failed).
    Interrupted,
}

impl RefModBatchItemStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Canceled => "canceled",
            Self::Interrupted => "interrupted",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "pending" => Self::Pending,
            "running" => Self::Running,
            "succeeded" => Self::Succeeded,
            "failed" => Self::Failed,
            "canceled" => Self::Canceled,
            "interrupted" => Self::Interrupted,
            _ => return None,
        })
    }

    /// Whether the item reached an outcome of its own (as opposed to waiting or running).
    pub fn is_settled(self) -> bool {
        !matches!(self, Self::Pending | Self::Running)
    }
}

/// One dataset of a batch, as the API queued it: the RefMod id it publishes under, the dataset (and
/// its chosen items, when not every one) and the full recipe (the shared recipe under this item's name).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModBatchItem {
    pub ref_mod_id: String,
    pub dataset_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_ids: Option<Vec<String>>,
    #[serde(default)]
    pub dataset_name: String,
    pub recipe: RefModRecipe,
}

/// Refuse a batch shape no layer can run: no datasets, more than [`REFMOD_BATCH_MAX_ITEMS`], a
/// dataset listed twice (it would publish the same RefMod twice under two ids), a blank or padded
/// dataset id, or a per-source mask (its asset list is per source, and every dataset has its own
/// sources). A broadcast mask and dataset subject masks apply to every dataset alike.
pub fn validate_refmod_batch_shape(
    dataset_ids: &[&str],
    mask: Option<&RefModMaskSpec>,
) -> Result<(), RefModError> {
    if dataset_ids.is_empty() {
        return Err(RefModError::new(
            ITEMS_FIELD,
            "items must list at least one training dataset",
        ));
    }
    if dataset_ids.len() > REFMOD_BATCH_MAX_ITEMS {
        return Err(RefModError::new(
            ITEMS_FIELD,
            format!("items must list at most {REFMOD_BATCH_MAX_ITEMS} datasets"),
        ));
    }
    for (index, id) in dataset_ids.iter().enumerate() {
        if id.trim().is_empty() || id.trim() != *id {
            return Err(RefModError::new(
                ITEMS_FIELD,
                format!("items[{index}].datasetId must be a dataset id"),
            ));
        }
        if dataset_ids[..index].contains(id) {
            return Err(RefModError::new(
                ITEMS_FIELD,
                format!("dataset {id} is listed more than once; each dataset makes one RefMod"),
            ));
        }
    }
    if let Some(RefModMaskSpec::PerSource { .. }) = mask {
        return Err(RefModError::new(
            MASK_FIELD,
            "a batch cannot use a perSource mask: each dataset has its own sources. Use \
             datasetSubjectMasks (each item's own subject mask) or a broadcast mask",
        ));
    }
    Ok(())
}

/// Parse and check a queued batch's `items` (worker side): the API's shape rules plus each item's
/// RefMod id, which must be valid and unique.
pub fn parse_refmod_batch_items(
    items: Option<&Value>,
    mask: Option<&RefModMaskSpec>,
) -> Result<Vec<RefModBatchItem>, RefModError> {
    let items: Vec<RefModBatchItem> = serde_json::from_value(items.cloned().unwrap_or(Value::Null))
        .map_err(|error| {
            RefModError::new(
                ITEMS_FIELD,
                format!("a RefMod batch needs items: [{{refModId, datasetId, recipe}}] ({error})"),
            )
        })?;
    let dataset_ids: Vec<&str> = items.iter().map(|item| item.dataset_id.as_str()).collect();
    validate_refmod_batch_shape(&dataset_ids, mask)?;
    for (index, item) in items.iter().enumerate() {
        validate_refmod_id(&item.ref_mod_id).map_err(|error| {
            RefModError::new(ITEMS_FIELD, format!("items[{index}]: {}", error.message))
        })?;
        if items[..index]
            .iter()
            .any(|other| other.ref_mod_id == item.ref_mod_id)
        {
            return Err(RefModError::new(
                ITEMS_FIELD,
                format!("items[{index}] repeats RefMod id {}", item.ref_mod_id),
            ));
        }
        if super::sanitize_refmod_name(&item.recipe.name).is_empty() {
            return Err(RefModError::new(
                ITEMS_FIELD,
                format!("items[{index}] has no RefMod name"),
            ));
        }
    }
    Ok(items)
}

/// The fingerprint of one fully prepared extraction: everything that decides the bytes it
/// publishes. Two attempts with the same fingerprint would extract the same RefMod, so a retry may
/// keep the earlier artifact; any change (a dataset image edited, added or removed, a mask redrawn,
/// another recipe, load cap, VAE, backend or engine revision) gives a different fingerprint.
pub fn refmod_extract_fingerprint(
    request: &RefModExtractRequest,
    load: &RefModFolderOptions,
) -> String {
    let canonical = json!({
        "version": FINGERPRINT_VERSION,
        "sources": request
            .sources
            .iter()
            .map(|source| json!({
                "origin": source.origin,
                "sha256": source.sha256,
                "format": source.format,
            }))
            .collect::<Vec<_>>(),
        "mask": request.mask.as_ref().map(|mask| json!({
            "spec": mask.spec,
            "images": mask
                .images
                .iter()
                .map(|image| json!({"origin": image.origin, "sha256": image.sha256}))
                .collect::<Vec<_>>(),
        })),
        "load": load,
        "recipe": request.recipe,
        "vae": request.vae,
        "backend": request.backend,
        "engineRevision": crate::inference_provenance::INFERENCE_REVISION,
    });
    crate::hashing::sha256_bytes(canonical.to_string().as_bytes())
}

/// What an item that never settled becomes once its batch is over: canceled when the batch was
/// canceled, interrupted when it failed or lost its worker. `None` while the batch still runs (or
/// completed, where every item settled).
pub fn unsettled_item_outcome(job_status: &JobStatus) -> Option<RefModBatchItemStatus> {
    match job_status {
        JobStatus::Canceled => Some(RefModBatchItemStatus::Canceled),
        JobStatus::Failed | JobStatus::Interrupted => Some(RefModBatchItemStatus::Interrupted),
        _ => None,
    }
}

/// Present a stored item of a batch in `job_status`: a pending or running item of a batch that is
/// over reads as [`unsettled_item_outcome`], so a reader never sees an item "running" in a batch
/// that stopped (a cancel or a lost worker can end the batch before it records every item).
pub fn settle_batch_item_for_read(item: &mut Value, job_status: &JobStatus) {
    let Some(outcome) = unsettled_item_outcome(job_status) else {
        return;
    };
    let settled = item
        .get("status")
        .and_then(Value::as_str)
        .and_then(RefModBatchItemStatus::parse)
        .is_some_and(RefModBatchItemStatus::is_settled);
    if !settled {
        item["status"] = json!(outcome.as_str());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dataset(id: &str) -> Value {
        json!({"refModId": format!("refmod_{id}"), "datasetId": id, "datasetName": id,
               "recipe": RefModRecipe::identity(id)})
    }

    #[test]
    fn the_batch_shape_is_refused_before_anything_runs() {
        let shape = |ids: &[&str], mask: Option<RefModMaskSpec>| {
            validate_refmod_batch_shape(ids, mask.as_ref()).map_err(|error| error.message)
        };
        assert!(shape(&[], None).unwrap_err().contains("at least one"));
        let many: Vec<String> = (0..=REFMOD_BATCH_MAX_ITEMS)
            .map(|i| format!("ds{i}"))
            .collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        assert!(shape(&many, None).unwrap_err().contains("at most 64"));
        assert!(shape(&["a", "a"], None)
            .unwrap_err()
            .contains("more than once"));
        assert!(shape(&[" a"], None).unwrap_err().contains("datasetId"));
        let per_source = RefModMaskSpec::PerSource {
            asset_ids: vec!["m".to_owned()],
        };
        assert!(shape(&["a"], Some(per_source))
            .unwrap_err()
            .contains("perSource"));
        assert!(shape(&["a", "b"], Some(RefModMaskSpec::DatasetSubjectMasks {})).is_ok());
        assert!(shape(
            &["a"],
            Some(RefModMaskSpec::Broadcast {
                asset_id: "m".to_owned()
            })
        )
        .is_ok());
    }

    #[test]
    fn queued_items_need_unique_valid_ids_and_names() {
        let items = parse_refmod_batch_items(Some(&json!([dataset("a"), dataset("b")])), None)
            .expect("valid items");
        assert_eq!(items.len(), 2);
        assert_eq!(items[1].ref_mod_id, "refmod_b");
        let mut repeated = dataset("b");
        repeated["refModId"] = json!("refmod_a");
        let error =
            parse_refmod_batch_items(Some(&json!([dataset("a"), repeated])), None).unwrap_err();
        assert!(error.message.contains("repeats RefMod id"), "{error}");
        let mut bad = dataset("a");
        bad["refModId"] = json!("../escape");
        assert!(parse_refmod_batch_items(Some(&json!([bad])), None).is_err());
        let mut unnamed = dataset("a");
        unnamed["recipe"] = serde_json::to_value(RefModRecipe::identity("  ")).unwrap();
        assert!(parse_refmod_batch_items(Some(&json!([unnamed])), None)
            .unwrap_err()
            .message
            .contains("no RefMod name"));
        assert!(parse_refmod_batch_items(None, None).is_err());
    }

    #[test]
    fn unsettled_items_of_a_finished_batch_read_as_its_outcome() {
        let read = |status: &str, job: JobStatus| {
            let mut item = json!({"itemId": "refmod_a", "status": status});
            settle_batch_item_for_read(&mut item, &job);
            item["status"].as_str().unwrap().to_owned()
        };
        assert_eq!(read("running", JobStatus::Canceled), "canceled");
        assert_eq!(read("pending", JobStatus::Interrupted), "interrupted");
        assert_eq!(read("pending", JobStatus::Failed), "interrupted");
        // A settled item keeps its own outcome, and a running batch shows its items as they are.
        assert_eq!(read("succeeded", JobStatus::Canceled), "succeeded");
        assert_eq!(read("failed", JobStatus::Interrupted), "failed");
        assert_eq!(read("running", JobStatus::Running), "running");
    }
}
