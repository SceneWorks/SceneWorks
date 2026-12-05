//! A generation request's RefMod fields (`refModIds`, `refModComposition`), read and checked the
//! same way for a video request and an H3-Image request, by the API, the sidecars and the worker.

use super::{ref_mod_admission_error, ref_mod_selections_error, RefModSelection};
use crate::contracts::JsonObject;
use serde_json::Value;

/// `refModIds` as typed selections, in order. An entry that is not a well-formed selection object
/// is never guessed at; it is left out here, and [`ref_mod_ids_payload_error`] refuses such a
/// payload on every path that reads it — submission, replay and the worker funnel — so a dropped
/// RefMod never renders silently.
pub fn payload_ref_mod_selections(payload: &JsonObject) -> Vec<RefModSelection> {
    payload
        .get("refModIds")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| serde_json::from_value(entry.clone()).ok())
                .collect()
        })
        .unwrap_or_default()
}

/// The authored `refModComposition` object, when the payload carries one.
pub fn payload_ref_mod_composition(payload: &JsonObject) -> Option<JsonObject> {
    payload
        .get(super::REF_MOD_COMPOSITION_FIELD)
        .and_then(Value::as_object)
        .cloned()
}

/// The actionable refusal for a `refModIds` value the typed parse cannot read whole: not a list,
/// or an entry that is not a `{ id, strength?, options?, artifactSha256?, name? }` object. `None` when it
/// is absent, `null` or every entry parses (the selection rules themselves — unique ids, strength
/// range — are [`ref_mod_selections_error`]'s).
pub fn ref_mod_ids_payload_error(payload: &JsonObject) -> Option<String> {
    let value = payload.get("refModIds").filter(|value| !value.is_null())?;
    let Some(entries) = value.as_array() else {
        return Some(
            "refModIds must be a list of { id, strength?, options?, artifactSha256?, name? } RefMod \
             selections"
                .to_owned(),
        );
    };
    let readable = payload_ref_mod_selections(payload).len();
    if readable == entries.len() {
        return None;
    }
    let (index, reason) = entries
        .iter()
        .enumerate()
        .find_map(|(index, entry)| {
            serde_json::from_value::<RefModSelection>(entry.clone())
                .err()
                .map(|error| (index, error.to_string()))
        })
        .unwrap_or((0, "unreadable".to_owned()));
    Some(format!(
        "refModIds[{index}] is not a RefMod selection {{ id: string, strength?: number, options?: \
         object, artifactSha256?: string }} ({reason}); only {readable} of {} entries can be \
         read. Fix or remove that entry and submit again — a RefMod is never dropped silently.",
        entries.len()
    ))
}

/// The RefMod fields of one typed request, borrowed: what the shared checks and the worker's loader
/// read, whichever kind of request carries them.
#[derive(Debug, Clone, Copy)]
pub struct RefModRequest<'a> {
    pub model: &'a str,
    pub model_manifest_entry: &'a JsonObject,
    pub selections: &'a [RefModSelection],
    /// Why `refModIds` could not be read whole, when it could not.
    pub selections_error: Option<&'a str>,
    pub composition: Option<&'a JsonObject>,
}

impl<'a> From<&'a crate::video_request::VideoRequest> for RefModRequest<'a> {
    fn from(request: &'a crate::video_request::VideoRequest) -> Self {
        Self {
            model: &request.model,
            model_manifest_entry: &request.model_manifest_entry,
            selections: &request.ref_mod_ids,
            selections_error: request.ref_mod_ids_error.as_deref(),
            composition: request.ref_mod_composition.as_ref(),
        }
    }
}

impl<'a> From<&'a crate::image_request::ImageRequest> for RefModRequest<'a> {
    fn from(request: &'a crate::image_request::ImageRequest) -> Self {
        Self {
            model: &request.model,
            model_manifest_entry: &request.model_manifest_entry,
            selections: &request.ref_mod_ids,
            selections_error: request.ref_mod_ids_error.as_deref(),
            composition: request.ref_mod_composition.as_ref(),
        }
    }
}

impl RefModRequest<'_> {
    /// Every rule that needs no artifact: the payload was read whole, the selection shape, the
    /// model's `limits.maxRefMods` (0 for every model but the MiniMax-H3 entries), no composition on
    /// a model that takes no RefMods, and the per-RefMod options and composition parsed into the
    /// engine types. Geometry-dependent rules run where the artifacts are loaded.
    pub fn error(&self) -> Option<String> {
        let composition = self.composition.cloned().map(Value::Object);
        self.selections_error
            .map(str::to_owned)
            .or_else(|| ref_mod_selections_error(self.selections))
            .or_else(|| {
                ref_mod_admission_error(
                    self.model,
                    self.selections.len(),
                    composition.as_ref(),
                    self.model_manifest_entry,
                )
                .map(|(_, message)| message)
            })
            .or_else(|| super::compose::request_entry_options(self.selections).err())
            .or_else(|| super::compose::request_composition(self.composition).err())
    }
}
