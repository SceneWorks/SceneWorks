//! The MiniMax-H3-Image reference slots a request's RefMods take (SW-7367, SW-7368).
//!
//! H3-Image packs its native reference images first, one slot each, then one slot per RefMod latent
//! frame per copy, within [`gen_core::h3_image::MAX_REFERENCES`] combined slots. The engine decides
//! this from geometry alone (`gen_core_h3::h3_image_refmod::plan_image_slots`), so submission, the
//! composition preview and the worker all ask it and cannot disagree with the render. This module
//! only names an overflowing RefMod as the user knows it: the engine knows its request index.

use super::compose::{
    self, RefModCompositionPreview, RefModGeometry, RefModHintSource, RefModImageSlotsPreview,
    ResolvedRefMods,
};
use super::RefModSelection;
use crate::contracts::JsonObject;
use gen_core::h3_image::{H3ImageRefusal, MAX_REFERENCES};
pub use gen_core_h3::h3_image_refmod::{native_reference_tokens, H3ImageSlots};
use gen_core_h3::h3_schedule::SigmaSchedule;

/// The slots `selections` (with `resolved` from [`compose::resolve_ref_mods`]) take beside `native`
/// reference images, or the refusal naming the RefMod that goes over. `geometries` and `labels` (how
/// the user knows each RefMod, [`super::refmod_entry_label`]) are indexed like `selections`.
pub fn image_ref_mod_slots(
    model: &str,
    selections: &[RefModSelection],
    resolved: &ResolvedRefMods,
    geometries: &[RefModGeometry],
    labels: &[String],
    native: usize,
) -> Result<H3ImageSlots, String> {
    let entries = compose::stack_entries(selections, geometries, &resolved.options);
    gen_core_h3::h3_image_refmod::plan_image_slots(native, &entries, resolved.composition.as_ref())
        .map_err(|error| {
            let error = error.to_string();
            slot_overflow(&error, geometries, native)
                .map(|(entry, needed, used)| {
                    let label = labels
                        .get(entry)
                        .cloned()
                        .unwrap_or_else(|| format!("refModIds[{entry}]"));
                    format!(
                        "RefMod {label} needs {needed} of {model}'s {MAX_REFERENCES} reference \
                         slots (one per latent frame, for each copy), but {used} are already taken \
                         ({native} by reference images, {} by RefMods). Remove reference images, \
                         RefMods or copies, or use a RefMod with fewer frames.",
                        used - native
                    )
                })
                .unwrap_or(error)
        })
}

/// The RefMod index, slots needed and slots used of the engine's overflow refusal. The engine's
/// error type carries only text, so this finds the refusal that renders as `error`.
fn slot_overflow(
    error: &str,
    geometries: &[RefModGeometry],
    native: usize,
) -> Option<(usize, usize, usize)> {
    geometries.iter().enumerate().find_map(|(refmod, g)| {
        let needed = g.frames;
        (native..=MAX_REFERENCES).find_map(|used| {
            let refusal = H3ImageRefusal::RefModSlots {
                refmod,
                needed,
                used,
                native,
            };
            (gen_core::Error::from(refusal).to_string() == error).then_some((refmod, needed, used))
        })
    })
}

/// A draft H3-Image request for [`preview_image_composition`], every slice indexed like
/// `selections`.
pub struct ImageCompositionDraft<'a> {
    pub model: &'a str,
    pub selections: &'a [RefModSelection],
    pub geometries: &'a [RefModGeometry],
    pub sources: &'a [RefModHintSource],
    pub labels: &'a [String],
    pub composition: Option<&'a JsonObject>,
    /// How many native reference images the request carries.
    pub native: usize,
    /// What they add, or `None` while an image's size is not known.
    pub native_tokens: Option<u64>,
    /// The request's scheduler name (`advanced.scheduler`); absent, blank or `default` is the
    /// published grid. Surrounding spaces are ignored, as the worker ignores them.
    pub scheduler: Option<&'a str>,
}

/// [`compose::preview_composition`] for H3-Image: the slots the engine packs, only the blocks that
/// take one, and the mix the denoising-step curve gives every slot at each step.
pub fn preview_image_composition(
    draft: ImageCompositionDraft<'_>,
) -> Result<RefModCompositionPreview, String> {
    let resolved =
        compose::resolve_ref_mods(draft.selections, draft.geometries, draft.composition)?;
    let slots = image_ref_mod_slots(
        draft.model,
        draft.selections,
        &resolved,
        draft.geometries,
        draft.labels,
        draft.native,
    )?;
    let step_mixes = slots
        .step_curve()
        .map(|_| {
            let scheduler = gen_core::h3_image::resolve_scheduler(
                draft
                    .scheduler
                    .map(str::trim)
                    .filter(|name| !name.is_empty() && *name != "default"),
            )
            .map_err(|error| error.to_string())?;
            SigmaSchedule::h3_image(scheduler)
                .map(|schedule| slots.step_mixes(schedule.timesteps()))
                .map_err(|error| error.to_string())
        })
        .transpose()?;
    let mut per_ref_mod = vec![0; draft.selections.len()];
    for slot in slots.refmods() {
        per_ref_mod[slot.refmod] += 1;
    }
    compose::preview_resolved(
        draft.selections,
        draft.geometries,
        draft.sources,
        resolved,
        draft.native_tokens,
        Some((
            &slots,
            RefModImageSlotsPreview {
                total: slots.len(),
                cap: MAX_REFERENCES,
                native: slots.native(),
                per_ref_mod,
                step_mixes,
            },
        )),
    )
}

#[cfg(test)]
#[path = "image_slots_tests.rs"]
mod tests;
