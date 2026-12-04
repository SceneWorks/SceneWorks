//! Which of MiniMax-H3-Image's reference slots a request's RefMods take (SW-7367).
//!
//! H3-Image packs its native reference images first, one slot each, then one slot per RefMod latent
//! frame per copy, within one combined cap (the model's `limits.maxReferenceAssets`). The pinned
//! engine decides this in `gen_core_h3::h3_image_refmod::image_slots`, from loaded latents, and
//! names an overflowing RefMod by its request index. This module applies the same rule to geometry
//! alone, so submission refuses before anything loads and names the RefMod as the user knows it.
//! `image_slots_tests` pins the two equal.

use super::compose::{RefModComposition, RefModFrameCurve, RefModGeometry, ResolvedRefMods};
use gen_core::refmod::RefModBlockMix;

/// The reference slots each RefMod of a request takes, indexed like `refModIds`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageRefModSlots {
    pub per_ref_mod: Vec<usize>,
}

impl ImageRefModSlots {
    /// Every RefMod's slots together: what the request adds to its native references.
    pub fn total(&self) -> usize {
        self.per_ref_mod.iter().sum()
    }
}

/// The combined reference slots a model declares for native references and RefMods
/// (`limits.maxReferenceAssets`), or the engine's own cap when the entry declares none.
pub fn image_reference_slot_cap(model_manifest_entry: &crate::contracts::JsonObject) -> usize {
    sceneworks_options::image_limits::image_max_reference_assets(model_manifest_entry)
        .unwrap_or(gen_core::h3_image::MAX_REFERENCES)
}

/// [`super::RefModRequest::error`] for an image request, plus the refusal of a denoising-step curve:
/// every rule that needs no artifact.
pub fn image_ref_mod_request_error(request: super::RefModRequest<'_>) -> Option<String> {
    request.error().or_else(|| {
        let composition = super::compose::request_composition(request.composition).ok()?;
        image_step_curve_error(request.model, composition.as_ref())
    })
}

/// The refusal for a denoising-step curve on H3-Image, whose engine has none yet. A flat curve is
/// the same as no curve and is admitted.
pub fn image_step_curve_error(
    model: &str,
    composition: Option<&RefModComposition>,
) -> Option<String> {
    gen_core_h3::h3_refmod::composition_step_curve(composition).map(|_| {
        format!(
            "refModComposition.stepCurve: {model} does not support the RefMod denoising-step curve. \
             Remove stepCurve or set it flat (every other composition control works here), or \
             choose MiniMax-H3 (minimax_h3) or MiniMax-H3 References (minimax_h3_ref) for video."
        )
    })
}

/// Whether a RefMod's frame curve is zero at every frame, which removes it from a still image even
/// when it has one frame (H3 video ignores the curve there).
fn curve_is_zero_everywhere(curve: Option<&RefModFrameCurve>) -> bool {
    match curve {
        None => false,
        Some(RefModFrameCurve::Envelope { value, .. }) => *value <= 0.0,
        Some(RefModFrameCurve::ControlPoints { points }) => points.iter().all(|p| p[1] <= 0.0),
        Some(RefModFrameCurve::PerFrame { values }) => values.iter().all(|&v| v <= 0.0),
    }
}

/// The slots `resolved` (from [`super::compose::resolve_ref_mods`]) takes beside `native` reference
/// images, or the refusal naming the RefMod that goes over `cap`. `geometries` and `labels` (how the
/// user knows each RefMod, [`super::refmod_entry_label`]) are indexed like `refModIds`.
pub fn image_ref_mod_slots(
    model: &str,
    resolved: &ResolvedRefMods,
    geometries: &[RefModGeometry],
    labels: &[String],
    native: usize,
    cap: usize,
) -> Result<ImageRefModSlots, String> {
    if let Some(message) = image_step_curve_error(model, resolved.composition.as_ref()) {
        return Err(message);
    }
    let mut per_ref_mod = vec![0usize; geometries.len()];
    let mut used = native;
    for block in &resolved.resolution.blocks {
        let contributes =
            match &block.mix {
                RefModBlockMix::Uniform(strength) => *strength != 0.0,
                RefModBlockMix::PerFrame(strengths) => strengths.iter().any(|&s| s != 0.0),
            } && !curve_is_zero_everywhere(resolved.options[block.entry].frame_curve.as_ref());
        if !contributes {
            continue;
        }
        let needed = geometries[block.entry].frames;
        if used + needed > cap {
            let label = labels
                .get(block.entry)
                .cloned()
                .unwrap_or_else(|| format!("refModIds[{}]", block.entry));
            return Err(format!(
                "RefMod {label} needs {needed} of {model}'s {cap} reference slots (one per latent \
                 frame, for each copy), but {used} are already taken ({native} by reference images, \
                 {} by RefMods). Remove reference images, RefMods or copies, or use a RefMod with \
                 fewer frames.",
                used - native
            ));
        }
        used += needed;
        per_ref_mod[block.entry] += needed;
    }
    Ok(ImageRefModSlots { per_ref_mod })
}

#[cfg(test)]
#[path = "image_slots_tests.rs"]
mod tests;
