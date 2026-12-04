//! A request's saved RefMods as engine conditioning, for the MiniMax-H3 video lanes and the
//! MiniMax-H3-Image lane (SW-6056, SW-6058, SW-6059, SW-7367, SW-7368).

use crate::{Path, WorkerError, WorkerResult};
use gen_core::Conditioning;
use sceneworks_core::refmod::{
    compose::{RefModGeometry, ResolvedRefMods},
    RefModRequest, RefModSelection,
};

/// The request-level RefMod composition (SW-6059) for `H3Extension::refmods`, parsed from this
/// job's own payload into the engine type and passed through unchanged. `None` when the request
/// carries none (the identity composition). Pure: derived from the request alone, so no job can
/// inherit another job's composition.
pub(crate) fn minimax_h3_ref_mod_composition<'a>(
    request: impl Into<RefModRequest<'a>>,
) -> WorkerResult<Option<gen_core::refmod::RefModComposition>> {
    sceneworks_core::refmod::compose::request_composition(request.into().composition)
        .map_err(WorkerError::InvalidPayload)
}

/// The contributing RefMods of a request, loaded and resolved.
struct LoadedRefMods {
    /// One `Conditioning::RefModLatent` per RefMod, in request order, carrying the stored latent,
    /// the selection's strength and its per-RefMod options exactly as the request authored them:
    /// the engine resolver composes them with the request-level composition, nothing is pre-applied
    /// here. The engine packs RefMod rows after every native reference in list order.
    conditioning: Vec<Conditioning>,
    /// The contributing selections, which `geometries` and `labels` follow.
    selections: Vec<RefModSelection>,
    geometries: Vec<RefModGeometry>,
    /// How the user knows each RefMod: the name its file records and its id.
    labels: Vec<String>,
    resolved: ResolvedRefMods,
}

/// Load and validate every contributing RefMod the API pinned (SW-6058), then build its
/// conditioning. The worker never reads a RefMod catalog: each selection carries the id and the
/// `artifactSha256` the API verified at submission, and the artifact is located by id in the job's
/// project library (`<project>/refmods/<id>/<id>.safetensors`) or the global one
/// (`<data>/refmods/<id>/<id>.safetensors`) — ids are unique across both. The file's digest must
/// equal the pin (the one digest the worker computes), then the shared engine validator must
/// accept it. A RefMod deleted, moved, changed or corrupted since submission (or a selection the
/// API never pinned) is refused by id before any model load. A zero-strength selection is dropped
/// here, as the engine's resolver drops it first (before axes, copies and scrambling, so its
/// absence changes no other block), so the request, the partition check and the recorded task all
/// describe the same reference set. Each kept selection's per-RefMod options (SW-6059) ride on its
/// conditioning unchanged, and the composition is resolved once by the engine over the loaded
/// geometry, so a request the engine would refuse (an undefined axis, a per-frame curve of the
/// wrong length) is refused before any model load.
fn load_ref_mods(
    data_dir: &Path,
    project_path: Option<&Path>,
    request: RefModRequest<'_>,
) -> WorkerResult<LoadedRefMods> {
    let engine = sceneworks_core::refmod::linked_refmod_engine();
    let mut conditioning = Vec::with_capacity(request.selections.len());
    let mut kept = Vec::with_capacity(request.selections.len());
    let mut geometries = Vec::with_capacity(request.selections.len());
    let mut labels = Vec::with_capacity(request.selections.len());
    for (index, selection) in request.selections.iter().enumerate() {
        if !sceneworks_core::refmod::ref_mod_contributes(selection.strength) {
            continue;
        }
        let refuse = |detail: String| {
            WorkerError::InvalidPayload(format!(
                "RefMod {}: {detail} Remove it from refModIds to render without it.",
                selection.id
            ))
        };
        let options = sceneworks_core::refmod::compose::entry_options(index, selection)
            .map_err(WorkerError::InvalidPayload)?;
        let pin = selection
            .artifact_sha256
            .as_deref()
            .filter(|sha| sceneworks_core::refmod::is_artifact_sha256(sha))
            .ok_or_else(|| {
                refuse(
                    "the request carries no verified artifact digest (it was not submitted \
                     through the SceneWorks API); resubmit the render."
                        .to_owned(),
                )
            })?;
        let base = ref_mod_base_dir(data_dir, project_path, &selection.id);
        let loaded = sceneworks_core::refmod::load_catalogued_refmod_artifact(
            engine.as_ref(),
            base,
            &selection.id,
            &format!("'{}'", selection.id),
            Some(pin),
        )
        .map_err(|error| refuse(error.to_string()))?;
        let artifact = sceneworks_core::refmod::read_refmod_artifact(&loaded.bytes)
            .map_err(|error| refuse(format!("{error}.")))?;
        geometries.push(RefModGeometry::from(&loaded.facts));
        labels.push(sceneworks_core::refmod::refmod_entry_label(
            &serde_json::json!({ "name": loaded.facts.name }),
            &selection.id,
        ));
        kept.push(selection.clone());
        conditioning.push(Conditioning::RefModLatent {
            latent: artifact.latent,
            strength: selection.strength as f32,
            options,
        });
    }
    let resolved =
        sceneworks_core::refmod::compose::resolve_ref_mods(&kept, &geometries, request.composition)
            .map_err(WorkerError::InvalidPayload)?;
    Ok(LoadedRefMods {
        conditioning,
        selections: kept,
        geometries,
        labels,
        resolved,
    })
}

/// A video request's contributing RefMods as MiniMax-H3 conditioning, in request order.
pub(crate) fn load_minimax_h3_ref_mods<'a>(
    data_dir: &Path,
    project_path: Option<&Path>,
    request: impl Into<RefModRequest<'a>>,
) -> WorkerResult<Vec<Conditioning>> {
    Ok(load_ref_mods(data_dir, project_path, request.into())?.conditioning)
}

/// What a MiniMax-H3-Image request's RefMods and composition add to its native references (SW-7367,
/// SW-7368).
#[derive(Debug)]
pub(crate) struct ImageRefMods {
    conditioning: Vec<Conditioning>,
    composition: Option<gen_core::refmod::RefModComposition>,
    /// The reference slots the RefMods take: one per latent frame per copy. Zero when the request
    /// carries only a denoising-step curve over its native references. Only the MLX memory request
    /// names them; Candle's has no overlay list.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) slots: usize,
}

/// Values in one packed H3-Image latent row: 24 channels in 2x2 patches.
const IMAGE_PATCH_VALUES: u64 = 24 * 2 * 2;

/// Peak device bytes one more reference row costs the H3-Image DiT, for the memory ladder. It is
/// the engines' own denoise formula at H3's dimensions in bf16 (hidden 5376, attention 7168, feed
/// forward 14336, head 128, 24-channel 2x2 patches): the block's live activations
/// `(6·5376 + 5·7168 + 3·14336) · 2`, the rotary and patch rows, and the packed latent.
const IMAGE_REF_MOD_BYTES_PER_TOKEN: u64 = (6 * 5376 + 5 * 7168 + 3 * 14336) * 2 // activations
    + IMAGE_PATCH_VALUES * 16 // patch and packed latent rows
    + 128 * 8 // rotary
    + 2 * 7168 * 2 // attention keys and values
    + 4 * 24 * 4; // latent

/// What one image render conditions on.
pub(crate) struct ImageConditioning {
    /// The native references, then every RefMod in request order: the engine packs them that way.
    pub(crate) conditioning: Vec<Conditioning>,
    /// The request-level composition for `H3Extension::refmods`.
    pub(crate) composition: Option<gen_core::refmod::RefModComposition>,
}

/// The one place an image request's RefMods join its native references: both lanes render
/// what it returns.
pub(crate) fn condition_on_ref_mods(
    native: Vec<Conditioning>,
    ref_mods: Option<&ImageRefMods>,
) -> ImageConditioning {
    let mut conditioning = native;
    let Some(ref_mods) = ref_mods else {
        return ImageConditioning {
            conditioning,
            composition: None,
        };
    };
    conditioning.extend(ref_mods.conditioning.iter().cloned());
    ImageConditioning {
        conditioning,
        composition: ref_mods.composition.clone(),
    }
}

/// Load an image request's RefMods and composition beside its ordered reference images `natives`,
/// with what they add to the peak the memory ladder prices. `MemoryGeometry` counts only native
/// references (the engine checks that count against the request), so the lane charges the rest as
/// request workspace; the engine then prices the exact request before it runs. `None` and no
/// charge when no RefMod takes a slot and no denoising-step curve re-mixes a native reference, so a
/// request whose RefMods are all at strength 0 is exactly text-to-image. Refuses a missing, changed
/// or corrupt artifact and more than the engine's combined reference slots before any model loads.
pub(crate) fn load_image_ref_mods(
    data_dir: &Path,
    project_path: &Path,
    request: &sceneworks_core::image_request::ImageRequest,
    natives: &[gen_core::Image],
) -> WorkerResult<(Option<ImageRefMods>, u64)> {
    if request.ref_mod_ids.is_empty() && request.ref_mod_composition.is_none() {
        return Ok((None, 0));
    }
    let loaded = load_ref_mods(data_dir, Some(project_path), request.into())?;
    let slots = sceneworks_core::refmod::image_slots::image_ref_mod_slots(
        &request.model,
        &loaded.selections,
        &loaded.resolved,
        &loaded.geometries,
        &loaded.labels,
        natives.len(),
    )
    .map_err(WorkerError::InvalidPayload)?;
    let step_curve = slots.step_curve().is_some();
    if slots.refmods().is_empty() && !step_curve {
        return Ok((None, 0));
    }
    let tokens = slots.refmod_tokens() as u64;
    let mut workspace_bytes = tokens.saturating_mul(IMAGE_REF_MOD_BYTES_PER_TOKEN);
    if step_curve {
        workspace_bytes =
            workspace_bytes.saturating_add(step_curve_bytes(request, natives, tokens));
    }
    let ref_mods = ImageRefMods {
        conditioning: loaded.conditioning,
        composition: loaded.resolved.composition,
        slots: slots.refmods().len(),
    };
    Ok((Some(ref_mods), workspace_bytes))
}

/// What a denoising-step curve holds beside the ordinary render: the engine's own formula, over
/// every reference row and the canvas H3-Image generates on. It counts the blurred latents as held
/// through the denoise, which only the Candle lane does.
fn step_curve_bytes(
    request: &sceneworks_core::image_request::ImageRequest,
    natives: &[gen_core::Image],
    ref_mod_tokens: u64,
) -> u64 {
    use gen_core::h3_image::{generation_canvas, MIN_GENERATION_AREA_DEFAULT, SIZE_STRIDE};
    let native_tokens: u64 = natives
        .iter()
        .map(|image| {
            sceneworks_core::refmod::image_slots::native_reference_tokens(image.width, image.height)
                as u64
        })
        .sum();
    let (width, height) =
        generation_canvas(request.width, request.height, MIN_GENERATION_AREA_DEFAULT);
    gen_core_h3::h3_image_refmod::image_step_curve_bytes(
        native_tokens.saturating_add(ref_mod_tokens),
        u64::from(width / SIZE_STRIDE) * u64::from(height / SIZE_STRIDE),
        IMAGE_PATCH_VALUES,
        true,
    )
}

/// The library holding RefMod `id`: the job's project when its directory is there, else the global
/// library (whose missing artifact is then reported).
fn ref_mod_base_dir<'a>(data_dir: &'a Path, project_path: Option<&'a Path>, id: &str) -> &'a Path {
    project_path
        .filter(|project| {
            sceneworks_core::refmod::refmod_artifact_dir(project, id).is_ok_and(|dir| dir.exists())
        })
        .unwrap_or(data_dir)
}

/// RefMod files and selections for the video and image tests.
#[cfg(test)]
pub(crate) mod test_support {
    use crate::Path;
    use serde_json::{json, Value};

    /// The selection the API pins for RefMod `id` stored under `base` (SW-6058): its id, the strength
    /// and the verified digest of its file.
    pub(crate) fn pinned_ref_mod(base: &Path, id: &str, strength: Option<f64>) -> Value {
        let path = sceneworks_core::refmod::refmod_artifact_path(base, id).unwrap();
        let mut selection = json!({
            "id": id,
            "artifactSha256": sceneworks_core::hashing::sha256_bytes(&std::fs::read(path).unwrap()),
        });
        if let Some(strength) = strength {
            selection["strength"] = json!(strength);
        }
        selection
    }

    /// A real RefMod file (written by the inference writer) at `<base>/refmods/<id>/<id>.safetensors`
    /// (`base` = the data dir for the global library, a project root for a project library),
    /// `frames` latent frames of 2x4, returning the latent a reader gets back.
    pub(crate) fn write_test_ref_mod(
        data_dir: &Path,
        id: &str,
        frames: usize,
        fill: f32,
    ) -> gen_core::refmod::RefModLatentTensor {
        let shape = [24, frames, 2, 4];
        let latent = gen_core::refmod::RefModLatentTensor::new(
            shape,
            (0..shape.iter().product::<usize>())
                .map(|i| fill + i as f32 / 256.0)
                .collect(),
            gen_core::refmod::RefModSourceDtype::F16,
        )
        .unwrap();
        let meta = gen_core::refmod::RefModMeta::from_json_object(
            json!({"name": id, "kind": if frames > 1 { "video" } else { "image" }, "mode": "encode"})
                .as_object()
                .unwrap(),
            id,
            [shape[1], shape[2], shape[3]],
        )
        .unwrap();
        let artifact = gen_core::refmod::RefModArtifact::new(latent, meta).unwrap();
        let path = sceneworks_core::refmod::refmod_artifact_path(data_dir, id).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, artifact.to_safetensors_bytes()).unwrap();
        sceneworks_core::refmod::read_refmod_artifact(&std::fs::read(&path).unwrap())
            .unwrap()
            .latent
    }
}
