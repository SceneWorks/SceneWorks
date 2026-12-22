use super::adapters::resolve_prepared_adapters;
use super::adapters::PreparedAdapters;
use super::conditioning::non_empty;
use super::conditioning::pose_entries;
use super::events::consume_gen_events;
use super::krea_imported::imported_model_quant;
use super::krea_imported::resolve_krea_imported_base_tier;
use super::krea_imported::KREA_IMPORTED_DEFAULT_STEPS;
use super::krea_multiphase::request_has_multiphase;
#[cfg(not(target_os = "macos"))]
use super::prepare_cached_candle_base_floor;
use super::prompt_upsampling::PromptEnhance;
use super::resolve_seed;
#[cfg(not(target_os = "macos"))]
use super::routing::imported_base_snapshot_companions;
use super::routing::imported_generate_request_has_unsupported_shape;
use super::routing::imported_generate_request_has_unsupported_shape_resolved;
use super::sdxl_imported::resolve_sdxl_imported_component_cache_only;
use super::sdxl_imported::resolve_sdxl_ldm_tokenizer_root_cache_only;
#[cfg(target_os = "macos")]
use super::stream::drive_gen_items;
#[cfg(not(target_os = "macos"))]
use super::stream::drive_gen_items_reported;
#[cfg(not(target_os = "macos"))]
use super::stream::start_cached_gen_stream_after_cold_admission_with_placement_using;
#[cfg(target_os = "macos")]
use super::stream::start_cached_gen_stream_with_request_state_using;
#[cfg(not(target_os = "macos"))]
use super::stream::ColdLoadAdmission;
use super::stream::GenEvent;
use super::stream::GeneratedImage;
use super::CancelFlag;
use super::GenerationOutput;
use super::GenerationRequest;
use super::ImagePlan;
use super::ImageRequest;
use super::LoadSpec;
use super::Progress;
use super::Quant;
use super::WeightsSource;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;
// Plan-driven image route (epic 20398, sc-20634): the universal-import walking skeleton.
//
// A user image model whose manifest entry carries `importPlan.checkpointId` is backed by a
// persisted `ImportPlanV1` in the app's checkpoint plan store (`<data>/checkpoints/`), compiled from
// a linked library root by `sceneworks_core::checkpoint_plan_store`. This route:
//
//   1. resolves and re-verifies the plan (record ↔ plan agreement, approved root present, every
//      layer's bytes still the bytes the plan was compiled from) — every refusal is a typed
//      `CheckpointPlanError` surfaced with its stable `[checkpoint-plan:<code>]` prefix, raised
//      BEFORE any loader is constructed;
//   2. resolves the provider by family + source shape + operation through the live provider
//      registry's imported-model authority (`imported_model_descriptor`), so an unknown family or
//      an unbound backend/operation refuses with a typed message rather than falling through;
//   3. builds an ordinary `LoadSpec` from the plan layers (primary `WeightsSource::File`, plus the
//      provider's declared required components), pins every file, and renders through the SAME
//      cached-generator seam every other lane uses. On the inference side the provider reads the
//      file through the mapped logical-weight reader and the registered codec table.
//
// Scope: `Generate` (text-to-image) for a single-file transformer plan. Edit / pose / multi-phase
// / reference shapes are not served here — they keep their family lanes until sc-20644 moves each
// family's full surface onto this route. The claim is therefore PER REQUEST, not per entry: this
// route takes the shapes it serves, and a managed entry's bespoke family lane keeps the rest, so
// importing a model under managed ownership never REMOVES a capability it had. Exactly one lane
// owns each REQUEST. A plan-backed request no lane claims at all is a typed refusal, never the
// procedural stub (see `CheckpointPlanSelection::into_unclaimed_refusal`).

use sceneworks_core::checkpoint_import::CheckpointContainerV1;
use sceneworks_core::checkpoint_plan_store::{
    CheckpointPlanError, CheckpointPlanStore, ResolvedCheckpointV1, ResolvedLayerV1,
};

fn resolve_checkpoint_plan_with_progress(
    store: &CheckpointPlanStore,
    checkpoint_id: &str,
    settings: &Settings,
) -> Result<ResolvedCheckpointV1, CheckpointPlanError> {
    if let Some(verified) = &settings.verified_plan_layers {
        // The guard already verified each layer against its frozen ledger (served in place, or
        // from its leased copy) and holds the route lease. The semantic plan and paths are typed
        // in-process state, independent of the worker's local checkpoint ID.
        return verified.resolve_checkpoint(checkpoint_id, &|| Ok(()));
    }
    store.resolve(checkpoint_id)
}

#[cfg(test)]
mod portable_plan_layer_tests {
    use super::*;
    use sceneworks_core::checkpoint_import::{ImportLayerV1, ImportPlanV1, SourceLocatorV1};

    #[test]
    fn private_plan_layers_keep_directory_siblings_and_refuse_missing_layer() {
        let data = tempfile::tempdir().unwrap();
        let mut settings = crate::test_env::offline_settings();
        settings.data_dir = data.path().to_path_buf();
        let original = data.path().join("library/transformer");
        let leased = data
            .path()
            .join("models/portable-attempts/route/bundle/model0/checkpoint-plan/transformer");
        std::fs::create_dir_all(&original).unwrap();
        std::fs::create_dir_all(&leased).unwrap();
        let files = [
            (
                "artifact:backbone",
                "model.safetensors",
                b"weights".as_slice(),
            ),
            ("artifact:descriptor", "config.json", b"{}".as_slice()),
        ];
        let mut layers = Vec::new();
        let lease = std::sync::Arc::new(
            sceneworks_core::file_lock::FileLock::open_exclusive(&data.path().join(".lease"))
                .unwrap(),
        );
        let mut verified =
            crate::external_library_runtime::VerifiedPlanLayers::new_for_test(lease.clone());
        for (layer_id, name, bytes) in files {
            let source = original.join(name);
            let private = leased.join(name);
            std::fs::write(&source, bytes).unwrap();
            std::fs::write(&private, bytes).unwrap();
            let digest = sceneworks_core::checkpoint_plan_store::source_file_sha256_with_check(
                &source,
                &|| Ok(()),
            )
            .unwrap();
            let layer = ImportLayerV1 {
                layer_id: layer_id.to_owned(),
                role: if name == "config.json" {
                    "descriptor"
                } else {
                    "transformer"
                }
                .to_owned(),
                target_path: format!("transformer/{name}"),
                container: if name == "config.json" {
                    CheckpointContainerV1::JsonDescriptor
                } else {
                    CheckpointContainerV1::Safetensors
                },
                source: SourceLocatorV1::linked("root", format!("transformer/{name}"), digest)
                    .unwrap(),
            };
            layers.push(layer);
            verified
                .insert("linked/root/checkpoint", layer_id, private)
                .unwrap();
        }
        let plan =
            ImportPlanV1::new("plan", CHECKPOINT_PLAN_RESIDENT_BASE_TIERS[0].0, layers).unwrap();
        let portable = sceneworks_core::model_artifacts::portable_binding::PortableCheckpointPlan::from_import_plan(&plan, None).unwrap();
        verified
            .add_plan("linked/root/checkpoint", portable.clone())
            .unwrap();
        settings.verified_plan_layers = Some(std::sync::Arc::new(verified));
        // The loader's source selection sees the private sibling directory, not library paths.
        let rebound = resolve_checkpoint_plan_with_progress(
            &CheckpointPlanStore::open(data.path()),
            "linked/root/checkpoint",
            &settings,
        )
        .unwrap();
        let selected = checkpoint_plan_primary_selection(
            &rebound,
            gen_core::ImportedModelSource::TransformerDirectory,
        )
        .unwrap();
        assert_eq!(selected.directory.as_deref(), Some(leased.as_path()));
        assert_eq!(selected.layers.len(), 2);

        let mut incomplete =
            crate::external_library_runtime::VerifiedPlanLayers::new_for_test(lease);
        incomplete
            .insert(
                "linked/root/checkpoint",
                "artifact:backbone",
                leased.join("model.safetensors"),
            )
            .unwrap();
        incomplete
            .add_plan("linked/root/checkpoint", portable.clone())
            .unwrap();
        settings.verified_plan_layers = Some(std::sync::Arc::new(incomplete));
        assert!(resolve_checkpoint_plan_with_progress(
            &CheckpointPlanStore::open(data.path()),
            "linked/root/checkpoint",
            &settings
        )
        .is_err());

        let mut altered = portable.clone();
        altered.layers[0].target_path = "elsewhere/model.safetensors".to_owned();
        let mut rejected =
            crate::external_library_runtime::VerifiedPlanLayers::new_for_test(std::sync::Arc::new(
                sceneworks_core::file_lock::FileLock::open_exclusive(
                    &data.path().join(".other-lease"),
                )
                .unwrap(),
            ));
        assert!(rejected
            .add_plan("linked/root/checkpoint", altered)
            .is_err());
        rejected
            .add_plan("linked/root/checkpoint", portable)
            .unwrap();
        rejected
            .insert(
                "linked/root/checkpoint",
                "artifact:backbone",
                leased.join("model.safetensors"),
            )
            .unwrap();
        rejected
            .insert(
                "linked/root/checkpoint",
                "artifact:descriptor",
                leased.join("config.json"),
            )
            .unwrap();
        rejected
            .insert("linked/root/checkpoint", "unplanned", leased.join("extra"))
            .unwrap();
        assert!(rejected
            .resolve_checkpoint("linked/root/checkpoint", &|| Ok(()))
            .is_err());
    }
}

/// The adapter/engine id recorded on assets rendered through the plan-driven route.
#[cfg(target_os = "macos")]
pub(super) const CHECKPOINT_PLAN_ENGINE: &str = "mlx_checkpoint_plan";
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) const CHECKPOINT_PLAN_ENGINE: &str = "candle_checkpoint_plan";

/// Plan layer roles the route maps to a provider source shape.
///
/// These are the inspector's role vocabulary (`checkpoint_inspector::infer_role_from_path` and
/// `base_weights::ComponentRole::as_str`), not a family list: which of them a given checkpoint
/// carries, and which source shape that implies, is decided by the family's registered
/// [`gen_core::CheckpointAdapterRegistration`], never by a branch on the family name.
const CHECKPOINT_PLAN_TRANSFORMER_ROLE: &str = "transformer";
const CHECKPOINT_PLAN_FUSED_ROLE: &str = "checkpoint";

/// The portable checkpoint-adapter authority for this plan's family, or a typed refusal.
///
/// This is the seam that makes a family's truth PLAN truth (E2/E5): eligible backends, the dialect
/// source shapes, the component topology and the per-operation capability policy are all read from
/// the adapter the provider crate registered, so adding a family is a registration rather than a
/// worker edit. A family with no registered adapter on this backend refuses here, before any loader
/// is constructed (E7).
pub(super) fn checkpoint_plan_adapter(
    family: &str,
    checkpoint_id: &str,
) -> WorkerResult<&'static gen_core::CheckpointAdapterRegistration> {
    crate::inference_runtime::checkpoint_adapter(family).ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:no-adapter-binding] checkpoint {checkpoint_id:?}: this runtime \
             registers no {family:?} checkpoint adapter, so its plan cannot be loaded on this \
             backend"
        ))
    })
}

/// Whether the family's own adapter declares this build's backend eligible.
///
/// Backend eligibility is ADAPTER truth, not an inference from "did a provider happen to register a
/// binding": Z-Image declares Candle only and Mage-Flow declares MLX only, and a request for the
/// other backend must say so with the adapter's own word rather than dying as a missing route.
pub(super) fn checkpoint_plan_backend_eligible(
    adapter: &gen_core::CheckpointAdapterRegistration,
    checkpoint_id: &str,
) -> WorkerResult<()> {
    if adapter
        .eligible_backends
        .contains(&crate::inference_runtime::CHECKPOINT_BACKEND)
    {
        return Ok(());
    }
    Err(WorkerError::InvalidPayload(format!(
        "[checkpoint-plan:backend-ineligible] checkpoint {checkpoint_id:?} ({} family) declares \
         eligible backends {:?}; this build binds {:?}, so the family is not runnable here",
        adapter.family,
        adapter.eligible_backends,
        crate::inference_runtime::CHECKPOINT_BACKEND
    )))
}

/// The one on-disk source shape this family's registered dialects describe.
///
/// Read from [`gen_core::CheckpointDialectRegistration::source`] rather than inferred from which
/// roles the plan happens to carry: the dialect table is the adapter's declaration of what its
/// loader opens (a single transformer file, a fused checkpoint, a component directory, a ComfyUI
/// tree), and a plan whose roles could be read two ways must not be silently resolved one of them.
///
/// A family whose dialects disagree refuses rather than guessing. FLUX.2 deliberately declares both
/// a ComfyUI tree and a standalone transformer file, so the general plan route refuses until the
/// persisted plan records a dialect id. A bespoke lane that already knows the exact source shape
/// validates that shape through `checkpoint_plan_lane_source_shape` instead.
pub(super) fn checkpoint_plan_source_shape(
    adapter: &gen_core::CheckpointAdapterRegistration,
    checkpoint_id: &str,
) -> WorkerResult<gen_core::ImportedModelSource> {
    let mut shapes: Vec<gen_core::ImportedModelSource> = adapter
        .dialects
        .iter()
        .map(|dialect| dialect.source)
        .collect();
    shapes.sort();
    shapes.dedup();
    match shapes.as_slice() {
        [shape] => Ok(*shape),
        [] => Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:no-adapter-binding] checkpoint {checkpoint_id:?} ({} family): the \
             registered adapter declares no dialects, so no source shape can be resolved",
            adapter.family
        ))),
        many => Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:ambiguous-component] checkpoint {checkpoint_id:?} ({} family): the \
             registered adapter declares {} distinct dialect source shapes ({many:?}); a compiled \
             plan records component roles, not a dialect id, so the shape cannot be resolved",
            adapter.family,
            many.len()
        ))),
    }
}

/// Validate the exact on-disk shape a bespoke lane opens against the registered adapter.
///
/// Unlike [`checkpoint_plan_source_shape`], this does not infer one shape for the whole family: the
/// caller is the loader for a specific dialect and therefore already knows whether it opens a file,
/// directory, fused checkpoint, or ComfyUI tree. The adapter remains authoritative — a lane cannot
/// claim a shape the family never registered — while a second, unrelated dialect does not make the
/// known lane ambiguous.
#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
pub(super) fn checkpoint_plan_lane_source_shape(
    adapter: &gen_core::CheckpointAdapterRegistration,
    checkpoint_id: &str,
    expected: gen_core::ImportedModelSource,
) -> WorkerResult<gen_core::ImportedModelSource> {
    if adapter
        .dialects
        .iter()
        .any(|dialect| dialect.source == expected)
    {
        return Ok(expected);
    }
    let mut declared: Vec<gen_core::ImportedModelSource> = adapter
        .dialects
        .iter()
        .map(|dialect| dialect.source)
        .collect();
    declared.sort();
    declared.dedup();
    Err(WorkerError::InvalidPayload(format!(
        "[checkpoint-plan:no-adapter-binding] checkpoint {checkpoint_id:?} ({} family): this \
         bespoke lane opens {expected:?}, but the registered adapter declares source shapes \
         {declared:?}",
        adapter.family
    )))
}

/// The persisted checkpoint id a manifest entry is bound to, when it is plan-backed. The same
/// reader the scheduler's imported claim uses (`jobs_store::checkpoint_plan_checkpoint_id`), so
/// admission and the worker agree on what "plan-backed" means.
pub(crate) fn checkpoint_plan_checkpoint_id(entry: &JsonObject) -> Option<&str> {
    sceneworks_core::jobs_store::checkpoint_plan_checkpoint_id(entry)
}

/// The registry operation this request asks for.
///
/// The same four-way discrimination every imported lane makes, in the same precedence order: an
/// explicit phase list is the finest-grained control and wins over everything; a strict-pose set
/// outside edit mode is the control surface; `edit_image` is the edit surface; everything else is
/// generation (plain text-to-image and reference-guided img2img both live there, because a
/// reference-guided init is the Generate descriptor's `Reference` conditioning, not a second
/// operation).
pub(super) fn checkpoint_plan_operation(
    request: &ImageRequest,
) -> gen_core::ImportedModelOperation {
    if request_has_multiphase(request) {
        gen_core::ImportedModelOperation::MultiPhase
    } else if !pose_entries(request).is_empty() && request.mode != "edit_image" {
        gen_core::ImportedModelOperation::Pose
    } else if request.mode == "edit_image" {
        gen_core::ImportedModelOperation::Edit
    } else {
        gen_core::ImportedModelOperation::Generate
    }
}

/// Whether THIS build binds a provider for the entry's family at the request's operation.
///
/// The per-request claim discriminator's registry half, and the reason the claim can widen family by
/// family without a family list here: a family whose row has landed binds every operation its
/// adapter declares, so the plan route takes its whole surface; a family still on its bespoke lane
/// binds only the operations that lane already delegated, so that lane keeps the rest.
///
/// Reads the entry's DECLARED family rather than the plan's, because this predicate must answer
/// without opening the plan store. The two disagreeing is a corrupt/edited entry, and the
/// conservative answer there is "the plan route owns it" — it then refuses with the plan's own
/// family, which is strictly better than handing a mislabelled entry to a family lane.
fn checkpoint_plan_binds_request_operation(request: &ImageRequest) -> bool {
    let Some(family) = crate::payload::trimmed_string(request.model_manifest_entry.get("family"))
    else {
        return true;
    };
    let Some(adapter) = crate::inference_runtime::checkpoint_adapter(family) else {
        return true;
    };
    let Ok(source) = checkpoint_plan_source_shape(adapter, "") else {
        return true;
    };
    crate::inference_runtime::imported_model_descriptor(
        family,
        source,
        checkpoint_plan_operation(request),
    )
    .is_some()
}

/// Every request axis the SELECTED provider cannot execute, as a typed refusal — or `None` when the
/// exact registered descriptor advertises everything this request asks for.
///
/// This is the generalization of what each bespoke imported lane used to answer with its own
/// hand-written predicate, and every gate below is read from the resolved
/// [`gen_core::ModelDescriptor`] rather than from a per-family constant:
///
/// * **adapters** — `supports_lora` / `supports_lokr`, which the registry already forces to `false`
///   for a binding declaring `inherit_adapters: false` (a full fine-tune whose moved base weights
///   cannot safely take an adapter fitted to the published checkpoint). So "may this family take a
///   LoRA on this source shape" is adapter truth, not a lane's opinion.
/// * **conditioning** — `Reference` / `MultiReference` / `Mask` / `Control` membership decides
///   img2img, the edit surface's reference count, masked edit, and strict pose.
/// * **operation** — the descriptor only exists because the binding for this exact
///   (family, source, operation) exists, so reaching here means the operation is bound.
///
/// The axes that are NOT descriptor-expressible stay explicit and fail closed: an identity
/// (`character_id` / `character_look_id`) needs asset-resolution paths this route does not own, and
/// Hires.fix on a pose set has no lane because the pose loop renders one image per pose and never
/// reads `hires_fix` — admitting it would return a successful image that silently ignored the
/// request (E8).
fn checkpoint_plan_request_shape_refusal(
    request: &ImageRequest,
    descriptor: &gen_core::ModelDescriptor,
    operation: gen_core::ImportedModelOperation,
    checkpoint_id: &str,
) -> Option<String> {
    let caps = &descriptor.capabilities;
    let refuse = |detail: &str| {
        Some(format!(
            "[checkpoint-plan:unsupported-operation] checkpoint {checkpoint_id:?}: the registered \
             {:?} provider {:?} for this checkpoint's source shape {detail}",
            operation, descriptor.id
        ))
    };
    if imported_model_quant(request, descriptor, "Checkpoint plan").is_err() {
        return refuse("does not accept the requested quantization tier");
    }
    if request.character_id.is_some() || request.character_look_id.is_some() {
        return refuse(
            "cannot render a character or look identity, which needs base-tier identity components \
             the plan-driven route does not stage",
        );
    }
    if !request.loras.is_empty() && !(caps.supports_lora || caps.supports_lokr) {
        return refuse("does not accept LoRA/LoKr adapters");
    }
    if non_empty(&request.mask_asset_id)
        && !caps
            .conditioning
            .contains(&gen_core::ConditioningKind::Mask)
    {
        return refuse("does not accept a mask");
    }
    // Material strict-control intent that did NOT resolve to the Pose operation (a pose set inside
    // edit mode, or a control payload the pose-mode reader rejects) has no lane anywhere.
    if (request.advanced_text("controlImage").is_some()
        || request
            .advanced_text("controlMode")
            .is_some_and(|mode| !mode.trim().is_empty()))
        && operation != gen_core::ImportedModelOperation::Pose
    {
        return refuse("cannot combine strict control intent with this operation");
    }
    match operation {
        gen_core::ImportedModelOperation::MultiPhase => {
            // Multi-phase renders one trajectory from pure noise: every conditioning field would be
            // silently dropped by the phase driver, so each one is refused rather than ignored.
            if request.mode == "edit_image"
                || !pose_entries(request).is_empty()
                || !request.reference_asset_ids.is_empty()
                || request.reference_asset_id.is_some()
                || request.source_asset_id.is_some()
            {
                return refuse(
                    "renders a multi-phase trajectory from noise and takes no reference, \
                     source, pose, or edit conditioning",
                );
            }
        }
        gen_core::ImportedModelOperation::Pose => {
            if !request.advanced_text("controlMode").is_none_or(|mode| {
                mode.trim().is_empty() || mode.trim().eq_ignore_ascii_case("pose")
            }) {
                return refuse("does not support the requested pose control mode");
            }
            if !caps
                .conditioning
                .contains(&gen_core::ConditioningKind::Control)
            {
                return refuse("does not accept control conditioning");
            }
            if request.hires_fix.enabled {
                return refuse(
                    "renders one image per pose and never applies Hires.fix, so a Hires.fix pose \
                     request would silently drop the refinement",
                );
            }
            // The plural edit set and a bare `sourceAssetId` are read by neither the pose resolver
            // nor the pose render loop; a single `referenceAssetId` is the likeness source.
            if !request.reference_asset_ids.is_empty() || request.source_asset_id.is_some() {
                return refuse(
                    "reads a single reference as the pose likeness source and would drop a plural \
                     reference set or a bare source asset",
                );
            }
        }
        gen_core::ImportedModelOperation::Edit => {
            let has_edit_reference = !request.reference_asset_ids.is_empty()
                || non_empty(&request.reference_asset_id)
                || non_empty(&request.source_asset_id);
            if !has_edit_reference {
                return refuse("requires a source or reference image to edit");
            }
            if !caps
                .conditioning
                .contains(&gen_core::ConditioningKind::Reference)
            {
                return refuse("does not accept reference conditioning");
            }
            if request.reference_asset_ids.len() > 1
                && !caps
                    .conditioning
                    .contains(&gen_core::ConditioningKind::MultiReference)
            {
                return refuse("accepts a single edit reference, not a plural reference set");
            }
        }
        gen_core::ImportedModelOperation::Generate => {
            // img2img rides a single `referenceAssetId`. The plural edit set and a bare
            // `sourceAssetId` are not read by the generate conditioning resolver, so admitting
            // either would silently render plain text-to-image.
            if !request.reference_asset_ids.is_empty() || request.source_asset_id.is_some() {
                return refuse(
                    "reads a single reference as the img2img init and would drop a plural \
                     reference set or a bare source asset",
                );
            }
            if request.reference_asset_id.is_some()
                && !caps
                    .conditioning
                    .contains(&gen_core::ConditioningKind::Reference)
            {
                return refuse("does not accept a reference-guided init");
            }
        }
    }
    None
}

/// Plan families whose bespoke lane can load a PLAN-BACKED entry — the migration state of sc-20644,
/// one row per family whose parity row has landed.
///
/// Not family truth, and deliberately not derived from anything: it is the answer to "has this
/// family's lane been taught to take its bytes from the plan yet", which is a fact about THIS
/// repository's migration, true of a different set of families each week. A family in this list has
/// a bespoke lane for a LINKED checkpoint (it sources the plan's verified layer); a family not in it
/// has one only for a MANAGED install, which still has `paths.model` for the lane to scan.
///
/// sc-20651 **retains** this table, and the sc-20644 note that said it would be deleted "together
/// with the lanes it names" was wrong: the deletion step proved the table must OUTLIVE the lanes.
/// Its sole reader is [`checkpoint_plan_shape_has_other_lane`], so removing it collapses
/// [`checkpoint_plan_unservable_shape`] into [`checkpoint_plan_unservable`] — and every LINKED
/// checkpoint (no loadable path, so [`checkpoint_plan_entry_has_bespoke_lane`] is false) whose shape
/// this route does not serve, which is LoRA / reference-guided / Hires.fix per
/// [`checkpoint_plan_serves_request_shape`], flips from a DECLINE that its family lane picks up to a
/// hard refusal. That is a capability regression, not a cleanup. What the table names is precisely
/// the set of families whose plan-sourced lanes are must-outlive, so the table is must-outlive too.
const CHECKPOINT_PLAN_BESPOKE_PLAN_SOURCED_FAMILIES: &[&str] =
    &["krea_2", "sdxl", "z-image", "qwen-image", "flux2"];

/// Whether SOME other lane could take this request if the plan route declines it.
///
/// Two ways a lane can exist, and both matter because the answer decides whether a route-capability
/// refusal is raised HERE or retained for the router's fall-through
/// ([`CheckpointPlanSelection::into_unclaimed_refusal`]):
///
/// * **installed bytes** — a MANAGED install (sc-20636) keeps `paths.model` alongside
///   `importPlan.checkpointId`, so its family's bespoke lane can scan for them. LOADABLE paths only
///   (`modelPath` / `paths.model` / `installedPath`), never `imported_entry_installed_path`'s
///   provenance-only `source.path` fallback: that one is a data-dir-relative breadcrumb an import
///   writes, and a linked entry carrying one would claim a bespoke lane it does not have and hand
///   that lane a path it must not read (sc-20636 review). The admission side keeps the wider reading
///   — "does this entry describe bytes anywhere" is a different question from "can a lane load it".
/// * **plan-sourced lane** — a family whose sc-20644 row has landed
///   ([`CHECKPOINT_PLAN_BESPOKE_PLAN_SOURCED_FAMILIES`]) has a lane for a LINKED checkpoint too: it
///   loads the plan's own verified layer. Without this, every shape the plan route does not serve
///   refused for a linked checkpoint, which is precisely the surface a family row exists to restore.
///
/// Declining rather than refusing never loses the refusal: the message is retained and re-raised if
/// no lane claims. Integrity refusals do not reach here at all — they are raised with `?`.
fn checkpoint_plan_entry_has_bespoke_lane(request: &ImageRequest) -> bool {
    sceneworks_core::jobs_store::imported_entry_loadable_path(&request.model_manifest_entry)
        .is_some()
}

/// Whether a lane exists that could serve a request SHAPE this route does not implement.
///
/// Strictly wider than [`checkpoint_plan_entry_has_bespoke_lane`], and used for exactly one class of
/// refusal: "this route's body does not do edit / pose / LoRA / Hires". That class is the one
/// another lane can cover, and for a family whose sc-20644 row has landed it covers it even for a
/// LINKED checkpoint, because the lane sources the plan's own verified layer.
///
/// Every OTHER refusal keeps the narrow reading. A missing base tier, an unresolvable component, an
/// unconsumed layer, an unbound adapter: no bespoke lane can fix any of those — it needs the same
/// component from the same place — so declining would only move an identical error out of PLANNING
/// and into a handler preamble, which is what AC2's "fail during planning, not in the loader" and E7
/// forbid.
fn checkpoint_plan_shape_has_other_lane(request: &ImageRequest) -> bool {
    if checkpoint_plan_entry_has_bespoke_lane(request) {
        return true;
    }
    request
        .model_manifest_entry
        .get("family")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|family| CHECKPOINT_PLAN_BESPOKE_PLAN_SOURCED_FAMILIES.contains(&family))
}

/// Whether the plan-driven route claims this request (the single-claim discriminator the bespoke
/// imported lanes consult so exactly one lane owns each request).
///
/// Plan-backed alone is not the discriminator while any family is still mid-migration: a managed
/// install reached that state by being imported — it had a full family lane a moment earlier — so
/// handing the route every request and refusing the ones its family's row has not reached would mean
/// importing a model through the managed path REMOVED a capability it had. The claim is therefore
/// per-request, and its width is REGISTRY-derived
/// ([`checkpoint_plan_binds_request_operation`]): the route takes every operation this build binds
/// for the entry's family, and that family's bespoke lane keeps only what is not yet bound. When a
/// family's last operation is bound, its lane claims nothing and can be deleted (E4).
pub(crate) fn request_is_checkpoint_plan_backed(request: &ImageRequest) -> bool {
    checkpoint_plan_checkpoint_id(&request.model_manifest_entry).is_some()
        && checkpoint_plan_binds_request_operation(request)
        && checkpoint_plan_serves_request_shape(request)
}

/// Whether this route can attach the request's LoRAs.
///
/// A family that declares `loader_reuse` loads through its built-in provider's own loader, which
/// installs adapters exactly as it does for the built-in model, and it has no bespoke lane to hand
/// them to. Every other family keeps its LoRA requests on its bespoke lane. Whether the bound
/// provider accepts adapters is still the descriptor's answer, in
/// [`checkpoint_plan_request_shape_refusal`].
fn checkpoint_plan_accepts_adapters(request: &ImageRequest) -> bool {
    request.loras.is_empty()
        || crate::payload::trimmed_string(request.model_manifest_entry.get("family"))
            .and_then(crate::inference_runtime::checkpoint_adapter)
            .is_some_and(|adapter| adapter.loader_reuse.is_some())
}

/// The request shapes the route's own generation body implements today.
///
/// Distinct from [`checkpoint_plan_binds_request_operation`], which asks the REGISTRY whether a
/// provider exists: this asks whether THIS route can drive that provider for the request's
/// conditioning. Both must hold for the route to claim, and the two are separate because they move
/// at different times — a family's binding is registered in the inference repo, while the body that
/// feeds it lives here.
///
/// Each family row of sc-20644 lifts one part of this gate and deletes the bespoke lane that was
/// holding the corresponding shape. Anything still listed here stays with its family lane, which is
/// what keeps importing a model from REMOVING a capability it had (sc-20636).
fn checkpoint_plan_serves_request_shape(request: &ImageRequest) -> bool {
    !imported_generate_request_has_unsupported_shape(request)
        && checkpoint_plan_accepts_adapters(request)
        && request.reference_asset_id.is_none()
        && !request.hires_fix.enabled
}

fn checkpoint_plan_serves_request_shape_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
) -> bool {
    !imported_generate_request_has_unsupported_shape_resolved(execution)
        && checkpoint_plan_accepts_adapters(execution)
        && execution.reference_asset_id.is_none()
        && !execution.hires_fix.enabled
}

/// How this route answers "I cannot serve this request": decline so the entry's own bespoke family
/// lane claims it, or — when there is no such lane — refuse.
///
/// The distinction is exactly whether the entry has SceneWorks-owned bytes another lane can load.
/// It applies ONLY to route-capability refusals (an unsupported shape, a layer this skeleton cannot
/// source, no adapter bound). Integrity refusals — drift, a missing source, a tampered plan — stay
/// fatal for every entry: falling back to a bespoke lane that would load the very bytes the plan
/// just rejected is the silent substitution E7/E8 forbid.
/// The outcome of offering a request to the plan-driven route.
///
/// A decline is not the same as "no opinion": the route declined because the entry LOOKED like it
/// had a bespoke family lane, and that lane may not exist for this shape. So the refusal it would
/// otherwise have raised is retained here and re-raised by the router if every lane declines —
/// without that, a plan-backed entry with no claiming lane reaches `generate_stub_stream` and the
/// job COMPLETES with procedural stub output instead of the typed refusal (sc-20636 review).
#[derive(Default)]
pub(crate) struct CheckpointPlanSelection {
    prepared: Option<PreparedCheckpointPlanSources>,
    declined: Option<String>,
}

impl CheckpointPlanSelection {
    fn served(sources: PreparedCheckpointPlanSources) -> Self {
        Self {
            prepared: Some(sources),
            declined: None,
        }
    }

    pub(super) fn is_available(&self) -> bool {
        self.prepared.is_some()
    }

    pub(super) fn into_sources(self) -> Option<PreparedCheckpointPlanSources> {
        self.prepared
    }

    /// The refusal to raise when NO lane claimed the request. `Ok(())` only for an entry that is
    /// not plan-backed at all; everything else is a typed refusal, never a stub render.
    pub(super) fn into_unclaimed_refusal(self, request: &ImageRequest) -> WorkerResult<()> {
        if let Some(message) = self.declined {
            return Err(WorkerError::InvalidPayload(message));
        }
        match checkpoint_plan_checkpoint_id(&request.model_manifest_entry) {
            Some(checkpoint_id) => Err(WorkerError::InvalidPayload(format!(
                "[checkpoint-plan:no-adapter-binding] checkpoint {checkpoint_id:?}: no image lane \
                 on this backend serves this request, and a plan-backed entry never renders \
                 procedural stub output"
            ))),
            None => Ok(()),
        }
    }
}

fn checkpoint_plan_unservable(
    request: &ImageRequest,
    message: String,
) -> WorkerResult<CheckpointPlanSelection> {
    checkpoint_plan_unservable_when(request, message, checkpoint_plan_entry_has_bespoke_lane)
}

/// The SHAPE-refusal form of [`checkpoint_plan_unservable`]: declines to any lane that could serve
/// the shape, including a plan-sourced bespoke lane for a linked checkpoint.
fn checkpoint_plan_unservable_shape(
    request: &ImageRequest,
    message: String,
) -> WorkerResult<CheckpointPlanSelection> {
    checkpoint_plan_unservable_when(request, message, checkpoint_plan_shape_has_other_lane)
}

fn checkpoint_plan_unservable_when(
    request: &ImageRequest,
    message: String,
    has_other_lane: fn(&ImageRequest) -> bool,
) -> WorkerResult<CheckpointPlanSelection> {
    if has_other_lane(request) {
        return Ok(CheckpointPlanSelection {
            prepared: None,
            declined: Some(message),
        });
    }
    Err(WorkerError::InvalidPayload(message))
}

fn checkpoint_plan_refusal(error: CheckpointPlanError) -> WorkerError {
    WorkerError::InvalidPayload(error.to_string())
}

/// Every plan-derived, pinned input the handler needs. Selected once in `prepare_image_route` and
/// carried through dispatch so the async preamble can never retarget a source.
pub(super) struct PreparedCheckpointPlanSources {
    pub(super) checkpoint_id: String,
    resolved: ResolvedCheckpointV1,
    /// The family's portable checkpoint-adapter authority — eligible backends, dialect source
    /// shapes, component topology and per-operation capability policy.
    adapter: &'static gen_core::CheckpointAdapterRegistration,
    /// The registered provider that loads this family/source/operation.
    pub(super) descriptor: gen_core::ModelDescriptor,
    /// The base provider the checkpoint names, when its loader accepts more than one.
    bound_provider: Option<&'static str>,
    pub(super) source: gen_core::ImportedModelSource,
    /// The registry operation the request selected, and the one the descriptor was resolved for.
    pub(super) operation: gen_core::ImportedModelOperation,
    /// The provider's primary weights, as the loader will receive them (a File for a single-file
    /// backbone, a Dir for a component-directory dialect).
    pub(super) primary: WeightsSource,
    /// Components the provider declares as required, resolved to local sources.
    components: Vec<CheckpointPlanComponent>,
    /// The primary's file(s), with the checkpoint backbone first.
    primary_pins: Vec<gen_core::PinnedWeightsFile>,
    /// Existing loader's immutable base root, when the adapter declares component substitution.
    loader_base: Option<PathBuf>,
    companion_pins: Vec<gen_core::PinnedWeightsFile>,
    /// The request's LoRAs, resolved and pinned with the rest of the sources.
    adapters: PreparedAdapters,
}

/// The backbone role a given source shape's primary layer must carry.
///
/// A fused checkpoint is the one shape whose backbone is the inspector's `checkpoint` role (an
/// all-in-one LDM/A1111 container); every other shape's backbone is a `transformer`. Derived from
/// the shape rather than from the family, so a new family that declares an existing dialect shape
/// inherits the rule with no edit here.
fn checkpoint_plan_primary_role(source: gen_core::ImportedModelSource) -> &'static str {
    match source {
        gen_core::ImportedModelSource::FusedCheckpoint => CHECKPOINT_PLAN_FUSED_ROLE,
        gen_core::ImportedModelSource::TransformerFile
        | gen_core::ImportedModelSource::TransformerDirectory
        | gen_core::ImportedModelSource::ComfyUiTree => CHECKPOINT_PLAN_TRANSFORMER_ROLE,
    }
}

/// The provider's primary weights, resolved from the plan, plus every plan layer that resolution
/// consumed and every payload-selected File token that must stay pinned from selection to load.
struct CheckpointPlanPrimary {
    weights: WeightsSource,
    consumed: std::collections::BTreeSet<String>,
    pins: Vec<gen_core::PinnedWeightsFile>,
}

/// Resolve the plan's primary weights for `source`.
///
/// The shape decides the artifact the loader is handed:
///
/// * `TransformerFile` / `FusedCheckpoint` / `ComfyUiTree` — the single backbone layer's FILE. (A
///   ComfyUI tree's encoder and VAE are separate FILES too, but they arrive as declared provider
///   COMPONENTS, not as the primary; see [`checkpoint_plan_component_from_layers`].)
/// * `TransformerDirectory` — the DIRECTORY holding the single backbone layer, which is what a
///   diffusers component dir's loader opens. Every other plan layer inside that directory (its
///   `config.json` sidecar, sharded weights) is consumed by the directory itself and pinned, so a
///   torn artifact is caught at selection rather than mid-load.
///
/// Exactly one backbone layer, always: two would mean the plan describes two models and the route
/// would have to pick, which is the silent substitution E8 forbids.
/// The PURE half of [`checkpoint_plan_primary`]: which artifact the loader gets and which plan
/// layers that artifact covers, decided entirely from the plan and the source shape with no
/// filesystem access. Split out so the shape rules are unit-testable over a synthesized
/// [`ResolvedCheckpointV1`] without materializing multi-gigabyte files.
#[derive(Debug)]
pub(super) struct CheckpointPlanPrimarySelection<'a> {
    /// `Some` only for a component-directory dialect, whose loader opens the directory itself.
    pub(super) directory: Option<PathBuf>,
    /// Every layer the primary artifact covers, in plan order. The backbone is always first.
    pub(super) layers: Vec<&'a ResolvedLayerV1>,
}

pub(super) fn checkpoint_plan_primary_selection<'a>(
    resolved: &'a ResolvedCheckpointV1,
    source: gen_core::ImportedModelSource,
) -> WorkerResult<CheckpointPlanPrimarySelection<'a>> {
    let role = checkpoint_plan_primary_role(source);
    let backbones: Vec<_> = resolved.layers_with_role(role).collect();
    let backbone = match backbones.as_slice() {
        [backbone] => *backbone,
        [] => {
            return Err(WorkerError::InvalidPayload(format!(
                "[checkpoint-plan:missing-component] checkpoint {:?} ({} family) resolves to a \
                 {source:?} source, which needs exactly one {role:?} layer; its plan carries roles \
                 [{}]",
                resolved.checkpoint_id,
                resolved.family(),
                checkpoint_plan_layer_roles(resolved)
            )))
        }
        many => {
            return Err(WorkerError::InvalidPayload(format!(
                "[checkpoint-plan:ambiguous-component] checkpoint {:?} ({} family) carries {} \
                 {role:?} layers; a {source:?} source has exactly one primary",
                resolved.checkpoint_id,
                resolved.family(),
                many.len()
            )))
        }
    };
    if source != gen_core::ImportedModelSource::TransformerDirectory {
        return Ok(CheckpointPlanPrimarySelection {
            directory: None,
            layers: vec![backbone],
        });
    }
    let directory = backbone.path.parent().ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:missing-component] checkpoint {:?} ({} family) resolves to a \
             component directory, but its {role:?} layer {:?} has no parent directory",
            resolved.checkpoint_id,
            resolved.family(),
            backbone.layer.layer_id
        ))
    })?;
    let mut layers = vec![backbone];
    layers.extend(resolved.layers.iter().filter(|layer| {
        layer.layer.layer_id != backbone.layer.layer_id && layer.path.parent() == Some(directory)
    }));
    Ok(CheckpointPlanPrimarySelection {
        directory: Some(directory.to_path_buf()),
        layers,
    })
}

fn checkpoint_plan_primary(
    resolved: &ResolvedCheckpointV1,
    source: gen_core::ImportedModelSource,
) -> WorkerResult<CheckpointPlanPrimary> {
    let selection = checkpoint_plan_primary_selection(resolved, source)?;
    let mut consumed = std::collections::BTreeSet::new();
    let mut pins = Vec::with_capacity(selection.layers.len());
    for (index, layer) in selection.layers.iter().enumerate() {
        consumed.insert(layer.layer.layer_id.clone());
        // The backbone is always `layers[0]` (see `checkpoint_plan_primary_selection`), and it is
        // the artifact the weights loader itself opens, so it is held to the weights containers
        // alone. The rest exist only for the component-directory shape — the sharded siblings and
        // the `config.json` sidecar that live beside the backbone — so they may also be JSON.
        let allowed = if index == 0 {
            CHECKPOINT_PLAN_WEIGHTS_CONTAINERS
        } else {
            CHECKPOINT_PLAN_DIRECTORY_CONTAINERS
        };
        pins.push(checkpoint_plan_pin(resolved, layer, allowed)?);
    }
    let weights = match selection.directory {
        Some(directory) => WeightsSource::Dir(directory),
        None => WeightsSource::File(
            pins.first()
                .expect("a primary selection always carries its backbone layer")
                .loader_path()
                .to_path_buf(),
        ),
    };
    Ok(CheckpointPlanPrimary {
        weights,
        consumed,
        pins,
    })
}

/// The containers a layer a WEIGHTS loader opens may be packed in.
///
/// Safetensors and nothing else, and stated as an ALLOW-list rather than as "not GGUF" on purpose:
/// every dialect registered on either backend today — `ldm`, `diffusers`, the ComfyUI trees —
/// opens safetensors, so a container that is not on this list is one no registered loader can read.
/// A denylist would admit the next container the inspector learns to recognize by default, which is
/// exactly the failure this gate exists to prevent.
const CHECKPOINT_PLAN_WEIGHTS_CONTAINERS: &[CheckpointContainerV1] =
    &[CheckpointContainerV1::Safetensors];

/// The containers a NON-backbone layer of a component directory may be packed in.
///
/// The component-directory shape hands the loader the whole directory, so the plan's sharded weight
/// files and the `config.json` sidecar beside them are pinned too. The sidecar is legitimately a
/// JSON descriptor; nothing in the directory may be GGUF.
const CHECKPOINT_PLAN_DIRECTORY_CONTAINERS: &[CheckpointContainerV1] = &[
    CheckpointContainerV1::Safetensors,
    CheckpointContainerV1::JsonDescriptor,
];

/// Pin one resolved plan layer's bytes for the life of the request.
///
/// The plan store already proved these bytes are the bytes the plan compiled from; the pin is what
/// keeps the async job preamble from being able to retarget the path between selection and load
/// (sc-18306), exactly as every bespoke imported lane pins its payload-selected files.
///
/// This is also the ONE place a plan layer becomes a loadable artifact — `checkpoint_plan_primary`
/// (every source shape, and through it the plan route and all three bespoke helpers) and
/// `checkpoint_plan_component_from_layers` (declared components, and the roles-only candle seam)
/// are its only callers — so it is where the CONTAINER is checked, before `pin` so much as opens
/// the file (sc-20651). Components resolved from a resident tier rather than from a plan layer
/// never reach here and are not plan bytes.
fn checkpoint_plan_pin(
    resolved: &ResolvedCheckpointV1,
    layer: &ResolvedLayerV1,
    allowed: &[CheckpointContainerV1],
) -> WorkerResult<gen_core::PinnedWeightsFile> {
    if !allowed.contains(&layer.layer.container) {
        return Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:unsupported-container] checkpoint {:?} ({} family) layer {:?} is a \
             {:?} container ({}), and this route loads {allowed:?}; a plan is never handed to a \
             loader that cannot read its container",
            resolved.checkpoint_id,
            resolved.family(),
            layer.layer.role,
            layer.layer.container,
            layer.layer.target_path,
        )));
    }
    gen_core::PinnedWeightsFile::pin(&layer.path).map_err(|error| {
        crate::classify_engine_error("Checkpoint plan source preparation failed", error)
    })
}

/// Every role the plan carries, for diagnostics.
pub(super) fn checkpoint_plan_layer_roles(resolved: &ResolvedCheckpointV1) -> String {
    resolved
        .plan
        .layers
        .iter()
        .map(|layer| layer.role.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Every plan layer this route does not source, as a typed refusal.
///
/// The inspector emits multi-layer plans — a linked directory Krea checkpoint compiles to
/// `transformer` + `vae` + `text_encoder`, and descriptor/artifact roles appear too. This skeleton
/// sources only the primary layer; the provider's remaining components come from the resident
/// family base tier. Loading the plan's transformer while quietly substituting the base tier's VAE
/// and encoder for the plan's OWN would be a silent substitution, and would mean the plan is not
/// consumed everywhere it is claimed to be. Refuse instead, naming the roles this route cannot
/// source, until sc-20644 maps each remaining role onto a provider component.
pub(super) fn checkpoint_plan_unconsumed_layers(
    resolved: &ResolvedCheckpointV1,
    consumed: &std::collections::BTreeSet<String>,
) -> WorkerResult<()> {
    let unconsumed: Vec<&str> = resolved
        .layers
        .iter()
        .filter(|layer| !consumed.contains(&layer.layer.layer_id))
        .map(|layer| layer.layer.role.as_str())
        .collect();
    if unconsumed.is_empty() {
        return Ok(());
    }
    // Name BOTH halves: the roles that would go unloaded, and the roles that were sourced. Without
    // the second half the diagnostic says a checkpoint is unservable without saying what the route
    // did take, which is the difference between an actionable message and a dead end.
    let sourced: Vec<&str> = resolved
        .layers
        .iter()
        .filter(|layer| consumed.contains(&layer.layer.layer_id))
        .map(|layer| layer.layer.role.as_str())
        .collect();
    Err(WorkerError::InvalidPayload(format!(
        "[checkpoint-plan:unconsumed-layer] checkpoint {:?} ({} family) compiles to {} layers, but \
         the plan-driven route sources only its {:?} layer(s); layer role(s) [{}] would be \
         silently replaced by the resident base tier's own components, so this checkpoint is not \
         servable on this route",
        resolved.checkpoint_id,
        resolved.family(),
        resolved.plan.layers.len(),
        sourced.join(", "),
        unconsumed.join(", ")
    )))
}

/// One provider-declared component, resolved from the plan's own layers by inspector role.
///
/// This is what makes a multi-artifact checkpoint — a ComfyUI tree's DiT + text encoder + VAE — a
/// PLAN load rather than a catalog assembly: the encoder and VAE the provider declares as
/// components come from the same verified plan the backbone did, so every byte the route loads was
/// hashed by the inspector and re-checked by the store. Exactly one layer per role, for the
/// [`checkpoint_plan_primary`] reason.
pub(super) fn checkpoint_plan_component_from_layers(
    resolved: &ResolvedCheckpointV1,
    component: &str,
    role: &'static str,
) -> WorkerResult<(WeightsSource, String, gen_core::PinnedWeightsFile)> {
    let layers: Vec<_> = resolved.layers_with_role(role).collect();
    match layers.as_slice() {
        [layer] => {
            // A declared component is bytes a loader opens, exactly like the backbone.
            let pin = checkpoint_plan_pin(resolved, layer, CHECKPOINT_PLAN_WEIGHTS_CONTAINERS)?;
            Ok((
                WeightsSource::File(pin.loader_path().to_path_buf()),
                layer.layer.layer_id.clone(),
                pin,
            ))
        }
        [] => Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:missing-component] checkpoint {:?} ({} family) requires component \
             {component:?}, which is sourced from this plan's {role:?} layer; the plan carries \
             roles [{}]",
            resolved.checkpoint_id,
            resolved.family(),
            checkpoint_plan_layer_roles(resolved)
        ))),
        many => Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:ambiguous-component] checkpoint {:?} ({} family) carries {} {role:?} \
             layers; component {component:?} is sourced from exactly one",
            resolved.checkpoint_id,
            resolved.family(),
            many.len()
        ))),
    }
}

/// One provider-declared component, resolved to bytes this backend can load.
struct CheckpointPlanComponent {
    id: std::borrow::Cow<'static, str>,
    source: WeightsSource,
    /// The plan layer this component consumed, when it came from the plan rather than from a
    /// resident tier. Feeds [`checkpoint_plan_unconsumed_layers`].
    consumed: Option<String>,
    /// The complete file input of a single-file component, even when its loader accepts a
    /// directory containing that member. An open-ended directory leaves this unset and
    /// requires a separate admission price.
    pin: Option<gen_core::PinnedWeightsFile>,
}

/// Resolve one provider-declared required component to a local source.
///
/// Two kinds of component, and the difference is which authority owns the bytes:
///
/// * **From the plan** — a ComfyUI tree's `text_encoder` / `vae` are artifacts of the very
///   checkpoint being loaded, so they come from its verified plan layers and are marked consumed.
/// * **Resident** — `base_snapshot` is the family's installed base tier, which supplies the shared
///   tokenizer and architecture config a bare backbone omits. WHETHER a family needs one, and which
///   families may satisfy it, is adapter truth
///   ([`gen_core::CheckpointAdapterRegistration::component_topology`] / `base_compatibility`);
///   WHERE that tier's bytes live is SceneWorks catalog data, which is what
///   [`CHECKPOINT_PLAN_RESIDENT_BASE_TIERS`] records.
///
/// Any component id this route cannot source refuses by name during planning, never inside a loader
/// (E7).
fn resolve_checkpoint_plan_component(
    component: &'static str,
    resolved: &ResolvedCheckpointV1,
    settings: &Settings,
) -> WorkerResult<CheckpointPlanComponent> {
    let family = resolved.family();
    let from_layers = |role: &'static str| -> WorkerResult<CheckpointPlanComponent> {
        let (source, layer_id, pin) =
            checkpoint_plan_component_from_layers(resolved, component, role)?;
        Ok(CheckpointPlanComponent {
            id: component.into(),
            source,
            consumed: Some(layer_id),
            pin: Some(pin),
        })
    };
    match component {
        gen_core::BASE_SNAPSHOT_COMPONENT => Ok(CheckpointPlanComponent {
            id: component.into(),
            source: WeightsSource::Dir(checkpoint_plan_resident_base_tier(
                family,
                &resolved.checkpoint_id,
                settings,
            )?),
            consumed: None,
            pin: None,
        }),
        gen_core::COMFYUI_TEXT_ENCODER_COMPONENT => from_layers("text_encoder"),
        gen_core::COMFYUI_VAE_COMPONENT => from_layers("vae"),
        // A fused SDXL checkpoint's model-agnostic CLIP tokenizer vocabulary. The staging root and
        // the pinned CLIP-L revision are the SDXL lane's own, so the plan route and that lane hand
        // the loader ONE directory rather than two copies (sc-20644 SDXL row).
        CHECKPOINT_PLAN_LDM_TOKENIZER_COMPONENT => Ok(CheckpointPlanComponent {
            id: component.into(),
            source: WeightsSource::Dir(resolve_sdxl_ldm_tokenizer_root_cache_only(
                settings,
                &resolved.checkpoint_id,
            )?),
            consumed: None,
            pin: None,
        }),
        // Anything else is a component only the FAMILY knows where to find — Mage-Flow's shared
        // `text_encoder` / `vae` live in an installed base tier addressed through the co-requisite
        // seam, not anywhere this route could guess. Ask that family's own resolver, so the plan
        // route and the family's other consumers refuse a missing component with one message.
        _ => {
            // A fused SDXL checkpoint's model-agnostic CLIP tokenizers under CANDLE's spelling
            // (`tokenizer_clip_l` / `tokenizer_clip_bigg`, where MLX spells the pair
            // `ldm_tokenizer` above). Same staging root, same pinned revisions, and the same one
            // table the bespoke candle lane stages from, so both routes hand the loader the
            // identical directory rather than two copies (sc-20651). `None` here means "not an
            // SDXL component id", which falls through to the family resolvers below.
            if let Some((dir, pin)) = resolve_sdxl_imported_component_cache_only(
                settings,
                family,
                component,
                &resolved.checkpoint_id,
            )? {
                return Ok(CheckpointPlanComponent {
                    id: component.into(),
                    source: WeightsSource::Dir(dir),
                    consumed: None,
                    pin: Some(pin),
                });
            }
            Err(WorkerError::InvalidPayload(format!(
                "[checkpoint-plan:missing-component] checkpoint {:?} ({family} family) requires                  component '{component}', which this runtime cannot supply for that family",
                resolved.checkpoint_id
            )))
        }
    }
}

/// The fused-LDM tokenizer component id (SDXL's `ldm_tokenizer`), spelled here because the constant
/// lives in the MLX-only `mlx-gen-sdxl` crate while this route serves both backends.
const CHECKPOINT_PLAN_LDM_TOKENIZER_COMPONENT: &str = "ldm_tokenizer";

/// Each plan family's resident base tier resolver: `(plan family, resolver)`.
///
/// Catalog data, not family truth: the adapter already declares that the family HAS a
/// `base-snapshot` dependency and which families may satisfy it. This is only the app's answer to
/// "and where did we install it, and is it complete". Each entry is the family's EXISTING resolver
/// — the same function, not a copy — so the plan route and that family's other consumers refuse a
/// missing or torn base with one message and one completeness probe. Adding a family is a one-row
/// change; a family with no row refuses by name rather than loading a neighbour's tier (E8).
#[allow(clippy::type_complexity)]
pub(super) const CHECKPOINT_PLAN_RESIDENT_BASE_TIERS: &[(
    &str,
    fn(&Settings) -> WorkerResult<PathBuf>,
)] = &[("krea_2", resolve_krea_imported_base_tier)];

/// The installed base tier directory for `family`, or that family's own typed refusal.
fn checkpoint_plan_resident_base_tier(
    family: &str,
    checkpoint_id: &str,
    settings: &Settings,
) -> WorkerResult<PathBuf> {
    let Some((_, resolve)) = CHECKPOINT_PLAN_RESIDENT_BASE_TIERS
        .iter()
        .find(|(candidate, _)| *candidate == family)
    else {
        return Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:missing-component] checkpoint {checkpoint_id:?} ({family} family) \
             requires a resident base tier, and this build records no installed base tier for that \
             family"
        )));
    };
    resolve(settings)
}

/// Account for the declared components in the cached Candle floor. A base snapshot supplies
/// only resident companion weights because the imported primary replaces its transformer.
/// Other components supply their complete file input through the prepared pins, including
/// auxiliary members such as tokenizer JSON that the snapshot's safetensors scan cannot price.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn checkpoint_plan_candle_components(
    sources: &PreparedCheckpointPlanSources,
    spec: &LoadSpec,
) -> WorkerResult<(Vec<PathBuf>, u64)> {
    let mut companions = Vec::new();
    let mut auxiliary_members = std::collections::BTreeMap::new();
    for component in &sources.components {
        let pin = component
            .pin
            .as_ref()
            .filter(|pin| spec.prepared_file_pins().get(pin.loader_path()) == Some(*pin));
        match (component.id.as_ref(), &component.source, pin) {
            (gen_core::BASE_SNAPSHOT_COMPONENT, WeightsSource::Dir(base_dir), None) => companions
                .extend(imported_base_snapshot_companions(
                    base_dir,
                    spec.text_encoder.is_some(),
                )),
            (id, WeightsSource::File(path), Some(pin))
                if id != gen_core::BASE_SNAPSHOT_COMPONENT && pin.loader_path() == path => {}
            (id, WeightsSource::Dir(dir), Some(pin))
                if id != gen_core::BASE_SNAPSHOT_COMPONENT
                    && pin.loader_path().parent() == Some(dir)
                    && pin.target_fingerprint().size > 0 =>
            {
                // Directory member bytes enter the incoming floor through their pins. That
                // alone supplies no evidence they can be reclaimed from the GPU.
                auxiliary_members.insert(pin.loader_path(), pin.target_fingerprint().size);
            }
            _ => {
                return Err(WorkerError::InvalidPayload(format!(
                    "[checkpoint-plan:unpriceable-component] checkpoint {:?} ({} family) declares component {:?} as {:?}, which this route's candle floor cannot account for; admitting it would leave those bytes unpriced",
                    sources.checkpoint_id,
                    sources.resolved.family(),
                    component.id,
                    component.source,
                )))
            }
        }
    }
    let auxiliary_bytes = auxiliary_members
        .into_values()
        .fold(0_u64, u64::saturating_add);
    Ok((companions, auxiliary_bytes))
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn prepare_checkpoint_plan_candle_floor(
    model: &str,
    settings: &Settings,
    sources: &PreparedCheckpointPlanSources,
    spec: &LoadSpec,
) -> WorkerResult<super::base_admission::CachedCandleBaseFloorAdmission> {
    let (companions, auxiliary_bytes) = if sources.loader_base.is_some() {
        // The complete selected companion members are already in the prepared pin set. The base
        // root supplies architecture JSON only: its original transformer is replaced and unpriced.
        let auxiliary_bytes = sources
            .companion_pins
            .iter()
            .filter(|pin| {
                !pin.loader_path()
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            })
            .fold(0_u64, |total, pin| {
                total.saturating_add(pin.target_fingerprint().size)
            });
        (Vec::new(), auxiliary_bytes)
    } else {
        checkpoint_plan_candle_components(sources, spec)?
    };
    // The engine reads the prompt enhancer's head only for a request that writes a caption, and
    // prices it on that request. Its file is not part of the cold load.
    let mut enhancer_head_bytes = 0_u64;
    for component in &sources.components {
        if component.id.as_ref() != sceneworks_core::moss_image::PROMPT_ENHANCER_COMPONENT {
            continue;
        }
        if let WeightsSource::File(path) = &component.source {
            let pin = spec.prepared_file_pin_for(path).map_err(|error| {
                crate::classify_engine_error(
                    "Checkpoint plan enhancer head admission failed",
                    error,
                )
            })?;
            enhancer_head_bytes = pin.map_or(0, |pin| pin.target_fingerprint().size);
        }
    }
    let companion_refs = companions.iter().map(PathBuf::as_path).collect::<Vec<_>>();
    Ok(
        prepare_cached_candle_base_floor(
            model,
            "Checkpoint plan",
            settings,
            spec,
            &companion_refs,
        )?
        .without_unloaded_source(enhancer_head_bytes)
        .without_auxiliary_reclaim_credit(auxiliary_bytes),
    )
}

/// Select the plan-driven route for a plan-backed manifest entry. An empty selection with no
/// retained refusal happens only when the entry is not plan-backed; a plan-backed entry that cannot
/// be served either refuses here or retains its refusal for the router's fall-through, never a
/// silent fall-through to the stub.
#[cfg(test)]
pub(super) fn prepare_checkpoint_plan_sources(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<CheckpointPlanSelection> {
    prepare_checkpoint_plan_sources_with_shape(
        request,
        settings,
        checkpoint_plan_serves_request_shape(request),
    )
}

pub(super) fn prepare_checkpoint_plan_sources_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> WorkerResult<CheckpointPlanSelection> {
    prepare_checkpoint_plan_sources_with_shape(
        execution,
        settings,
        checkpoint_plan_serves_request_shape_resolved(execution),
    )
}

/// Resolve a registered component replacement against the immutable builtin product declaration.
/// Both ordinary model loading and this route use the same descriptor/co-requisite resolver.
#[allow(clippy::type_complexity)]
fn prepare_reused_checkpoint_loader(
    adapter: &gen_core::CheckpointAdapterRegistration,
    descriptor: &gen_core::ModelDescriptor,
    resolved: &ResolvedCheckpointV1,
    entry: &JsonObject,
    moss_options: Option<&gen_core::moss_image::MossImageOptions>,
    settings: &Settings,
) -> WorkerResult<
    Option<(
        PathBuf,
        std::collections::BTreeMap<String, WeightsSource>,
        Vec<gen_core::PinnedWeightsFile>,
    )>,
> {
    let Some(reuse) = adapter.loader_reuse else {
        return Ok(None);
    };
    let base = sceneworks_core::checkpoint_loader::bound_base(entry)
        .map_err(WorkerError::InvalidPayload)?
        .ok_or_else(|| {
            WorkerError::InvalidPayload("Checkpoint loader has no compatible base binding".into())
        })?;
    let base_id = base["id"].as_str().expect("builtin base id");
    let declared_base = resolved
        .plan
        .context
        .get(sceneworks_core::model_artifacts::provenance::MODEL_DECLARATION_KEY)
        .and_then(|declaration| declaration.pointer("/baseLineage/baseModel"))
        .and_then(Value::as_str);
    if declared_base != Some(base_id) {
        return Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:base-mismatch] checkpoint {:?} binds base {:?}, but the selected model declares {base_id:?}",
            resolved.checkpoint_id, declared_base
        )));
    }
    let primary = sceneworks_core::model_artifacts::artifact_selection::model_download(&base)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "Base {base_id:?} has no primary source declaration"
            ))
        })?;
    let snapshot = |row: &Value| -> WorkerResult<PathBuf> {
        let repo = row.get("repo").and_then(Value::as_str).ok_or_else(|| {
            WorkerError::InvalidPayload("Base component has no repository".into())
        })?;
        let revision = row.get("revision").and_then(Value::as_str).ok_or_else(|| {
            WorkerError::InvalidPayload("Base component has no immutable revision".into())
        })?;
        crate::huggingface_pinned_snapshot_dir(&settings.data_dir, repo, revision)
            .ok_or_else(|| WorkerError::InvalidPayload(format!("Base {base_id:?} component {repo}@{revision} is missing; install or repair the compatible base in Models")))
    };
    let root = snapshot(&primary)?;
    let mut components = crate::model_jobs::resolve_co_requisites(descriptor, &base, settings)?;
    // The selected step mode's published low-rank files, and the prompt enhancer's head when the
    // request's entry binds the installed one, from the base's own frozen declaration.
    let base_entry = base.as_object().expect("builtin base object");
    let selected = match moss_options {
        Some(options) => sceneworks_core::moss_image::selected_components(base_entry, options)
            .map_err(WorkerError::InvalidPayload)?,
        None => base_entry.clone(),
    };
    let selected = Value::Object(sceneworks_core::moss_image::with_installed_enhancer_head(
        selected,
        base_entry,
        |_| binds_prompt_enhancer_head(entry),
    ));
    let is_optional = |row: &Value| {
        row.get("componentId")
            .and_then(Value::as_str)
            .is_some_and(sceneworks_core::moss_image::is_bound_component_id)
    };
    let downloads = selected
        .get("downloads")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    for id in downloads
        .iter()
        .filter(|row| is_optional(row))
        .filter_map(|row| row.get("componentId").and_then(Value::as_str))
    {
        let source = crate::model_jobs::resolve_optional_component(&selected, id, settings)
            .ok_or_else(|| {
                WorkerError::InvalidPayload(format!(
                    "MOSS component {id} missing; install the selected optional package in Models"
                ))
            })?;
        components.insert(id.to_owned(), source);
    }
    let mut pins = Vec::new();
    let mut pin = |path: PathBuf| -> WorkerResult<()> {
        pins.push(crate::paths::pin_app_managed_model_file(
            settings,
            &path,
            "Checkpoint companion",
        )?);
        Ok(())
    };
    // A replacement keeps configuration from the base, but never pins/reads its old denoiser.
    for relative in primary
        .get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        if sceneworks_core::checkpoint_loader::is_base_descriptor(relative)
            && !relative.contains(['*', '?', '['])
        {
            pin(crate::safe_join(&root, relative)?)?;
        }
    }
    for row in downloads {
        let Some(id) = row.get("componentId").and_then(Value::as_str) else {
            continue;
        };
        let Some(source) = components.get(id) else {
            continue;
        };
        if let WeightsSource::File(path) = source {
            if is_optional(row) {
                verify_moss_optional_file(row, path)?;
            }
            pin(path.clone())?;
            continue;
        }
        let directory = snapshot(row)?;
        for relative in row
            .get("files")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            let path = crate::safe_join(&directory, relative)?;
            if relative.contains(['*', '?', '[']) {
                let matches = glob::glob(&path.to_string_lossy())
                    .map_err(|e| WorkerError::InvalidPayload(e.to_string()))?;
                for member in matches {
                    let member = member.map_err(|e| WorkerError::InvalidPayload(e.to_string()))?;
                    if member.is_file() {
                        pin(member)?;
                    }
                }
            } else {
                pin(path)?;
            }
        }
    }
    if reuse.base_component_role != "base-snapshot" {
        return Err(WorkerError::InvalidPayload(format!(
            "Unknown reusable loader base role {:?}",
            reuse.base_component_role
        )));
    }
    Ok(Some((root, components, pins)))
}

/// Whether the server bound the installed prompt-enhancer head to this request's entry. It does so
/// whether or not the request enhances, so the toggle never changes the load. The MLX loader has no
/// enhancer and refuses the component.
fn binds_prompt_enhancer_head(entry: &JsonObject) -> bool {
    !cfg!(target_os = "macos") && sceneworks_core::moss_image::binds_enhancer_head(entry)
}

/// The frozen identity of one published optional file, as the built-in MOSS lane checks it.
fn verify_moss_optional_file(row: &Value, path: &Path) -> WorkerResult<()> {
    let field = |key: &str| row.get(key).and_then(Value::as_str).unwrap_or_default();
    let relative = row
        .pointer("/files/0")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let pin = gen_core::PinnedWeightsFile::pin(path)
        .map_err(|error| crate::classify_engine_error("MOSS component pin", error))?;
    gen_core::moss_image::verify_moss_image_asset(&pin, field("repo"), field("revision"), relative)
        .map_err(|error| crate::classify_engine_error("MOSS frozen component identity", error))
}

#[cfg(test)]
mod reusable_loader_tests {
    use super::*;
    use sceneworks_core::checkpoint_import::{
        CheckpointCatalogRecordV1, ImportLayerV1, ImportPlanV1, SourceLocatorV1,
    };

    struct Fixture {
        _data: tempfile::TempDir,
        _cache: sceneworks_core::hf_home::test_support::CacheRootGuard,
        settings: Settings,
        entry: JsonObject,
        resolved: ResolvedCheckpointV1,
        descriptor: gen_core::ModelDescriptor,
        shared_vae: PathBuf,
    }

    fn fixture() -> Fixture {
        fixture_bound_to("moss_image_base")
    }

    fn fixture_bound_to(base_id: &'static str) -> Fixture {
        let data = tempfile::tempdir().unwrap();
        let hub = data.path().join("hub");
        let cache = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
            data.path().to_path_buf(),
            hub.clone(),
        );
        let mut settings = crate::test_env::offline_settings();
        settings.data_dir = data.path().to_path_buf();
        let mut entry = json!({"id":"serenity","family":sceneworks_core::model_family::MOSS_IMAGE,"baseModel":base_id})
            .as_object()
            .unwrap()
            .clone();
        sceneworks_core::checkpoint_loader::apply_bound_base_defaults(&mut entry).unwrap();
        let base = sceneworks_core::checkpoint_loader::bound_base(&entry)
            .unwrap()
            .unwrap();
        let mut shared_vae = PathBuf::new();
        for row in sceneworks_core::checkpoint_loader::component_downloads(&base) {
            let repo = row["repo"].as_str().unwrap();
            let root = hub
                .join(format!("models--{}", repo.replace('/', "--")))
                .join("snapshots")
                .join(row["revision"].as_str().unwrap());
            for relative in row["files"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(Value::as_str)
            {
                let path = root.join(relative);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                // Only source selection, hashes and shapes run here; no model loads or arrays.
                std::fs::write(&path, b"fixture metadata and weight source").unwrap();
                if relative == "vae/diffusion_pytorch_model.safetensors" {
                    shared_vae = path;
                }
            }
        }
        let imported = data.path().join("serenity.safetensors");
        std::fs::write(&imported, b"selected imported checkpoint bytes").unwrap();
        let digest = sceneworks_core::checkpoint_plan_store::source_file_sha256_with_check(
            &imported,
            &|| Ok(()),
        )
        .unwrap();
        let layer = ImportLayerV1 {
            layer_id: "transformer".into(),
            role: "transformer".into(),
            target_path: "serenity.safetensors".into(),
            container: CheckpointContainerV1::Safetensors,
            source: SourceLocatorV1::linked("fixture", "serenity.safetensors", digest).unwrap(),
        };
        let mut plan = ImportPlanV1::new(
            "fixture-plan",
            sceneworks_core::model_family::MOSS_IMAGE,
            vec![layer.clone()],
        )
        .unwrap();
        plan.context =
            sceneworks_core::model_artifacts::provenance::import_declaration_context(&entry)
                .unwrap();
        let resolved = ResolvedCheckpointV1 {
            checkpoint_id: "linked/fixture/serenity.safetensors".into(),
            record: CheckpointCatalogRecordV1::from_plan(
                "linked/fixture/serenity.safetensors",
                &plan,
            )
            .unwrap(),
            plan,
            layers: vec![ResolvedLayerV1 {
                layer,
                path: imported,
                rehashed: false,
            }],
        };
        let descriptor = gen_core::ModelDescriptor {
            id: base_id,
            family: "moss_image",
            backend: "candle",
            modality: gen_core::Modality::Image,
            capabilities: Default::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &["moss-shared-snapshot"],
            control_kinds: None,
        };
        Fixture {
            _data: data,
            _cache: cache,
            settings,
            entry,
            resolved,
            descriptor,
            shared_vae,
        }
    }

    #[test]
    fn reused_loader_pins_the_imported_primary_and_selected_companions() {
        let fx = fixture();
        let adapter = &gen_core::MOSS_IMAGE_CHECKPOINT_ADAPTER;
        let (root, mut components, companion_pins) = prepare_reused_checkpoint_loader(
            adapter,
            &fx.descriptor,
            &fx.resolved,
            &fx.entry,
            None,
            &fx.settings,
        )
        .unwrap()
        .unwrap();
        let primary =
            checkpoint_plan_primary(&fx.resolved, gen_core::ImportedModelSource::TransformerFile)
                .unwrap();
        let imported = primary.weights.clone();
        let lora = fx.settings.data_dir.join("style.safetensors");
        std::fs::write(&lora, b"selected style adapter").unwrap();
        let source = PreparedCheckpointPlanSources {
            checkpoint_id: fx.resolved.checkpoint_id.clone(),
            resolved: fx.resolved,
            adapter,
            descriptor: fx.descriptor,
            bound_provider: None,
            source: gen_core::ImportedModelSource::TransformerFile,
            operation: gen_core::ImportedModelOperation::Generate,
            primary: primary.weights,
            components: vec![CheckpointPlanComponent {
                id: "moss-shared-snapshot".into(),
                source: components.remove("moss-shared-snapshot").unwrap(),
                consumed: None,
                pin: None,
            }],
            primary_pins: primary.pins,
            loader_base: Some(root.clone()),
            companion_pins,
            adapters: PreparedAdapters {
                specs: vec![gen_core::AdapterSpec::new(
                    lora.clone(),
                    0.8,
                    gen_core::AdapterKind::Lora,
                )],
                pins: vec![gen_core::PinnedWeightsFile::pin(&lora).unwrap()],
            },
        };
        let spec = checkpoint_plan_load_spec(&source, None).unwrap();
        assert_eq!(spec.weights, WeightsSource::Dir(root.clone()));
        assert_eq!(spec.checkpoint_component("transformer"), Some(&imported));
        assert!(spec.prepared_file_pins().get(&fx.shared_vae).is_some());
        assert_eq!(spec.adapters.len(), 1);
        assert_eq!(
            (&spec.adapters[0].path, spec.adapters[0].scale),
            (&lora, 0.8)
        );
        assert!(spec.prepared_file_pins().get(&lora).is_some());
        let old_base = root.join("transformer/diffusion_pytorch_model-00001-of-00003.safetensors");
        std::fs::write(&old_base, b"base bytes are not selected").unwrap();
        assert!(spec.prepared_file_pins().get(&old_base).is_none());
        assert!(spec.validate_prepared_file_pins().is_ok());
        let WeightsSource::File(imported) = imported else {
            panic!("single file source");
        };
        std::fs::write(imported, b"changed imported checkpoint").unwrap();
        assert!(spec.validate_prepared_file_pins().is_err());
    }

    /// An SFT-bound import runs the published step modes: the selected one's file comes from the
    /// built-in SFT declaration, and only its frozen bytes are accepted.
    #[test]
    fn an_sft_import_binds_the_selected_step_mode_and_checks_its_identity() {
        use gen_core::moss_image::{MossImageAcceleration, MossImageOptions};
        let fx = fixture_bound_to("moss_image_sft");
        let prepare = |acceleration| {
            prepare_reused_checkpoint_loader(
                &gen_core::MOSS_IMAGE_CHECKPOINT_ADAPTER,
                &fx.descriptor,
                &fx.resolved,
                &fx.entry,
                Some(&MossImageOptions {
                    acceleration,
                    ..Default::default()
                }),
                &fx.settings,
            )
        };
        let (_, components, _) = prepare(MossImageAcceleration::Off).unwrap().unwrap();
        assert_eq!(
            components.keys().map(String::as_str).collect::<Vec<_>>(),
            ["moss-shared-snapshot"]
        );
        let error = prepare(MossImageAcceleration::Turbo4Bf16).unwrap_err();
        assert!(
            error.to_string().contains("install the selected optional"),
            "{error}"
        );

        let base = sceneworks_core::checkpoint_loader::bound_base(&fx.entry)
            .unwrap()
            .unwrap();
        let selected = sceneworks_core::moss_image::selected_components(
            base.as_object().unwrap(),
            &MossImageOptions {
                acceleration: MossImageAcceleration::Turbo4Bf16,
                ..Default::default()
            },
        )
        .unwrap();
        let row = selected["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| {
                row["componentId"]
                    .as_str()
                    .is_some_and(sceneworks_core::moss_image::is_runtime_optional_component_id)
            })
            .unwrap();
        let path = fx
            .settings
            .data_dir
            .join("hub")
            .join(format!(
                "models--{}",
                row["repo"].as_str().unwrap().replace('/', "--")
            ))
            .join("snapshots")
            .join(row["revision"].as_str().unwrap())
            .join(row["files"][0].as_str().unwrap());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"not the published adapter").unwrap();
        let error = prepare(MossImageAcceleration::Turbo4Bf16).unwrap_err();
        assert!(
            !error.to_string().contains("install the selected optional"),
            "{error}"
        );
    }

    /// The enhancer head joins the load only when the server bound the installed one to the
    /// import's entry, and only its frozen bytes are accepted.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn an_import_binds_the_installed_enhancer_head_and_checks_its_identity() {
        let mut fx = fixture();
        let head = sceneworks_core::moss_image::enhancer_head_rows(&fx.entry)
            .first()
            .cloned()
            .expect("the import inherits the enhancer head");
        let prepare = |fx: &Fixture| {
            prepare_reused_checkpoint_loader(
                &gen_core::MOSS_IMAGE_CHECKPOINT_ADAPTER,
                &fx.descriptor,
                &fx.resolved,
                &fx.entry,
                None,
                &fx.settings,
            )
        };
        let (_, components, _) = prepare(&fx).unwrap().unwrap();
        assert!(!components.contains_key("moss-prompt-enhancer-head"));

        fx.entry = sceneworks_core::moss_image::with_installed_enhancer_head(
            fx.entry.clone(),
            &fx.entry,
            |_| true,
        );
        assert!(binds_prompt_enhancer_head(&fx.entry));
        let error = prepare(&fx).unwrap_err();
        assert!(
            error.to_string().contains("install the selected optional"),
            "{error}"
        );
        let path = fx
            .settings
            .data_dir
            .join("hub")
            .join(format!(
                "models--{}",
                head["repo"].as_str().unwrap().replace('/', "--")
            ))
            .join("snapshots")
            .join(head["revision"].as_str().unwrap())
            .join(head["files"][0].as_str().unwrap());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"not the published head").unwrap();
        let error = prepare(&fx).unwrap_err();
        assert!(
            !error.to_string().contains("install the selected optional"),
            "{error}"
        );
    }

    /// One engine call renders one image, so a replay's captions follow their prompts.
    #[test]
    fn recorded_captions_follow_their_prompt_to_each_image() {
        let request = |count: u32| {
            ImageRequest::from_payload(
                json!({"model":"serenity","prompt":"a fox","prompts":["a fox","a wolf"],
                    "count":count,"seed":7,"advanced":{"enhancePrompt":true}})
                .as_object()
                .unwrap(),
            )
        };
        let prototype = |captions: &[&str]| {
            let mut prototype = GenerationRequest::default();
            prototype.extensions.moss_image = Some(gen_core::MossImageExtension {
                options: Some(gen_core::moss_image::MossImageOptions {
                    prompt_enhancer: Some(gen_core::moss_image::MossPromptEnhancer {
                        captions: captions.iter().map(|value| (*value).to_owned()).collect(),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            });
            prototype
        };
        let replay = prototype(&["a red fox at dawn", "a grey wolf in snow"]);
        let request = request(2);
        let images = checkpoint_plan_images(&request, &replay).unwrap();
        assert_eq!(images.len(), 4);
        for image in &images {
            let expected = if image.prompt == "a fox" {
                "a red fox at dawn"
            } else {
                "a grey wolf in snow"
            };
            assert_eq!(image.caption.as_deref(), Some(expected));
        }
        assert!(checkpoint_plan_images(&request, &prototype(&["only one"])).is_err());
        assert!(checkpoint_plan_images(&request, &prototype(&[]))
            .unwrap()
            .iter()
            .all(|image| image.caption.is_none()));

        let enhance = PromptEnhance::from_advanced(
            "moss_image_base",
            json!({"enhancePrompt":true,"enhanceMaxTokens":32768})
                .as_object()
                .unwrap(),
        )
        .unwrap();
        let mut generation = replay.clone();
        checkpoint_plan_enhance(
            &enhance,
            &mut generation,
            images[3].caption.clone(),
            gen_core::PromptEnhancementSink::default(),
        );
        assert!(generation.enhance_prompt);
        assert_eq!(
            generation
                .extensions
                .moss_image
                .unwrap()
                .options
                .unwrap()
                .prompt_enhancer
                .unwrap()
                .captions,
            ["a grey wolf in snow"]
        );
    }

    #[test]
    fn missing_companion_and_changed_base_binding_refuse_before_loading() {
        let mut fx = fixture();
        let adapter = &gen_core::MOSS_IMAGE_CHECKPOINT_ADAPTER;
        fx.resolved
            .plan
            .context
            .get_mut(sceneworks_core::model_artifacts::provenance::MODEL_DECLARATION_KEY)
            .unwrap()["baseLineage"]["baseModel"] = json!("moss_image_sft");
        assert!(prepare_reused_checkpoint_loader(
            adapter,
            &fx.descriptor,
            &fx.resolved,
            &fx.entry,
            None,
            &fx.settings
        )
        .unwrap_err()
        .to_string()
        .contains("base-mismatch"));
        fx.resolved.plan.context =
            sceneworks_core::model_artifacts::provenance::import_declaration_context(&fx.entry)
                .unwrap();
        std::fs::remove_file(&fx.shared_vae).unwrap();
        assert!(prepare_reused_checkpoint_loader(
            adapter,
            &fx.descriptor,
            &fx.resolved,
            &fx.entry,
            None,
            &fx.settings
        )
        .unwrap_err()
        .to_string()
        .contains("missing"));
        fx.entry.insert("baseModel".into(), json!("krea_2_raw"));
        assert!(prepare_reused_checkpoint_loader(
            adapter,
            &fx.descriptor,
            &fx.resolved,
            &fx.entry,
            None,
            &fx.settings
        )
        .unwrap_err()
        .to_string()
        .contains("incompatible"));
    }
}

fn prepare_checkpoint_plan_sources_with_shape(
    request: &ImageRequest,
    settings: &Settings,
    serves_shape: bool,
) -> WorkerResult<CheckpointPlanSelection> {
    let Some(checkpoint_id) = checkpoint_plan_checkpoint_id(&request.model_manifest_entry) else {
        return Ok(CheckpointPlanSelection::default());
    };
    if !serves_shape {
        return checkpoint_plan_unservable_shape(
            request,
            format!(
                "[checkpoint-plan:unsupported-operation] checkpoint {checkpoint_id:?} is served \
                 through the plan-driven route for text-to-image generation only; edit, reference, \
                 pose, multi-phase, LoRA, and Hires.fix requests are not on this route yet"
            ),
        );
    }
    let store = CheckpointPlanStore::open(&settings.data_dir);
    // Integrity: never declined, always fatal. A drifted, missing, or tampered plan must not fall
    // through to a lane that would load the same bytes unverified.
    let resolved = resolve_checkpoint_plan_with_progress(&store, checkpoint_id, settings)
        .map_err(checkpoint_plan_refusal)?;
    let family = resolved.family().to_owned();
    // Family truth, in the order a planner needs it: is there an adapter at all, is this backend
    // eligible for it, and what on-disk shape do its dialects describe. All three come from the
    // registered adapter, so a family is added by registering one (E2).
    let adapter = match checkpoint_plan_adapter(&family, checkpoint_id) {
        Ok(adapter) => adapter,
        Err(error) => return checkpoint_plan_unservable(request, error.to_string()),
    };
    if let Err(error) = checkpoint_plan_backend_eligible(adapter, checkpoint_id) {
        return checkpoint_plan_unservable(request, error.to_string());
    }
    let source = match checkpoint_plan_source_shape(adapter, checkpoint_id) {
        Ok(source) => source,
        Err(error) => return checkpoint_plan_unservable(request, error.to_string()),
    };
    let operation = checkpoint_plan_operation(request);
    let bound_provider =
        sceneworks_core::checkpoint_loader::bound_provider(&request.model_manifest_entry);
    let Some(descriptor) = crate::inference_runtime::imported_model_descriptor_as(
        &family,
        source,
        operation,
        bound_provider,
    ) else {
        return checkpoint_plan_unservable(
            request,
            format!(
                "[checkpoint-plan:no-adapter-binding] checkpoint {checkpoint_id:?}: this runtime's \
                 provider registry has no {family:?} adapter bound for {source:?} {operation:?} on \
                 this backend"
            ),
        );
    };
    if let Some(reason) =
        checkpoint_plan_request_shape_refusal(request, &descriptor, operation, checkpoint_id)
    {
        return checkpoint_plan_unservable_shape(request, reason);
    }
    let primary = match checkpoint_plan_primary(&resolved, source) {
        Ok(primary) => primary,
        Err(error) => return checkpoint_plan_unservable(request, error.to_string()),
    };
    let CheckpointPlanPrimary {
        weights: primary_weights,
        mut consumed,
        pins: primary_pins,
    } = primary;
    if adapter.loader_reuse.is_some() && request.portable_aux.has_paths() {
        return Err(WorkerError::InvalidPayload("Portable component bindings for this reusable checkpoint loader must be staged as a complete base closure; local cache fallback is refused".into()));
    }
    let moss_options = request
        .native_generation_request()
        .map_err(WorkerError::InvalidPayload)?
        .and_then(|native| native.extensions.moss_image)
        .and_then(|moss| moss.options);
    let reused = prepare_reused_checkpoint_loader(
        adapter,
        &descriptor,
        &resolved,
        &request.model_manifest_entry,
        moss_options.as_ref(),
        settings,
    )?;
    let (loader_base, mut declared_components, companion_pins) = match reused {
        Some((root, components, pins)) => (Some(root), components, pins),
        None => (None, std::collections::BTreeMap::new(), Vec::new()),
    };
    let mut components = Vec::with_capacity(descriptor.required_components.len());
    for component in descriptor.required_components {
        if let Some(source) = declared_components.remove(*component) {
            components.push(CheckpointPlanComponent {
                id: (*component).into(),
                source,
                consumed: None,
                pin: None,
            });
            continue;
        }
        let mut resolved_component =
            match resolve_checkpoint_plan_component(component, &resolved, settings) {
                Ok(component) => component,
                Err(error) => return checkpoint_plan_unservable(request, error.to_string()),
            };
        if let Some(layer_id) = resolved_component.consumed.take() {
            consumed.insert(layer_id);
        }
        components.push(resolved_component);
    }
    // What the provider does not require: the step mode's files and the prompt enhancer's head,
    // already pinned above.
    components.extend(
        declared_components
            .into_iter()
            .filter(|(id, _)| sceneworks_core::moss_image::is_bound_component_id(id))
            .map(|(id, source)| CheckpointPlanComponent {
                id: id.into(),
                source,
                consumed: None,
                pin: None,
            }),
    );
    let adapters = resolve_prepared_adapters(request, settings)?;
    // Last, because a component is one of the things that CAN consume a layer: only now is the
    // consumed set complete, so only now can "this plan carries bytes nobody loads" be decided.
    if let Err(error) = checkpoint_plan_unconsumed_layers(&resolved, &consumed) {
        return checkpoint_plan_unservable(request, error.to_string());
    }
    Ok(CheckpointPlanSelection::served(
        PreparedCheckpointPlanSources {
            checkpoint_id: checkpoint_id.to_owned(),
            resolved,
            adapter,
            descriptor,
            bound_provider,
            source,
            operation,
            primary: primary_weights,
            components,
            primary_pins,
            loader_base,
            companion_pins,
            adapters,
        },
    ))
}

/// Whether an entry's DECLARED family routes it to `family`'s lane at all.
///
/// The question every bespoke plan-source helper must ask FIRST, and the distinction that keeps
/// `family-mismatch` meaningful. A lane is offered every plan-backed request whose shape the plan
/// route declined, including requests belonging to other families — a plan-backed `krea_2` entry
/// carrying Hires.fix is offered to the Mage-Flow lane on its way past. That is not a corrupt plan
/// and not an error; it is simply not that lane's request, so the lane declines.
///
/// Without this the store was opened for every such request and the plan's own family compared
/// against the asking lane's, so a perfectly good Krea checkpoint raised a FATAL
/// `[checkpoint-plan:family-mismatch]` from the Mage-Flow lane — and `prepare_image_route`
/// propagates that with `?`, so the job died instead of being served by Krea's lane.
///
/// An entry with NO declared family is offered to every lane, exactly as it is today: the plan is
/// then the only authority, and [`checkpoint_plan_family_matches`] is what decides.
fn checkpoint_plan_entry_routes_to(entry: &JsonObject, family: &str) -> bool {
    crate::payload::trimmed_string(entry.get("family")).is_none_or(|declared| declared == family)
}

/// The importer-stamped structural dialect of one plan-backed manifest entry.
///
/// Family identity cannot answer this: FLUX.2 registers both a standalone transformer file and a
/// ComfyUI tree. Missing and unknown labels fail closed so a sibling family lane cannot claim the
/// plan by family alone. These are the canonical labels emitted by the catalog and capability facts.
#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
pub(super) fn checkpoint_plan_entry_source_shape(
    entry: &JsonObject,
) -> Option<gen_core::ImportedModelSource> {
    match entry.get("importSourceShape").and_then(Value::as_str) {
        Some("transformer_file") => Some(gen_core::ImportedModelSource::TransformerFile),
        Some("fused_checkpoint") => Some(gen_core::ImportedModelSource::FusedCheckpoint),
        Some("transformer_directory") => Some(gen_core::ImportedModelSource::TransformerDirectory),
        Some("comfy_ui_tree") => Some(gen_core::ImportedModelSource::ComfyUiTree),
        _ => None,
    }
}

/// Refuse a plan whose family is not the one the asking lane loads.
///
/// Reached only for an entry whose DECLARED family already routes here
/// ([`checkpoint_plan_entry_routes_to`]), so a mismatch at this point means the entry claims one
/// family and its compiled plan says another — a corrupt or edited entry. That stays FATAL: handing
/// a mislabelled checkpoint to the wrong family's loader is the silent substitution E8 forbids.
fn checkpoint_plan_family_matches(
    resolved: &ResolvedCheckpointV1,
    checkpoint_id: &str,
    family: &str,
) -> WorkerResult<()> {
    if resolved.family() == family {
        return Ok(());
    }
    Err(WorkerError::InvalidPayload(format!(
        "[checkpoint-plan:family-mismatch] checkpoint {checkpoint_id:?} compiles to the {:?} \
         family, but this entry declares {family:?} and routes to that lane; a plan is never \
         loaded by another family's loader",
        resolved.family()
    )))
}

/// The verified plan layer a family's BESPOKE lane must load, for a plan-backed entry whose request
/// this route does not claim.
///
/// The two halves of sc-20644's per-family parity are separable: WHICH lane runs a request is the
/// single-claim discriminator ([`request_is_checkpoint_plan_backed`]), and WHICH BYTES that lane
/// opens is the plan. Before this existed the second half was tied to the first — a plan-backed
/// entry's bespoke lane declined outright — so importing a checkpoint through the managed or linked
/// path REMOVED every capability the plan route does not yet serve (LoRA, edit, pose, multi-phase,
/// img2img, Hires.fix), and a LINKED checkpoint, which has no installed path at all, could not reach
/// them by any route. The family's lane now serves those shapes, on the SAME verified layer the plan
/// route would have handed the provider, so the two routes are byte-identical inputs to the same
/// generation body and a fixed seed renders equal on either (E2/E5).
///
/// `Ok(None)` only when the entry is not plan-backed; every other outcome is decided here:
///
/// * integrity — a drifted, missing or tampered plan is FATAL, exactly as it is on the plan route.
///   Falling back to a directory scan of the same bytes the store just rejected is the silent
///   substitution E7/E8 forbid, and it is the reason this helper resolves the store rather than
///   letting the lane's own scan continue.
/// * family — a plan compiled for another family never feeds this lane, even if the manifest entry
///   claims otherwise.
/// * shape — a bespoke lane whose primary is one FILE cannot be handed a component directory; that
///   refuses by name rather than loading the directory's first shard.
/// * completeness — a plan carrying layers this lane does not source (a linked Krea directory's own
///   `vae` / `text_encoder`) refuses through the SAME [`checkpoint_plan_unconsumed_layers`] the plan
///   route uses, because loading the plan's transformer while quietly substituting the resident base
///   tier's encoder and VAE would consume the plan only partly while claiming it fully.
/// * routing — an entry whose DECLARED family is another lane's is DECLINED, not refused; see
///   [`checkpoint_plan_entry_routes_to`].
pub(crate) fn checkpoint_plan_bespoke_primary_pin(
    request: &ImageRequest,
    settings: &Settings,
    family: &str,
) -> WorkerResult<Option<gen_core::PinnedWeightsFile>> {
    let Some((checkpoint_id, source, primary)) =
        checkpoint_plan_bespoke_primary(request, settings, family)?
    else {
        return Ok(None);
    };
    if source == gen_core::ImportedModelSource::TransformerDirectory {
        return Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:unsupported-operation] checkpoint {checkpoint_id:?} ({family} family) \
             resolves to a component directory, which this family's single-file lane cannot open"
        )));
    }
    // A non-directory shape's selection is exactly its backbone layer, so its pin list is the one
    // pin the lane loads. Assert rather than index blindly: a future shape that widened the
    // selection would otherwise silently hand the lane the first of several files.
    match primary.pins.as_slice() {
        [pin] => Ok(Some(pin.clone())),
        many => Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:ambiguous-component] checkpoint {checkpoint_id:?} ({family} family) \
             resolves a {source:?} primary to {} files; this family's lane loads exactly one",
            many.len()
        ))),
    }
}

/// A plan-sourced ComfyUI tree: the backbone plus each sidecar role the lane declared it consumes.
///
/// The tree families (Z-Image, Qwen-Image, FLUX.2) differ from the single-file ones in that their
/// checkpoint is SEVERAL files — a transformer, and depending on the family a text encoder and a
/// VAE — and the bespoke lanes assemble those from a live catalog scan of an `external_base_*` row.
/// A LINKED tree has no such row, so the plan's own verified layers are the only source, and they
/// are also the only source that was hashed by the inspector and re-checked by the store.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) struct CheckpointPlanBespokeTree {
    pub(crate) primary: gen_core::PinnedWeightsFile,
    /// `(role, pin)` for each role the caller declared, in the order it declared them.
    pub(crate) sidecars: Vec<(&'static str, gen_core::PinnedWeightsFile)>,
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
impl CheckpointPlanBespokeTree {
    /// The pin for one REQUIRED sidecar role. Panics only on a role the caller did not declare as
    /// required, which is a programming error rather than a runtime condition — a role declared and
    /// absent already refused inside [`checkpoint_plan_bespoke_tree`].
    pub(crate) fn sidecar(&self, role: &str) -> &gen_core::PinnedWeightsFile {
        self.optional_sidecar(role).unwrap_or_else(|| {
            panic!("role {role:?} was not declared required to checkpoint_plan_bespoke_tree")
        })
    }

    /// The pin for an OPTIONAL sidecar role: `None` when the plan does not carry it, which is the
    /// family's signal to fall back to its resident snapshot's own copy.
    pub(crate) fn optional_sidecar(&self, role: &str) -> Option<&gen_core::PinnedWeightsFile> {
        self.sidecars
            .iter()
            .find(|(candidate, _)| *candidate == role)
            .map(|(_, pin)| pin)
    }
}

/// The TREE form of [`checkpoint_plan_bespoke_primary_pin`], for a family whose checkpoint is a
/// backbone plus named sidecar artifacts.
///
/// `consumed_roles` is the lane's DECLARATION of which sidecars it loads, and it is what makes the
/// completeness check meaningful: the unconsumed-layer refusal runs over the backbone plus exactly
/// these roles, so a plan carrying an artifact the lane would silently replace with a resident
/// snapshot's own copy refuses instead (E8). Declaring a role the plan does not carry refuses too —
/// a lane never loads a sidecar the plan did not record.
///
/// `optional_roles` is for a family whose tree MAY carry an artifact (Qwen-Image's in-place VAE): a
/// plan that has it consumes it, a plan that does not falls back to the family's resident snapshot.
/// The distinction is the family's, not this route's, and it is spelled at the call site so the
/// completeness check still refuses anything neither list names.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn checkpoint_plan_bespoke_tree(
    request: &ImageRequest,
    settings: &Settings,
    family: &str,
    consumed_roles: &[&'static str],
    optional_roles: &[&'static str],
) -> WorkerResult<Option<CheckpointPlanBespokeTree>> {
    let Some(checkpoint_id) = checkpoint_plan_checkpoint_id(&request.model_manifest_entry) else {
        return Ok(None);
    };
    // Same first question as every other bespoke source helper: is this lane the one being asked?
    // (review blocker 1 — the ComfyUI-tree lanes are on the reviewer's list too.)
    if !checkpoint_plan_entry_routes_to(&request.model_manifest_entry, family) {
        return Ok(None);
    }
    // The entry's importer-stamped dialect is the only source identity a compiled plan carries:
    // the plan itself records component roles, not a dialect id. A sibling dialect for the same
    // family must decline here rather than being fed to this ComfyUI-tree loader. The retained plan
    // route refusal is raised later if no correct sibling lane claims it.
    let Some(source) = checkpoint_plan_entry_source_shape(&request.model_manifest_entry) else {
        return Ok(None);
    };
    if source != gen_core::ImportedModelSource::ComfyUiTree {
        return Ok(None);
    }
    let checkpoint_id = checkpoint_id.to_owned();
    let store = CheckpointPlanStore::open(&settings.data_dir);
    let resolved = resolve_checkpoint_plan_with_progress(&store, &checkpoint_id, settings)
        .map_err(checkpoint_plan_refusal)?;
    checkpoint_plan_family_matches(&resolved, &checkpoint_id, family)?;
    let adapter = checkpoint_plan_adapter(family, &checkpoint_id)?;
    checkpoint_plan_backend_eligible(adapter, &checkpoint_id)?;
    let source = checkpoint_plan_lane_source_shape(adapter, &checkpoint_id, source)?;
    let primary = checkpoint_plan_primary(&resolved, source)?;
    let mut consumed = primary.consumed.clone();
    let mut sidecars = Vec::with_capacity(consumed_roles.len());
    for role in consumed_roles {
        let (_, layer_id, pin) = checkpoint_plan_component_from_layers(&resolved, role, role)?;
        consumed.insert(layer_id);
        sidecars.push((*role, pin));
    }
    for role in optional_roles {
        // Present-or-absent is the question; a role present MORE than once is still ambiguous and
        // still refuses, so this asks the layer table directly rather than swallowing the error.
        if resolved.layers_with_role(role).next().is_none() {
            continue;
        }
        let (_, layer_id, pin) = checkpoint_plan_component_from_layers(&resolved, role, role)?;
        consumed.insert(layer_id);
        sidecars.push((*role, pin));
    }
    checkpoint_plan_unconsumed_layers(&resolved, &consumed)?;
    match primary.pins.as_slice() {
        [pin] => Ok(Some(CheckpointPlanBespokeTree {
            primary: pin.clone(),
            sidecars,
        })),
        many => Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:ambiguous-component] checkpoint {checkpoint_id:?} ({family} family) \
             resolves a {source:?} backbone to {} files; this family's lane loads exactly one",
            many.len()
        ))),
    }
}

/// A plan-sourced checkpoint resolved entirely by NAMED ROLE, with no shape-derived primary.
///
/// The third and last shape a bespoke lane can want, and the one Wan 2.2 needs: its ComfyUI
/// checkpoint has no single backbone at all. It carries a high-noise and a low-noise expert, both
/// selected per denoise step, so there is nothing for [`checkpoint_plan_primary`] to pick and asking
/// it to pick would be the ambiguity the expert role vocabulary exists to remove.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) struct CheckpointPlanBespokeRoles {
    /// `(role, pin)` for every role the caller declared that the plan carries, in declaration order.
    pub(crate) layers: Vec<(&'static str, gen_core::PinnedWeightsFile)>,
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
impl CheckpointPlanBespokeRoles {
    /// The pin for one REQUIRED role. Panics only on a role the caller did not declare required,
    /// which is a programming error — a role declared required and absent already refused.
    pub(crate) fn required(&self, role: &str) -> &gen_core::PinnedWeightsFile {
        self.optional(role).unwrap_or_else(|| {
            panic!("role {role:?} was not declared required to checkpoint_plan_bespoke_roles")
        })
    }

    /// The pin for an OPTIONAL role: `None` when the plan does not carry it, which is the family's
    /// signal to fall back to its resident snapshot's own copy.
    pub(crate) fn optional(&self, role: &str) -> Option<&gen_core::PinnedWeightsFile> {
        self.layers
            .iter()
            .find(|(candidate, _)| *candidate == role)
            .map(|(_, pin)| pin)
    }
}

/// Resolve a plan-backed checkpoint to the exact set of layers a lane names, with no primary.
///
/// Takes the manifest ENTRY rather than a request, because the only thing it reads from a request is
/// `model_manifest_entry` and the caller may be a video job, whose request type is different. That is
/// also why it is `pub(crate)`: this seam is about checkpoint plans, not about image jobs.
///
/// It deliberately does NOT consult the checkpoint adapter, and the omission is the point rather
/// than an oversight. The adapter supplies two things — the dialect SOURCE SHAPE and the eligible
/// BACKENDS — and a roles-only resolution needs neither: there is no primary whose shape must be
/// decided, and the only caller is compiled behind `cfg(backend-candle)`, so "is this backend
/// eligible" is already a compile-time fact here. Requiring an adapter anyway would add a
/// cross-repository dependency for its own sake. The family truth this resolution DOES need — which
/// artifact is which expert — comes from the plan, which is the stronger authority: the inspector
/// hashed those bytes and the store re-checked them.
///
/// Every refusal the other bespoke helpers raise still applies: integrity is fatal, a plan compiled
/// for another family never feeds this lane, a declared-required role that is absent or ambiguous
/// refuses by name, and a layer neither list names trips
/// [`checkpoint_plan_unconsumed_layers`] rather than being silently left unloaded (E7/E8).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn checkpoint_plan_bespoke_roles(
    entry: &JsonObject,
    settings: &Settings,
    family: &str,
    required_roles: &[&'static str],
    optional_roles: &[&'static str],
) -> WorkerResult<Option<CheckpointPlanBespokeRoles>> {
    let Some(checkpoint_id) = checkpoint_plan_checkpoint_id(entry) else {
        return Ok(None);
    };
    // Same first question as [`checkpoint_plan_bespoke_primary`] and [`checkpoint_plan_bespoke_tree`],
    // and for the same reason (sc-20644 review blocker 1): this helper is offered every plan-backed
    // entry whose shape the plan route declined, other families' included. Without the gate an
    // entry DECLARING another family reached the store and then tripped the family-mismatch refusal
    // below — which is FATAL and propagated with `?`, so a perfectly good checkpoint killed the job
    // the moment the Wan lane was offered it. Declining is the right answer; the refusal below is
    // reserved for the case it was written for, an entry whose declared family routes HERE but
    // whose compiled plan says otherwise.
    if !checkpoint_plan_entry_routes_to(entry, family) {
        return Ok(None);
    }
    let checkpoint_id = checkpoint_id.to_owned();
    let store = CheckpointPlanStore::open(&settings.data_dir);
    let resolved = resolve_checkpoint_plan_with_progress(&store, &checkpoint_id, settings)
        .map_err(checkpoint_plan_refusal)?;
    if resolved.family() != family {
        return Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:family-mismatch] checkpoint {checkpoint_id:?} compiles to the {:?} \
             family, but this entry routes to the {family:?} lane; a plan is never loaded by \
             another family's loader",
            resolved.family()
        )));
    }
    let mut consumed = std::collections::BTreeSet::new();
    let mut layers = Vec::with_capacity(required_roles.len() + optional_roles.len());
    for role in required_roles {
        let (_, layer_id, pin) = checkpoint_plan_component_from_layers(&resolved, role, role)?;
        consumed.insert(layer_id);
        layers.push((*role, pin));
    }
    for role in optional_roles {
        // Present-or-absent is the question; a role present MORE than once is still ambiguous and
        // still refuses, so this asks the layer table directly rather than swallowing the error.
        if resolved.layers_with_role(role).next().is_none() {
            continue;
        }
        let (_, layer_id, pin) = checkpoint_plan_component_from_layers(&resolved, role, role)?;
        consumed.insert(layer_id);
        layers.push((*role, pin));
    }
    checkpoint_plan_unconsumed_layers(&resolved, &consumed)?;
    Ok(Some(CheckpointPlanBespokeRoles { layers }))
}

/// The shared body of both bespoke-source helpers: resolve and re-verify the plan, prove it belongs
/// to this family and this backend, read the shape from the adapter, select the primary, and refuse
/// a plan whose layers this lane would not consume.
#[allow(clippy::type_complexity)]
fn checkpoint_plan_bespoke_primary(
    request: &ImageRequest,
    settings: &Settings,
    family: &str,
) -> WorkerResult<Option<(String, gen_core::ImportedModelSource, CheckpointPlanPrimary)>> {
    let Some(checkpoint_id) = checkpoint_plan_checkpoint_id(&request.model_manifest_entry) else {
        return Ok(None);
    };
    // FIRST, before the store is even opened: is this lane the one being asked? A lane is offered
    // every plan-backed request whose shape the plan route declined, other families' included, and
    // one of those is not an error (review blocker 1).
    if !checkpoint_plan_entry_routes_to(&request.model_manifest_entry, family) {
        return Ok(None);
    }
    let checkpoint_id = checkpoint_id.to_owned();
    let store = CheckpointPlanStore::open(&settings.data_dir);
    let resolved = resolve_checkpoint_plan_with_progress(&store, &checkpoint_id, settings)
        .map_err(checkpoint_plan_refusal)?;
    checkpoint_plan_family_matches(&resolved, &checkpoint_id, family)?;
    let adapter = checkpoint_plan_adapter(family, &checkpoint_id)?;
    checkpoint_plan_backend_eligible(adapter, &checkpoint_id)?;
    let source = checkpoint_plan_source_shape(adapter, &checkpoint_id)?;
    let primary = checkpoint_plan_primary(&resolved, source)?;
    checkpoint_plan_unconsumed_layers(&resolved, &primary.consumed)?;
    Ok(Some((checkpoint_id, source, primary)))
}

/// Optional per-request override of a u32 knob: `advanced[key]`, else the manifest entry's
/// `[key]`. `None` means "the provider's own default", which the registry descriptor owns.
fn resolved_checkpoint_plan_u32(request: &ImageRequest, key: &'static str) -> Option<u32> {
    let parse = |value: &Value| {
        value
            .as_u64()
            .or_else(|| value.as_str()?.trim().parse().ok())
            .and_then(|value| u32::try_from(value).ok())
    };
    request
        .advanced_i64(key)
        .and_then(|value| u32::try_from(value).ok())
        .or_else(|| request.model_manifest_entry.get(key).and_then(parse))
}

fn resolved_checkpoint_plan_f32(request: &ImageRequest, key: &'static str) -> Option<f32> {
    let parse = |value: &Value| {
        value
            .as_f64()
            .or_else(|| value.as_str()?.trim().parse().ok())
            .map(|value| value as f32)
    };
    request
        .advanced_f64(key)
        .map(|value| value as f32)
        .or_else(|| request.model_manifest_entry.get(key).and_then(parse))
}

/// The `LoadSpec` the plan implies: the primary file plus every declared component, with the
/// request's quant and every file pin finalized. Pure given the prepared sources, so the parity
/// test can compare it against the legacy lane's spec.
pub(super) fn checkpoint_plan_load_spec(
    sources: &PreparedCheckpointPlanSources,
    quant: Option<Quant>,
) -> WorkerResult<LoadSpec> {
    let mut spec = sources
        .components
        .iter()
        .fold(LoadSpec::new(sources.primary.clone()), |spec, component| {
            spec.with_component(component.id.as_ref(), component.source.clone())
        });
    if let Some(root) = &sources.loader_base {
        let reuse = sources
            .adapter
            .loader_reuse
            .expect("prepared reused loader");
        spec.weights = WeightsSource::Dir(root.clone());
        spec = spec.with_checkpoint_component(reuse.component_role, sources.primary.clone());
    }
    if let Some(quant) = quant {
        spec = spec.with_quant(quant);
    }
    if !sources.adapters.specs.is_empty() {
        spec = spec.with_adapters(sources.adapters.specs.clone());
    }
    // Every File token the plan contributed — the primary's file(s) and each component sourced from
    // a plan layer — finalized in one atomic pass on the spec admission and load both use, so no
    // await between selection and load can retarget one of them (sc-18306).
    crate::paths::prepare_load_spec_with_file_pins(
        &mut spec,
        sources
            .primary_pins
            .iter()
            .chain(sources.companion_pins.iter())
            .chain(sources.adapters.pins.iter())
            .chain(
                sources
                    .components
                    .iter()
                    .filter_map(|component| component.pin.as_ref()),
            )
            .cloned(),
        "Checkpoint plan source preparation failed",
    )?;
    Ok(spec)
}

fn checkpoint_plan_raw_settings(
    request: &ImageRequest,
    sources: &PreparedCheckpointPlanSources,
    steps: Option<u32>,
    guidance: Option<f32>,
    quant_bits: Option<i64>,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    // This route consumes pinned source layers directly, not a cache derivative. Never echo an
    // advanced-setting claim as conversion history.
    raw.remove("checkpointDerivative");
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("mode".to_owned(), Value::String("text_to_image".to_owned()));
    raw.insert(
        "engine".to_owned(),
        Value::String(CHECKPOINT_PLAN_ENGINE.to_owned()),
    );
    raw.insert(
        "checkpointId".to_owned(),
        Value::String(sources.checkpoint_id.clone()),
    );
    raw.insert(
        "importPlanId".to_owned(),
        Value::String(sources.resolved.plan.plan_id.clone()),
    );
    raw.insert(
        "importPlanSemanticDigest".to_owned(),
        Value::String(sources.resolved.record.plan.semantic_digest.clone()),
    );
    raw.insert(
        "importPlanFamily".to_owned(),
        Value::String(sources.resolved.plan.family.clone()),
    );
    raw.insert(
        "importPlanProvider".to_owned(),
        Value::String(sources.descriptor.id.to_owned()),
    );
    raw.insert(
        "importPlanSource".to_owned(),
        Value::String(format!("{:?}", sources.source)),
    );
    // The authority that decided this render's family truth, recorded beside the plan identity that
    // decided its bytes: an asset can be traced back to the exact adapter registration and the exact
    // registry operation the route resolved, not just to the provider that ran.
    raw.insert(
        "importPlanAdapter".to_owned(),
        Value::String(sources.adapter.adapter_id.to_owned()),
    );
    raw.insert(
        "importPlanOperation".to_owned(),
        Value::String(format!("{:?}", sources.operation)),
    );
    if let Some(steps) = steps {
        raw.insert("numInferenceSteps".to_owned(), json!(steps));
    }
    if let Some(guidance) = guidance {
        raw.insert("guidanceScale".to_owned(), json!(guidance));
    }
    raw.insert(
        "mlxQuantize".to_owned(),
        quant_bits.map_or(Value::Null, Value::from),
    );
    raw
}

/// The plan route's MLX request inputs. This skeleton serves text-to-image only — no references,
/// PiD, or phases reach it (`prepare_checkpoint_plan_sources` refuses those shapes) — so this is the
/// identity `krea_imported_memory_inputs(request, &[], None, adapters, None)` produces for the same
/// request, and the two lanes price the same geometry.
#[cfg(target_os = "macos")]
pub(super) fn checkpoint_plan_memory_inputs(
    request: &ImageRequest,
    engine_id: &str,
    spec: &gen_core::LoadSpec,
) -> crate::mlx_fit_gate::MlxRequestInputs {
    crate::mlx_fit_gate::MlxRequestInputs {
        native_batch: 1,
        width: request.width,
        height: request.height,
        count: request.count,
        mode: request.mode.clone(),
        overlay: (!spec.adapters.is_empty()).then(|| format!("adapters:{}", spec.adapters.len())),
        has_reference: false,
        reference_count: 0,
        use_pid: false,
        has_phases: false,
        conditioning_windows: Some(crate::mlx_fit_gate::clip_windows_for_spec(
            engine_id,
            spec,
            &request.prompt,
            &request.negative_prompt,
        )),
        negative_branch: false,
        prefix_kv_cache_eligible: false,
        reference_resources: None,
        pag_workspace_bytes: crate::execution_planner::request_pag_workspace_bytes(
            request,
            request.width,
            request.height,
            1,
            resolved_checkpoint_plan_u32(request, "steps")
                .map(|steps| steps.clamp(1, 100))
                .unwrap_or(KREA_IMPORTED_DEFAULT_STEPS),
            None,
        ),
    }
}

/// Ignore an unused negative prompt using the bound provider's capability contract.
pub(super) fn checkpoint_plan_negative_prompt(
    request: &ImageRequest,
    descriptor: &gen_core::ModelDescriptor,
) -> Option<String> {
    let negative = request.negative_prompt.trim();
    (descriptor.capabilities.supports_negative_prompt && !negative.is_empty())
        .then(|| negative.to_owned())
}

/// Low Res Start for a plan-backed render, refused when the bound provider or the catalog entry does
/// not offer it. `steps` is the count the provider will run.
pub(super) fn checkpoint_plan_low_res_start(
    request: &ImageRequest,
    descriptor: &gen_core::ModelDescriptor,
    steps: u32,
) -> WorkerResult<Option<gen_core::LowResStartSpec>> {
    let supported = descriptor.capabilities.supports_low_res_start
        && sceneworks_core::image_sampling_controls::supports_low_res_start(
            &request.model_manifest_entry,
        );
    request
        .resolved_low_res_start_spec(supported, steps)
        .map_err(WorkerError::InvalidPayload)
}

/// Request prototype shared by both plan-backed native lanes; omitted controls keep provider defaults.
pub(super) fn checkpoint_plan_generation_request(request: &ImageRequest) -> GenerationRequest {
    GenerationRequest {
        width: request.width,
        height: request.height,
        steps: resolved_checkpoint_plan_u32(request, "steps").map(|steps| steps.clamp(1, 100)),
        guidance: resolved_checkpoint_plan_f32(request, "guidanceScale"),
        ..super::sampling::explicit_sampling_request(request)
    }
}

/// A live request budget for a component-reusing provider's existing allocation guard. The
/// provider computes its structural peak from the authenticated selected sources and the actual
/// request before allocations; no source-size estimate is promoted to a measured request bound.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn checkpoint_plan_provider_memory_context(
    contract: &gen_core::MemoryProviderContract,
    precision: gen_core::Precision,
    quant: Option<gen_core::Quant>,
    width: u32,
    height: u32,
    budget: gen_core::MemoryBudget,
    cache_state: gen_core::MemoryCacheState,
) -> gen_core::MemoryRunContext {
    let calibration = contract.calibration.as_ref();
    gen_core::MemoryRunContext {
        selection: gen_core::MemorySelection {
            strategy: gen_core::MemoryStrategy::Resident,
            parameters: Default::default(),
            tier: gen_core::MemoryNumericTier {
                precision,
                quant,
                component_precision_floors: &[],
            },
        },
        optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
        calibration_abi: calibration.map_or(0, |identity| identity.abi),
        calibration_fingerprint: calibration
            .map_or_else(String::new, |identity| identity.fingerprint.clone()),
        load_shape: contract.load_shape,
        mode: gen_core::MemoryMode::TextToImage,
        has_reference: false,
        use_pid: false,
        has_phases: false,
        geometry: gen_core::MemoryGeometry {
            width,
            height,
            batch: 1,
            frames: 1,
            reference_count: 0,
        },
        reference_resources: None,
        overlay: None,
        budget,
        predicted_peak_bytes: 0,
        cache_state,
        evidence_revision: "provider-owned-structural-request-bound".into(),
        low_res_start: None,
    }
}

/// One image of a plan-driven job.
struct CheckpointPlanImage {
    seed: i64,
    prompt: String,
    /// The caption a replay recorded for this image's prompt.
    caption: Option<String>,
}

/// The job's images in output order. This route renders one image per engine call, so a replay's
/// captions, one per prompt, are split to the images of their prompt.
fn checkpoint_plan_images(
    request: &ImageRequest,
    prototype: &GenerationRequest,
) -> WorkerResult<Vec<CheckpointPlanImage>> {
    let captions = prototype
        .extensions
        .moss_image
        .as_ref()
        .and_then(|moss| moss.options.as_ref())
        .and_then(|options| options.prompt_enhancer.as_ref())
        .map_or(&[][..], |enhancer| enhancer.captions.as_slice());
    let prompts = request.prompts.len().max(1);
    if !captions.is_empty() && captions.len() != prompts {
        return Err(WorkerError::InvalidPayload(format!(
            "advanced.mossImage.prompt_enhancer.captions has {} captions for {prompts} prompts",
            captions.len()
        )));
    }
    Ok((0..request.image_count() as usize)
        .map(|index| CheckpointPlanImage {
            seed: resolve_seed(request, index),
            prompt: request.image_prompt(index).to_owned(),
            caption: captions.get(request.image_prompt_index(index)).cloned(),
        })
        .collect())
}

/// Turn on the provider's in-job prompt enhancer for one image's request.
fn checkpoint_plan_enhance(
    enhance: &PromptEnhance,
    generation: &mut GenerationRequest,
    caption: Option<String>,
    sink: gen_core::PromptEnhancementSink,
) {
    enhance.apply(generation, sink);
    if let (Some(caption), Some(enhancer)) = (
        caption,
        generation
            .extensions
            .moss_image
            .as_mut()
            .and_then(|moss| moss.options.as_mut())
            .and_then(|options| options.prompt_enhancer.as_mut()),
    ) {
        enhancer.captions = vec![caption];
    }
}

/// Plan-driven text-to-image: `prompts × count` renders, each its own seed, through the provider the
/// registry bound for the plan's family and source shape.
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_checkpoint_plan_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    sources: PreparedCheckpointPlanSources,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    let resolved_pag = super::sampling::resolve_bespoke_pag_with_capability(
        request,
        sources.descriptor.capabilities.pag.as_ref(),
    )?;
    let (quant, quant_bits) =
        imported_model_quant(request, &sources.descriptor, "Checkpoint plan")?;
    let (width, height) = (request.width, request.height);
    let mut prototype = request
        .native_generation_request()
        .map_err(WorkerError::InvalidPayload)?
        .unwrap_or_else(|| checkpoint_plan_generation_request(request));
    prototype.features.pag = resolved_pag;
    prototype.features.nag = request
        .resolved_nag_with_capability(
            sources.descriptor.capabilities.nag.as_ref(),
            prototype.guidance,
        )
        .map_err(WorkerError::InvalidPayload)?;
    prototype.features.low_res_start = checkpoint_plan_low_res_start(
        request,
        &sources.descriptor,
        prototype.steps.unwrap_or(KREA_IMPORTED_DEFAULT_STEPS),
    )?;
    let steps = prototype.steps;
    let guidance = prototype.guidance;
    let raw_settings = checkpoint_plan_raw_settings(request, &sources, steps, guidance, quant_bits);
    let negative_prompt = checkpoint_plan_negative_prompt(request, &sources.descriptor);
    let enhance = PromptEnhance::from_resolved(request)?;
    let work = checkpoint_plan_images(request, &prototype)?;
    let total = work.len();

    // Primary selection pins the verified backbone before its sidecars and companions.
    let primary_pin = sources.primary_pins.first().ok_or_else(|| {
        WorkerError::InvalidPayload("checkpoint plan has no prepared primary backbone".into())
    })?;
    let checkpoint =
        super::stream::ImportedCheckpointPublisher::new(&request.model_manifest_entry, primary_pin);
    let spec = checkpoint_plan_load_spec(&sources, quant)?;
    let adapter_identities =
        super::lane_controls::adapter_identities(api, settings, job, request, &spec.adapters).await;
    let engine_id = sources.descriptor.id;
    let load_family = sources.resolved.family().to_owned();
    let load_source = sources.source;
    let load_operation = sources.operation;
    let load_provider = sources.bound_provider;
    let load_generator = move |_id: &str, spec: &LoadSpec| {
        crate::inference_runtime::load_imported(
            &load_family,
            load_source,
            load_operation,
            load_provider,
            spec,
        )
    };

    // Admission is the legacy Krea imported lane's, not a weaker twin (sc-20634 review).
    //
    // macOS: the manifest/geometry-aware request plan plus the request-state seam, so the same
    // weights get the same residency policy, the same warm/loaded-policy settlement, and the same
    // per-request refusal boundary they get on the bespoke lane. `apply_residency_policy` is NOT
    // called here: the generator cache runs it inside its own cold loader, and the bespoke Krea
    // lane leaves it to the cache for exactly that reason.
    //
    // candle: the base snapshot is a companion whose `transformer/` the plan's file replaces, so
    // the cached floor adds the shared companion weights to the exact prepared file sizes.
    // The replaced transformer stays outside the floor, and independently staged component
    // files are validated and priced through their pins.
    let exact_replay_pin = request.exact_replay_memory_pin();
    let overlay_bytes =
        crate::admission::image::request_overlay_bytes_for_minimum(&request.loras, Some(&spec));
    let plan_backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    let plan_tier = crate::payload::tier_for_bits(quant_bits, "bf16");
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        plan_backend,
        plan_tier,
        width,
        height,
        request.execution_batch(),
        0,
        overlay_bytes,
        &request.mode,
        exact_replay_pin.is_some(),
    );
    #[cfg(target_os = "macos")]
    let memory_plan = crate::mlx_fit_gate::MlxRequestPlan::try_for_spec_and_manifest(
        engine_id,
        &request.model,
        &spec,
        Some(&request.model_manifest_entry),
        None,
    )?;
    #[cfg(target_os = "macos")]
    let memory_inputs = checkpoint_plan_memory_inputs(request, engine_id, &spec);
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let request_workspace =
        crate::execution_planner::request_nag_workspace_bytes(request, width, height, 1)
            .saturating_add(
                crate::execution_planner::low_res_start_workspace_bytes_with_source(
                    engine_id,
                    None,
                    width,
                    height,
                    1,
                    steps.unwrap_or(KREA_IMPORTED_DEFAULT_STEPS),
                    prototype.features.low_res_start.as_ref(),
                )?,
            );
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let cold_admission =
        prepare_checkpoint_plan_candle_floor(&request.model, settings, &sources, &spec)?
            .with_pag_workspace(request_workspace)
            .with_minimum(cell_minimum)
            .with_exact_replay(exact_replay_pin)
            .with_warning_reporter(api, settings, &job.id);

    let checkpoint_id = sources.checkpoint_id.clone();
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let reused_loader_context = sources
        .loader_base
        .is_some()
        .then(|| (settings.gpu_id.clone(), spec.precision, spec.quantize));
    type CompletedImage = (
        GeneratedImage,
        super::render::GuidanceReports,
        crate::JsonObject,
    );
    let generate_one = move |model: &dyn gen_core::Generator,
                             image: CheckpointPlanImage,
                             enhancement: gen_core::PromptEnhancementSink,
                             memory: Option<gen_core::GenerationMemory>,
                             context: Option<&gen_core::MemoryRunContext>,
                             _cache_state: gen_core::MemoryCacheState,
                             preview: gen_core::PreviewSink,
                             cancel: &CancelFlag,
                             on_progress: &mut dyn FnMut(Progress),
                             negative_prompt: Option<String>,
                             checkpoint_id: &str|
          -> WorkerResult<Option<CompletedImage>> {
        if cancel.is_cancelled() {
            return Ok(None);
        }
        let CheckpointPlanImage {
            seed,
            prompt,
            caption,
        } = image;
        let mut generation = GenerationRequest {
            prompt,
            prompt_batch: Vec::new(),
            negative_prompt,
            width,
            height,
            count: 1,
            seed: Some(seed as u64),
            steps,
            guidance,
            preview,
            cancel: cancel.clone(),
            memory,
            ..prototype.clone()
        };
        checkpoint_plan_enhance(&enhance, &mut generation, caption, enhancement);
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        let provider_context = if context.is_none() {
            reused_loader_context.as_ref().map(|(gpu_id, precision, quant)| {
                let contract = model.memory_strategy_contract().ok_or_else(|| WorkerError::InvalidPayload(
                    "A reusable checkpoint loader must publish its existing request memory contract".into()))?;
                let raw = crate::admission::budget::probe_candle_vram_fresh_blocking(gpu_id)
                    .map_err(|_| crate::admission::memory_probe_refusal(crate::admission::BudgetDomain::DeviceVram, "checkpoint_loader", "Checkpoint loader device memory budget unavailable"))?;
                let bytes = |gib: f64| (gib.max(0.0) * crate::fit_gate::BYTES_PER_GIB) as u64;
                Ok::<_, WorkerError>(checkpoint_plan_provider_memory_context(
                    contract, *precision, *quant, width, height, gen_core::MemoryBudget {
                        total_bytes: bytes(raw.total_gb),
                        committed_bytes: bytes((raw.total_gb - raw.free_gb).max(0.0)),
                        reclaimable_bytes: 0,
                        reserved_headroom_bytes: bytes(crate::vram_gate::HEADROOM_GB).saturating_add(request_workspace),
                    },
                    _cache_state,
                ))
            }).transpose()?
        } else {
            None
        };
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        let context = context.or(provider_context.as_ref());
        // The same seam every request-scoped MLX lane generates through: the selected memory
        // strategy plus its run context. On candle both are `None` and this is the plain call.
        let report = match crate::memory_strategy::generate_with_scope_execution_report(
            model,
            &mut generation,
            context,
            on_progress,
        ) {
            Ok(report) => report,
            // A poisoned process keeps its fatal class even when cancellation raced it.
            Err(error @ gen_core::Error::ProcessPoisoned(_)) => {
                return Err(super::render::generation_error(
                    &format!("Checkpoint plan {checkpoint_id:?} generation failed"),
                    error,
                ));
            }
            Err(_) if cancel.is_cancelled() => return Ok(None),
            Err(error) => {
                return Err(crate::generation_error(
                    &format!("Checkpoint plan {checkpoint_id:?} generation failed"),
                    error,
                ));
            }
        };
        // The image's facts: each LoRA joined with the provider's apply report, and what executed.
        let mut facts = super::lane_controls::image_facts(
            &[],
            &adapter_identities,
            &report.generation.adapter_apply_reports,
            None,
        )
        .unwrap_or_default();
        facts.insert(
            "workerExecutionReport".into(),
            serde_json::to_value(report.execution).map_err(WorkerError::Json)?,
        );
        let reports = super::render::GuidanceReports {
            pag: report.generation.pag,
            nag: report.generation.nag,
            low_res_start: report.generation.low_res_start,
        };
        match report.generation.output {
            Some(GenerationOutput::Images(mut images)) => {
                let image = images.pop().ok_or_else(|| {
                    WorkerError::Engine(format!(
                        "Checkpoint plan {checkpoint_id:?} produced no image"
                    ))
                })?;
                Ok(Some((
                    (seed, image.width, image.height, image.pixels),
                    reports,
                    facts,
                )))
            }
            _ => Err(WorkerError::Engine(format!(
                "Checkpoint plan {checkpoint_id:?} returned non-image output"
            ))),
        }
    };

    #[cfg(target_os = "macos")]
    let run_warning_runtime = tokio::runtime::Handle::current();
    #[cfg(target_os = "macos")]
    let run_warning_api = api.clone();
    #[cfg(target_os = "macos")]
    let run_warning_settings = settings.clone();
    #[cfg(target_os = "macos")]
    let run_warning_job_id = job.id.clone();
    #[cfg(target_os = "macos")]
    let (cancel, rx, blocking) = start_cached_gen_stream_with_request_state_using(
        job.id.clone(),
        engine_id,
        0,
        crate::generator_cache::GeneratorRequestLoad::from(spec).with_minimum(cell_minimum.clone()),
        format!("Checkpoint plan {checkpoint_id:?} load failed"),
        load_generator,
        move |model,
              initial_cache_state,
              loaded_policy,
              warm_policy,
              external_committed_bytes,
              tx,
              cancel| {
            let mut request_cache_state = initial_cache_state;
            let mut warm_policy = crate::execution_planner::WarmPolicyOnce::new(warm_policy);
            let facts_tx = tx.clone();
            drive_gen_items(tx, work, move |index, image, preview, on_progress| {
                if cancel.is_cancelled() {
                    return Ok(None);
                }
                let evaluation = crate::mlx_fit_gate::evaluate_request_with_minimum(
                    model,
                    &memory_plan,
                    &memory_inputs,
                    request_cache_state,
                    loaded_policy.offload_policy,
                    warm_policy.take(),
                    external_committed_bytes,
                    cell_minimum.as_ref(),
                    exact_replay_pin.as_ref(),
                )?;
                if let Some(warning) =
                    crate::admission::image::below_minimum_warning_for_mlx_evaluation(
                        &evaluation,
                        cell_minimum.as_ref(),
                        exact_replay_pin.as_ref(),
                    )
                {
                    crate::progress::spawn_report_memory_warning(
                        &run_warning_runtime,
                        run_warning_api.clone(),
                        run_warning_settings.clone(),
                        run_warning_job_id.clone(),
                        warning,
                    );
                }
                request_cache_state = gen_core::MemoryCacheState::Warm;
                let _request_memory_limit = evaluation
                    .process_limit_bytes
                    .and_then(crate::generator_cache::apply_request_gpu_memory_limit);
                let Some((generated, reports, mut facts)) = generate_one(
                    model,
                    image,
                    gen_core::PromptEnhancementSink::default(),
                    Some(evaluation.memory),
                    Some(&evaluation.context),
                    evaluation.context.cache_state,
                    preview,
                    &cancel,
                    on_progress,
                    negative_prompt.clone(),
                    &checkpoint_id,
                )?
                else {
                    return Ok(None);
                };
                reports.record(&mut facts);
                let _ = facts_tx.blocking_send(GenEvent::ImageFacts { index, facts });
                checkpoint.publish(&facts_tx, model);
                Ok(Some(generated))
            })
        },
    );

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let incoming_reclaimable_weight_bytes = cold_admission.reclaimable_weight_bytes();
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let (cancel, rx, blocking) = start_cached_gen_stream_after_cold_admission_with_placement_using(
        job.id.clone(),
        engine_id,
        0,
        spec,
        format!("Checkpoint plan {checkpoint_id:?} load failed"),
        ColdLoadAdmission::new(
            incoming_reclaimable_weight_bytes,
            move |resident_reclaimable_weight_bytes| {
                cold_admission.admit(resident_reclaimable_weight_bytes)
            },
        ),
        load_generator,
        move |model, cache_state, _loaded_policy, tx, cancel| {
            let mut item_cache_state = cache_state;
            let facts_tx = tx.clone();
            drive_gen_items_reported(
                tx,
                work,
                move |index, image, preview, enhancement, on_progress| {
                    let enhancement = enhancement.for_prompt(&image.prompt);
                    let Some((generated, reports, mut facts)) = generate_one(
                        model,
                        image,
                        enhancement,
                        None,
                        None,
                        item_cache_state,
                        preview,
                        &cancel,
                        on_progress,
                        negative_prompt.clone(),
                        &checkpoint_id,
                    )?
                    else {
                        return Ok(None);
                    };
                    item_cache_state = gen_core::MemoryCacheState::Warm;
                    reports.record(&mut facts);
                    let _ = facts_tx.blocking_send(GenEvent::ImageFacts { index, facts });
                    // A plan-backed imported checkpoint reaches the same runtime handle as the
                    // bespoke imported-Krea route, so publish the handle's post-load receipt through
                    // the same event seam. The consumer applies this measured fact set to the image
                    // event that follows, replacing the honest pre-load `no-runtime-receipt` fallback.
                    checkpoint.publish(&facts_tx, model);
                    Ok(Some(generated))
                },
            )
        },
    );

    consume_gen_events(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        CHECKPOINT_PLAN_ENGINE,
        &raw_settings,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}
