//! SceneWorks' explicit inference composition root.
//!
//! The platform bundle owns the provider list. This module owns the single process-wide catalog
//! value and exposes the narrow loading/introspection seams used by the worker. The non-native
//! desktop build deliberately gets empty registries instead of linking a tensor backend.

#[cfg(native_lane)]
use std::sync::OnceLock;

// Used only by the macOS-gated `textllms()` introspection seam below.
#[cfg(all(test, target_os = "macos"))]
use gen_core::core_llm::TextLlmRegistration;
use gen_core::core_llm::{LoadSpec as TextLoadSpec, ModelRequirements, TextLlm, TextLlmRegistry};
use gen_core::{AudioTransform, Generator, LoadSpec, ProviderRegistry, VoiceEmbedder};
#[cfg(native_lane)]
use gen_core::{Captioner, ImageEmbedder, ModelRegistration, TextEmbedder, Trainer};

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) mod cuda;
#[cfg(target_os = "macos")]
pub(crate) mod mlx;
#[cfg(not(native_lane))]
mod none;

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use runtime_cuda as platform_runtime;
#[cfg(target_os = "macos")]
use runtime_macos as platform_runtime;

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use cuda as active_backend;
#[cfg(target_os = "macos")]
use mlx as active_backend;

#[cfg(all(feature = "test-support", native_lane))]
pub(crate) use active_backend::test_support;
#[cfg(native_lane)]
pub(crate) use active_backend::{
    audio_providers, converters, cv, memory_helpers, utilities, KreaTokenizer, MediaImage,
};

#[cfg(native_lane)]
fn catalog() -> &'static platform_runtime::RuntimeCatalog {
    static CATALOG: OnceLock<platform_runtime::RuntimeCatalog> = OnceLock::new();
    CATALOG.get_or_init(|| {
        platform_runtime::catalog().unwrap_or_else(|error| {
            panic!("the compile-time inference bundle must form a valid runtime catalog: {error}")
        })
    })
}

/// The bundled audio preparer used by CPU-only consumer fixtures. The production audio registry
/// and this preparer come from the same pinned platform catalog.
#[cfg(all(test, unix, native_lane))]
pub(crate) fn audio_preparers() -> &'static gen_core::core_llm::SnapshotPreparerRegistry {
    catalog()
        .audio_preparers()
        .expect("the native runtime includes an audio preparer")
}

/// The linked inference bundle's complete weights-free capability snapshot.
///
/// This is the source for the checked-in parity descriptor artifact. Returning JSON keeps the
/// worker-side artifact schema identical to `runtime-catalog::RuntimeCatalogSnapshot::to_json`
/// without defining a second copy of the inference contract in SceneWorks.
pub(crate) fn capability_snapshot_json() -> Option<serde_json::Value> {
    #[cfg(native_lane)]
    {
        Some(catalog().snapshot().to_json())
    }

    #[cfg(not(native_lane))]
    {
        None
    }
}

/// Canonical `sga.capabilities/2` capability export assembled live from the linked platform
/// runtime catalog (`SW-6983`, `REG-3`). Returns `None` on builds without a linked tensor backend.
pub(crate) fn linked_capabilities_export(
) -> Option<Result<sceneworks_core::sga_capabilities::CapabilitiesExportV2, String>> {
    #[cfg(native_lane)]
    {
        Some(platform_runtime::capabilities_export().map_err(|error| error.to_string()))
    }

    #[cfg(not(native_lane))]
    {
        None
    }
}

pub(crate) fn media() -> &'static ProviderRegistry {
    #[cfg(native_lane)]
    {
        catalog().media()
    }

    #[cfg(not(native_lane))]
    {
        none::empty_media()
    }
}

/// Fresh, weights-free provider-owned memory-contract surfaces for generated capability facts.
/// Kept separate from the process catalog so each platform dumper can construct its contract-only
/// inventory without loading model weights.
pub(crate) fn memory_contract_surface_registry() -> gen_core::Result<ProviderRegistry> {
    #[cfg(native_lane)]
    {
        platform_runtime::memory_contract_surface_registry()
    }

    #[cfg(not(native_lane))]
    {
        none::empty_memory_contract_surface_registry()
    }
}

/// A registered trainer descriptor without loading model weights. Used by the training dry-run and
/// real-run shared preflight so both paths validate the active backend's exact network surface.
pub(crate) fn trainer_descriptor(id: &str) -> Option<gen_core::TrainerDescriptor> {
    media()
        .trainers()
        .map(|registration| (registration.descriptor)())
        .find(|descriptor| descriptor.id == id)
}

/// The runtime's dedicated **candle audio** provider registry (SceneWorks Audio Studio, epic 13400 /
/// sc-13404), or `None` when this build ships no audio lane. Audio is candle-native on every platform
/// and rides a separate registry from [`media`] (the mlx media graph on macOS): the `runtime-macos`
/// bundle carries it default-on (`default = ["media", "audio"]`, sc-12835), so the macOS GPU worker
/// links it without any feature wiring here. The non-native desktop build has no catalog at all, so
/// it returns `None` (an audio job never routes there — the capability is never advertised).
pub(crate) fn audio() -> Option<&'static ProviderRegistry> {
    #[cfg(native_lane)]
    {
        catalog().audio()
    }

    #[cfg(not(native_lane))]
    {
        None
    }
}

/// Load an audio [`Generator`] by id from the runtime's candle audio registry (sc-13404). Errors
/// clearly when this build ships no audio lane, mirroring how [`load`] resolves a media generator —
/// the audio worker turns this into a loud job failure rather than a silent no-op.
pub(crate) fn load_audio(id: &str, spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    refuse_unverified_portable_sources(spec)?;
    audio()
        .ok_or_else(|| {
            gen_core::Error::Msg(
                "no audio lane is linked in this runtime build (the candle audio registry is \
                 unavailable)"
                    .to_owned(),
            )
        })?
        .load(id, spec)
}

/// True when `id` names an audio **Generator** whose advertised [`Capabilities`] consume
/// [`gen_core::ConditioningKind::ReferenceAudio`] — i.e. a native clone-TTS provider (Chatterbox's
/// `chatterbox_tts`) that renders a full cloned-voice WAV from a script + reference clip in a single
/// [`Generator::generate`] call (sc-13412). This is the capability gate the Voice Clone job routes
/// on: the moment such a generator is linked into the audio catalog it lights up the native
/// single-call path; otherwise the two-call Kokoro→OpenVoice conversion chain remains the fallback.
///
/// Deliberately checks the GENERATOR registry, not the audio-transform registry: OpenVoice V2 is an
/// [`AudioTransform`] that also advertises `ReferenceAudio`, but it re-timbres existing speech and so
/// cannot render from text on its own — only a text→waveform generator can. Weights-free: reads the
/// registration's `descriptor` alone (no model load). Returns `false` on a build with no audio lane.
pub(crate) fn audio_generator_clones_from_reference(id: &str) -> bool {
    audio().is_some_and(|registry| {
        registry.generators().any(|registration| {
            let descriptor = (registration.descriptor)();
            descriptor.id == id
                && descriptor
                    .capabilities
                    .conditioning
                    .contains(&gen_core::ConditioningKind::ReferenceAudio)
        })
    })
}

/// The audio **Generator** descriptor for `id` (epic 13657, sc-13679), or `None` when `id` is
/// unknown or this build ships no audio lane. Weights-free — reads the registration's `descriptor`
/// alone (like [`audio_generator_clones_from_reference`]), so the worker can read a model's
/// [`gen_core::ModelDescriptor::required_components`] and stage its coRequisite-provisioned components
/// BEFORE building the `LoadSpec` it loads with.
pub(crate) fn audio_descriptor(id: &str) -> Option<gen_core::ModelDescriptor> {
    audio()?
        .generators()
        .map(|registration| (registration.descriptor)())
        .find(|descriptor| descriptor.id == id)
}

/// `candle_audio_yue2`'s public API beyond the registry (sc-22999): run verification, the run layout
/// constants. Present exactly when this build links the audio lane.
#[cfg(native_lane)]
pub(crate) use platform_runtime::audio_providers::candle_audio_yue2;

/// Verify a published YuE2 run directory — every artifact's size and SHA-256, and, when
/// `expected` is given, its recorded run identity — with the engine's own `verify_run`. Returns
/// its `result.json`. Errors on a build with no audio lane (nothing there could read the run).
pub(crate) fn verify_yue2_run(
    dir: &std::path::Path,
    expected: Option<&str>,
) -> Result<serde_json::Value, String> {
    #[cfg(native_lane)]
    {
        candle_audio_yue2::run::verify_run(dir, expected).map_err(|error| error.to_string())
    }
    #[cfg(not(native_lane))]
    {
        let _ = (dir, expected);
        Err("no audio lane is linked in this runtime build; a YuE2 run cannot be verified".into())
    }
}

/// Prepare an audio model snapshot through the audio lane's snapshot preparer (sc-22999: YuE2's
/// locally derived `q8` / `q4` tiers). Errors on a build with no audio lane.
pub(crate) fn prepare_audio_snapshot(
    spec: &gen_core::core_llm::PrepareSpec,
) -> Result<gen_core::core_llm::PrepareReport, String> {
    #[cfg(native_lane)]
    {
        catalog()
            .audio_preparers()
            .ok_or_else(|| "this runtime bundle declares no audio lane preparer".to_owned())?
            .prepare_snapshot(spec)
            .map_err(|error| error.to_string())
    }
    #[cfg(not(native_lane))]
    {
        let _ = spec;
        Err("no audio lane is linked in this runtime build; the tier cannot be derived".into())
    }
}

/// Load an audio [`AudioTransform`] by id from the runtime's candle audio registry — the
/// non-prompt audio→audio lane (OpenVoice V2 tone-color voice conversion, sc-13411 C4). The audio
/// twin of [`load_audio`]: errors clearly when this build ships no audio lane so the voice-clone job
/// turns it into a loud job failure rather than a silent no-op.
pub(crate) fn load_audio_transform(
    id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<Box<dyn AudioTransform>> {
    refuse_unverified_portable_sources(spec)?;
    audio()
        .ok_or_else(|| {
            gen_core::Error::Msg(
                "no audio lane is linked in this runtime build (the candle audio registry is \
                 unavailable)"
                    .to_owned(),
            )
        })?
        .load_audio_transform(id, spec)
}

/// Load an audio **voice embedder** (a speaker-encoder, e.g. `chatterbox_ve`) by id from the runtime's
/// candle audio registry (sc-13517). It maps a reference audio clip to a raw 256-d speaker-identity
/// vector — the identity twin of `load_image_embedder`. Errors clearly when this build ships no audio
/// lane so the register-a-voice flow turns it into a loud failure rather than a silent no-op. Unlike
/// the clone Generator's `Conditioning::ReferenceAudio` path (which the provider re-embeds internally),
/// this seam exposes the embedding directly for the saved-voice registry's near-duplicate detection.
pub(crate) fn load_voice_embedder(
    id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<Box<dyn VoiceEmbedder>> {
    refuse_unverified_portable_sources(spec)?;
    audio()
        .ok_or_else(|| {
            gen_core::Error::Msg(
                "no audio lane is linked in this runtime build (the candle audio registry is \
                 unavailable)"
                    .to_owned(),
            )
        })?
        .load_voice_embedder(id, spec)
}

pub(crate) fn text() -> &'static TextLlmRegistry {
    #[cfg(native_lane)]
    {
        catalog().text()
    }

    #[cfg(not(native_lane))]
    {
        none::empty_text()
    }
}

#[cfg(native_lane)]
pub(crate) fn generators() -> impl ExactSizeIterator<Item = &'static ModelRegistration> {
    media().generators()
}

/// The media (image/video) **Generator** descriptor for `id` (epic 13657, sc-13679), or `None` when
/// `id` is unknown. The image/video twin of [`audio_descriptor`]: weights-free registry introspection
/// so the generation harness can resolve a model's coRequisite-provisioned components before building
/// its `LoadSpec`. Dormant until an image provider advertises `required_components` (SDXL, sc-13682);
/// every current media descriptor advertises `&[]`, so the seam that reads this is a no-op today.
#[cfg(native_lane)]
pub(crate) fn media_descriptor(id: &str) -> Option<gen_core::ModelDescriptor> {
    media()
        .generators()
        .map(|registration| (registration.descriptor)())
        .find(|descriptor| descriptor.id == id)
}

#[cfg(all(test, native_lane))]
std::thread_local! {
    static TEST_MEDIA_ENCODER_CONTRACT: std::cell::Cell<
        Option<(&'static [&'static str], gen_core::EncoderContract)>
    > = const { std::cell::Cell::new(None) };
}

/// Scoped compact contract override for tests that exercise the production sealed-source path.
/// Production builds cannot install an override, and the guard restores a nested predecessor.
#[cfg(all(test, native_lane))]
pub(crate) struct TestMediaEncoderContractGuard {
    previous: Option<(&'static [&'static str], gen_core::EncoderContract)>,
}

#[cfg(all(test, native_lane))]
impl Drop for TestMediaEncoderContractGuard {
    fn drop(&mut self) {
        TEST_MEDIA_ENCODER_CONTRACT.set(self.previous);
    }
}

#[cfg(all(test, native_lane))]
pub(crate) fn scoped_test_media_encoder_contract(
    ids: &'static [&'static str],
    contract: gen_core::EncoderContract,
) -> TestMediaEncoderContractGuard {
    TestMediaEncoderContractGuard {
        previous: TEST_MEDIA_ENCODER_CONTRACT.replace(Some((ids, contract))),
    }
}

/// Resolve the provider-owned text-encoder contract for an ordinary generator or an explicitly
/// registered bespoke/composed route. Missing is fail-closed: consumers must never infer a sibling
/// base id or hardcode a family contract.
#[cfg(native_lane)]
pub(crate) fn media_encoder_contract(id: &str) -> Option<gen_core::EncoderContract> {
    let production_contract = media().provider_encoder_contract(id)?;
    #[cfg(test)]
    if let Some((ids, contract)) = TEST_MEDIA_ENCODER_CONTRACT.get() {
        if ids.contains(&id) {
            return Some(contract);
        }
    }
    Some(production_contract)
}

fn check_portable_source_path(path: &std::path::Path) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    if sceneworks_core::model_artifacts::local_preference::portable_scope_covers(path)
        == Some(false)
    {
        return Err(format!(
            "portable model binding: {} is not among the files this route verified; \
             refusing to load it",
            path.display()
        ));
    }
    Ok(())
}

/// The load-boundary check for portable routes: every model source a [`LoadSpec`] hands an engine
/// (primary weights, control and IP-Adapter branches, external text encoder) that lies inside a
/// snapshot a portable scope serves in place must be covered by that route's verified files
/// ([`sceneworks_core::model_artifacts::local_preference::portable_scope_covers`]). A resolver that
/// picked another tier or an unverified file in the served hub snapshot fails here, naming the path,
/// before any load. A non-portable job, and any source outside a served snapshot, is unaffected.
pub(crate) fn refuse_unverified_portable_sources(spec: &LoadSpec) -> gen_core::Result<()> {
    let sources = std::iter::once(&spec.weights)
        .chain(spec.components.values())
        .chain(spec.control.iter())
        .chain(spec.extra_controls.iter())
        .chain(spec.ip_adapter.iter())
        .chain(spec.text_encoder.iter());
    for source in sources {
        let (gen_core::WeightsSource::Dir(path) | gen_core::WeightsSource::File(path)) = source;
        check_portable_source_path(path).map_err(gen_core::Error::Msg)?;
    }
    Ok(())
}

/// The load-boundary check for portable LLM routes: every configured path on a [`TextLoadSpec`]
/// (`source`, `weights_source`, `projector_source`, `mtp_head_source`, `draft_source`, `adapter`,
/// `source_seal`, and `prepared_pins`) that lies inside a snapshot a portable scope serves in place
/// must be covered by that route's verified files.
pub(crate) fn refuse_unverified_portable_text_sources(
    spec: &TextLoadSpec,
) -> gen_core::core_llm::Result<()> {
    for path in [
        (!spec.source.is_empty()).then(|| std::path::Path::new(&spec.source)),
        spec.weights_source
            .as_ref()
            .map(gen_core::core_llm::WeightsSource::as_path),
        spec.projector_source.as_deref().map(std::path::Path::new),
        spec.mtp_head_source.as_deref().map(std::path::Path::new),
        spec.draft_source.as_deref().map(std::path::Path::new),
        spec.adapter
            .as_ref()
            .map(|adapter| std::path::Path::new(&adapter.source)),
        spec.source_seal
            .as_ref()
            .map(gen_core::core_llm::SourceSeal::loader_path),
    ]
    .into_iter()
    .flatten()
    .chain(
        spec.prepared_pins
            .iter()
            .flat_map(|pins| pins.keys().map(std::path::PathBuf::as_path)),
    ) {
        check_portable_source_path(path).map_err(gen_core::core_llm::Error::Msg)?;
    }
    Ok(())
}

// Only the macOS prompt-refine tests iterate the TextLlm registry; on the Windows/candle build
// nothing calls this, so gate it to match its callers and stay warning-clean under -D warnings.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn textllms() -> impl ExactSizeIterator<Item = &'static TextLlmRegistration> {
    text().registrations()
}

pub(crate) fn load(id: &str, spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    refuse_unverified_portable_sources(spec)?;
    admit_lossy_attention(id)?;
    media().load(id, spec)
}

/// SW-6132: apply (or refuse) a standalone job's `advanced.lossyAttention` through the shared
/// `attention_path` helper. A build without the candle runtime has no lossy kernels, so any opt-in
/// is a typed refusal there.
#[cfg(native_lane)]
pub(crate) fn apply_standalone_lossy_attention(
    job: &sceneworks_core::contracts::JobSnapshot,
) -> crate::WorkerResult<()> {
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        crate::attention_path::apply_standalone_request(job)
    }
    #[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
    {
        if sceneworks_core::options::lossy_attention::payload_requests_lossy_attention(&job.payload)
        {
            let engine = job
                .payload
                .get("engine")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("this engine");
            return Err(crate::WorkerError::InvalidPayload(
                sceneworks_core::options::lossy_attention::mlx_refusal(engine).detail,
            ));
        }
        Ok(())
    }
}

/// SW-6132: `raw_settings` with this job's lossy attention receipt (`attentionExecution`) when it
/// opted in; unchanged otherwise, and on a build without the candle runtime.
#[cfg(native_lane)]
pub(crate) fn with_attention_execution(raw_settings: serde_json::Value) -> serde_json::Value {
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        let mut raw_settings = raw_settings;
        crate::attention_path::record_attention_execution(&mut raw_settings);
        raw_settings
    }
    #[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
    {
        raw_settings
    }
}

/// SW-6132: refuse the job's `advanced.lossyAttention` opt-in for an engine that cannot take it,
/// before anything loads (a typed `Unsupported`). Inert when the job requested nothing, and on a
/// build without the candle runtime (whose routes never see the option: the API refuses it).
pub(crate) fn admit_lossy_attention(id: &str) -> gen_core::Result<()> {
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        crate::attention_path::admit_engine(id)
    }
    #[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
    {
        let _ = id;
        Ok(())
    }
}

#[cfg(native_lane)]
pub(crate) fn load_imported(
    family: &str,
    source: gen_core::ImportedModelSource,
    operation: gen_core::ImportedModelOperation,
    bound_provider: Option<&str>,
    spec: &LoadSpec,
) -> gen_core::Result<Box<dyn Generator>> {
    refuse_unverified_portable_sources(spec)?;
    media().load_imported_as(family, source, operation, bound_provider, spec)
}

/// Load a non-prompt image→image [`gen_core::Transform`] (restoration / upscaling) by id from the
/// media registry — the Iris-3B restorer `iris_3b_restore` (sc-25683). A build that links no native
/// bundle has an empty registry, so this is a typed "no transform registered" error there.
pub(crate) fn load_transform(
    id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<Box<dyn gen_core::Transform>> {
    refuse_unverified_portable_sources(spec)?;
    admit_lossy_attention(id)?;
    media().load_transform(id, spec)
}

/// The registered descriptor of a media transform, if this build links one.
#[cfg(all(test, native_lane))]
pub(crate) fn transform_descriptor(id: &str) -> Option<gen_core::TransformDescriptor> {
    media()
        .transforms()
        .map(|registration| (registration.descriptor)())
        .find(|descriptor| descriptor.id == id)
}

/// Resolve one validated imported source shape and operation to the ordinary provider descriptor
/// that will load it. Missing is an explicit unsupported answer; callers must not union sibling
/// routes by family.
#[cfg(native_lane)]
pub(crate) fn imported_model_descriptor(
    family: &str,
    source: gen_core::ImportedModelSource,
    operation: gen_core::ImportedModelOperation,
) -> Option<gen_core::ModelDescriptor> {
    imported_model_descriptor_as(family, source, operation, None)
}

/// [`imported_model_descriptor`] on the base provider the checkpoint names, when its loader accepts
/// more than one (`sceneworks_core::checkpoint_loader::bound_provider`).
#[cfg(native_lane)]
pub(crate) fn imported_model_descriptor_as(
    family: &str,
    source: gen_core::ImportedModelSource,
    operation: gen_core::ImportedModelOperation,
    bound_provider: Option<&str>,
) -> Option<gen_core::ModelDescriptor> {
    media().imported_model_descriptor_as(family, source, operation, bound_provider)
}

/// The portable checkpoint-adapter authority for one PLAN family spelling (epic 20398, sc-20644).
///
/// Keyed on [`CheckpointAdapterRegistration::compatibility_projection`], not on the adapter's own
/// portable `family`: a compiled `ImportPlanV1` carries the inspector's family token
/// (`crate::checkpoint_inspector::normalize_family` — `"mage-flow"`, `"z-image"`, `"krea_2"`), which
/// is exactly the projection spelling, and it is the same key
/// [`ProviderRegistry::imported_model_descriptor`] resolves routes under. Looking the adapter up by
/// the portable `family` instead would silently miss `mage_flow` vs `mage-flow` and hand the plan
/// route a "no adapter" answer for a family this backend really does bind.
///
/// This is what makes a family's eligible backends, dialect source shapes, component topology and
/// capability policy PLAN truth rather than a per-lane constant in this repository (E2/E5).
#[cfg(native_lane)]
pub(crate) fn checkpoint_adapter(
    plan_family: &str,
) -> Option<&'static gen_core::CheckpointAdapterRegistration> {
    media()
        .checkpoint_adapters()
        .find(|adapter| adapter.compatibility_projection.family == plan_family)
}

/// The [`gen_core::CheckpointBackend`] this worker build actually binds providers for.
///
/// A single value per build, not a runtime probe: the MLX and Candle catalogs are compiled in by
/// mutually exclusive cfg, so "which backend am I" is a compile-time fact. Used to check a family's
/// declared [`CheckpointAdapterRegistration::eligible_backends`] before any load is attempted, so an
/// explicitly ineligible family (Z-Image on MLX, Mage-Flow on Candle) refuses during planning with
/// the adapter's own truth instead of failing inside a loader.
#[cfg(target_os = "macos")]
pub(crate) const CHECKPOINT_BACKEND: gen_core::CheckpointBackend = gen_core::CheckpointBackend::Mlx;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) const CHECKPOINT_BACKEND: gen_core::CheckpointBackend =
    gen_core::CheckpointBackend::Candle;

#[cfg(native_lane)]
pub(crate) fn load_trainer(id: &str, spec: &LoadSpec) -> gen_core::Result<Box<dyn Trainer>> {
    refuse_unverified_portable_sources(spec)?;
    media().load_trainer(id, spec)
}

#[cfg(native_lane)]
pub(crate) fn load_captioner(id: &str, spec: &LoadSpec) -> gen_core::Result<Box<dyn Captioner>> {
    refuse_unverified_portable_sources(spec)?;
    media().load_captioner(id, spec)
}

#[cfg(native_lane)]
pub(crate) fn load_image_embedder(
    id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<Box<dyn ImageEmbedder>> {
    refuse_unverified_portable_sources(spec)?;
    media().load_image_embedder(id, spec)
}

/// SW-6056: the VAE-only MiniMax-H3 RefMod extractor (`minimax_h3_refmod`) from this platform's
/// catalog.
#[cfg(native_lane)]
pub(crate) fn load_refmod_extractor(
    id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<Box<dyn gen_core::RefModExtractor>> {
    refuse_unverified_portable_sources(spec)?;
    media().load_refmod_extractor(id, spec)
}

#[cfg(native_lane)]
pub(crate) fn load_text_embedder(
    id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<Box<dyn TextEmbedder>> {
    refuse_unverified_portable_sources(spec)?;
    media().load_text_embedder(id, spec)
}

pub(crate) fn load_for_model_with(
    spec: &TextLoadSpec,
    requirements: &ModelRequirements,
) -> gen_core::core_llm::Result<Box<dyn TextLlm>> {
    refuse_unverified_portable_text_sources(spec)?;
    let _load_cancel = gen_core::core_llm::install_load_cancel(spec.cancel.clone());
    spec.verify_source_pins()?;
    text().load_for_model_with(spec, requirements)
}

// ---------------------------------------------------------------------------
// Consolidated single-boundary platform facades (`SW-7064` / `LANE-5`)
// ---------------------------------------------------------------------------

/// Release the active backend's freed-buffer cache in production builds when device cleanup is
/// permitted. No-op under `cfg(test)` and on builds without a native tensor backend.
pub(crate) fn clear_backend_cache_for_production() {
    #[cfg(all(target_os = "macos", not(test)))]
    if crate::owner_device_cleanup_allowed() {
        mlx::clear_cache();
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle", not(test)))]
    {
        cuda::release_cuda_backend_cache_after_evict();
    }
}

/// Reset the backend's process-global peak-memory high-water mark at job start (macOS/MLX
/// production only). No-op under `cfg(test)` and on non-MLX builds.
pub(crate) fn reset_backend_peak_memory_for_production() {
    #[cfg(all(target_os = "macos", not(test)))]
    mlx::reset_peak_memory();
}

/// Read the backend's process-global peak-memory high-water mark in bytes (macOS/MLX production
/// only). Returns `None` under `cfg(test)` and on non-MLX builds.
pub(crate) fn backend_peak_memory_bytes_for_production() -> Option<u64> {
    #[cfg(all(target_os = "macos", not(test)))]
    {
        Some(mlx::peak_memory_bytes())
    }
    #[cfg(any(not(target_os = "macos"), test))]
    {
        None
    }
}

#[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
struct NoopDropGuard;

#[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
impl Drop for NoopDropGuard {
    fn drop(&mut self) {}
}

/// Install the per-thread runtime quantization-cache context on Candle/CUDA builds; no-op
/// elsewhere.
pub(crate) fn install_quantization_cache_context() -> impl Drop {
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        cuda::install_quantization_cache_context()
    }
    #[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
    {
        NoopDropGuard
    }
}

/// Host native-execution codec capability rendered from the startup CUDA compute-cap probe
/// (Candle/CUDA) or dense-only elsewhere.
pub(crate) fn host_native_execution_capability(
    compute_cap: Option<f32>,
) -> sceneworks_core::checkpoint_weight_facts::NativeExecutionCapabilityFact {
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        cuda::host_native_execution_capability(compute_cap)
    }
    #[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
    {
        let _ = compute_cap;
        sceneworks_core::checkpoint_weight_facts::NativeExecutionCapabilityFact::dense_only()
    }
}

/// Sorted bespoke memory-route waivers exported by the active runtime bundle (Candle/CUDA) or
/// empty elsewhere.
pub(crate) fn bespoke_memory_route_waivers(
) -> Vec<crate::engine_capability_facts::BespokeMemoryRouteWaiverFact> {
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    {
        cuda::bespoke_memory_route_waivers()
    }
    #[cfg(not(all(not(target_os = "macos"), feature = "backend-candle")))]
    {
        Vec::new()
    }
}

/// Prefix-KV-cache demand bytes for Qwen-Image 2.1 on the active native runtime, or `None` on
/// builds without a linked tensor backend.
pub(crate) fn qwen_image_2_1_prefix_kv_cache_demand_bytes(
    tier_quant: Option<gen_core::Quant>,
    width: u32,
    height: u32,
    reference_count: u32,
    negative_branch: bool,
) -> Option<u64> {
    #[cfg(native_lane)]
    {
        active_backend::qwen_image_2_1_prefix_kv_cache_demand_bytes(
            tier_quant,
            width,
            height,
            reference_count,
            negative_branch,
        )
    }
    #[cfg(not(native_lane))]
    {
        let _ = (tier_quant, width, height, reference_count, negative_branch);
        None
    }
}

/// Request transient budget bytes for Qwen-Image 2.1 on macOS/MLX, or `None` elsewhere.
pub(crate) fn qwen_image_2_1_request_transient_budget_bytes(
    tier_quant: Option<gen_core::Quant>,
    width: u32,
    height: u32,
    reference_count: u32,
    negative_branch: bool,
    forced_tile_edge: Option<u32>,
) -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        mlx::qwen_image_2_1_request_transient_budget_bytes(
            tier_quant,
            width,
            height,
            reference_count,
            negative_branch,
            forced_tile_edge,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            tier_quant,
            width,
            height,
            reference_count,
            negative_branch,
            forced_tile_edge,
        );
        None
    }
}

/// Convert a single-file FLUX.2-klein checkpoint into a diffusers snapshot on the active native
/// runtime.
pub(crate) fn convert_flux2_klein_diffusers(
    source_file: &std::path::Path,
    base_dir: &std::path::Path,
    out_dir: &std::path::Path,
) -> Result<(), String> {
    #[cfg(native_lane)]
    {
        active_backend::convert_flux2_klein_diffusers(source_file, base_dir, out_dir)
    }
    #[cfg(not(native_lane))]
    {
        none::convert_flux2_klein_diffusers(source_file, base_dir, out_dir)
    }
}

#[cfg(native_lane)]
pub(crate) fn minimax_h3_vae_tile() -> (u64, u64) {
    active_backend::minimax_h3_vae_tile()
}

#[cfg(native_lane)]
pub(crate) fn validate_ltx25_training_request(
    engine_id: &str,
    request: &gen_core::TrainingRequest,
) -> crate::WorkerResult<()> {
    active_backend::validate_ltx25_training_request(engine_id, request)
}

#[cfg(native_lane)]
pub(crate) fn normalize_training_cfg(value: &str) -> String {
    active_backend::normalize_training_cfg(value)
}

#[cfg(native_lane)]
pub(crate) fn validate_new_family_training_request(
    label: &str,
    normalized: &gen_core::TrainingRequest,
) -> crate::WorkerResult<()> {
    active_backend::validate_new_family_training_request(label, normalized)
}

#[cfg(native_lane)]
pub(crate) fn load_krea_tokenizer(root: &std::path::Path) -> Result<KreaTokenizer, String> {
    active_backend::load_krea_tokenizer(root)
}

#[cfg(native_lane)]
pub(crate) fn load_iris_depth_estimator(
    spec: &LoadSpec,
) -> gen_core::Result<Box<dyn gen_core_iris::depth::IrisDepthEstimator>> {
    active_backend::load_iris_depth_estimator(spec)
}

/// Every plan row on `lane` must resolve through the shipped registry to a weights-free provider
/// contract that implements the rung the plan will select for it (sc-18408 item (d); sc-22736 for
/// the rung). Derived from the plan rather than a hand-maintained provider list: adding a planned
/// lane without registering its contract, or planning a rung the provider's contract refuses
/// (Candle SCAIL-2 declares `Resident` alone, so a `staged_residency` plan would fail
/// `validate_selection` on every attempt — the 3-cell blocker the sc-22736 review found), must
/// fail here before the calibration adapter reaches a physical capture.
///
/// Provider-owned contract fixtures avoid filesystem-shaped test doubles where providers expose
/// them — or, for a route with no optimized surface, the typed resident-only witness, which is the
/// same weights-free builder on the other of the two mutually exclusive seams (the registry
/// builder refuses both at once); SDXL and FLUX.2-dev intentionally fall back to their normal
/// registrations, whose contract builders are themselves weights-free.
///
/// A weights-free contract is not required to carry a calibration identity (sc-22738): families
/// whose identity is keyed on the artifact-proven tier (Candle SD3.5, Ideogram 4) publish it only
/// from a sealed load receipt. Where a weights-free surface does publish one, it must preserve the
/// row's load shape.
///
/// The planned rung is exactly what `memory-calibration-harness.mjs` `planAnchor` sends: the row's
/// own `rung` when it states one, else the lane default. That default is not respelled here
/// (sc-22738) — both sides read `config/anchor-lane-default-strategy.json`, so a change to either
/// side that this does not follow is a red here.
#[cfg(all(test, native_lane))]
pub(crate) fn every_planned_lane_row_resolves_a_weights_free_contract_implementing_its_rung(
    lane: &str,
    expected_backend: gen_core::MemoryBackend,
) {
    use gen_core::{MemorySelection, MemoryStrategy, WeightsSource};
    let plan: serde_json::Value =
        serde_json::from_str(include_str!("../../../config/memory-calibration-plan.json"))
            .expect("memory calibration plan parses");
    // The plan key identifies the model quant, backend, optional pipeline axes and endpoint.
    // The entry supplies the exact geometry, artifact axes and strategy to validate.
    let anchors = plan["anchors"].as_object().expect("plan anchors object");
    let registry = media();
    // sc-22738: the lane default is READ, never respelled. `memory-calibration-harness.mjs`'s
    // `ANCHOR_STRATEGY` — the composition `planAnchor` applies to every row with no `strategy`
    // override — is built from this same file, so a change to the JS default reaches this walk
    // instead of leaving it asserting a rung the plan no longer captures at. Fail-closed: an absent
    // lane or a non-string rung panics rather than falling back to a default nothing declared.
    let lane_defaults: serde_json::Value = serde_json::from_str(include_str!(
        "../../../config/anchor-lane-default-strategy.json"
    ))
    .expect("anchor lane default strategy parses");
    let lane_default_rung = lane_defaults["lanes"][lane]["rung"]
        .as_str()
        .unwrap_or_else(|| {
            panic!("config/anchor-lane-default-strategy.json declares no rung for lane {lane}")
        })
        .to_owned();
    let lane_default_rung = lane_default_rung.as_str();
    // SW-F363: the engines that stage every request whatever rung is selected. Their rows record
    // the staged composition they render, which makes a staged override legitimate for them; on
    // MLX each listed provider's registered descriptor must carry the engine's own flag. (Candle
    // descriptors publish no such flag, so the Candle half is the declaration's word.)
    let always_stage: Vec<String> = lane_defaults["enginesThatAlwaysStage"][lane]
        .as_array()
        .map(|providers| {
            providers
                .iter()
                .filter_map(|provider| provider.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    if lane == "mlx" {
        for provider in &always_stage {
            let descriptor = registry
                .generators()
                .map(|registration| (registration.descriptor)())
                .find(|descriptor| descriptor.id == provider.as_str())
                .unwrap_or_else(|| {
                    panic!("{provider} is declared always-staging but not registered")
                });
            assert!(
                descriptor
                    .capabilities
                    .unconditionally_engages_staged_residency,
                "{provider} is declared always-staging on mlx but its descriptor does not say so"
            );
        }
    }
    let mut engine_staged = 0_usize;
    let mut checked = 0_usize;
    let mut overridden = 0_usize;

    let mut optimized_rows = 0_usize;
    for (key, row) in anchors.iter() {
        // SW-F363: an optional fourth segment names one of the cell's regime anchors.
        let coordinates: Vec<&str> = key.split(':').collect();
        let (tier, backend, regime) = match coordinates.as_slice() {
            [_model_id, tier, backend] => (*tier, *backend, None),
            [_model_id, tier, backend, regime @ ("resident" | "resident_large" | "optimized" | "lora")] => {
                (*tier, *backend, Some(*regime))
            }
            ["ltx_2_5", tier, backend, "dev" | "distilled", "conv" | "diffvae"] => {
                (*tier, *backend, None)
            }
            ["ltx_2_5", tier, backend, "dev" | "distilled", "conv" | "diffvae", regime @ ("resident" | "optimized")] => {
                (*tier, *backend, Some(*regime))
            }
            _ => panic!("anchor key {key} must be <modelId>:<tier>:<backend>[:<regime>]"),
        };
        if backend != lane {
            continue;
        }
        let provider = row["provider"].as_str().expect("anchor provider");
        let mode = row["mode"].as_str().expect("anchor mode");
        let overlay = row["overlay"].as_str().expect("anchor overlay");
        let load_shape = match row["loadShape"].as_str().expect("anchor loadShape") {
            "eager_materialization" => gen_core::LoadShape::EagerMaterialization,
            "deferred_materialization" => gen_core::LoadShape::DeferredMaterialization,
            other => {
                panic!("planned {lane} lane {provider}/{mode} names unknown load shape {other}")
            }
        };

        let override_rung = row["strategy"]["rung"].as_str();
        let planned_rung = override_rung.unwrap_or(lane_default_rung);
        let supports_sequential_offload =
            sceneworks_core::memory_contracts::route_supports_sequential_offload(
                registry.route_record(provider),
            );

        let mut base_spec = LoadSpec::new(WeightsSource::Dir(std::path::PathBuf::from("fixture")))
            .with_load_shape(load_shape);
        let quant = match tier {
            "q4" => Some(gen_core::Quant::Q4),
            "q8" => Some(gen_core::Quant::Q8),
            "fp8r" => Some(gen_core::Quant::Fp8Rowwise),
            "nvfp4" => Some(gen_core::Quant::Nvfp4),
            "bf16" | "default" => None,
            "fp8" | "nf4" | "int8-convrot"
                if provider == "ideogram_4_6_dev" && lane == "candle" =>
            {
                None
            }
            other => panic!("planned {lane} lane {provider}/{mode} names unknown tier {other}"),
        };
        if let Some(quant) = quant {
            base_spec = base_spec.with_quant(quant);
        }
        if coordinates[0] == "ltx_2_5" {
            if row["transformerVariant"] == "dev" {
                base_spec.adapters.push(gen_core::AdapterSpec::new(
                    std::path::PathBuf::from("fixture-dev-refinement-lora.safetensors"),
                    1.0,
                    gen_core::AdapterKind::Lora,
                ));
            }
            if row["decoder"] == "diffvae" {
                base_spec = base_spec.with_component(
                    "diffusion_video_vae",
                    WeightsSource::File("fixture-diffusion-vae.safetensors".into()),
                );
            }
        }
        if provider == "moss_image_base" {
            base_spec = base_spec.with_component(
                "moss-shared-snapshot",
                WeightsSource::Dir(std::path::PathBuf::from("fixture-moss-shared")),
            );
        }
        if provider == "ideogram_4_6_dev" {
            let components: &[&str] = match tier {
                "q4" | "q8" => &["text_encoder", "transformer"],
                "fp8" => &["ideogram_4_6_fp8_snapshot"],
                "nf4" => &["ideogram_4_6_nf4_snapshot"],
                "int8-convrot" => &["ideogram_4_6_convrot_snapshot"],
                _ => &[],
            };
            for component in components {
                base_spec = base_spec.with_component(
                    *component,
                    WeightsSource::Dir(std::path::PathBuf::from("fixture").join(component)),
                );
            }
        }
        match overlay {
            "none" => {}
            "control:1" => {
                base_spec = base_spec.with_control(WeightsSource::File(std::path::PathBuf::from(
                    "fixture-control",
                )));
            }
            // sc-22728: production represents a `lora` overlay as an adapter stack on the
            // LoadSpec — the built-in Qwen edit Lightning distill is one LoRA at scale 1.0
            // ahead of any user adapters (`image_jobs/qwen.rs`), which is exactly the shape
            // the memory adapter's Lightning arm builds.
            "lora" => {
                base_spec = base_spec.with_adapters(vec![gen_core::AdapterSpec::new(
                    std::path::PathBuf::from("fixture-lora.safetensors"),
                    1.0,
                    gen_core::AdapterKind::Lora,
                )]);
            }
            // Use the registered identity route's exact load shape. Both dedicated routes
            // require face weights; the declared control route also requires its IP adapter,
            // whereas the encoder-based route binds the identity encoder and EVA tower.
            "identity" => {
                let control_identity = registry
                    .route_record(provider)
                    .is_some_and(|route| route.structure.weight_plan.requires_control_overlay);
                base_spec.identity = Some(gen_core::IdentityWeights {
                    encoder: (!control_identity).then(|| {
                        WeightsSource::File(std::path::PathBuf::from("fixture-identity-encoder"))
                    }),
                    eva: (!control_identity).then(|| {
                        WeightsSource::File(std::path::PathBuf::from("fixture-identity-eva"))
                    }),
                    face_dir: Some(WeightsSource::Dir(std::path::PathBuf::from(
                        "fixture-identity-face",
                    ))),
                });
                if control_identity {
                    base_spec.control = Some(WeightsSource::File("fixture-control".into()));
                    base_spec.ip_adapter = Some(WeightsSource::File("fixture-ip-adapter".into()));
                }
            }
            other => panic!(
                "planned {lane} lane {provider}/{mode} names unmapped overlay {other}; teach the \
                 generic contract guard how production represents it"
            ),
        }

        // InstantID's request-scoped native loader is resolved from its declared
        // RouteRecord contract. Validate it alongside registered providers.
        let registration = registry
            .memory_strategy_registrations()
            .find(|registration| registration.provider_id == provider);
        assert!(
            registration.is_some()
                || registry
                    .route_record(provider)
                    .is_some_and(|route| route.structure.memory_contract.is_some()),
            "planned {lane} lane {provider}/{mode} has no native memory contract"
        );
        // Mirror `sceneworks-memory-adapter::registered_route::offload_policy_for_strategy`:
        // routes declaring `RouteStagedResidencyMode::FromResidencySurface` (e.g. LTX-2.5 / LTX-2.3
        // Candle after SW-F398) expose staged residency when loaded with `OffloadPolicy::Sequential`.
        let spec_for_rung = |rung: &str| {
            let mut spec = base_spec.clone();
            if rung != "resident" && supports_sequential_offload {
                spec = spec.with_offload_policy(gen_core::OffloadPolicy::Sequential);
            }
            spec
        };
        let try_derive_contract = |spec: &LoadSpec| {
            // SW-7013 / ENG-13: derive weights-free contracts straight from RouteRecord metadata
            // (`structure.memory_contract`), keeping a production registration check when absent.
            registry
                .weights_free_memory_contract(provider, spec)
                .and_then(|contract| match contract {
                    Some(contract) => Ok(contract),
                    None => (registration
                        .expect("provider with no declarative contract must register one")
                        .contract)(spec),
                })
        };
        let derive_contract = |spec: &LoadSpec| {
            try_derive_contract(spec).unwrap_or_else(|error| {
                panic!("planned {lane} lane {provider}/{mode} cannot build a weights-free memory contract: {error}")
            })
        };
        let contract = derive_contract(&spec_for_rung(planned_rung));

        if row["residentOnly"].as_bool() == Some(true) {
            assert_eq!(planned_rung, "resident", "{key}: resident-only baseline");
            // Check both materialization shapes and the provider's sequential policy.
            // A resident-only declaration expires as soon as any optimization is implemented.
            for shape in [
                gen_core::LoadShape::EagerMaterialization,
                gen_core::LoadShape::DeferredMaterialization,
            ] {
                for rung in ["resident", "optimized"] {
                    let spec = spec_for_rung(rung).with_load_shape(shape);
                    if let Ok(surface) = try_derive_contract(&spec) {
                        assert!(!MemoryStrategy::ALL.into_iter().any(|strategy| strategy.is_optimized() && matches!(
                            surface.capability(strategy).map(|capability| &capability.support),
                            Some(gen_core::MemoryStrategySupport::Implemented),
                        )), "{key}: native contract implements an optimization; declare its optimized endpoint");
                    }
                }
            }
        }

        assert_eq!(
            contract.provider_id, provider,
            "planned {lane} lane {provider}/{mode} resolved another provider's contract"
        );
        assert_eq!(
            contract.backend.backend_kind(),
            expected_backend,
            "planned {lane} lane {provider}/{mode} resolved a contract on another lane"
        );
        assert_eq!(
            contract.load_shape, load_shape,
            "planned {lane} lane {provider}/{mode} contract does not preserve its load shape"
        );
        // A weights-free contract MAY carry no calibration identity (sc-22738). Epic 22723 keyed
        // the production identity on the ARTIFACT-PROVEN tier — the Candle SD3.5 (sc-22730) and
        // Ideogram 4 (sc-22732) families publish it only from a sealed load receipt, and every
        // weights-free path in those crates passes `None` on purpose ("a named tier is not a
        // proven one"). That `None` is not the pre-epic "provider has not adopted calibration"
        // compatibility default this walk used to refuse: the loaded contract the capture arm
        // reads does publish the identity, and the adapter refuses a loaded contract without one.
        // So the identity is asserted only where a weights-free surface publishes it, and what
        // every row is held to weights-free is the rung check below.
        if let Some(calibration) = contract.calibration.as_ref() {
            assert_eq!(
                calibration.load_shape, load_shape,
                "planned {lane} lane {provider}/{mode} calibration identity does not preserve \
                 its load shape"
            );
        }

        // The planned rung — the row's own `strategy.rung` (sc-22734's single-composition
        // override), else the lane default `planAnchor` applies — must be one this contract
        // EXECUTES. `validate_selection` is the production refusal the adapter hits after the load;
        // asking it here, weights-free, is what makes every planned cell non-vacuous rather than
        // three of them unrunnable by construction.
        let as_strategy = |rung: &str| match rung {
            "resident" => MemoryStrategy::Resident,
            "staged_residency" => MemoryStrategy::StagedResidency,
            // SW-F363: only an `optimized` regime row may select a bounded rung.
            "bounded_decode" if regime == Some("optimized") => MemoryStrategy::BoundedDecode,
            "bounded_attention" if regime == Some("optimized") => MemoryStrategy::BoundedAttention,
            "bounded_transformer_residency" if regime == Some("optimized") => {
                MemoryStrategy::BoundedTransformerResidency
            }
            other => panic!("{key}: plans a rung an anchor may not plan: {other}"),
        };
        // The row's one exact parameter tuple (SW-F363) — the `planned.strategy.parameters` the
        // adapter reads — so a bounded rung is validated at the values it will execute.
        let planned_parameters = &row["strategy"]["parameters"];
        let parameter = |name: &str| {
            planned_parameters[name].as_u64().map(|value| {
                u32::try_from(value).unwrap_or_else(|_| panic!("{key}: {name} exceeds u32"))
            })
        };
        let parameters = gen_core::MemoryStrategyParameters {
            stage_residency: planned_parameters["stageResidency"].as_bool(),
            decode_tile_edge: parameter("decodeTileEdge"),
            decode_overlap: parameter("decodeOverlap"),
            attention_chunk_size: parameter("attentionChunkSize"),
            transformer_window_size: parameter("transformerWindowSize"),
            transformer_window_component: match planned_parameters["transformerWindowComponent"]
                .as_str()
            {
                None => None,
                Some("dit") => Some(gen_core::TransformerComponent::Dit),
                Some("both") => Some(gen_core::TransformerComponent::Both),
                Some(other) => panic!("{key}: unknown transformerWindowComponent {other}"),
            },
        };
        let selection_for = |strategy: MemoryStrategy| MemorySelection {
            strategy,
            parameters: if strategy == as_strategy(planned_rung) {
                parameters
            } else {
                gen_core::MemoryStrategyParameters::default()
            },
            tier: gen_core::MemoryNumericTier {
                precision: gen_core::Precision::Bf16,
                quant,
                component_precision_floors: &[],
            },
        };
        contract
            .validate_selection(&selection_for(as_strategy(planned_rung)))
            .unwrap_or_else(|error| {
                panic!(
                "{key}: the plan selects {planned_rung} but the {provider} contract refuses it — \
                 the anchor would fail at `contract.validate_selection` on every attempt: {error}"
            )
            });
        // SW-F363: the regime rows state their composition rather than inheriting it, so the
        // forced-override rule below is not theirs. A `resident` row is the resident composition
        // (validated above); an `optimized` row must engage EVERY rung this contract implements
        // at the row's load shape — "fully optimized" is the contract's answer, not the plan's —
        // and attest exactly that set.
        // A `resident_large` row is the resident composition measured at a larger size.
        if let Some(regime @ ("resident" | "resident_large" | "optimized")) = regime {
            if regime == "optimized" {
                let engaged = contract
                    .engaged_composition_for_selection(&selection_for(as_strategy(planned_rung)));
                // A weights-free streamable route can expose a transformer window that its
                // actual snapshot cannot materialize (e.g. sharded BF16 FLUX.1). Only the
                // provider's declared artifact-dependent block stack may defer this comparison.
                // The adapter requires full engagement against the production contract both
                // before dispatch and after load, including that window when it is implemented.
                let defer_artifact_window = !engaged.contains(&MemoryStrategy::BoundedTransformerResidency)
                    && registry.route_record(provider).is_some_and(|route| {
                        route.bindings.memory.runtime_facts.is_some()
                            && route.structure.memory_contract.as_ref().is_some_and(|memory| matches!(
                                memory.block_stack,
                                gen_core::RouteBlockStackMemorySpec::Streamable { .. }
                                    | gen_core::RouteBlockStackMemorySpec::StreamableWhenMarkerFile { .. }
                            ))
                    });
                let must_engage = |strategy: MemoryStrategy| {
                    strategy != MemoryStrategy::BoundedTransformerResidency
                        || !defer_artifact_window
                };
                let implemented: Vec<MemoryStrategy> = MemoryStrategy::ALL
                    .into_iter()
                    .filter(|rung| {
                        must_engage(*rung)
                            && matches!(
                                contract
                                    .capability(*rung)
                                    .map(|capability| &capability.support),
                                Some(gen_core::MemoryStrategySupport::Implemented)
                            )
                    })
                    .collect();
                // An eager load can hide a valid block-window strategy. Check every
                // supported materialization shape with the same native offload policy
                // that the capture adapter will use.
                for shape in [
                    gen_core::LoadShape::EagerMaterialization,
                    gen_core::LoadShape::DeferredMaterialization,
                ] {
                    if let Ok(alternate) =
                        try_derive_contract(&spec_for_rung(planned_rung).with_load_shape(shape))
                    {
                        for strategy in MemoryStrategy::ALL {
                            if must_engage(strategy)
                                && matches!(
                                    alternate
                                        .capability(strategy)
                                        .map(|capability| &capability.support),
                                    Some(gen_core::MemoryStrategySupport::Implemented)
                                )
                            {
                                assert!(implemented.contains(&strategy), "{key}: {shape:?} implements {strategy:?}; select a fully optimized load shape");
                            }
                        }
                    }
                }
                assert_eq!(
                    engaged, implemented,
                    "{key}: an optimized anchor engages every rung the {provider} contract \
                     implements at {load_shape:?}"
                );
                let planned_engaged: Vec<MemoryStrategy> = row["strategy"]["engagedRungs"]
                    .as_array()
                    .unwrap_or_else(|| panic!("{key}: an optimized row states engagedRungs"))
                    .iter()
                    .map(|rung| as_strategy(rung.as_str().expect("rung name")))
                    .collect();
                assert_eq!(
                    planned_engaged, engaged,
                    "{key}: the planned engaged set is the one the contract attests"
                );
                optimized_rows += 1;
            }
            checked += 1;
            continue;
        }
        // A resident base paired with an explicit optimized row is a two-endpoint
        // campaign, including lanes whose historical default was an intermediate.
        // The optimized row has its contract check above.
        if planned_rung == "resident" && anchors.contains_key(&format!("{key}:optimized")) {
            assert_eq!(
                planned_rung, "resident",
                "{key}: the base measures resident"
            );
            assert!(
                anchors.contains_key(&format!("{key}:optimized")),
                "{key}: the base requires its paired optimized endpoint"
            );
            checked += 1;
            overridden += usize::from(override_rung.is_some());
            continue;
        }
        // For other base rows an override is derived (sc-22734, sc-22736): a row may move off the lane
        // default only because the contract refuses that default — SenseNova classifies
        // `StagedResidency` structurally not applicable, Candle SCAIL-2 implements `Resident`
        // alone — so an override that names a rung other than the default is legitimate exactly
        // when the default itself fails `validate_selection`. Same rung as the default (the MLX
        // SenseNova rows) moves nothing and proves nothing.
        if override_rung.is_some() {
            overridden += 1;
        }
        if planned_rung != lane_default_rung
            && planned_rung == "staged_residency"
            && always_stage.iter().any(|staged| staged == provider)
        {
            engine_staged += 1;
        } else if planned_rung != lane_default_rung {
            let default_contract = derive_contract(&spec_for_rung(lane_default_rung));
            let default_refused = default_contract
                .validate_selection(&selection_for(as_strategy(lane_default_rung)))
                .is_err();
            assert!(
                default_refused,
                "{key}: overrides the {lane} lane default {lane_default_rung} with {planned_rung}, \
                 but the {provider} contract would have executed the default — an override must be \
                 forced by the contract, not chosen"
            );
        }
        checked += 1;
    }

    assert!(
        checked > 0,
        "the shipped plan must contain at least one {lane} anchor"
    );
    assert!(
        overridden > 0,
        "{lane}: the plan exercises the strategy override at least once"
    );
    if lane == "mlx" {
        assert!(
            engine_staged > 0,
            "mlx: the always-staging declaration is exercised by at least one staged row"
        );
    }
    assert!(
        optimized_rows > 0,
        "{lane}: the plan carries at least one fully optimized regime anchor (SW-F363)"
    );
}

#[cfg(test)]
mod tests {
    #[cfg(native_lane)]
    #[test]
    fn every_shipped_partial_component_floor_table_uses_the_provider_entry_rule() {
        use gen_core::Quant;
        let mut registrations = super::media().generators().peekable();
        assert!(
            registrations.peek().is_some(),
            "the native media bundle must register providers"
        );
        let mut floor_providers = Vec::new();
        for registration in registrations {
            let descriptor = (registration.descriptor)();
            let floors = descriptor.capabilities.component_precision_floors;
            for selected in [
                None,
                Some(Quant::Q4),
                Some(Quant::Q8),
                Some(Quant::Nvfp4),
                Some(Quant::Fp8Rowwise),
            ] {
                let expected: Vec<_> = floors
                    .iter()
                    .copied()
                    .filter(|floor| selected.is_some_and(|tier| floor.applies_to(tier)))
                    .collect();
                assert_eq!(
                    sceneworks_core::memory_contracts::active_component_floors(floors, selected),
                    expected,
                    "component floors for {} at {selected:?}",
                    descriptor.id
                );
            }
            if !floors.is_empty() {
                floor_providers.push(descriptor.id);
            }
        }
        floor_providers.sort_unstable();
        let expected: &[&str] = if cfg!(target_os = "macos") {
            &["wan2_2_ti2v_5b"]
        } else {
            &[]
        };
        assert_eq!(floor_providers.as_slice(), expected);
    }

    /// The candle half of sc-18408 item (d) / sc-22736: every candle plan row resolves a
    /// weights-free contract that implements its planned rung — including the three SCAIL-2 cells
    /// whose provider declares `Resident` alone and which the plan therefore anchors resident.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    fn every_planned_candle_lane_resolves_a_weights_free_provider_contract() {
        super::every_planned_lane_row_resolves_a_weights_free_contract_implementing_its_rung(
            "candle",
            gen_core::MemoryBackend::Candle,
        );
    }

    #[cfg(native_lane)]
    #[test]
    fn test_encoder_contract_override_cannot_advertise_a_missing_route() {
        let contract = super::media_encoder_contract("qwen_image")
            .expect("the platform catalog registers Qwen Image");
        let _guard = super::scoped_test_media_encoder_contract(&["missing-test-route"], contract);

        assert_eq!(super::media_encoder_contract("missing-test-route"), None);
    }

    #[test]
    fn composition_is_available_without_loading_weights() {
        let media_count = super::media().generators().len();

        // The admitted text-LLM roster is an inference-pin fact: assert the exact id set rather
        // than a bare count so the next roster move names itself in the failure output.
        #[cfg(native_lane)]
        let text_ids: Vec<String> = {
            let mut ids: Vec<String> = super::text()
                .registrations()
                .map(|registration| (registration.descriptor)().id)
                .collect();
            ids.sort();
            ids
        };

        #[cfg(target_os = "macos")]
        {
            assert!(media_count > 50);
            assert_eq!(
                text_ids,
                [
                    "mlx-joycaption",
                    "mlx-llama",
                    "mlx-starvector-1b",
                    "mlx-starvector-8b",
                ]
            );
        }

        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        {
            assert!(media_count > 40);
            assert_eq!(
                text_ids,
                [
                    "candle-llama",
                    "candle-llava",
                    "candle-starvector-1b",
                    "candle-starvector-8b",
                ]
            );
        }

        #[cfg(not(native_lane))]
        {
            assert_eq!(media_count, 0);
            assert_eq!(super::text().registrations().len(), 0);
        }
    }

    #[tokio::test]
    async fn cancel_flag_is_unified_between_gen_core_and_core_llm() {
        assert_eq!(
            std::any::TypeId::of::<gen_core::CancelFlag>(),
            std::any::TypeId::of::<gen_core::core_llm::CancelFlag>()
        );
        let media_flag = gen_core::CancelFlag::new();
        let llm_flag: gen_core::core_llm::CancelFlag = media_flag.to_llm();
        assert!(std::sync::Arc::ptr_eq(
            media_flag.as_arc(),
            llm_flag.as_arc()
        ));

        let handle = tokio::task::spawn_blocking(|| ());
        let mut guard = crate::progress::CancelJoinGuard::new(llm_flag.clone(), handle);
        guard.cancel_and_join().await;
        assert!(media_flag.is_cancelled());
        assert!(llm_flag.is_cancelled());
    }

    #[test]
    fn text_load_spec_enforces_load_cancel_and_portable_source_pins() {
        use gen_core::core_llm::{
            CancelFlag, LoadSpec as TextLoadSpec, ModelRequirements, PreparedSourcePins,
            SourceSeal, WeightsSource,
        };
        use sceneworks_core::model_artifacts::local_preference::{
            prefer_portable_snapshots, LocalArtifactOverlayEntry,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let snapshot = dir
            .path()
            .join("hub/models--eng14-test--llm-boundary/snapshots/1111111111111111111111111111111111111111");
        let verified_dir = snapshot.join("q8");
        let unverified_dir = snapshot.join("q4");
        let outside_dir = dir.path().join("unscoped-local");
        std::fs::create_dir_all(&verified_dir).expect("create verified dir");
        std::fs::create_dir_all(&unverified_dir).expect("create unverified dir");
        std::fs::create_dir_all(&outside_dir).expect("create outside dir");
        let verified_file = verified_dir.join("model.safetensors");
        let unverified_file = unverified_dir.join("model.safetensors");
        let outside_file = outside_dir.join("model.safetensors");
        std::fs::write(&verified_file, b"verified-weights").expect("write verified");
        std::fs::write(&unverified_file, b"unverified-weights").expect("write unverified");
        std::fs::write(&outside_file, b"local-weights").expect("write outside");

        // Pre-canceled load fails closed with Error::Canceled before selection or weight reads.
        let canceled = CancelFlag::new();
        canceled.cancel();
        let err = super::load_for_model_with(
            &TextLoadSpec::from_weights_source(WeightsSource::Dir(outside_dir.clone()))
                .with_cancel(canceled),
            &ModelRequirements::default(),
        )
        .err()
        .expect("pre-canceled TextLoadSpec must abort before provider load");
        assert!(
            matches!(err, gen_core::core_llm::Error::Canceled),
            "expected Error::Canceled, got {err:?}"
        );

        // Local unpinned path outside any portable overlay passes source checks.
        let local_spec = TextLoadSpec::dense(outside_dir.to_string_lossy().into_owned());
        assert!(super::refuse_unverified_portable_text_sources(&local_spec).is_ok());
        assert!(local_spec.verify_source_pins().is_ok());

        // Under a portable overlay for `eng14-test/llm-boundary`, verified files pass while
        // sibling unverified paths in primary/companion slots are refused before loading.
        let _portable = prefer_portable_snapshots(vec![LocalArtifactOverlayEntry {
            repository: "eng14-test/llm-boundary".to_owned(),
            revision: "1111111111111111111111111111111111111111".to_owned(),
            snapshot_root: snapshot,
            files: vec!["q8/model.safetensors".into()],
        }])
        .expect("install portable overlay");

        let ok_spec = TextLoadSpec::from_weights_source(WeightsSource::Dir(verified_dir.clone()));
        assert!(super::refuse_unverified_portable_text_sources(&ok_spec).is_ok());

        let mut unverified_pins = PreparedSourcePins::prepared();
        unverified_pins
            .insert(SourceSeal::pin(&verified_file).expect("seal verified file"))
            .expect("insert verified seal");
        unverified_pins
            .insert(SourceSeal::pin(&unverified_file).expect("seal unverified file"))
            .expect("insert unverified seal");
        unverified_pins.finalize();

        for bad_spec in [
            TextLoadSpec::from_weights_source(WeightsSource::Dir(unverified_dir.clone())),
            TextLoadSpec::dense(verified_dir.to_string_lossy().into_owned())
                .with_draft(unverified_dir.to_string_lossy().into_owned()),
            TextLoadSpec::dense(verified_dir.to_string_lossy().into_owned())
                .with_mtp_head(unverified_file.to_string_lossy().into_owned()),
            TextLoadSpec::dense(verified_dir.to_string_lossy().into_owned())
                .with_projector(unverified_file.to_string_lossy().into_owned()),
            TextLoadSpec::dense(verified_dir.to_string_lossy().into_owned())
                .with_adapter(unverified_file.to_string_lossy().into_owned()),
            TextLoadSpec::from_weights_source(WeightsSource::File(verified_file.clone()))
                .with_prepared_pins(unverified_pins),
        ] {
            let refusal = super::load_for_model_with(&bad_spec, &ModelRequirements::default())
                .err()
                .expect("unverified portable TextLoadSpec path must be refused");
            assert!(
                refusal
                    .to_string()
                    .contains("is not among the files this route verified"),
                "expected portable binding refusal, got {refusal}"
            );
        }

        // SourceSeal attached to TextLoadSpec must match loader path (verified before provider load).
        let mismatched_seal =
            SourceSeal::pin(&outside_file).expect("seal unrelated file for mismatch check");
        let mismatch_spec = TextLoadSpec::from_weights_source(WeightsSource::File(verified_file))
            .with_source_seal(mismatched_seal);
        let err = super::load_for_model_with(&mismatch_spec, &ModelRequirements::default())
            .err()
            .expect(
                "mismatched SourceSeal on TextLoadSpec must fail verify_source_pins before load",
            );
        assert!(
            matches!(
                err,
                gen_core::core_llm::Error::Unsupported(ref msg)
                    if msg.contains("source_seal path mismatch")
            ),
            "expected source_seal path mismatch error, got {err:?}"
        );
    }
}
