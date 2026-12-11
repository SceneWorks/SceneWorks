//! Bind a real Dev request and selected native contract to the verified endpoint pair.
#[cfg(native_lane)]
use gen_core::LoadSpec;
use gen_core::{MemoryProviderContract, MemorySelection};
#[cfg(native_lane)]
use sceneworks_core::memory_anchor::ideogram46::{ArtifactIdentity, PHYSICAL_DIGEST_PREFIX};
use sceneworks_core::{
    image_request::{ideogram46, ideogram46_authored_caption},
    memory_anchor::{
        ideogram46::{price, PackagedEndpoints, RequestGeometry, WorkingSet},
        AnchorBackend, AnchorPhaseBytes,
    },
};

#[derive(Clone)]
pub(crate) struct Demand {
    geometry: RequestGeometry,
    prompt: String,
    images: u32,
    tier: &'static str,
    repository: String,
    revision: String,
}

impl Demand {
    pub(crate) fn new(
        geometry: &RequestGeometry,
        tier: &'static str,
        prompt: &str,
        enhance: bool,
        images: u32,
    ) -> Option<Self> {
        // An authored caption bypasses Magic in the native provider even when the toggle is set.
        // Active Magic carries its own extra model phase, which the raw endpoint pair does not price.
        if enhance && !ideogram46_authored_caption(prompt) {
            return None;
        }
        let fields = &sceneworks_core::registry::builtin_model_spec(ideogram46::ID)?
            .product
            .fields;
        let source = fields.get("downloads")?.as_array()?.iter().find(|row| {
            row.get("variant").and_then(serde_json::Value::as_str) == Some(tier)
                && row.get("coRequisite").and_then(serde_json::Value::as_bool) != Some(true)
        })?;
        Some(Self {
            geometry: geometry.clone(),
            prompt: prompt.to_owned(),
            images,
            tier,
            repository: source.get("repo")?.as_str()?.to_owned(),
            revision: source.get("revision")?.as_str()?.to_owned(),
        })
    }

    #[cfg(native_lane)]
    pub(crate) fn bind<'a>(
        &'a self,
        backend: AnchorBackend,
        spec: &LoadSpec,
        contract: &MemoryProviderContract,
    ) -> Option<Pricing<'a>> {
        self.bind_with_tokens(backend, spec, contract, || {
            u32::try_from(
                crate::inference_runtime::memory_helpers::ideogram::prompt_token_count(
                    spec,
                    &self.prompt,
                    !self.geometry.references.is_empty(),
                )
                .ok()?,
            )
            .ok()
        })
    }

    #[cfg(native_lane)]
    pub(crate) fn bind_with_tokens<'a>(
        &'a self,
        backend: AnchorBackend,
        spec: &LoadSpec,
        contract: &MemoryProviderContract,
        text_tokens: impl FnOnce() -> Option<u32>,
    ) -> Option<Pricing<'a>> {
        if contract.provider_id != ideogram46::ID
            || contract.asset_facts.overlay_bytes != 0
            || !spec.adapters.is_empty()
            || spec.resolved_route.as_deref() != Some(ideogram46::ID)
            || spec.control.is_some()
            || !spec.extra_controls.is_empty()
        {
            return None;
        }
        let phase = contract.phase_facts.as_ref()?;
        let transformer = phase.transformer_stream.as_ref()?;
        let codec = phase.autoencoder.as_ref()?;
        let assets = contract.asset_facts;
        if assets.conditioning_bytes == 0
            || codec.encoder_bytes == 0
            || codec.decoder_bytes == 0
            || transformer.peak_bytes(None) != assets.transformer_bytes
            || codec.encoder_bytes.checked_add(codec.decoder_bytes) != Some(assets.decoder_bytes)
        {
            return None;
        }
        let largest_block = transformer
            .stacks
            .iter()
            .flatten()
            .copied()
            .max()
            .filter(|bytes| *bytes > 0)?;
        let mut identities = contract
            .resident_components()
            .iter()
            .filter(|component| {
                component.kind
                    == gen_core::MemoryComponentKind::TransformerSubStack(
                        gen_core::TransformerComponent::Dit,
                    )
            })
            .filter_map(|component| component.id.strip_prefix(PHYSICAL_DIGEST_PREFIX));
        let digest = identities.next()?;
        if identities.next().is_some() {
            return None;
        }
        let endpoints = PackagedEndpoints::resolve(
            backend,
            self.tier,
            &ArtifactIdentity {
                repository: &self.repository,
                revision: &self.revision,
                native_inventory_sha256: digest,
            },
        );
        if endpoints.is_none() && backend != AnchorBackend::Candle {
            return None;
        }
        Some(Pricing {
            demand: self,
            endpoints,
            text_tokens: text_tokens()?,
            working_set: WorkingSet {
                text: assets.conditioning_bytes,
                transformer: assets.transformer_bytes,
                transformer_trunk: transformer.resident_bytes,
                largest_block,
                encoder: codec.encoder_bytes,
                decoder: codec.decoder_bytes,
            },
        })
    }
}

pub(crate) struct Pricing<'a> {
    demand: &'a Demand,
    endpoints: Option<PackagedEndpoints<'static>>,
    text_tokens: u32,
    working_set: WorkingSet,
}

impl Pricing<'_> {
    pub(crate) fn has_anchors(&self) -> bool {
        self.endpoints.is_some()
    }

    pub(crate) fn phases(
        &self,
        contract: &MemoryProviderContract,
        selection: &MemorySelection,
    ) -> Option<AnchorPhaseBytes> {
        contract.validate_selection(selection).ok()?;
        let engaged = contract.engaged_composition_for_selection(selection);
        let regime =
            sceneworks_core::memory_contracts::request_regime(&engaged, &selection.parameters);
        let geometry = self
            .demand
            .geometry
            .priced(self.text_tokens, self.demand.images);
        let Some(endpoints) = &self.endpoints else {
            if selection.strategy != gen_core::MemoryStrategy::Resident {
                return None;
            }
            return price(geometry, AnchorBackend::Candle, self.working_set, regime)
                .map(|estimate| estimate.device);
        };
        let estimate = endpoints.estimate(self.working_set, geometry, regime)?;
        tracing::debug!(
            model = ideogram46::ID,
            tier = self.demand.tier,
            text_tokens = self.text_tokens,
            ?selection.strategy,
            resident_record = estimate.resident_record,
            optimized_record = estimate.optimized_record,
            endpoint_spread_bytes = estimate.endpoint_spread_bytes,
            host_bytes = estimate.estimate.host,
            "priced Ideogram 4.6 request from its two native anchors"
        );
        Some(estimate.estimate.device)
    }

    pub(crate) fn peak(
        &self,
        contract: &MemoryProviderContract,
        selection: &MemorySelection,
    ) -> Option<u64> {
        let phases = self.phases(contract, selection)?;
        Some(phases.conditioning.max(phases.denoise).max(phases.decode))
    }
}
