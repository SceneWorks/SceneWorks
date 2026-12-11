//! Bind a real Dev request and selected native contract to the verified endpoint pair.
#[cfg(native_lane)]
use gen_core::LoadSpec;
use gen_core::{MemoryProviderContract, MemorySelection};
#[cfg(native_lane)]
use sceneworks_core::memory_anchor::ideogram46::{ArtifactIdentity, PHYSICAL_DIGEST_PREFIX};
use sceneworks_core::{
    image_request::{ideogram46, ideogram46_authored_caption},
    memory_anchor::{
        ideogram46::{
            candle_lora_workspace_bytes, price, PackagedEndpoints, RequestGeometry, WorkingSet,
        },
        AnchorBackend, AnchorPhaseBytes,
    },
};

#[derive(Clone)]
pub(crate) struct Demand {
    geometry: RequestGeometry,
    prompt: String,
    images: u32,
    magic_peak_bytes: u64,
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
            magic_peak_bytes: 0,
            tier,
            repository: source.get("repo")?.as_str()?.to_owned(),
            revision: source.get("revision")?.as_str()?.to_owned(),
        })
    }

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    pub(crate) fn set_magic_peak(&mut self, bytes: u64) {
        self.magic_peak_bytes = bytes;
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
        let has_adapters = !spec.adapters.is_empty();
        if contract.provider_id != ideogram46::ID
            || has_adapters != (contract.asset_facts.overlay_bytes != 0)
            || (has_adapters && backend != AnchorBackend::Candle)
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
        let endpoints = if has_adapters || self.magic_peak_bytes != 0 {
            None
        } else {
            PackagedEndpoints::resolve(
                backend,
                self.tier,
                &ArtifactIdentity {
                    repository: &self.repository,
                    revision: &self.revision,
                    native_inventory_sha256: digest,
                },
            )
        };
        if endpoints.is_none() && backend != AnchorBackend::Candle {
            return None;
        }
        Some(Pricing {
            demand: self,
            endpoints,
            text_tokens: if self.magic_peak_bytes == 0 {
                text_tokens()?
            } else {
                sceneworks_core::image_request::ideogram46_native::MAX_TEXT_TOKENS as u32
            },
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
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    pub(crate) fn has_anchors(&self) -> bool {
        self.endpoints.is_some()
    }

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    pub(crate) fn magic_peak_bytes(&self) -> u64 {
        self.demand.magic_peak_bytes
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
            let mut device =
                price(geometry, AnchorBackend::Candle, self.working_set, regime)?.device;
            let adapter_bytes = contract.asset_facts.overlay_bytes;
            if adapter_bytes > 0 {
                device.denoise = device
                    .denoise
                    .saturating_add(candle_lora_workspace_bytes(geometry, adapter_bytes));
            }
            return Some(device);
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

/// Price the local caption stage from the same prompt turn and image preprocessing as Candle.
/// The native provider releases this stage before the renderer takes device memory.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn magic_edit_peak(
    weights: &std::path::Path,
    request: &gen_core::GenerationRequest,
) -> gen_core::Result<u64> {
    use gen_core::core_llm::{
        resource::{estimate_request_bytes, LlmMemoryGeometry},
        vision_preprocess::Qwen35ImageProcessor,
        JinjaChatTemplate, RenderOptions, Tokenizer,
    };
    use sceneworks_core::image_request::ideogram46_native::{
        self as native, magic_prompt as magic,
    };

    fn invalid(message: impl std::fmt::Display) -> gen_core::Error {
        gen_core::Error::Msg(format!("Ideogram 4.6 Magic Prompt: {message}"))
    }

    let plan = native::plan_request(request)?;
    let source = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(weights.to_path_buf()));
    let metadata = native::artifacts::MAGIC_PROMPT_SOURCE_FILES
        .iter()
        .filter(|file| {
            file.path.starts_with("magic_prompt_lora/") && !file.path.ends_with(".safetensors")
        })
        .map(|file| native::artifacts::bind_bf16_file(&source, weights, file.path))
        .collect::<gen_core::Result<Vec<_>>>()?;
    let assets = magic::MagicPromptAssets::load(weights)?;
    let template = JinjaChatTemplate::from_template_file(
        assets.path(magic::MagicPromptAssetRole::ChatTemplate)?,
    )
    .map_err(invalid)?;
    let tokenizer = Tokenizer::from_file(assets.path(magic::MagicPromptAssetRole::Tokenizer)?)
        .map_err(invalid)?;
    let image_pad = tokenizer.encode("<|image_pad|>", false).map_err(invalid)?;
    let [image_pad] = image_pad.as_slice() else {
        return Err(invalid("tokenizer has no image placeholder"));
    };
    let processor = Qwen35ImageProcessor {
        patch_size: assets.processor.patch_size,
        temporal_patch_size: assets.processor.temporal_patch_size,
        merge_size: assets.processor.merge_size,
        min_pixels: assets.processor.min_pixels,
        max_pixels: assets.processor.max_pixels,
        ..Default::default()
    };
    let mut peak = None;
    let result = magic::resolve_prompt(
        request,
        &plan,
        magic::PromptPlan::Edit,
        Some(&assets),
        |turn, sampling| {
            let framed = template
                .render_structured(
                    &turn.template_messages(),
                    &RenderOptions {
                        add_generation_prompt: true,
                        ..Default::default()
                    },
                )
                .map_err(invalid)?;
            let mut ids = tokenizer.encode(&framed, false).map_err(invalid)?;
            let framed_tokens = ids.len();
            ids.retain(|id| id != image_pad);
            if framed_tokens - ids.len() != turn.references.len() {
                return Err(invalid("reference placeholders do not match the edit"));
            }

            let mut visual_tokens = 0usize;
            let mut vision_peak = 0u64;
            for reference in turn.references {
                let image = magic::prepare_reference(reference.image)?;
                let (height, width) = processor
                    .smart_resize(image.height as usize, image.width as usize)
                    .map_err(invalid)?;
                let patches = (height / processor.patch_size) * (width / processor.patch_size);
                visual_tokens += patches / processor.merge_size.pow(2);

                // A vision block prices the complete attention matrix (16 heads, three F32
                // buffers) as an upper bound. Blocks run one reference at a time. Include
                // the FP32 input pixels and the Qwen3-VL ViT's 1152/4304-wide intermediates.
                let patches = patches as u64;
                let pixels = (height * width * 3 * processor.temporal_patch_size) as u64 * 4;
                let attention = patches * patches * 16 * 12;
                let intermediates = patches * (12 * 1152 + 3 * 4304) * 4;
                vision_peak = vision_peak.max(pixels + attention + intermediates);
            }

            let prompt_tokens = ids.len() + visual_tokens;
            if prompt_tokens + sampling.max_new_tokens as usize > magic::MAX_CONTEXT_TOKENS {
                return Err(invalid("the edit exceeds the Qwen3-VL context"));
            }
            // The vision features and all three DeepStack taps survive into language prefill.
            let features = visual_tokens as u64 * 4 * 4096 * 4;
            let request_bytes = estimate_request_bytes(
                prompt_tokens,
                sampling.max_new_tokens,
                LlmMemoryGeometry {
                    query_heads: 32,
                    kv_heads: 8,
                    head_dim: 128,
                    layers: 36,
                    element_bytes: 4,
                    score_element_bytes: 4,
                    hidden_size: 4096,
                    intermediate_size: 12288,
                    vocab_size: 151936,
                    recurrent_bytes: 0,
                },
                vision_peak + features,
                0,
            )
            .ok_or_else(|| invalid("the edit exceeds the available address space"))?;
            let weights_bytes: u64 = native::artifacts::MAGIC_PROMPT_SOURCE_FILES
                .iter()
                .filter(|file| file.path.ends_with(".safetensors"))
                .map(|file| {
                    // PEFT factors may expand from BF16 into F32.
                    if file.path.ends_with("adapter_model.safetensors") {
                        file.size * 2
                    } else {
                        file.size
                    }
                })
                .sum();
            peak = Some(weights_bytes + request_bytes);
            // Stop the shared orchestration after obtaining the exact edit turn. No learned
            // work is performed here. The provider validates and executes the real request.
            Err(gen_core::Error::Canceled)
        },
    );
    match (result, peak) {
        (Err(gen_core::Error::Canceled), Some(bytes)) => {
            for seal in metadata {
                seal.verify_unchanged()?;
            }
            Ok(bytes)
        }
        (Err(error), _) => Err(error),
        _ => Err(invalid("no edit prompt was prepared")),
    }
}
