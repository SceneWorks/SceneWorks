use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, OnceLock};
use std::thread;
use std::time::Duration;

use gen_core::{
    AdapterKind, AdapterSpec, FileStatFingerprint, Generator, LoadShape,
    LoadShapeDeclarationResult, LoadSpec, MemoryCacheState, MemoryDecodeGeometryPolicy, MoeExpert,
    OffloadPolicy, PinnedWeightsFile, Precision, Quant, WeightsSource,
};

use crate::cache_thread::{self, CacheAccess, CacheJob, CacheThread, Fingerprint, SeamMessages};
use crate::WorkerResult;

/// The generator cache is a single-resident [`crate::cache_thread::CacheThread`] keyed by
/// [`LoadIdentity`], holding a loaded `Box<dyn Generator>`. The generic scaffolding (dedicated
/// worker thread, idle-timeout eviction, panic containment, `Fingerprint`, oneshot-reply seam) lives
/// in [`crate::cache_thread`]; this module supplies only the key derivation, the loader, and the
/// message strings (sc-11191, F-019).
struct CachedGenerator {
    generator: Box<dyn Generator>,
    /// The execution policy selected on the cold load. Most providers keep this materialization
    /// fact outside their reusable identity; Candle SDXL binds it because Sequential is irreversible.
    loaded_policy: ExecutionPolicy,
    /// Process-global MLX active bytes that predated this cached generator. Request admission must
    /// never mistake these unrelated allocations for already-resident generator weights.
    external_committed_bytes: u64,
    /// Conservative source-weight bytes bound to this exact resident cache entry. Candle File-route
    /// admission may credit only these bytes before replacing the entry; a process-global peak can
    /// describe an older, larger model and over-admit the incoming load. Ordinary entries use zero
    /// until their route supplies an exact cache-bound value. Sequential entries expose zero: their
    /// complete source floor includes staged components that the provider may already have dropped,
    /// so it is not a proved lower bound on the entry's current resident VRAM.
    reclaimable_weight_bytes: u64,
    /// Backend-committed bytes added by this exact cold load. Unlike the historical external
    /// baseline, this is a fixed provider attribution that remains valid when unrelated process
    /// allocations grow or shrink before a later warm request.
    provider_resident_bytes: u64,
}

impl CachedGenerator {
    fn observed_residency_bytes(&self) -> u64 {
        observed_cached_residency_bytes(
            self.provider_resident_bytes,
            self.reclaimable_weight_bytes,
            self.generator.retained_weight_bytes(),
        )
    }
}

#[cfg(any(native_lane, test))]
type GeneratorCache = CacheThread<LoadIdentity, CachedGenerator>;
type GeneratorJob = CacheJob<LoadIdentity, CachedGenerator>;

#[cfg(test)]
const DEFAULT_GENERATOR_CACHE_IDLE_SECONDS: u64 = cache_thread::DEFAULT_CACHE_IDLE_SECONDS;

/// The generator cache does NOT free the backend cache before a cold load (unlike the refine cache,
/// which sets this `true` to bound peak memory to one ~16 GB model). A cold miss here clears the
/// resident generator and loads, sizing the load via the fit-gate/residency policy in the loader
/// closure rather than a pre-load backend trim. This divergence is deliberate and documented — see
/// the [`crate::cache_thread`] module docs; do not silently unify it away.
const GENERATOR_EVICT_BEFORE_LOAD: bool = false;

#[cfg(all(target_os = "macos", not(test)))]
fn capture_backend_committed_bytes() -> WorkerResult<u64> {
    if crate::owner_device_cleanup_allowed() {
        crate::inference_runtime::mlx::clear_cache();
    }
    Ok(crate::inference_runtime::mlx::active_memory_bytes())
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle", not(test)))]
fn capture_backend_committed_bytes() -> WorkerResult<u64> {
    candle_memory_snapshot().map(|(free, total)| total.saturating_sub(free))
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle", not(test)))]
fn candle_memory_snapshot() -> WorkerResult<(u64, u64)> {
    crate::admission::budget::probe_cuda_driver_mem_get_info().map_err(|error| {
        crate::WorkerError::Engine(format!(
            "CUDA VRAM snapshot around generator load failed: {error}"
        ))
    })
}

// Unit seams inject backend-neutral generators and deliberately create no Metal/CUDA context. Keep
// their cache-accounting handshake deterministic; production binaries still execute the physical
// probes above, including the real CUDA acceptance workflow.
#[cfg(test)]
fn capture_backend_committed_bytes() -> WorkerResult<u64> {
    Ok(0)
}

#[cfg(not(any(test, native_lane)))]
fn capture_backend_committed_bytes() -> WorkerResult<u64> {
    Ok(0)
}

fn adapter_reconfiguration_budget(engine_id: &str) -> WorkerResult<gen_core::MemoryBudget> {
    crate::admission::budget::probe_adapter_reconfiguration_budget(engine_id)
}

static GENERATOR_WORKER: OnceLock<mpsc::Sender<GeneratorJob>> = OnceLock::new();

/// A CUDA primary-context lease held for the span of one cold load.
///
/// `mem_get_info` is a bare `cuMemGetInfo_v2`: it reports the CURRENT context's device and fails
/// with `CUDA_ERROR_INVALID_CONTEXT` when the calling thread has no context bound. The generator
/// cache runs on a dedicated OS thread that binds one only as a side effect of building the candle
/// device — which happens INSIDE the load, after the pre-load snapshot. So the snapshot has to
/// establish the context itself, and must hold the lease across the load: the primary context is
/// refcounted, and dropping the last reference destroys it out from under the thread that still has
/// it current (a later `mem_get_info` then fails with `CUDA_ERROR_CONTEXT_IS_DESTROYED`).
///
/// Holding it only for the load keeps eviction reclaim intact. If graph caches retain other context
/// references, the shared post-eviction cleanup synchronizes frees and trims unused pool pages.
///
/// Device 0 is this worker's GPU: the `auto` supervisor spawns each per-GPU child with
/// `CUDA_VISIBLE_DEVICES=<its gpu id>`, which is the same assumption
/// `runtime_cuda::media::default_device()` makes when the load builds its device.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle", not(test)))]
type BackendLoadContext = crate::inference_runtime::cuda::CudaPrimaryContextLease;

#[cfg(all(not(target_os = "macos"), feature = "backend-candle", not(test)))]
fn bind_backend_load_context() -> WorkerResult<BackendLoadContext> {
    crate::inference_runtime::cuda::bind_cuda_primary_context()
}

// The MLX, non-candle, and unit-seam builds take no lease: Metal needs no per-thread context and
// the seams create no device at all. Still a guard value rather than `()`, so the call sites read
// the same on every platform.
#[cfg(any(target_os = "macos", not(feature = "backend-candle"), test))]
struct BackendLoadContext;

#[cfg(any(target_os = "macos", not(feature = "backend-candle"), test))]
fn bind_backend_load_context() -> WorkerResult<BackendLoadContext> {
    Ok(BackendLoadContext)
}

const fn provider_resident_delta(
    pre_load_committed_bytes: u64,
    post_load_committed_bytes: u64,
) -> u64 {
    post_load_committed_bytes.saturating_sub(pre_load_committed_bytes)
}

/// Conservative observed resident bytes for a generator owned by `generator_cache` (`LANE-3`):
/// takes the maximum of the measured cold-load device delta, any route-bound reclaimable weight
/// floor, and the provider's own retained-weight census.
fn observed_cached_residency_bytes(
    provider_resident_bytes: u64,
    reclaimable_weight_bytes: u64,
    retained_weight_bytes: Option<u64>,
) -> u64 {
    provider_resident_bytes
        .max(reclaimable_weight_bytes)
        .max(retained_weight_bytes.unwrap_or(0))
}

/// Constructed only after imported plan authority and the actual prepared source seals agree.
#[derive(Clone, Debug)]
pub(crate) struct PreparedH3CacheContext {
    pub(crate) identity: String,
    pub(crate) receipt: sceneworks_core::minimax_h3_load::PreparedH3Load,
}

/// Load sources for the original request-aware cache callback. Ordinary callers retain their
/// LoadSpec API; imported H3 additionally carries its content-bound prepared closure.
pub(crate) struct GeneratorRequestLoad {
    spec: LoadSpec,
    prepared_h3: Option<PreparedH3CacheContext>,
    #[cfg(target_os = "macos")]
    pub(crate) scail2_fit: Option<std::sync::Arc<crate::video_admission::Scail2PluralFit>>,
    #[cfg(target_os = "macos")]
    pub(crate) minimum: Option<crate::admission::ComputedMinimum>,
}

impl GeneratorRequestLoad {
    #[cfg(target_os = "macos")]
    pub(crate) fn with_minimum(
        mut self,
        minimum: Option<crate::admission::ComputedMinimum>,
    ) -> Self {
        self.minimum = minimum;
        self
    }
}

impl From<LoadSpec> for GeneratorRequestLoad {
    fn from(spec: LoadSpec) -> Self {
        (spec, None).into()
    }
}

impl From<(LoadSpec, Option<PreparedH3CacheContext>)> for GeneratorRequestLoad {
    fn from((spec, prepared_h3): (LoadSpec, Option<PreparedH3CacheContext>)) -> Self {
        Self {
            spec,
            prepared_h3,
            #[cfg(target_os = "macos")]
            scail2_fit: None,
            #[cfg(target_os = "macos")]
            minimum: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LoadIdentity {
    engine_id: String,
    /// Exact catalog route and its packaged semantic decode policy are load identity: a warm shared
    /// engine must not retain a sibling checkpoint's authority or an older policy table.
    resolved_route: Option<String>,
    decode_geometry_policies: Vec<MemoryDecodeGeometryPolicy>,
    decode_geometry_policy_authoritative: bool,
    decode_quality_runtime_identity: Option<gen_core::MemoryDecodeQualityRuntimeIdentity>,
    weights: CacheWeightsSource,
    quantize: Option<Quant>,
    precision: Precision,
    control: Option<CacheWeightsSource>,
    extra_controls: Vec<CacheWeightsSource>,
    ip_adapter: Option<CacheWeightsSource>,
    adapters: Vec<CacheAdapterSpec>,
    ltx23_ic_lora_digests: BTreeMap<PathBuf, [u8; 32]>,
    // Per-generation PiD decoder aux-weights (epic 7840, sc-7849): `(checkpoint, gemma)` when the
    // generator was loaded with `LoadSpec::with_pid`, else `None`. Keyed so a PiD-equipped load is a
    // distinct cache entry from the plain VAE load — toggling `usePid` reloads rather than reusing a
    // generator with the wrong decoder.
    pid: Option<(CacheWeightsSource, CacheWeightsSource)>,
    identity: Option<CacheIdentityWeights>,
    text_encoder: Option<CacheWeightsSource>,
    /// `LoadSpec::components` is a `BTreeMap`, so iteration preserves the stable component-id order.
    components: Vec<(String, CacheWeightsSource)>,
    /// The complete prepared receipt participates in warm identity even when a contract-owned
    /// companion (for example a File encoder's sibling config or selected tokenizer) is not nested
    /// beneath any `WeightsSource` slot.
    prepared_files: Vec<PinnedWeightsFile>,
    /// Plan-bound imported H3 closure, including native sibling files outside configured Dir slots.
    imported_h3: Option<(String, Vec<PinnedWeightsFile>)>,
    /// sc-24806: an MLX load released from its declared Sequential policy to eager Resident
    /// (`Eligible` + `Resident`) has no staging seam, so it must never warm-serve a request that
    /// still needs the declared Sequential load (or the reverse); the two reload instead.
    released_resident: bool,
    /// Candle SDXL retains its cold-load Sequential policy as a staging floor. A later Resident
    /// request cannot undo it, so switching residency must reload to execute the admitted shape.
    sdxl_cuda_offload_policy: Option<OffloadPolicy>,
    /// StarVector (`SW-7428` / `OPT-1`) applies `spec.offload_policy` (`Resident` vs `Sequential`)
    /// at decoder load time without warm policy rematerialization, so switching residency must
    /// reload rather than collide on the warm cache entry.
    starvector_offload_policy: Option<OffloadPolicy>,
}

/// Request-scoped residency and materialization intent, split from [`LoadIdentity`] so changing a
/// policy ordinarily does not force the same weights/composition to reload. Candle SDXL's retained
/// Sequential loader policy is an exception: its admitted Resident shape requires a fresh loader.
///
/// sc-18317 made the warm-hit case a decision rather than a substitution: see
/// [`propose_warm_policy`] and [`crate::execution_planner`]. A cached generator now runs under the
/// requested policy when that request is strictly tighter at peak than the loaded shape, its source
/// can re-open components, the loaded instance's contract implements staging, AND the request-scoped
/// ladder actually has a staged candidate to move to; otherwise it runs under the loaded policy. The
/// settled outcome is reported on `generator_cache_warm_policy_decision`. Either way no new generator
/// is constructed — the switch is component re-materialization inside `gen_core::residency`, not a
/// cache miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExecutionPolicy {
    pub(crate) offload_policy: OffloadPolicy,
    pub(crate) load_shape: LoadShape,
    pub(crate) load_shape_declaration_result: LoadShapeDeclarationResult,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CacheWeightsSource {
    Dir(PathBuf, Fingerprint, Vec<PinnedWeightsFile>),
    File(PathBuf, Box<CacheFileIdentity>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CacheFileIdentity {
    /// The exact caller-prepared identity handed through to inference, retained opaquely so every
    /// entry/target/path-component field participates in cache equality.
    Prepared(PinnedWeightsFile),
    /// Compatibility mode for older unprepared callers. Re-pin or nonce only exists on this arm.
    Fallback(CacheFileFingerprint),
}

/// Mutation-sensitive identity for an imported single-file source or adapter.
///
/// The legacy [`Fingerprint`] follows symlinks and records only target length + mtime, so retargeting
/// an extension-bearing snapshot link to a different same-sized blob with the same timestamp could
/// otherwise collide with a resident generator. Keep both the lexical entry and resolved target
/// identity, matching the pin that streamed providers enforce on every reopen. If pinning fails, use
/// a fresh nonce so an unstatable source can never hit an older cache entry.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CacheFileFingerprint {
    Pinned {
        entry: FileStatFingerprint,
        target: FileStatFingerprint,
    },
    Unavailable(u64),
}

static UNAVAILABLE_FILE_FINGERPRINT_NONCE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

impl CacheFileFingerprint {
    fn of(path: &Path) -> Self {
        match PinnedWeightsFile::pin(path) {
            Ok(pinned) => Self::Pinned {
                entry: pinned.entry_fingerprint().clone(),
                target: pinned.target_fingerprint().clone(),
            },
            Err(_) => Self::Unavailable(
                UNAVAILABLE_FILE_FINGERPRINT_NONCE
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            ),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CacheAdapterSpec {
    path: PathBuf,
    fingerprint: CacheFileIdentity,
    scale_bits: u32,
    kind: AdapterKind,
    pass_scale_bits: Option<Vec<u32>>,
    moe_expert: Option<MoeExpert>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CacheIdentityWeights {
    encoder: Option<CacheWeightsSource>,
    eva: Option<CacheWeightsSource>,
    face_dir: Option<CacheWeightsSource>,
}

impl LoadIdentity {
    /// Names of the identity fields that differ from `other`, in declaration order. Explains a cache
    /// miss (sc-27985): a reload that silently discards a resident model is otherwise
    /// indistinguishable from a cache defect.
    pub(crate) fn changed_fields(&self, other: &Self) -> Vec<&'static str> {
        // Exhaustive destructure: a new identity field fails to compile until it is reported here.
        let Self {
            engine_id,
            resolved_route,
            decode_geometry_policies,
            decode_geometry_policy_authoritative,
            decode_quality_runtime_identity,
            weights,
            quantize,
            precision,
            control,
            extra_controls,
            ip_adapter,
            adapters,
            ltx23_ic_lora_digests,
            pid,
            identity,
            text_encoder,
            components,
            prepared_files,
            imported_h3,
            released_resident,
            sdxl_cuda_offload_policy,
            starvector_offload_policy,
        } = self;
        let mut changed = Vec::new();
        macro_rules! field {
            ($name:ident) => {
                if *$name != other.$name {
                    changed.push(stringify!($name));
                }
            };
        }
        field!(engine_id);
        field!(resolved_route);
        field!(decode_geometry_policies);
        field!(decode_geometry_policy_authoritative);
        field!(decode_quality_runtime_identity);
        field!(weights);
        field!(quantize);
        field!(precision);
        field!(control);
        field!(extra_controls);
        field!(ip_adapter);
        field!(adapters);
        field!(ltx23_ic_lora_digests);
        field!(pid);
        field!(identity);
        field!(text_encoder);
        field!(components);
        field!(prepared_files);
        field!(imported_h3);
        field!(released_resident);
        field!(sdxl_cuda_offload_policy);
        field!(starvector_offload_policy);
        changed
    }

    /// Adapter composition can change without changing immutable model ownership. Keep every
    /// base source identity intact; only adapter-only prepared receipts may be disregarded.
    fn same_base_as(&self, other: &Self) -> bool {
        let base = |identity: &Self| {
            let mut result = identity.clone();
            result.prepared_files.retain(|pin| {
                !identity
                    .adapters
                    .iter()
                    .any(|adapter| adapter.path == pin.loader_path())
            });
            result.adapters.clear();
            result.ltx23_ic_lora_digests.clear();
            result
        };
        base(self) == base(other)
    }

    /// The named components (`LoadSpec::components` ids, e.g. Iris's `text_encoder`) this identity
    /// was loaded with. Test/introspection helper.
    #[cfg(test)]
    pub(crate) fn component_ids(&self) -> Vec<String> {
        self.components.iter().map(|(id, _)| id.clone()).collect()
    }

    #[cfg(test)]
    pub(crate) fn from_load_spec(engine_id: &str, spec: &LoadSpec) -> Self {
        Self::try_from_load_spec(engine_id, spec)
            .expect("unprepared LoadSpec cache identity remains infallible")
    }

    fn try_from_load_spec_with_h3(
        engine_id: &str,
        spec: &LoadSpec,
        context: Option<&PreparedH3CacheContext>,
    ) -> WorkerResult<Self> {
        let mut key = Self::try_from_load_spec(engine_id, spec).map_err(|error| {
            crate::classify_engine_error("Generator cache source validation failed", error)
        })?;
        if let Some(context) = context {
            context
                .receipt
                .validate(spec)
                .map_err(crate::WorkerError::InvalidPayload)?;
            key.imported_h3 = Some((context.identity.clone(), context.receipt.files().to_vec()));
        }
        Ok(key)
    }

    pub(crate) fn try_from_load_spec(engine_id: &str, spec: &LoadSpec) -> gen_core::Result<Self> {
        Self::try_from_load_spec_for_backend(
            engine_id,
            spec,
            cfg!(all(not(target_os = "macos"), feature = "backend-candle")),
        )
    }

    fn try_from_load_spec_for_backend(
        engine_id: &str,
        spec: &LoadSpec,
        candle: bool,
    ) -> gen_core::Result<Self> {
        spec.validate_load_shape_declaration()?;
        spec.validate_prepared_file_pins()?;
        Ok(Self {
            engine_id: engine_id.to_owned(),
            resolved_route: spec.resolved_route.clone(),
            decode_geometry_policies: spec.decode_geometry_policies.clone(),
            decode_geometry_policy_authoritative: spec.decode_geometry_policy_authoritative,
            decode_quality_runtime_identity: spec.decode_quality_runtime_identity.clone(),
            weights: CacheWeightsSource::from_spec(spec, &spec.weights)?,
            quantize: spec.quantize,
            precision: spec.precision,
            control: spec
                .control
                .as_ref()
                .map(|source| CacheWeightsSource::from_spec(spec, source))
                .transpose()?,
            extra_controls: spec
                .extra_controls
                .iter()
                .map(|source| CacheWeightsSource::from_spec(spec, source))
                .collect::<gen_core::Result<_>>()?,
            ip_adapter: spec
                .ip_adapter
                .as_ref()
                .map(|source| CacheWeightsSource::from_spec(spec, source))
                .transpose()?,
            adapters: spec
                .adapters
                .iter()
                .map(|adapter| CacheAdapterSpec::from_spec(spec, adapter))
                .collect::<gen_core::Result<_>>()?,
            ltx23_ic_lora_digests: spec.ltx23_ic_lora_digests().clone(),
            pid: spec
                .pid
                .as_ref()
                .map(|pid| {
                    Ok::<_, gen_core::Error>((
                        CacheWeightsSource::from_spec(spec, &pid.checkpoint)?,
                        CacheWeightsSource::from_spec(spec, &pid.gemma)?,
                    ))
                })
                .transpose()?,
            identity: spec
                .identity
                .as_ref()
                .map(|identity| {
                    Ok::<_, gen_core::Error>(CacheIdentityWeights {
                        encoder: identity
                            .encoder
                            .as_ref()
                            .map(|source| CacheWeightsSource::from_spec(spec, source))
                            .transpose()?,
                        eva: identity
                            .eva
                            .as_ref()
                            .map(|source| CacheWeightsSource::from_spec(spec, source))
                            .transpose()?,
                        face_dir: identity
                            .face_dir
                            .as_ref()
                            .map(|source| CacheWeightsSource::from_spec(spec, source))
                            .transpose()?,
                    })
                })
                .transpose()?,
            text_encoder: spec
                .text_encoder
                .as_ref()
                .map(|source| CacheWeightsSource::from_spec(spec, source))
                .transpose()?,
            components: spec
                .components
                .iter()
                .map(|(id, source)| Ok((id.clone(), CacheWeightsSource::from_spec(spec, source)?)))
                .collect::<gen_core::Result<_>>()?,
            prepared_files: spec
                .prepared_file_pins()
                .iter()
                .map(|(_, pin)| pin.clone())
                .collect(),
            imported_h3: None,
            released_resident: cfg!(target_os = "macos")
                && spec.load_shape_declaration_result == LoadShapeDeclarationResult::Eligible
                && spec.offload_policy == OffloadPolicy::Resident,
            sdxl_cuda_offload_policy: (candle && engine_id == "sdxl")
                .then_some(spec.offload_policy),
            starvector_offload_policy: matches!(engine_id, "starvector_1b" | "starvector_8b")
                .then_some(spec.offload_policy),
        })
    }
}

impl ExecutionPolicy {
    pub(crate) fn from_load_spec(spec: &LoadSpec) -> Self {
        Self {
            offload_policy: spec.offload_policy,
            load_shape: spec.load_shape,
            load_shape_declaration_result: spec.load_shape_declaration_result,
        }
    }
}

/// Decide a warm hit's execution-policy switch and hand the decision on as a proposal (sc-18317).
///
/// A cold access has no decision to make: the loader just ran under exactly the policy
/// [`crate::mlx_fit_gate::apply_residency_policy`] selected, so the loaded policy IS the effective
/// one. Only a warm hit can be asked to run under a policy other than the one its resident weights
/// were materialized under, and [`crate::execution_planner::decide_warm_policy`] owns that call.
///
/// **This function does not log.** A granted switch is only half a fact here: whether honoring it
/// changes anything depends on the request-scoped memory ladder, which chooses staging from its
/// candidate set. So the decision travels as a
/// [`crate::execution_planner::WarmPolicyProposal`] that the consumer must settle — the MLX planner
/// settles it from the selection it actually produced, and a route with no request-scoped memory seam
/// declines it. That is why `rematerialized` cannot be emitted for a request that runs resident.
///
/// Both fail-closed signals are read here, and both come from the RESIDENT entry rather than from the
/// engine id: the source's re-openability from the spec, and staged-residency support from the loaded
/// generator's own `MemoryProviderContract` (a per-instance fact — the same engine loaded under
/// `Resident` may have been built with no reload loaders at all).
fn propose_warm_policy(
    engine_id: &'static str,
    access: CacheAccess,
    cached: &CachedGenerator,
    spec: &LoadSpec,
    requested_policy: ExecutionPolicy,
) -> crate::execution_planner::WarmPolicyProposal {
    use crate::execution_planner::{
        decide_warm_policy, SourceReopenability, StagingAttestation, WarmPolicyDecision,
        WarmPolicyProposal,
    };
    let loaded_policy = cached.loaded_policy;
    let reopenability = SourceReopenability::of_spec(spec);
    let attestation = StagingAttestation::of_generator(cached.generator.as_ref());
    let decision = if access == CacheAccess::Warm {
        decide_warm_policy(loaded_policy, requested_policy, reopenability, attestation)
    } else {
        WarmPolicyDecision::Unchanged
    };
    WarmPolicyProposal::new(
        engine_id,
        decision,
        loaded_policy,
        requested_policy,
        reopenability,
        attestation,
    )
}

impl CacheWeightsSource {
    fn from_spec(spec: &LoadSpec, source: &WeightsSource) -> gen_core::Result<Self> {
        Ok(match source {
            WeightsSource::Dir(path) => {
                let absolute = std::path::absolute(path)?;
                let prepared_members = spec
                    .prepared_file_pins()
                    .iter()
                    .filter(|(member, _)| member.starts_with(&absolute))
                    .map(|(_, pin)| pin.clone())
                    .collect();
                Self::Dir(path.clone(), Fingerprint::of(path), prepared_members)
            }
            WeightsSource::File(path) => Self::File(
                path.clone(),
                Box::new(match spec.prepared_file_pin_for(path)? {
                    Some(pin) => CacheFileIdentity::Prepared(pin.clone()),
                    None => CacheFileIdentity::Fallback(CacheFileFingerprint::of(path)),
                }),
            ),
        })
    }
}

impl CacheAdapterSpec {
    fn from_spec(load_spec: &LoadSpec, adapter: &AdapterSpec) -> gen_core::Result<Self> {
        Ok(Self {
            path: adapter.path.clone(),
            fingerprint: match load_spec.prepared_file_pin_for(&adapter.path)? {
                Some(pin) => CacheFileIdentity::Prepared(pin.clone()),
                None => CacheFileIdentity::Fallback(CacheFileFingerprint::of(&adapter.path)),
            },
            scale_bits: adapter.scale.to_bits(),
            kind: adapter.kind,
            pass_scale_bits: adapter
                .pass_scales
                .as_ref()
                .map(|scales| scales.iter().map(|scale| scale.to_bits()).collect()),
            moe_expert: adapter.moe_expert,
        })
    }
}

/// Selects the existing serialized cache worker; isolated tests use the same worker loop.
#[derive(Clone)]
pub(crate) struct GeneratorCacheHandle {
    worker: mpsc::Sender<GeneratorJob>,
    evict_transform: bool,
}
impl GeneratorCacheHandle {
    pub(crate) fn global() -> Self {
        Self {
            worker: generator_worker().clone(),
            evict_transform: true,
        }
    }

    #[cfg(test)]
    pub(crate) fn isolated() -> (Self, thread::JoinHandle<()>) {
        let (worker, rx) = mpsc::channel();
        let join = thread::spawn(move || {
            run_generator_cache_worker_with_residency(rx, None, None, Default::default())
        });
        (
            Self {
                worker,
                evict_transform: false,
            },
            join,
        )
    }

    #[cfg(test)]
    pub(crate) fn evict(&self) -> impl std::future::Future<Output = WorkerResult<bool>> + '_ {
        evict_cached_generator_on(&self.worker)
    }
}

type ResidentGeneratorKey = std::sync::Arc<std::sync::RwLock<Option<String>>>;

fn resident_generator_key() -> &'static ResidentGeneratorKey {
    static KEY: OnceLock<ResidentGeneratorKey> = OnceLock::new();
    KEY.get_or_init(Default::default)
}

/// The resident generator's scheduling key, published only by the cache owner and readable without
/// waiting for a render, so a heartbeat never queues behind one.
pub(crate) fn loaded_model() -> Option<String> {
    resident_generator_key()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

fn generator_worker() -> &'static mpsc::Sender<GeneratorJob> {
    GENERATOR_WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let idle_timeout = cache_thread::idle_timeout_from_env();
        thread::Builder::new()
            .name("sceneworks-mlx-generator-cache".to_owned())
            .spawn(move || {
                run_generator_cache_worker_with_residency(
                    rx,
                    idle_timeout,
                    Some(cache_thread::ResidencyObserver::new(
                        CachedGenerator::observed_residency_bytes,
                        crate::admission::budget::record_cached_generator_residency_bytes,
                    )),
                    resident_generator_key().clone(),
                );
            })
            .expect("start MLX generator cache worker");
        tx
    })
}

/// Thin wrapper over the generic [`cache_thread::run_cache_worker`]: no evict-before-load
/// ([`GENERATOR_EVICT_BEFORE_LOAD`]) and the generator-specific idle-eviction log.
/// Used by isolated tests that should not mutate the process-wide cached-residency global.
#[cfg(test)]
fn run_generator_cache_worker(rx: mpsc::Receiver<GeneratorJob>, idle_timeout: Option<Duration>) {
    run_generator_cache_worker_with_residency(rx, idle_timeout, None, Default::default());
}

fn run_generator_cache_worker_with_residency(
    rx: mpsc::Receiver<GeneratorJob>,
    idle_timeout: Option<Duration>,
    residency_observer: Option<cache_thread::ResidencyObserver<CachedGenerator>>,
    resident_key: ResidentGeneratorKey,
) {
    crate::generator_panic::on_generator_owner(|| {
        let cache =
            CacheThread::with_residency_observer(GENERATOR_EVICT_BEFORE_LOAD, residency_observer)
                .with_fatal_panics(cfg!(target_os = "macos"))
                .with_key_observer(move |key: Option<&LoadIdentity>| {
                    // A job without a key (an upscale, say) clears the previous one: the generator
                    // it loaded replaced the one that key named.
                    *resident_key
                        .write()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        key.and_then(|_| crate::load_progress::generator_affinity_key());
                });
        cache_thread::run_cache_worker_with_cache(
            rx,
            idle_timeout,
            cache,
            |key: &LoadIdentity, idle_seconds| {
                // Documented event (docs/observability.md): expected idle-timeout eviction, so info
                // level with the engine + idle window.
                tracing::info!(
                    event = "generator_cache_idle_evicted",
                    engine = %key.engine_id,
                    idleSeconds = idle_seconds,
                );
            },
        )
    });
}

/// Documented event (docs/observability.md): why a request cold-loads instead of reusing the
/// resident generator — an empty cache, or the identity fields that differ from the resident key.
fn log_generator_cache_miss(resident: Option<&LoadIdentity>, incoming: &LoadIdentity) {
    match resident {
        None => tracing::info!(
            event = "generator_cache_miss",
            engine = %incoming.engine_id,
            reason = "empty",
        ),
        Some(resident) => tracing::info!(
            event = "generator_cache_miss",
            engine = %incoming.engine_id,
            reason = "identity_changed",
            residentEngine = %resident.engine_id,
            changed = %resident.changed_fields(incoming).join(","),
        ),
    }
}

#[cfg(test)]
fn generator_cache_idle_timeout(raw: Option<&str>) -> Option<Duration> {
    cache_thread::idle_timeout_from_secs(raw, DEFAULT_GENERATOR_CACHE_IDLE_SECONDS)
}

/// Apply the GPU memory ceiling to the MLX runtime (epic 7819, sc-7820).
///
/// `bytes == 0` means the user configured no ceiling; a **derived default** is applied instead — see
/// [`resolve_gpu_memory_limit`] (GitHub #1932). When non-zero we set two MLX knobs:
/// - `set_memory_limit` — soft backpressure: when active memory exceeds the limit MLX blocks and
///   waits for in-flight GPU work to drain rather than hard-failing. It is a target, not a hard
///   sandbox; a single oversized allocation can still exceed it (and on a too-low cap a model whose
///   working set genuinely needs more will thrash/swap or hit a Metal OOM — already contained by the
///   `catch_unwind` guard above).
/// - `set_wired_limit` — caps pinned (non-pageable) residency so the OS can reclaim the rest of
///   unified memory for other apps. macOS 15+. **Clamped to the device wired ceiling** — MLX throws
///   if asked for more than the device `recommendedMaxWorkingSetSize`, and its default error handler
///   answers that throw with `exit(-1)`, killing the worker at startup (sc-12178, GitHub #1544: an
///   8 GB Mac's ceiling is ~5.3 GB, so a 6–7 GB user cap crashed the worker). See
///   [`clamp_wired_limit`].
///
/// On the derived default path (`bytes == 0`), we also apply a bounded `set_cache_limit`
/// (SW-7426 / E12) so MLX returns multi-GiB freed buffers promptly to macOS while retaining a
/// hot step-to-step working cache (unlike `set_cache_limit(0)`, which causes reallocation storms).
/// A user-configured Settings ceiling overrides both the memory limit and the cache limit, and
/// `set_wired_limit` stays untouched on the derived path (#1947).
///
/// The MLX limit is **process-global**, so calling this once at worker startup (before any model
/// load) covers generations, upscales, AND LoRA training — even though training takes a separate
/// path from the generator cache.
/// The GPU memory ceiling (bytes) currently *requested* of this process's MLX runtime, so the live
/// sync (sc-7824) only re-applies on an actual change. `u64::MAX` is the "nothing applied yet"
/// sentinel — distinct from `0` ("no user ceiling"), so the first real value (including a deliberate
/// `0` that drops back to the derived default) always takes effect.
///
/// This holds the REQUESTED value, not the resolved one, precisely so the dedupe stays stable: a
/// user with no ceiling writes `0` to the handoff file forever, and comparing that against a
/// *resolved* default would re-apply on every poll. The resolved figure lives in
/// [`EFFECTIVE_GPU_MEMORY_LIMIT`].
#[cfg(all(target_os = "macos", not(test)))]
static APPLIED_GPU_MEMORY_LIMIT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

/// The ceiling (bytes) actually handed to `set_memory_limit`, for the Settings telemetry readout.
/// `0` = nothing applied (no user ceiling AND no memory probe signal, so MLX keeps its own default).
#[cfg(all(target_os = "macos", not(test)))]
static EFFECTIVE_GPU_MEMORY_LIMIT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// The cache limit (bytes) actually handed to `set_cache_limit` (`0` = nothing applied).
#[cfg(all(target_os = "macos", not(test)))]
static EFFECTIVE_GPU_CACHE_LIMIT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Clamp a requested wired-residency cap (bytes) to the device's wired ceiling (sc-12178).
///
/// MLX's `set_wired_limit` THROWS when asked for more than the device `recommendedMaxWorkingSetSize`,
/// and MLX's *default* error handler answers that throw with `exit(-1)` — an uncatchable libc exit
/// (not a Rust panic the worker's `catch_unwind` guard could contain) that hard-kills the worker at
/// startup, before it ever claims a job. That is the GitHub #1544 crash: on an 8 GB Mac the ceiling
/// is ~5.3 GB, so a 6–7 GB user cap (the natural "leave RAM for the OS" choice) killed the worker.
///
/// A cap at or below the ceiling never throws — and a cap ABOVE it is meaningless anyway, since the
/// device already bounds wired residency there. `device_ceiling == 0` (ceiling unknown) yields `0`,
/// which MLX reads as "no wired cap" (its default): the safe fall-back.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn clamp_wired_limit(requested: usize, device_ceiling: usize) -> usize {
    if device_ceiling == 0 {
        return 0;
    }
    requested.min(device_ceiling)
}

/// Resolve the memory limit (bytes) to hand MLX, given the user's configured ceiling (`0` = none)
/// and the machine's total unified memory. `0` out means "apply nothing, leave MLX on its default".
///
/// ## Why an unset ceiling can NOT stay on the MLX default (GitHub #1932)
/// MLX's default budget is **1.5× the device recommended working set**, and that working set is
/// itself ~2/3 of unified memory on Apple Silicon — see [`device_wired_ceiling_bytes`], which
/// recovers the ceiling by dividing the default limit by 1.5. Composing the two: MLX's default
/// budget is ≈ **100% of physical RAM**. On a large Mac the headroom above a model's real footprint
/// hides that; on an 8 GB Mac it means MLX will keep climbing until the machine has nothing left for
/// macOS itself, and a unified-memory exhaustion with GPU allocations outstanding takes the whole
/// system down (the #1932 report: an 8 GB iMac M3 hard-restarting within ~10 s of pressing Generate,
/// far too fast to be the thermal event it looks like). MLX's limit is soft backpressure — on
/// reaching it MLX frees its cache and waits for in-flight GPU work to drain instead of climbing —
/// so a limit set *below* physical RAM is exactly the mechanism that keeps the pressure recoverable.
///
/// The derived default is `total − legacy_unified_reserve(total)`, reusing the fit gate's typed
/// fallback policy rather than a second, independent number. That agreement
/// is load-bearing in both directions: the fit gate's weights-fit floor (sc-12179, GitHub #1544)
/// admits a model whose weights fit the same legacy ceiling, so a runtime ceiling derived the same
/// way can never refuse to hold a tier the gate just admitted. On an 8 GB Mac that is a 6 GiB
/// ceiling, which still clears the 5.49 GiB z-image-turbo q4 baseline the floor is anchored on.
///
/// A configured ceiling always wins unchanged — this only fills in the unset case. No probe signal
/// ⇒ `0` ⇒ MLX keeps its default, the same fail-open the fit gate takes when it cannot size the
/// machine. `total <= reserve` likewise yields `0`: a machine smaller than the OS reserve has no
/// sensible ceiling to derive, and a nonsense-small limit would thrash rather than protect.
#[cfg(any(target_os = "macos", test))]
const DERIVED_MLX_CACHE_LIMIT_MIN_BYTES: u64 = 256 * 1024 * 1024;
#[cfg(any(target_os = "macos", test))]
const DERIVED_MLX_CACHE_LIMIT_MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Resolved MLX runtime limits (SW-7426 / E12): soft memory limit, freed-buffer cache limit, and
/// whether to apply a clamped wired-residency limit.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedGpuMemoryLimits {
    pub memory_limit_bytes: u64,
    pub cache_limit_bytes: u64,
    pub apply_wired_limit: bool,
}

/// Resolve both the MLX memory limit and freed-buffer cache limit (SW-7426 / E12).
///
/// - When `requested == 0` (derived default): `memory_limit_bytes` is unified memory less the
///   SW-F352 OS reserve (`fit_gate::unified_available_bytes`), `cache_limit_bytes` is bounded to
///   `memory_limit / 8` clamped to `[256 MiB, 2 GiB]` so freed buffers return to macOS without
///   reallocation storms, and `apply_wired_limit` is `false` (#1947).
/// - When `requested > 0` (user Settings ceiling): `requested` overrides both `memory_limit_bytes`
///   and `cache_limit_bytes`, and `apply_wired_limit` is `true` (clamped to device ceiling).
#[cfg(any(target_os = "macos", test))]
pub(crate) fn resolve_gpu_memory_limits(
    requested: u64,
    total_unified_bytes: Option<u64>,
) -> ResolvedGpuMemoryLimits {
    if requested > 0 {
        return ResolvedGpuMemoryLimits {
            memory_limit_bytes: requested,
            cache_limit_bytes: requested,
            apply_wired_limit: true,
        };
    }
    let Some(total) = total_unified_bytes else {
        return ResolvedGpuMemoryLimits {
            memory_limit_bytes: 0,
            cache_limit_bytes: 0,
            apply_wired_limit: false,
        };
    };
    let memory_limit_bytes = crate::fit_gate::unified_available_bytes(total);
    if memory_limit_bytes == 0 {
        return ResolvedGpuMemoryLimits {
            memory_limit_bytes: 0,
            cache_limit_bytes: 0,
            apply_wired_limit: false,
        };
    }
    let cache_limit_bytes = (memory_limit_bytes / 8)
        .clamp(
            DERIVED_MLX_CACHE_LIMIT_MIN_BYTES,
            DERIVED_MLX_CACHE_LIMIT_MAX_BYTES,
        )
        .min(memory_limit_bytes);
    ResolvedGpuMemoryLimits {
        memory_limit_bytes,
        cache_limit_bytes,
        apply_wired_limit: false,
    }
}

#[cfg(test)]
pub(crate) fn resolve_gpu_memory_limit(requested: u64, total_unified_bytes: Option<u64>) -> u64 {
    resolve_gpu_memory_limits(requested, total_unified_bytes).memory_limit_bytes
}

/// The device's wired-residency ceiling in bytes (`recommendedMaxWorkingSetSize`), derived once.
///
/// MLX documents its default memory limit as 1.5× the device recommended working set
/// (`get_memory_limit`), so reading that default and dividing by 1.5 recovers the true hardware
/// ceiling with no new binding or Metal query. The read MUST happen before the first
/// `set_memory_limit` (after which `get_memory_limit` returns our value, not the default); the
/// `OnceLock` both caches the constant hardware property and pins the read to the first application,
/// while the limit is still MLX's untouched default. `/ 3 * 2` (rather than `* 2 / 3`) makes any
/// integer rounding go DOWNward, staying at or below the ceiling — which never throws.
#[cfg(target_os = "macos")]
pub(crate) fn device_wired_ceiling_bytes() -> usize {
    static CEILING: OnceLock<usize> = OnceLock::new();
    *CEILING.get_or_init(|| crate::inference_runtime::mlx::memory_limit_bytes() / 3 * 2)
}

#[cfg(all(target_os = "macos", not(test)))]
fn set_gpu_memory_limit_inner(requested: u64) {
    use std::sync::atomic::Ordering;
    // Capture the device wired ceiling BEFORE mutating the memory limit — the derivation reads MLX's
    // default `get_memory_limit`, which is only the hardware default until the first `set_memory_limit`.
    let wired_ceiling = device_wired_ceiling_bytes();
    let resolved = resolve_gpu_memory_limits(
        requested,
        crate::admission::budget::raw_unified_memory_bytes(),
    );
    APPLIED_GPU_MEMORY_LIMIT.store(requested, Ordering::SeqCst);
    if resolved.memory_limit_bytes == 0 {
        // No user ceiling and no probe signal: leave MLX on its own default budget, byte-identical
        // to the pre-#1932 behavior. Nothing to report to the telemetry readout either.
        EFFECTIVE_GPU_MEMORY_LIMIT.store(0, Ordering::SeqCst);
        EFFECTIVE_GPU_CACHE_LIMIT.store(0, Ordering::SeqCst);
        return;
    }
    let limit = resolved.memory_limit_bytes as usize;
    let cache_limit = resolved.cache_limit_bytes as usize;
    let previous_limit = crate::inference_runtime::mlx::set_memory_limit_bytes(limit);
    let previous_cache_limit = crate::inference_runtime::mlx::set_cache_limit_bytes(cache_limit);
    // The wired cap is only touched for a ceiling the USER configured. `set_wired_limit` raises the
    // amount MLX PINS (macOS cannot reclaim pinned pages), so applying one off the derived default
    // would push the small Mac in #1932 the wrong way — the point there is to let the OS reclaim.
    // Clamped so `set_wired_limit` can never throw and `exit(-1)` the worker (sc-12178, GitHub #1544).
    // `0` in both log fields means "left untouched", which is exactly what MLX reads `0` as too.
    let (wired_limit, previous_wired) = if resolved.apply_wired_limit {
        let wired_limit = clamp_wired_limit(limit, wired_ceiling);
        (
            wired_limit,
            crate::inference_runtime::mlx::set_wired_limit_bytes(wired_limit),
        )
    } else {
        (0, 0)
    };
    EFFECTIVE_GPU_MEMORY_LIMIT.store(resolved.memory_limit_bytes, Ordering::SeqCst);
    EFFECTIVE_GPU_CACHE_LIMIT.store(resolved.cache_limit_bytes, Ordering::SeqCst);
    tracing::info!(
        event = "gpu_memory_limit_applied",
        requestedBytes = requested,
        limitBytes = limit,
        cacheLimitBytes = cache_limit,
        wiredLimitBytes = wired_limit,
        deviceWiredCeilingBytes = wired_ceiling,
        previousLimitBytes = previous_limit,
        previousCacheLimitBytes = previous_cache_limit,
        previousWiredLimitBytes = previous_wired,
        derivedDefault = requested == 0,
        "applied GPU memory ceiling to the MLX runtime"
    );
}

#[cfg(all(target_os = "macos", not(test)))]
pub(crate) fn apply_gpu_memory_limit(bytes: u64) {
    set_gpu_memory_limit_inner(bytes);
}

/// Restores the process-global MLX soft limit after one exact evidence-covered request.
///
/// Jobs are serialized on the generator thread, so this guard cannot race another generation. It
/// intentionally never calls `set_wired_limit`: #1947 established that a derived path must not raise
/// pinned residency.
#[cfg(all(target_os = "macos", not(test)))]
pub(crate) struct RequestGpuMemoryLimitGuard {
    previous: usize,
}

#[cfg(all(target_os = "macos", not(test)))]
impl Drop for RequestGpuMemoryLimitGuard {
    fn drop(&mut self) {
        if crate::owner_device_cleanup_allowed() {
            crate::inference_runtime::mlx::set_memory_limit_bytes(self.previous);
        }
    }
}

#[cfg(all(target_os = "macos", test))]
pub(crate) struct RequestGpuMemoryLimitGuard;

#[cfg(all(target_os = "macos", not(test)))]
pub(crate) fn apply_request_gpu_memory_limit(
    evidence_ceiling_bytes: u64,
) -> Option<RequestGpuMemoryLimitGuard> {
    if evidence_ceiling_bytes == 0 {
        return None;
    }
    let previous = crate::inference_runtime::mlx::memory_limit_bytes();
    let evidence_ceiling = usize::try_from(evidence_ceiling_bytes).unwrap_or(usize::MAX);
    let applied = previous.min(evidence_ceiling);
    crate::inference_runtime::mlx::set_memory_limit_bytes(applied);
    tracing::info!(
        event = "mlx_request_memory_limit_applied",
        evidenceCeilingBytes = evidence_ceiling,
        appliedBytes = applied,
        previousBytes = previous,
        wiredLimitChanged = false,
        "applied request-scoped MLX soft limit from verified memory evidence"
    );
    Some(RequestGpuMemoryLimitGuard { previous })
}

#[cfg(all(target_os = "macos", test))]
pub(crate) fn apply_request_gpu_memory_limit(
    evidence_ceiling_bytes: u64,
) -> Option<RequestGpuMemoryLimitGuard> {
    (evidence_ceiling_bytes > 0).then_some(RequestGpuMemoryLimitGuard)
}

/// Re-read the live GPU-memory-limit handoff file and apply it if it changed since the last applied
/// value (epic 7819, sc-7824). Called from the worker poll loop *between jobs*, so moving the
/// Settings slider takes effect on the next job without a worker restart. An absent file is a
/// no-op (the spawn-time `SCENEWORKS_GPU_MEMORY_LIMIT_BYTES` value stays in force); a written `0`
/// actively drops a previously-applied cap back to the derived default ([`resolve_gpu_memory_limit`]).
/// The dedupe compares REQUESTED values, so a user with no ceiling (a permanent `0` in the file)
/// re-applies once and then stays quiet.
#[cfg(all(target_os = "macos", not(test)))]
pub(crate) fn sync_gpu_memory_limit(config_dir: &Path) {
    use std::sync::atomic::Ordering;
    let path = sceneworks_core::app_paths::gpu_memory_limit_file(config_dir);
    let Some(bytes) = std::fs::read_to_string(&path)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
    else {
        return;
    };
    if APPLIED_GPU_MEMORY_LIMIT.load(Ordering::SeqCst) != bytes {
        set_gpu_memory_limit_inner(bytes);
    }
}

/// Publish a snapshot of the MLX runtime's process-global memory counters to the telemetry file for
/// the desktop Settings readout (epic 7819, sc-7825). `limit_bytes` reports the cap this worker has
/// actually applied (`0` = none), not MLX's internal default budget, so the UI can show "peak vs
/// limit" honestly. Best-effort: a write failure is ignored (the readout just goes stale).
#[cfg(all(target_os = "macos", not(test)))]
pub(crate) fn write_gpu_telemetry(config_dir: &Path) {
    use std::sync::atomic::Ordering;
    // The EFFECTIVE ceiling, so "peak vs limit" reads honestly on a machine running the derived
    // default (GitHub #1932) — that is a cap this worker really applied, not MLX's internal budget.
    // Still `0` when nothing was applied at all.
    let telemetry = sceneworks_core::app_paths::GpuMemoryTelemetry {
        active_bytes: crate::inference_runtime::mlx::active_memory_bytes(),
        peak_bytes: crate::inference_runtime::mlx::peak_memory_bytes(),
        cache_bytes: crate::inference_runtime::mlx::cache_memory_bytes(),
        limit_bytes: EFFECTIVE_GPU_MEMORY_LIMIT.load(Ordering::SeqCst),
    };
    if let Ok(json) = serde_json::to_string(&telemetry) {
        let path = sceneworks_core::app_paths::gpu_telemetry_file(config_dir);
        let _ = std::fs::write(&path, json);
    }
}

/// Spawn a background task that republishes MLX memory telemetry on a short interval (epic 7819,
/// sc-7825). Runs independently of the job poll loop so the readout reflects usage *during* a
/// generation, not only between jobs. The first tick fires immediately. The task lives for the
/// worker's lifetime (aborted when the process exits).
#[cfg(all(target_os = "macos", not(test)))]
pub(crate) fn spawn_gpu_telemetry(config_dir: PathBuf) {
    crate::load_progress::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(2));
        loop {
            ticker.tick().await;
            write_gpu_telemetry(&config_dir);
        }
    });
}

/// The MLX soft memory limit this worker applied (configured or derived default), or `None` when it
/// left MLX on its own default. Every request-scoped guard only ever LOWERS it
/// ([`apply_request_gpu_memory_limit`]), so it upper-bounds the free memory a provider measures at
/// decode time (`limit − active`) -- the budget a budget-planned VAE decode tiles against.
#[cfg(all(target_os = "macos", not(test)))]
pub(crate) fn applied_mlx_memory_limit_bytes() -> Option<u64> {
    match EFFECTIVE_GPU_MEMORY_LIMIT.load(std::sync::atomic::Ordering::SeqCst) {
        0 => None,
        limit => Some(limit),
    }
}

/// Off macOS no MLX limit is ever applied.
#[cfg(all(not(target_os = "macos"), not(test)))]
pub(crate) fn applied_mlx_memory_limit_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
thread_local! {
    static TEST_APPLIED_MLX_MEMORY_LIMIT: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

/// Tests never apply an MLX limit (see [`apply_gpu_memory_limit`]); a test that exercises a
/// consumer of the applied limit sets it for its own thread with
/// [`set_test_applied_mlx_memory_limit`].
#[cfg(test)]
pub(crate) fn applied_mlx_memory_limit_bytes() -> Option<u64> {
    TEST_APPLIED_MLX_MEMORY_LIMIT.with(std::cell::Cell::get)
}

/// Set (or clear) the applied MLX limit [`applied_mlx_memory_limit_bytes`] reports on this test
/// thread.
#[cfg(test)]
pub(crate) fn set_test_applied_mlx_memory_limit(limit: Option<u64>) {
    TEST_APPLIED_MLX_MEMORY_LIMIT.with(|cell| cell.set(limit));
}

#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn apply_gpu_memory_limit(_bytes: u64) {}

#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn sync_gpu_memory_limit(_config_dir: &Path) {}

#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn spawn_gpu_telemetry(_config_dir: PathBuf) {}

/// User-facing message strings for the generator cache seam, preserving the exact wording the worker
/// emitted before the `cache_thread` extraction (sc-11191, F-019).
const GENERATOR_SEAM_MESSAGES: SeamMessages = SeamMessages {
    entry_missing: "Generator cache entry missing after load.",
    panic_reset: "MLX generation panicked and was contained (the engine likely ran out of memory; \
                  the cached generator was reset)",
    worker_stopped: "MLX generator cache worker stopped",
    worker_dropped: "MLX generator cache worker dropped the job result",
};

/// One fallible admission check for a true generator-cache cold miss. It is consumed on the cache
/// worker only after a different resident has been dropped, and is never touched for an exact warm
/// [`LoadIdentity`] hit. That key already includes weight fingerprints, quant/precision,
/// adapters, controls, offload policy, and load shape, so every field that changes resident tensors
/// forces this cold path instead of borrowing another layout's admission.
#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
pub(crate) struct GeneratorColdLoadAdmission {
    gate: Box<dyn FnOnce() -> WorkerResult<()> + Send + 'static>,
}

#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
impl GeneratorColdLoadAdmission {
    pub(crate) fn new(gate: impl FnOnce() -> WorkerResult<()> + Send + 'static) -> Self {
        Self {
            gate: Box::new(gate),
        }
    }

    fn admit(self) -> WorkerResult<()> {
        (self.gate)()
    }
}

#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
struct GeneratorColdLoadTransaction {
    request_cancel: gen_core::CancelFlag,
    admission: GeneratorColdLoadAdmission,
}

#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
impl GeneratorColdLoadTransaction {
    fn new(request_cancel: gen_core::CancelFlag, admission: GeneratorColdLoadAdmission) -> Self {
        Self {
            request_cancel,
            admission,
        }
    }
}

pub(crate) async fn with_cached_generator<R>(
    engine_id: &'static str,
    spec: LoadSpec,
    load_error_context: impl Into<String>,
    run: impl FnOnce(&dyn Generator) -> WorkerResult<R> + Send + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_for_request_using(
        engine_id,
        spec,
        load_error_context,
        crate::inference_runtime::load,
        move |generator,
              _cache_state,
              _loaded_policy,
              warm_policy,
              _external_committed_bytes,
              _provider_resident_bytes| {
            // This seam hands the caller only the generator, so there is no request-scoped memory
            // block through which a policy switch could take effect. Decline truthfully instead of
            // dropping the decision.
            warm_policy
                .decline(crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory);
            run(generator)
        },
    )
    .await
}

/// Run one request against a cached generator while exposing the independent request-policy inputs
/// that do not belong in [`LoadIdentity`].
///
/// The callback receives, in order, the policy the resident generator was loaded under and a
/// [`crate::execution_planner::WarmPolicyProposal`] — the vetted decision about this request's own
/// policy intent, which the callback MUST settle (by threading it into the request-scoped planner) or
/// decline (if the route has no such seam). The proposal is `#[must_use]` for that reason.
///
/// The two slots are not interchangeable: memory admission must keep using the LOADED policy, because
/// it names the shape the resident weights are actually in and therefore the shape the budget was
/// proved against. The proposal's effective policy is an execution intent, never an admission input.
///
/// Production reaches this through [`with_cached_generator_for_request_using`] with the real loader
/// (the image stream's `_using` seam threads its loader down, sc-25679); this production-loader
/// shorthand remains for tests that render real weights through the cache.
#[cfg(test)]
pub(crate) async fn with_cached_generator_for_request<R>(
    engine_id: &'static str,
    spec: LoadSpec,
    load_error_context: impl Into<String>,
    run: impl FnOnce(
            &dyn Generator,
            MemoryCacheState,
            ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
        ) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_for_request_using(
        engine_id,
        spec,
        load_error_context,
        crate::inference_runtime::load,
        run,
    )
    .await
}

/// `with_cached_generator_for_request` with a cache-aware cold-load admission hook.
///
/// The hook runs on the cache thread only when this request is a genuine miss, immediately before a
/// different resident key is dropped. An exact-key warm hit therefore never re-runs a pre-load gate
/// (or evicts the generator it is about to use), while a different-key request can price the resident
/// entry as reclaimable and then reload exactly once. Candle's imported/ComfyUI routes use this to
/// keep their live-VRAM floor on the same lifecycle as the registered generator they now cache.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn with_cached_generator_for_request_after_cold_admission<R>(
    engine_id: &'static str,
    spec: LoadSpec,
    load_error_context: impl Into<String>,
    incoming_reclaimable_weight_bytes: u64,
    cold_admission: impl FnOnce(u64) -> WorkerResult<()> + Send + 'static,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(
            &dyn Generator,
            MemoryCacheState,
            ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
        ) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_for_request_after_cold_admission_using_on(
        generator_worker(),
        crate::transform_cache::evict_resident_transform(),
        engine_id,
        spec,
        load_error_context,
        incoming_reclaimable_weight_bytes,
        cold_admission,
        load_generator,
        run,
    )
    .await
}

/// [`with_cached_generator`] with the loader supplied by the caller — the seam a test injects a
/// backend-neutral stub `Generator` through (sc-3724), so the load→progress→cancel→output contract can
/// be driven with no tensor backend linked.
///
/// `pub(crate)` for sc-12318: `video_jobs`' `generate_video_using` threads its own loader down to here,
/// which is what makes the async per-family generation arms (`generate_mochi`,
/// `generate_candle_video`) reachable from a unit test. Their pre-load decisions — the frame lattice
/// and the Mochi fit gate — are otherwise unpinned, since a test can assert the free functions an arm
/// calls but never that it calls them.
#[cfg(test)]
pub(crate) async fn with_cached_generator_using<R>(
    engine_id: &'static str,
    spec: LoadSpec,
    load_error_context: impl Into<String>,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(&dyn Generator) -> WorkerResult<R> + Send + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_for_request_using(
        engine_id,
        spec,
        load_error_context,
        load_generator,
        move |generator,
              _cache_state,
              _loaded_policy,
              warm_policy,
              _external_committed_bytes,
              _provider_resident_bytes| {
            // This seam hands the caller only the generator, so there is no request-scoped memory
            // block through which a policy switch could take effect. Decline truthfully instead of
            // dropping the decision.
            warm_policy
                .decline(crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory);
            run(generator)
        },
    )
    .await
}

/// Candle SCAIL sibling of [`with_cached_generator_using`]: an exact warm key reuses the resident
/// without admission, while a miss evicts first and runs `cold_admission` immediately before the
/// loader. The lookup/evict/gate/load sequence is one cache-worker job, never an external
/// peek-then-act pair.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn with_cached_generator_using_cold_admission<R>(
    engine_id: &'static str,
    spec: LoadSpec,
    load_error_context: impl Into<String>,
    request_cancel: gen_core::CancelFlag,
    cold_admission: GeneratorColdLoadAdmission,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(&dyn Generator) -> WorkerResult<R> + Send + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_using_cold_admission_on(
        generator_worker().clone(),
        crate::transform_cache::evict_resident_transform(),
        engine_id,
        spec,
        load_error_context,
        GeneratorColdLoadTransaction::new(request_cancel, cold_admission),
        load_generator,
        run,
    )
    .await
}

#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
#[allow(clippy::too_many_arguments)]
async fn with_cached_generator_using_cold_admission_on<R>(
    worker: mpsc::Sender<GeneratorJob>,
    evict_transform: impl std::future::Future<Output = WorkerResult<bool>> + Send,
    engine_id: &'static str,
    spec: LoadSpec,
    load_error_context: impl Into<String>,
    cold_load: GeneratorColdLoadTransaction,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(&dyn Generator) -> WorkerResult<R> + Send + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_for_request_using_cold_admission_on(
        worker,
        evict_transform,
        engine_id,
        spec,
        load_error_context,
        cold_load,
        load_generator,
        move |generator,
              _cache_state,
              _loaded_policy,
              warm_policy,
              _external_committed_bytes,
              _provider_resident_bytes| {
            warm_policy
                .decline(crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory);
            run(generator)
        },
    )
    .await
}

/// Request-policy sibling of [`with_cached_generator_using_cold_admission`]. It preserves the
/// atomic cold-miss admission transaction while exposing the same physical cache/load accounting
/// as [`with_cached_generator_for_request_using`].
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn with_cached_generator_for_request_using_cold_admission<R>(
    engine_id: &'static str,
    spec: LoadSpec,
    load_error_context: impl Into<String>,
    request_cancel: gen_core::CancelFlag,
    cold_admission: GeneratorColdLoadAdmission,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(
            &dyn Generator,
            MemoryCacheState,
            ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
        ) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_for_request_using_cold_admission_on(
        generator_worker().clone(),
        crate::transform_cache::evict_resident_transform(),
        engine_id,
        spec,
        load_error_context,
        GeneratorColdLoadTransaction::new(request_cancel, cold_admission),
        load_generator,
        run,
    )
    .await
}

#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
#[allow(clippy::too_many_arguments)]
async fn with_cached_generator_for_request_using_cold_admission_on<R>(
    worker: mpsc::Sender<GeneratorJob>,
    evict_transform: impl std::future::Future<Output = WorkerResult<bool>> + Send,
    engine_id: &'static str,
    spec: LoadSpec,
    load_error_context: impl Into<String>,
    cold_load: GeneratorColdLoadTransaction,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(
            &dyn Generator,
            MemoryCacheState,
            ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
        ) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    let GeneratorColdLoadTransaction {
        request_cancel,
        admission: cold_admission,
    } = cold_load;
    // SW-6132: see `with_cached_generator_for_request_after_cold_admission_using_on_with_h3_prepared`.
    crate::inference_runtime::admit_lossy_attention(engine_id)
        .map_err(|error| crate::classify_engine_error("Lossy attention opt-in refused", error))?;
    // One resident engine across the generator and transform caches (sc-25683). Injected so a test
    // on a local cache worker never touches the process-global transform cache.
    evict_transform.await?;
    let key = LoadIdentity::try_from_load_spec(engine_id, &spec).map_err(|error| {
        crate::classify_engine_error("Generator cache source validation failed", error)
    })?;
    let requested_policy = ExecutionPolicy::from_load_spec(&spec);
    let run_spec = spec.clone();
    let load_error_context = load_error_context.into();
    let load = move || {
        let spec = crate::mlx_fit_gate::apply_residency_policy(spec, engine_id)?;
        let loaded_policy = ExecutionPolicy::from_load_spec(&spec);
        // Held across the load so the two snapshots share one live primary context (see
        // `bind_backend_load_context`).
        let _backend_context = bind_backend_load_context()?;
        let external_committed_bytes = capture_backend_committed_bytes()?;
        let generator = load_generator(engine_id, &spec)
            .map_err(|error| crate::classify_engine_error(&load_error_context, error))?;
        let post_load_committed_bytes = capture_backend_committed_bytes()?;
        Ok(CachedGenerator {
            generator,
            loaded_policy,
            external_committed_bytes,
            // This cold-evict route supplies no exact cache-bound source figure, so it claims no
            // reclaimable credit rather than borrowing a process-global peak.
            reclaimable_weight_bytes: 0,
            provider_resident_bytes: provider_resident_delta(
                external_committed_bytes,
                post_load_committed_bytes,
            ),
        })
    };
    cache_thread::run_cached_with_access_after_cold_evict(
        worker,
        key,
        move || {
            if request_cancel.is_cancelled() {
                Err(crate::WorkerError::Canceled(
                    "Video generation canceled by user.".to_owned(),
                ))
            } else {
                Ok(())
            }
        },
        move || cold_admission.admit(),
        load,
        move |cached, access| {
            let cache_state = match access {
                CacheAccess::Cold => MemoryCacheState::Cold,
                CacheAccess::Warm => MemoryCacheState::Warm,
            };
            let warm_policy =
                propose_warm_policy(engine_id, access, cached, &run_spec, requested_policy);
            run(
                cached.generator.as_ref(),
                cache_state,
                cached.loaded_policy,
                warm_policy,
                cached.external_committed_bytes,
                cached.provider_resident_bytes,
            )
        },
        GENERATOR_SEAM_MESSAGES,
    )
    .await
}

pub(crate) async fn with_cached_generator_for_request_using<R>(
    engine_id: &'static str,
    load: impl Into<GeneratorRequestLoad> + Send,
    load_error_context: impl Into<String>,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(
            &dyn Generator,
            MemoryCacheState,
            ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
        ) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_for_request_using_cache(
        GeneratorCacheHandle::global(),
        engine_id,
        load,
        load_error_context,
        load_generator,
        run,
    )
    .await
}

pub(crate) async fn with_cached_generator_for_request_using_cache<R>(
    cache: GeneratorCacheHandle,
    engine_id: &'static str,
    load: impl Into<GeneratorRequestLoad> + Send,
    load_error_context: impl Into<String>,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(
            &dyn Generator,
            MemoryCacheState,
            ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
        ) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_for_request_using_cache_prepared(
        cache,
        engine_id,
        load,
        load_error_context,
        || Ok(()),
        load_generator,
        move |generator, state, policy, warm, external, resident, ()| {
            run(generator, state, policy, warm, external, resident)
        },
    )
    .await
}

/// Owner-local request compilation and its cached load/run share one indivisible queue command.
pub(crate) async fn with_cached_generator_for_request_using_cache_prepared<P, R>(
    cache: GeneratorCacheHandle,
    engine_id: &'static str,
    load: impl Into<GeneratorRequestLoad> + Send,
    load_error_context: impl Into<String>,
    prepare: impl FnOnce() -> WorkerResult<P> + Send + 'static,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(
            &dyn Generator,
            MemoryCacheState,
            ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
            P,
        ) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    P: 'static,
    R: Send + 'static,
{
    with_cached_generator_for_request_after_cold_admission_using_on_with_h3_prepared(
        &cache.worker,
        async {
            if cache.evict_transform {
                crate::transform_cache::evict_resident_transform().await
            } else {
                Ok(false)
            }
        },
        engine_id,
        load.into(),
        load_error_context,
        0,
        |_| Ok(()),
        prepare,
        load_generator,
        run,
    )
    .await
}

#[cfg(test)]
async fn with_cached_generator_for_request_using_on<R>(
    worker: &mpsc::Sender<GeneratorJob>,
    evict_transform: impl std::future::Future<Output = WorkerResult<bool>> + Send,
    engine_id: &'static str,
    load: impl Into<GeneratorRequestLoad> + Send,
    load_error_context: impl Into<String>,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(
            &dyn Generator,
            MemoryCacheState,
            ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
        ) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_for_request_after_cold_admission_using_on_with_h3(
        worker,
        evict_transform,
        engine_id,
        load.into(),
        load_error_context,
        0,
        |_| Ok(()),
        load_generator,
        run,
    )
    .await
}

#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
#[allow(clippy::too_many_arguments)]
async fn with_cached_generator_for_request_after_cold_admission_using_on<R>(
    worker: &mpsc::Sender<GeneratorJob>,
    evict_transform: impl std::future::Future<Output = WorkerResult<bool>> + Send,
    engine_id: &'static str,
    spec: LoadSpec,
    load_error_context: impl Into<String>,
    incoming_reclaimable_weight_bytes: u64,
    cold_admission: impl FnOnce(u64) -> WorkerResult<()> + Send + 'static,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(
            &dyn Generator,
            MemoryCacheState,
            ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
        ) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_for_request_after_cold_admission_using_on_with_h3(
        worker,
        evict_transform,
        engine_id,
        spec.into(),
        load_error_context,
        incoming_reclaimable_weight_bytes,
        cold_admission,
        load_generator,
        run,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
#[cfg(any(all(not(target_os = "macos"), feature = "backend-candle"), test))]
async fn with_cached_generator_for_request_after_cold_admission_using_on_with_h3<R>(
    worker: &mpsc::Sender<GeneratorJob>,
    evict_transform: impl std::future::Future<Output = WorkerResult<bool>> + Send,
    engine_id: &'static str,
    load: GeneratorRequestLoad,
    load_error_context: impl Into<String>,
    incoming_reclaimable_weight_bytes: u64,
    cold_admission: impl FnOnce(u64) -> WorkerResult<()> + Send + 'static,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(
            &dyn Generator,
            MemoryCacheState,
            ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
        ) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    with_cached_generator_for_request_after_cold_admission_using_on_with_h3_prepared(
        worker,
        evict_transform,
        engine_id,
        load,
        load_error_context,
        incoming_reclaimable_weight_bytes,
        cold_admission,
        || Ok(()),
        load_generator,
        move |generator, state, policy, warm, external, resident, ()| {
            run(generator, state, policy, warm, external, resident)
        },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn with_cached_generator_for_request_after_cold_admission_using_on_with_h3_prepared<P, R>(
    worker: &mpsc::Sender<GeneratorJob>,
    evict_transform: impl std::future::Future<Output = WorkerResult<bool>> + Send,
    engine_id: &'static str,
    load: GeneratorRequestLoad,
    load_error_context: impl Into<String>,
    incoming_reclaimable_weight_bytes: u64,
    cold_admission: impl FnOnce(u64) -> WorkerResult<()> + Send + 'static,
    prepare: impl FnOnce() -> WorkerResult<P> + Send + 'static,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    run: impl FnOnce(
            &dyn Generator,
            MemoryCacheState,
            ExecutionPolicy,
            crate::execution_planner::WarmPolicyProposal,
            u64,
            u64,
            P,
        ) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    P: 'static,
    R: Send + 'static,
{
    // SW-6132: a lossy-attention opt-in the engine cannot take is the job's typed refusal before
    // a warm hit renders or a cold miss loads.
    crate::inference_runtime::admit_lossy_attention(engine_id)
        .map_err(|error| crate::classify_engine_error("Lossy attention opt-in refused", error))?;
    let GeneratorRequestLoad {
        spec,
        prepared_h3,
        #[cfg(target_os = "macos")]
        scail2_fit,
        #[cfg(target_os = "macos")]
        minimum,
    } = load;
    // One resident engine across the generator and transform caches (sc-25683): a resident
    // restoration transform is dropped before a generator can load on top of it. A no-op when no
    // transform was ever loaded. Injected (production passes the process-global
    // `transform_cache::evict_resident_transform`) so a test on a local cache worker never evicts the
    // global transform another test is asserting on.
    evict_transform.await?;
    let key = LoadIdentity::try_from_load_spec_with_h3(engine_id, &spec, prepared_h3.as_ref())?;
    let requested_policy = ExecutionPolicy::from_load_spec(&spec);
    let load_error_context = load_error_context.into();
    let admission_spec = spec.clone();
    let reuse_spec = spec.clone();
    let run_spec = spec.clone();
    // The loader owns the generator-specific cold-load policy. Pre-load unified-memory fit-gate +
    // residency selection (epic 10834; sc-10835 Phase 0, sc-10839 Phase 1): BEFORE crate::inference_runtime::load
    // allocates, either reject a model that can't fit this machine's unified memory (a wired
    // overcommit SIGKILLs the worker mid-load rather than returning a catchable error) OR, for a
    // provider that supports sequential component residency, select `OffloadPolicy::Sequential` when
    // the resident sum won't fit but the staged max-single-component will. This runs only on a cold
    // miss (a warm cache hit never invokes the loader), so an already-resident model is never re-gated.
    let load = move || {
        spec.validate_prepared_file_pins().map_err(|error| {
            crate::classify_engine_error("Generator cold-load source validation failed", error)
        })?;
        // The plural SCAIL measurement binds the source and placement together. Check the
        // measured cold price before load; changing placement here invalidates that measurement.
        #[cfg(target_os = "macos")]
        let spec = match scail2_fit {
            Some(fit) => {
                // The NAG workspace is a denoise-time activation only the loaded provider prices;
                // the execution-stage check charges it before any denoise (SW-7523).
                fit.check_live(&spec, MemoryCacheState::Cold, "cold_load", 0, 0)?;
                spec
            }
            None => crate::mlx_fit_gate::apply_residency_policy_with_minimum(
                spec,
                engine_id,
                minimum.as_ref(),
            )?,
        };
        #[cfg(not(target_os = "macos"))]
        let spec = crate::mlx_fit_gate::apply_residency_policy(spec, engine_id)?;
        spec.validate_prepared_file_pins().map_err(|error| {
            crate::classify_engine_error(
                "Generator residency-policy source validation failed",
                error,
            )
        })?;
        let loaded_policy = ExecutionPolicy::from_load_spec(&spec);
        // Held across the load so the two snapshots share one live primary context (see
        // `bind_backend_load_context`).
        let _backend_context = bind_backend_load_context()?;
        let external_committed_bytes = capture_backend_committed_bytes()?;
        let generator = load_generator(engine_id, &spec)
            .map_err(|error| crate::classify_engine_error(&load_error_context, error))?;
        let post_load_committed_bytes = capture_backend_committed_bytes()?;
        let reclaimable_weight_bytes = match loaded_policy.offload_policy {
            OffloadPolicy::Resident => incoming_reclaimable_weight_bytes,
            OffloadPolicy::Sequential => 0,
        };
        let provider_resident_bytes =
            provider_resident_delta(external_committed_bytes, post_load_committed_bytes);
        Ok(CachedGenerator {
            generator,
            loaded_policy,
            external_committed_bytes,
            reclaimable_weight_bytes,
            provider_resident_bytes,
        })
    };
    let run = move |cached: &CachedGenerator, access, prepared| {
        run_spec.validate_prepared_file_pins().map_err(|error| {
            crate::classify_engine_error("Generator run source validation failed", error)
        })?;
        if access == CacheAccess::Warm {
            tracing::info!(
                event = "generator_cache_hit",
                engine = engine_id,
                adapter_count = run_spec.adapters.len(),
                "Reusing the resident generator"
            );
        }
        let cache_state = match access {
            CacheAccess::Cold => MemoryCacheState::Cold,
            CacheAccess::Warm => MemoryCacheState::Warm,
        };
        let warm_policy =
            propose_warm_policy(engine_id, access, cached, &run_spec, requested_policy);
        run(
            cached.generator.as_ref(),
            cache_state,
            cached.loaded_policy,
            warm_policy,
            cached.external_committed_bytes,
            cached.provider_resident_bytes,
            prepared,
        )
    };
    let incoming_key = key.clone();
    let reuse_key = key.clone();
    cache_thread::run_cached_with_access_after_cold_admission_prepared(
        worker,
        key,
        prepare,
        move |resident_key, cached| {
            // The slot is one serialized generator, so a provider may keep its shared components and
            // become the incoming load in place. They stay this entry's weights: charged through the
            // provider's census and freed with the entry by any later eviction.
            let adapters = cached.generator.supports_adapter_reconfiguration()
                && resident_key.same_base_as(&reuse_key);
            let sources = cached.generator.supports_source_reconfiguration()
                && resident_key.engine_id == reuse_key.engine_id;
            if cached.loaded_policy != requested_policy || !(adapters || sources) {
                return Ok(false);
            }
            reuse_spec.validate_prepared_file_pins().map_err(|e| {
                crate::classify_engine_error("Reconfiguration source validation failed", e)
            })?;
            let _context = bind_backend_load_context()?;
            let adapters = adapters && {
                let budget = adapter_reconfiguration_budget(engine_id)?;
                cached
                    .generator
                    .try_reconfigure_adapters(&reuse_spec, budget)
                    .map_err(|e| {
                        crate::classify_engine_error("Adapter reconfiguration failed", e)
                    })?
            };
            if !adapters
                && !(sources
                    && cached
                        .generator
                        .try_reconfigure_sources(&reuse_spec)
                        .map_err(|e| {
                            crate::classify_engine_error("Source reconfiguration failed", e)
                        })?)
            {
                return Ok(false);
            }
            // The cold-load allocation delta no longer describes this composition. Let request
            // admission use the provider's actual retained-weight census rather than crediting a
            // stale adapter allocation. Lazy materialization can also have occurred since load.
            cached.provider_resident_bytes = 0;
            cached.reclaimable_weight_bytes = match cached.loaded_policy.offload_policy {
                OffloadPolicy::Resident => incoming_reclaimable_weight_bytes,
                OffloadPolicy::Sequential => 0,
            };
            if adapters {
                tracing::info!(
                    event = "generator_cache_adapters_reconfigured",
                    engine = engine_id,
                    "Retained base model and replaced only its adapter stack"
                );
            } else {
                tracing::info!(
                    event = "generator_cache_sources_reconfigured",
                    engine = engine_id,
                    changed = %resident_key.changed_fields(&reuse_key).join(","),
                    retainedBytes = cached.generator.retained_weight_bytes(),
                    "Kept the components both loads share and replaced the rest"
                );
            }
            Ok(true)
        },
        move |resident| {
            log_generator_cache_miss(resident.map(|(key, _)| key), &incoming_key);
            let resident = resident.map(|(_, cached)| cached);
            admission_spec
                .validate_prepared_file_pins()
                .map_err(|error| {
                    crate::classify_engine_error(
                        "Generator cold-admission source validation failed",
                        error,
                    )
                })?;
            // A provider's warm set (`Generator::retained_weight_bytes`) is freed with the entry
            // this miss drops, exactly as resident weights are.
            cold_admission(resident.map_or(0, |cached| {
                cached
                    .reclaimable_weight_bytes
                    .max(cached.generator.retained_weight_bytes().unwrap_or(0))
            }))
        },
        load,
        run,
        GENERATOR_SEAM_MESSAGES,
    )
    .await
}

/// Run `run` against a freshly-loaded, **uncached** generator on the shared cache thread (epic 10451
/// Phase 2c, sc-10671). Unlike [`with_cached_generator`], the generator is built by the caller-supplied
/// `load` closure (not `crate::inference_runtime::load` from a `LoadSpec`) — the path an in-place ComfyUI base takes,
/// whose weights are per-file and don't fit a registry `(engine_id, spec)` key. Any resident cached
/// generator is **evicted first** (freeing its VRAM back to the backend pool) so a large fresh load —
/// e.g. a ~28 GB in-place Wan MoE (two 14B experts) — has room; the fresh generator is dropped when
/// `run` returns (never cached). Runs on the cache thread, so it keeps that thread's serialization and
/// panic containment (an engine OOM fails only this job, and evicts).
///
/// Candle-only: the sole caller is the in-place ComfyUI Wan base lane (`video_jobs`, candle-gated), so
/// this is dead code on the MLX / non-candle builds — gated to match the caller.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn with_uncached_generator<R>(
    load: impl FnOnce() -> WorkerResult<Box<dyn Generator>> + Send + 'static,
    run: impl FnOnce(&dyn Generator, MemoryCacheState, OffloadPolicy, u64, u64) -> WorkerResult<R>
        + Send
        + 'static,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    use crate::WorkerError;
    // One resident engine across the generator and transform caches (sc-25683).
    crate::transform_cache::evict_resident_transform().await?;
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel::<WorkerResult<R>>();
    let progress_context = crate::load_progress::Context::capture();
    let job: GeneratorJob = Box::new(move |cache: &mut GeneratorCache| {
        let _progress = progress_context.install();
        let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // Free the resident cached generator (if any) before loading the fresh one, so the process
            // has room for the large in-place weights. CUDA cleanup completes asynchronous frees
            // and returns unused pool pages even when graph caches keep the context alive.
            if cache.evict().is_some() {
                cache_thread::release_backend_cache_after_evict();
            }
            // The in-place ComfyUI route is uncached, but it still needs the same post-load
            // accounting handshake as a cache miss: capture the baseline only after the previous
            // cached generator has been evicted, then retain this exact load's committed delta for
            // admission. Passing zero here would make a Candle contract double-charge its already
            // resident weights and would not be a truthful same-snapshot budget.
            // Held across the load so the two snapshots share one live primary context (see
            // `bind_backend_load_context`).
            let _backend_context = bind_backend_load_context()?;
            let external_committed_bytes = capture_backend_committed_bytes()?;
            let generator = load()?;
            let post_load_committed_bytes = capture_backend_committed_bytes()?;
            run(
                generator.as_ref(),
                MemoryCacheState::Cold,
                OffloadPolicy::Sequential,
                external_committed_bytes,
                provider_resident_delta(external_committed_bytes, post_load_committed_bytes),
            )
        })) {
            Ok(result) => result,
            Err(panic) => {
                // Post-panic backend state is suspect; the resident (already-evicted) cache stays empty.
                cache_thread::release_backend_cache_after_evict();
                Err(WorkerError::Engine(format!(
                    "generation panicked and was contained (the engine likely ran out of memory): {}",
                    cache_thread::panic_message(panic.as_ref())
                )))
            }
        };
        let _ = reply_tx.send(result);
    });
    generator_worker()
        .send(job)
        .map_err(|_| WorkerError::Engine("MLX generator cache worker stopped".to_owned()))?;
    reply_rx.await.map_err(|_| {
        WorkerError::Engine("MLX generator cache worker dropped the job result".to_owned())
    })?
}

/// Evict the resident cached generator (if any) from the single-slot cache, freeing its cudarc pool
/// pages, and wait for the eviction to complete. Returns `true` if a generator was evicted, `false`
/// when the slot was already empty (both are success). The evict-then-reclaim primitive for the
/// bespoke candle edit/control lanes (sc-13960).
///
/// Those lanes load a bespoke `runtime_cuda` provider (`QwenEdit` / `KreaStrictControl`) off the cache
/// thread through `start_gen_stream`, so — unlike the txt2img gate (base.rs, which loads THROUGH
/// [`with_cached_generator`], evicting on a cold miss) or the video comfyui lane ([`with_uncached_generator`])
/// — nothing frees the resident txt2img generator's pages before their load. That is why they budget
/// against RAW free (sc-13588): a live co-resident generator's cudarc pool pages are NOT reclaimable,
/// so crediting them would over-admit an OOM. This gives them the missing lever: evict FIRST — freeing
/// the resident generator's VRAM back for the incoming load — then the caller may safely fold
/// [`crate::vram_gate::with_reclaimable`]. (Whether the freed VRAM returns to the driver or stays in
/// cudarc's in-process pool depends on device ownership; measured on the RTX PRO 6000, a full generator
/// drop returns most of it to the driver — either way it is available to the next load, the same
/// property the shipped video [`with_uncached_generator`] lane relies on.) The eviction is the exact
/// `cache.evict()` + [`cache_thread::release_backend_cache_after_evict`] pair [`with_uncached_generator`]
/// performs before its in-place load; on CUDA the release is a no-op (cudarc has no `empty_cache`).
///
/// **Concurrency.** The evict runs as a job on the single cache thread, so it serializes with every
/// cache load/evict; there is no window where a load observes a half-evicted slot. The worker processes
/// one generation at a time, so no concurrent job re-populates the cache between this evict and the
/// bespoke lane's subsequent `start_gen_stream` load — the same single-in-flight assumption base.rs's
/// reclaim already relies on. (Idle-timeout eviction only ever *evicts*, never loads, so it cannot
/// re-occupy the pool either.)
///
/// On macOS it is YuE2's admission lever too (sc-23001): YuE2 runs on candle-Metal beside the MLX
/// generator the cache keeps warm for 300 s after an image job, in the same unified working set, so a
/// render that fits only without that generator evicts it first (the release clears the MLX cache).
#[cfg(native_lane)]
pub(crate) async fn evict_cached_generator() -> WorkerResult<bool> {
    evict_cached_generator_on(generator_worker()).await
}

/// [`evict_cached_generator`] for a caller on a plain OS thread (the transform cache thread, sc-25683):
/// enqueues the same eviction job and waits for the generator thread's reply synchronously. Never
/// call it from the generator cache thread itself (it would wait on its own queue) or from inside a
/// Tokio runtime worker (it blocks).
#[cfg(native_lane)]
pub(crate) fn evict_cached_generator_blocking() -> WorkerResult<bool> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel::<bool>();
    let progress_context = crate::load_progress::Context::capture();
    let job: GeneratorJob = Box::new(move |cache: &mut GeneratorCache| {
        let _progress = progress_context.install();
        let evicted = cache.evict().is_some();
        if evicted {
            cache_thread::release_backend_cache_after_evict();
        }
        let _ = reply_tx.send(evicted);
    });
    generator_worker()
        .send(job)
        .map_err(|_| crate::WorkerError::Engine("MLX generator cache worker stopped".to_owned()))?;
    reply_rx.blocking_recv().map_err(|_| {
        crate::WorkerError::Engine("MLX generator cache worker dropped the job result".to_owned())
    })
}

/// The weights the cached generator keeps warm between requests
/// ([`Generator::retained_weight_bytes`]), or `None` when nothing is cached or it holds none. A
/// different-key load evicts them with the entry, and a warm hit's provider releases them before
/// any request that does not reuse them, so a pre-load gate may credit them as reclaimable.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) async fn cached_generator_retained_bytes() -> WorkerResult<Option<u64>> {
    cached_generator_retained_bytes_on(generator_worker()).await
}

#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
async fn cached_generator_retained_bytes_on(
    worker: &mpsc::Sender<GeneratorJob>,
) -> WorkerResult<Option<u64>> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel::<Option<u64>>();
    let job: GeneratorJob = Box::new(move |cache: &mut GeneratorCache| {
        let _ = reply_tx.send(
            cache
                .resident_model()
                .and_then(|cached| cached.generator.retained_weight_bytes()),
        );
    });
    worker
        .send(job)
        .map_err(|_| crate::WorkerError::Engine("generator cache worker stopped".to_owned()))?;
    reply_rx.await.map_err(|_| {
        crate::WorkerError::Engine("generator cache worker dropped the job result".to_owned())
    })
}

/// The bytes the cached generator's own cold load added (its `provider_resident_bytes`), or `None`
/// when nothing is cached — what evicting it gives back to the unified working set (sc-23001).
#[cfg(target_os = "macos")]
pub(crate) async fn cached_generator_resident_bytes() -> WorkerResult<Option<u64>> {
    cached_generator_resident_bytes_on(generator_worker()).await
}

#[cfg(target_os = "macos")]
async fn cached_generator_resident_bytes_on(
    worker: &mpsc::Sender<GeneratorJob>,
) -> WorkerResult<Option<u64>> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel::<Option<u64>>();
    let progress_context = crate::load_progress::Context::capture();
    let job: GeneratorJob = Box::new(move |cache: &mut GeneratorCache| {
        let _progress = progress_context.install();
        let _ = reply_tx.send(
            cache
                .resident_model()
                .map(|cached| cached.provider_resident_bytes),
        );
    });
    worker
        .send(job)
        .map_err(|_| crate::WorkerError::Engine("MLX generator cache worker stopped".to_owned()))?;
    reply_rx.await.map_err(|_| {
        crate::WorkerError::Engine("MLX generator cache worker dropped the job result".to_owned())
    })
}

/// [`evict_cached_generator`] against a caller-supplied cache-worker sender — the seam a unit test drives
/// its own seeded [`GeneratorCache`] worker through (the production entry point uses the process-global
/// [`generator_worker`]).
#[cfg(any(native_lane, test))]
async fn evict_cached_generator_on(worker: &mpsc::Sender<GeneratorJob>) -> WorkerResult<bool> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel::<bool>();
    let progress_context = crate::load_progress::Context::capture();
    let job: GeneratorJob = Box::new(move |cache: &mut GeneratorCache| {
        let _progress = progress_context.install();
        let evicted = cache.evict().is_some();
        if evicted {
            // Complete CUDA frees and trim unused pool pages before acknowledging the eviction.
            cache_thread::release_backend_cache_after_evict();
        }
        let _ = reply_tx.send(evicted);
    });
    worker
        .send(job)
        .map_err(|_| crate::WorkerError::Engine("MLX generator cache worker stopped".to_owned()))?;
    reply_rx.await.map_err(|_| {
        crate::WorkerError::Engine("MLX generator cache worker dropped the job result".to_owned())
    })
}

/// Snapshot the host/allocator ceiling on the serialized MLX worker. Tier probes describe a cold
/// complete pipeline; the real cache transaction credits retained weights and charges unrelated
/// allocations again immediately before generation.
#[cfg(target_os = "macos")]
pub(crate) async fn mlx_tier_budget(
    engine_id: &'static str,
) -> WorkerResult<gen_core::MemoryBudget> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    let job: GeneratorJob = Box::new(move |_cache| {
        let result = crate::admission::budget::probe_mlx_tier_budget_sync(engine_id);
        let _ = reply_tx.send(result);
    });
    generator_worker()
        .send(job)
        .map_err(|_| crate::WorkerError::Engine("MLX generator cache worker stopped".to_owned()))?;
    reply_rx.await.map_err(|_| {
        crate::WorkerError::Engine("MLX generator cache worker dropped the tier budget".to_owned())
    })?
}

/// Test seam (sc-25684): load the backend-neutral staging stub into the PROCESS-GLOBAL generator
/// cache through the production cache entry point (including its eviction of a resident transform),
/// standing in for a warm generator a task switch must evict. Callers hold
/// [`crate::test_env::env_lock`] so tests touching the global caches serialize.
#[cfg(test)]
pub(crate) async fn load_stub_into_global_cache(weights: &Path) -> WorkerResult<()> {
    with_cached_generator_for_request_using_on(
        generator_worker(),
        crate::transform_cache::evict_resident_transform(),
        "sc3724_stub",
        LoadSpec::new(WeightsSource::Dir(weights.to_path_buf())),
        "stub load",
        |_id, spec| tests::staging_stub_load(spec),
        |_, _, _, warm_policy: crate::execution_planner::WarmPolicyProposal, _, _| {
            warm_policy
                .decline(crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory);
            Ok(())
        },
    )
    .await
}

/// Test seam (sc-25684): whether the process-global generator cache holds a resident generator
/// (without evicting it), and the component ids of the spec it was loaded with — so a task-switch
/// test can see a text encoder leave with its generator.
#[cfg(test)]
pub(crate) async fn global_generator_resident() -> Option<Vec<String>> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel::<Option<Vec<String>>>();
    let progress_context = crate::load_progress::Context::capture();
    let job: GeneratorJob = Box::new(move |cache: &mut GeneratorCache| {
        let _progress = progress_context.install();
        let _ = reply_tx.send(cache.resident_key().map(LoadIdentity::component_ids));
    });
    generator_worker()
        .send(job)
        .expect("generator worker alive");
    reply_rx.await.expect("generator worker replies")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bound for a test waiting on an event a cache worker thread WILL produce (a seed or probe ack,
    /// a residency report, a blocker release). Only a hang ever reaches it, so it is generous: 1-2 s
    /// bounds timed out on starved self-hosted CI runners.
    const WORKER_EVENT_TIMEOUT: Duration = Duration::from_secs(30);

    /// A residency observer for an isolated cache worker that forwards every report to the test's own
    /// channel (and, when `record_global`, to the process-wide residency). Tests synchronise on THIS
    /// worker's reports instead of polling the process-wide value, which parallel tests that drive the
    /// production generator worker may also reset to 0 (`CacheThread::evict` always reports 0).
    fn forwarding_residency_observer(
        measure: fn(&CachedGenerator) -> u64,
        record_global: bool,
    ) -> (
        cache_thread::ResidencyObserver<CachedGenerator>,
        mpsc::Receiver<u64>,
    ) {
        let (report_tx, report_rx) = mpsc::channel();
        let observer = cache_thread::ResidencyObserver::new(measure, move |bytes| {
            if record_global {
                crate::admission::budget::record_cached_generator_residency_bytes(bytes);
            }
            let _ = report_tx.send(bytes);
        });
        (observer, report_rx)
    }

    /// Block until the worker reports 0 resident bytes AFTER having reported a resident model: the
    /// idle-timeout (or explicit) eviction event. A stale pre-load 0 (`discard_entry` on an empty
    /// slot) is skipped because it precedes the resident report.
    fn wait_for_reported_eviction(reports: &mpsc::Receiver<u64>) {
        let mut saw_resident = false;
        loop {
            let bytes = reports
                .recv_timeout(WORKER_EVENT_TIMEOUT)
                .expect("cache worker reports idle eviction");
            if bytes != 0 {
                saw_resident = true;
            } else if saw_resident {
                return;
            }
        }
    }

    #[test]
    fn provider_attribution_is_the_conservative_same_load_snapshot_delta() {
        assert_eq!(provider_resident_delta(7, 27), 20);
        assert_eq!(
            provider_resident_delta(27, 7),
            0,
            "a noisy shrinking snapshot never wraps"
        );
    }
    use crate::WorkerError;

    // sc-12178 (GitHub #1544): the requested GPU cap is clamped to the device wired ceiling so
    // `set_wired_limit` can never throw and `exit(-1)` the worker. An 8 GB Mac's ceiling is ~5.3 GB,
    // so a 7 GB cap must come back as the ceiling, not 7 GB.
    #[test]
    fn clamp_wired_limit_never_exceeds_the_device_ceiling() {
        let gib = 1024 * 1024 * 1024_usize;
        let ceiling = 5 * gib + gib / 3; // ~5.3 GiB, a realistic 8 GB-Mac working set.

        // A cap ABOVE the ceiling (the #1544 crash trigger) is pulled down to the ceiling.
        assert_eq!(clamp_wired_limit(7 * gib, ceiling), ceiling);
        // A cap BELOW the ceiling is honored unchanged.
        assert_eq!(clamp_wired_limit(4 * gib, ceiling), 4 * gib);
        // Exactly at the ceiling is allowed (set_wired_limit throws only on STRICTLY greater).
        assert_eq!(clamp_wired_limit(ceiling, ceiling), ceiling);
        // Clearing the cap (0) stays 0 regardless of ceiling.
        assert_eq!(clamp_wired_limit(0, ceiling), 0);
        // Unknown ceiling (0) ⇒ 0 ⇒ MLX default "no wired cap" (never a spurious clamp-to-something).
        assert_eq!(clamp_wired_limit(7 * gib, 0), 0);
    }

    // sc-12178 on-device probe: the clamp derives the device wired ceiling as
    // `get_memory_limit() / 1.5` (MLX documents its default limit as 1.5× the recommended working
    // set). Pure unit tests can't validate that assumption against real hardware, so this ignored
    // test does: it confirms the derived ceiling is a plausible fraction of unified memory AND that
    // `set_wired_limit(ceiling)` does NOT throw (a throw would `exit(-1)` this test process — the
    // exact #1544 crash — so a clean return IS the assertion). Run explicitly:
    //   cargo test -p sceneworks-worker --lib -- --ignored --nocapture device_wired_ceiling
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs a Metal device; run explicitly on a real Mac"]
    fn device_wired_ceiling_is_a_plausible_fraction_and_never_throws() {
        let default_limit = crate::inference_runtime::mlx::memory_limit_bytes();
        assert!(
            default_limit > 0,
            "MLX default memory limit should be positive"
        );
        let ceiling = default_limit / 3 * 2;

        let total: u64 = String::from_utf8_lossy(
            &std::process::Command::new("sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .expect("sysctl hw.memsize")
                .stdout,
        )
        .trim()
        .parse()
        .expect("hw.memsize parses");

        eprintln!(
            "get_memory_limit()={default_limit} derived_ceiling={ceiling} hw.memsize={total} \
             (ceiling = {:.0}% of RAM)",
            ceiling as f64 / total as f64 * 100.0
        );
        // recommendedMaxWorkingSetSize is ~50–80% of unified memory on Apple Silicon; the derived
        // ceiling must land in that band (guards against the 1.5× assumption silently breaking).
        assert!(
            (ceiling as f64) > 0.4 * total as f64 && (ceiling as f64) < 0.95 * total as f64,
            "derived ceiling {ceiling} is not a plausible fraction of {total}"
        );
        // The clamp target must not throw (would exit(-1) this process). Restore the prior value after.
        let prev = crate::inference_runtime::mlx::set_wired_limit_bytes(clamp_wired_limit(
            usize::MAX,
            ceiling,
        ));
        crate::inference_runtime::mlx::set_wired_limit_bytes(prev);
    }

    // GitHub #1932: with no user-configured ceiling, MLX's own default budget is ~1.5x the device
    // recommended working set — itself ~2/3 of unified memory — i.e. roughly ALL of physical RAM. On
    // an 8 GB Mac that lets MLX starve macOS and take the machine down. The derived default keeps a
    // reserve free so MLX hits soft backpressure first.
    #[test]
    fn unset_gpu_ceiling_derives_a_default_that_reserves_memory_for_the_os() {
        let gib = 1024 * 1024 * 1024_u64;
        let reserve = 2 * gib; // fit_gate::LEGACY_UNIFIED_FALLBACK_RESERVE_GB

        // An 8 GB Mac (the #1932 machine): 6 GiB, which still clears the 5.49 GiB z-image-turbo q4
        // baseline the fit gate's weights-fit floor admits — the ceiling never refuses a tier the
        // gate just let in.
        assert_eq!(
            resolve_gpu_memory_limit(0, Some(8 * gib)),
            8 * gib - reserve
        );
        assert!(resolve_gpu_memory_limit(0, Some(8 * gib)) < 8 * gib);
        // Same shape on bigger machines — a flat reserve, never a fraction that would lock a large
        // Mac out of its own memory.
        assert_eq!(
            resolve_gpu_memory_limit(0, Some(128 * gib)),
            128 * gib - reserve
        );

        // Load-bearing #1947 invariant, through both real decision functions: every synthetic tier
        // admitted only by the Decision 2 legacy override has a resident/staged weight set no larger
        // than the process ceiling derived from the same typed reserve.
        for (host_gib, total_weights_gib, text_encoder_gib) in
            [(8_u64, 5_u64, 2_u64), (32, 28, 12), (128, 124, 60)]
        {
            let admitted = crate::mlx_fit_gate::decide_residency(
                total_weights_gib * gib,
                text_encoder_gib * gib,
                Some(crate::mlx_fit_gate::MlxMemoryBudget {
                    total_gb: host_gib as f64,
                }),
                true,
            );
            assert!(
                !matches!(
                    admitted,
                    crate::mlx_fit_gate::ResidencyOutcome::Reject { .. }
                ),
                "fixture must exercise an admitted legacy tier"
            );
            let staged_weights = text_encoder_gib.max(total_weights_gib - text_encoder_gib) * gib;
            assert!(
                staged_weights <= resolve_gpu_memory_limit(0, Some(host_gib * gib)),
                "an admitted staged working set cannot exceed the derived process ceiling"
            );
        }

        // A configured ceiling always wins unchanged; the derived default only fills the unset case.
        assert_eq!(resolve_gpu_memory_limit(4 * gib, Some(8 * gib)), 4 * gib);
        // ...including one ABOVE the derived default: the user's explicit choice is not second-guessed.
        assert_eq!(resolve_gpu_memory_limit(7 * gib, Some(8 * gib)), 7 * gib);

        // No probe signal ⇒ 0 ⇒ leave MLX on its default, the same fail-open the fit gate takes when
        // it cannot size the machine (and the pre-#1932 behavior).
        assert_eq!(resolve_gpu_memory_limit(0, None), 0);
        // A machine at or below the reserve has no sensible ceiling to derive — 0, not a nonsense
        // limit that would thrash instead of protect.
        assert_eq!(resolve_gpu_memory_limit(0, Some(reserve)), 0);
        assert_eq!(resolve_gpu_memory_limit(0, Some(gib)), 0);
        // A configured ceiling is still honored on an unprobeable machine.
        assert_eq!(resolve_gpu_memory_limit(4 * gib, None), 4 * gib);
    }

    #[test]
    fn sw7426_derived_mlx_limits_set_os_reserve_cache_limit_and_allow_settings_override() {
        let mib = 1024 * 1024_u64;
        let gib = 1024 * mib;
        let reserve = 2 * gib;

        // 8 GiB Mac: 6 GiB memory limit, 768 MiB cache limit, wired limit untouched.
        let small = resolve_gpu_memory_limits(0, Some(8 * gib));
        assert_eq!(small.memory_limit_bytes, 8 * gib - reserve);
        assert_eq!(small.cache_limit_bytes, 768 * mib);
        assert!(!small.apply_wired_limit);

        // 128 GiB Mac: 126 GiB memory limit, cache limit capped at 2 GiB so freed buffers return
        // to macOS instead of hoarding tens of GiB, wired limit untouched (#1947).
        let large = resolve_gpu_memory_limits(0, Some(128 * gib));
        assert_eq!(large.memory_limit_bytes, 128 * gib - reserve);
        assert_eq!(large.cache_limit_bytes, 2 * gib);
        assert!(large.cache_limit_bytes < large.memory_limit_bytes);
        assert!(!large.apply_wired_limit);

        // User's Settings ceiling overrides BOTH the derived memory limit and the derived cache
        // limit, and enables clamped wired residency.
        let user = resolve_gpu_memory_limits(48 * gib, Some(128 * gib));
        assert_eq!(user.memory_limit_bytes, 48 * gib);
        assert_eq!(user.cache_limit_bytes, 48 * gib);
        assert!(user.apply_wired_limit);

        // Missing or too-small probe leaves MLX untouched.
        assert_eq!(
            resolve_gpu_memory_limits(0, None),
            ResolvedGpuMemoryLimits {
                memory_limit_bytes: 0,
                cache_limit_bytes: 0,
                apply_wired_limit: false,
            }
        );
        assert_eq!(
            resolve_gpu_memory_limits(0, Some(reserve)),
            ResolvedGpuMemoryLimits {
                memory_limit_bytes: 0,
                cache_limit_bytes: 0,
                apply_wired_limit: false,
            }
        );
    }

    #[test]
    fn imported_h3_cache_key_includes_sealed_component_contents_and_membership() {
        let root = tempfile::tempdir().unwrap();
        for component in [
            "transformer",
            "transformer_ref",
            "text_encoder",
            "vae",
            "audio_vae",
            "tokenizer",
        ] {
            std::fs::create_dir_all(root.path().join(component)).unwrap();
            std::fs::write(
                root.path().join(component).join("model.safetensors"),
                component,
            )
            .unwrap();
        }
        let fresh = || LoadSpec::new(WeightsSource::Dir(root.path().to_owned()));
        let mut spec = fresh();
        let receipt = sceneworks_core::minimax_h3_load::PreparedH3Load::prepare(&mut spec).unwrap();
        let key = LoadIdentity::try_from_load_spec("minimax_h3", &spec).unwrap();
        let mut same = fresh();
        sceneworks_core::minimax_h3_load::PreparedH3Load::prepare(&mut same).unwrap();
        assert_eq!(
            key,
            LoadIdentity::try_from_load_spec("minimax_h3", &same).unwrap()
        );
        std::fs::write(
            root.path().join("audio_vae/model.safetensors"),
            b"different decoder",
        )
        .unwrap();
        assert!(receipt.validate(&spec).is_err());
        let mut changed = fresh();
        sceneworks_core::minimax_h3_load::PreparedH3Load::prepare(&mut changed).unwrap();
        assert_ne!(
            key,
            LoadIdentity::try_from_load_spec("minimax_h3", &changed).unwrap()
        );
        let key = LoadIdentity::try_from_load_spec("minimax_h3", &changed).unwrap();
        std::fs::write(
            root.path().join("transformer/adaln-table.safetensors"),
            b"new table",
        )
        .unwrap();
        let mut table = fresh();
        sceneworks_core::minimax_h3_load::PreparedH3Load::prepare(&mut table).unwrap();
        assert_ne!(
            key,
            LoadIdentity::try_from_load_spec("minimax_h3", &table).unwrap()
        );
    }

    #[test]
    fn imported_h3_supplemental_key_covers_semantic_plan_and_external_reference() {
        let root = tempfile::tempdir().unwrap();
        let backbone = tempfile::tempdir().unwrap();
        for name in ["transformer", "transformer_ref"] {
            std::fs::create_dir_all(backbone.path().join(name)).unwrap();
            std::fs::write(backbone.path().join(name).join("model.safetensors"), name).unwrap();
        }
        let prepare = |identity: &str| {
            let mut spec = LoadSpec::new(WeightsSource::Dir(root.path().to_owned()));
            spec.components.insert(
                "transformer".into(),
                WeightsSource::Dir(backbone.path().join("transformer")),
            );
            let receipt =
                sceneworks_core::minimax_h3_load::PreparedH3Load::prepare(&mut spec).unwrap();
            let context = PreparedH3CacheContext {
                identity: identity.to_owned(),
                receipt,
            };
            LoadIdentity::try_from_load_spec_with_h3("minimax_h3", &spec, Some(&context)).unwrap()
        };
        let before = prepare("source-bound-plan:schedule-a");
        assert_eq!(before, prepare("source-bound-plan:schedule-a"));
        assert_ne!(before, prepare("source-bound-plan:schedule-b"));
        // sc-27985 cache-miss reasons must name the imported closure, not report an empty diff.
        assert_eq!(
            before.changed_fields(&prepare("source-bound-plan:schedule-b")),
            ["imported_h3"]
        );
        std::fs::write(
            backbone.path().join("transformer_ref/model.safetensors"),
            b"different reference table",
        )
        .unwrap();
        assert_ne!(before, prepare("source-bound-plan:schedule-a"));
    }

    #[test]
    fn cache_key_includes_adapter_fingerprint() {
        let dir = tempfile::tempdir().expect("tempdir");
        let adapter = dir.path().join("style.safetensors");
        std::fs::write(&adapter, b"adapter").expect("write adapter");
        let base = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/base")));
        let mut with_adapter = base.clone();
        with_adapter.adapters = vec![AdapterSpec::new(adapter, 0.8, AdapterKind::Lora)];
        let mut different_scale = with_adapter.clone();
        different_scale.adapters[0].scale = 0.9;

        assert_ne!(
            LoadIdentity::from_load_spec("z_image_turbo", &base),
            LoadIdentity::from_load_spec("z_image_turbo", &with_adapter)
        );
        assert_ne!(
            LoadIdentity::from_load_spec("z_image_turbo", &with_adapter),
            LoadIdentity::from_load_spec("z_image_turbo", &different_scale)
        );
    }

    #[test]
    fn adapter_reuse_identity_preserves_base_source_route_and_precision_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("base.safetensors");
        let adapter_path = dir.path().join("adapter.safetensors");
        std::fs::write(&base_path, b"immutable base").unwrap();
        std::fs::write(&adapter_path, b"adapter").unwrap();
        let prepared = |scale: Option<f32>| {
            let mut spec = LoadSpec::new(WeightsSource::File(base_path.clone()))
                .with_resolved_route("moss_image_sft:Off:edit=false");
            let mut pins = vec![gen_core::PinnedWeightsFile::pin(&base_path).unwrap()];
            if let Some(scale) = scale {
                spec.adapters.push(AdapterSpec::new(
                    adapter_path.clone(),
                    scale,
                    AdapterKind::Lora,
                ));
                pins.push(gen_core::PinnedWeightsFile::pin(&adapter_path).unwrap());
            }
            spec.prepare_with_file_pins(pins).unwrap();
            spec
        };
        let key =
            |spec: &LoadSpec| LoadIdentity::try_from_load_spec("moss_image_sft", spec).unwrap();
        let plain = key(&prepared(None));
        let first = key(&prepared(Some(0.5)));
        assert_ne!(plain, first);
        assert!(plain.same_base_as(&first));
        assert!(first.same_base_as(&key(&prepared(Some(1.0)))));
        std::fs::write(&adapter_path, b"new adapter bytes").unwrap();
        assert!(first.same_base_as(&key(&prepared(Some(0.7)))));
        let mut other_route = prepared(Some(0.7));
        other_route.resolved_route = Some("another checkpoint".into());
        assert!(!first.same_base_as(&key(&other_route)));
        let mut other_precision = prepared(Some(0.7));
        other_precision.precision = gen_core::Precision::Fp32;
        assert!(!first.same_base_as(&key(&other_precision)));
        std::fs::write(&base_path, b"changed base model bytes").unwrap();
        assert!(!first.same_base_as(&key(&prepared(Some(0.7)))));
    }

    #[test]
    fn ltx23_cache_distinguishes_authorized_guide_role_from_the_same_adapter_stack() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("guide.safetensors");
        std::fs::write(&file, b"authorized guide bytes").unwrap();
        let pin = PinnedWeightsFile::pin(&file).unwrap();
        let mut spec = LoadSpec::new(WeightsSource::Dir(folder.path().to_owned()));
        spec.adapters
            .push(AdapterSpec::new(file.clone(), 0.8, AdapterKind::Lora));
        spec.set_prepared_file_pin(&file, pin.clone()).unwrap();
        spec.prepare_file_sources().unwrap();
        let style = LoadIdentity::from_load_spec("ltx_2_3", &spec);
        spec.set_ltx23_ic_lora(pin).unwrap();
        spec.prepare_file_sources().unwrap();
        let guide = LoadIdentity::from_load_spec("ltx_2_3", &spec);
        assert_ne!(style, guide);
        assert_eq!(style.changed_fields(&guide), ["ltx23_ic_lora_digests"]);
        assert!(style.same_base_as(&guide));
    }

    #[test]
    fn cache_miss_reason_names_only_the_changed_identity_fields() {
        let dir = tempfile::tempdir().expect("tempdir");
        let adapter = dir.path().join("style.safetensors");
        std::fs::write(&adapter, b"adapter").expect("write adapter");
        let base = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/base")))
            .with_resolved_route("moss_image_sft:Off:edit=false");
        let mut with_adapter = base.clone();
        with_adapter.adapters = vec![AdapterSpec::new(adapter, 1.0, AdapterKind::Lora)];
        let accelerated = base
            .clone()
            .with_resolved_route("moss_image_sft:Dmd:edit=false");
        let identity = |spec: &LoadSpec| LoadIdentity::from_load_spec("moss_image_sft", spec);

        assert!(identity(&base).changed_fields(&identity(&base)).is_empty());
        assert_eq!(
            identity(&with_adapter).changed_fields(&identity(&base)),
            ["adapters"]
        );
        assert_eq!(
            identity(&base).changed_fields(&identity(&accelerated)),
            ["resolved_route"]
        );
    }

    #[test]
    fn execution_policy_does_not_change_load_identity() {
        let base = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/z-image/q4")));
        let staged = base.clone().with_offload_policy(OffloadPolicy::Sequential);
        let deferred = base
            .clone()
            .with_load_shape(LoadShape::DeferredMaterialization);
        let staged_deferred = staged
            .clone()
            .with_load_shape(LoadShape::DeferredMaterialization);
        let declared_applied = base.clone().with_applied_load_shape_declaration();
        let declared_refused = base.clone().with_refused_load_shape_declaration();

        let specs = [
            &base,
            &staged,
            &deferred,
            &staged_deferred,
            &declared_applied,
            &declared_refused,
        ];
        let identities = specs.map(|spec| LoadIdentity::from_load_spec("z_image_turbo", spec));
        assert!(
            identities.iter().all(|identity| identity == &identities[0]),
            "offload, load shape, and declaration authority are request policy, not load identity"
        );
        assert_eq!(
            LoadIdentity::from_load_spec("z_image_turbo", &base),
            LoadIdentity::from_load_spec("z_image_turbo", &declared_refused),
            "a declaration refusal must not force a weights reload",
        );
        // sc-24806: an MLX load released from its declared Sequential policy cannot stage, so it
        // must not warm-serve the declared Sequential load of the same weights, nor the reverse.
        let released = base.clone().with_eligible_load_shape_declaration();
        let declared_sequential = staged_deferred
            .clone()
            .with_applied_load_shape_declaration();
        assert_eq!(
            LoadIdentity::from_load_spec("z_image_turbo", &released)
                != LoadIdentity::from_load_spec("z_image_turbo", &declared_sequential),
            cfg!(target_os = "macos"),
        );
        assert_eq!(
            LoadIdentity::from_load_spec("z_image_turbo", &released),
            LoadIdentity::from_load_spec("z_image_turbo", &released.clone()),
        );
        assert_ne!(
            ExecutionPolicy::from_load_spec(&base),
            ExecutionPolicy::from_load_spec(&declared_refused),
            "NotEvaluated+Eager and Refused+Eager are distinct request policy",
        );

        let policies = specs.map(ExecutionPolicy::from_load_spec);
        for left in 0..policies.len() {
            for right in (left + 1)..policies.len() {
                assert_ne!(
                    policies[left], policies[right],
                    "residency/materialization/declaration combinations remain distinct policy intents"
                );
            }
        }
    }

    fn fully_populated_load_spec(root: &Path) -> LoadSpec {
        for file in [
            "base.safetensors",
            "control.safetensors",
            "control-2.safetensors",
            "control-3.safetensors",
            "ip-adapter.safetensors",
            "adapter-a.safetensors",
            "adapter-b.safetensors",
            "pid.safetensors",
            "identity.safetensors",
            "eva.safetensors",
            "vae.safetensors",
        ] {
            std::fs::write(root.join(file), file.as_bytes()).expect("write load fixture");
        }
        for dir in ["gemma", "face", "text-encoder", "tokenizer"] {
            std::fs::create_dir(root.join(dir)).expect("create load fixture directory");
        }

        let mut spec = LoadSpec::new(WeightsSource::File(root.join("base.safetensors")));
        spec.quantize = Some(Quant::Q4);
        spec.precision = Precision::Bf16;
        spec.control = Some(WeightsSource::File(root.join("control.safetensors")));
        spec.extra_controls = vec![
            WeightsSource::File(root.join("control-2.safetensors")),
            WeightsSource::File(root.join("control-3.safetensors")),
        ];
        spec.ip_adapter = Some(WeightsSource::File(root.join("ip-adapter.safetensors")));
        spec.adapters = vec![
            AdapterSpec::new(root.join("adapter-a.safetensors"), 0.75, AdapterKind::Lora)
                .with_pass_scales(vec![0.25, 0.75])
                .with_moe_expert(MoeExpert::High),
            AdapterSpec::new(root.join("adapter-b.safetensors"), 1.25, AdapterKind::Lokr)
                .with_moe_expert(MoeExpert::Low),
        ];
        spec.pid = Some(gen_core::PidWeights {
            checkpoint: WeightsSource::File(root.join("pid.safetensors")),
            gemma: WeightsSource::Dir(root.join("gemma")),
        });
        spec.identity = Some(gen_core::IdentityWeights {
            encoder: Some(WeightsSource::File(root.join("identity.safetensors"))),
            eva: Some(WeightsSource::File(root.join("eva.safetensors"))),
            face_dir: Some(WeightsSource::Dir(root.join("face"))),
        });
        spec.text_encoder = Some(WeightsSource::Dir(root.join("text-encoder")));
        spec.components.insert(
            "tokenizer".to_owned(),
            WeightsSource::Dir(root.join("tokenizer")),
        );
        spec.components.insert(
            "vae".to_owned(),
            WeightsSource::File(root.join("vae.safetensors")),
        );
        spec
    }

    #[test]
    fn every_load_affecting_field_discriminates_load_identity() {
        let load_dir = tempfile::tempdir().expect("load tempdir");
        let load_root = load_dir.path();
        let base = fully_populated_load_spec(load_root);
        let identity = LoadIdentity::from_load_spec("provider", &base);

        macro_rules! assert_field_changes_identity {
            ($field:literal, $change:expr) => {{
                let mut changed = base.clone();
                ($change)(&mut changed);
                assert_ne!(
                    identity,
                    LoadIdentity::from_load_spec("provider", &changed),
                    "{} must participate in load identity",
                    $field
                );
            }};
        }

        assert_ne!(
            identity,
            LoadIdentity::from_load_spec("different-provider", &base),
            "engine id must participate in load identity"
        );
        assert_field_changes_identity!("weights", |spec: &mut LoadSpec| {
            spec.weights = WeightsSource::File(PathBuf::from("/load/other-base.safetensors"));
        });
        assert_field_changes_identity!("quantize", |spec: &mut LoadSpec| {
            spec.quantize = Some(Quant::Q8);
        });
        assert_field_changes_identity!("precision", |spec: &mut LoadSpec| {
            spec.precision = Precision::Fp32;
        });
        assert_field_changes_identity!("decode quality authority", |spec: &mut LoadSpec| {
            spec.decode_geometry_policy_authoritative = true;
        });
        assert_field_changes_identity!("control", |spec: &mut LoadSpec| {
            spec.control = None;
        });
        assert_field_changes_identity!("extra_controls order", |spec: &mut LoadSpec| {
            spec.extra_controls.swap(0, 1);
        });
        assert_field_changes_identity!("ip_adapter", |spec: &mut LoadSpec| {
            spec.ip_adapter = None;
        });
        assert_field_changes_identity!("adapter path", |spec: &mut LoadSpec| {
            spec.adapters[0].path = PathBuf::from("/load/other-adapter.safetensors");
        });
        assert_field_changes_identity!("adapter scale", |spec: &mut LoadSpec| {
            spec.adapters[0].scale = 0.5;
        });
        assert_field_changes_identity!("adapter kind", |spec: &mut LoadSpec| {
            spec.adapters[0].kind = AdapterKind::Lokr;
        });
        assert_field_changes_identity!("adapter pass scales", |spec: &mut LoadSpec| {
            spec.adapters[0].pass_scales = Some(vec![0.5, 0.5]);
        });
        assert_field_changes_identity!("adapter MoE expert", |spec: &mut LoadSpec| {
            spec.adapters[0].moe_expert = Some(MoeExpert::Low);
        });
        assert_field_changes_identity!("adapter order", |spec: &mut LoadSpec| {
            spec.adapters.swap(0, 1);
        });
        assert_field_changes_identity!("PiD checkpoint", |spec: &mut LoadSpec| {
            spec.pid.as_mut().unwrap().checkpoint =
                WeightsSource::File(PathBuf::from("/load/other-pid.safetensors"));
        });
        assert_field_changes_identity!("PiD Gemma", |spec: &mut LoadSpec| {
            spec.pid.as_mut().unwrap().gemma =
                WeightsSource::Dir(PathBuf::from("/load/other-gemma"));
        });
        assert_field_changes_identity!("identity encoder", |spec: &mut LoadSpec| {
            spec.identity.as_mut().unwrap().encoder = None;
        });
        assert_field_changes_identity!("identity EVA", |spec: &mut LoadSpec| {
            spec.identity.as_mut().unwrap().eva = None;
        });
        assert_field_changes_identity!("identity face directory", |spec: &mut LoadSpec| {
            spec.identity.as_mut().unwrap().face_dir = None;
        });
        assert_field_changes_identity!("text encoder", |spec: &mut LoadSpec| {
            spec.text_encoder = None;
        });
        assert_field_changes_identity!("component key", |spec: &mut LoadSpec| {
            let original_index = spec
                .components
                .keys()
                .position(|key| key == "vae")
                .expect("vae component position");
            let source = spec.components.remove("vae").unwrap();
            spec.components.insert("vae_v2".to_owned(), source);
            let renamed_index = spec
                .components
                .keys()
                .position(|key| key == "vae_v2")
                .expect("renamed VAE component position");
            assert_eq!(
                original_index, renamed_index,
                "the component-key mutation must preserve source order"
            );
        });
        assert_field_changes_identity!("component source", |spec: &mut LoadSpec| {
            spec.components.insert(
                "vae".to_owned(),
                WeightsSource::File(PathBuf::from("/load/other-vae.safetensors")),
            );
        });

        let policy_only = base
            .clone()
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization);
        assert_eq!(
            identity,
            LoadIdentity::from_load_spec("provider", &policy_only),
            "only execution policy is excluded from load identity"
        );
    }

    // sc-8841 (F-039): the fingerprint helper is the core of the fix — it must report a DIFFERENT
    // value when a file at the same path changes (size or mtime), and `Unavailable` (a distinct,
    // cache-missing value) when the path can't be stat'd.
    #[test]
    fn fingerprint_tracks_content_change_and_missing_files() {
        use std::io::Write;
        use std::time::SystemTime;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("weights.safetensors");
        std::fs::write(&path, b"original").expect("write original");
        let original = Fingerprint::of(&path);
        assert!(
            matches!(original, Fingerprint::Present { .. }),
            "an existing file must fingerprint as Present, got {original:?}"
        );
        // Re-stat with no change: same fingerprint → the common case still hits the cache.
        assert_eq!(
            original,
            Fingerprint::of(&path),
            "an unchanged file must produce a stable fingerprint (no spurious cache miss)"
        );

        // Grow the file (size changes) — must differ even if the clock granularity hides the mtime.
        {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .expect("open for append");
            f.write_all(b"-more-bytes").expect("append");
        }
        assert_ne!(
            original,
            Fingerprint::of(&path),
            "a size change at the same path must change the fingerprint"
        );

        // mtime sensitivity, proven as a pure value comparison so it does not depend on filesystem
        // timestamp granularity or a coarse system clock: two same-size fingerprints whose mtime
        // differs must NOT compare equal (a same-size overwrite — e.g. a re-convert that lands an
        // identically-sized file — still busts the cache via the mtime).
        let now = SystemTime::now();
        let earlier = Fingerprint::Present {
            size: 4096,
            mtime: Some(now),
        };
        let later = Fingerprint::Present {
            size: 4096,
            mtime: Some(now + Duration::from_secs(120)),
        };
        assert_ne!(
            earlier, later,
            "a bumped mtime at the same size must change the fingerprint"
        );

        // Missing path → Unavailable, distinct from any Present value so a stat error rebuilds
        // rather than serving a stale entry.
        let missing = Fingerprint::of(&dir.path().join("does-not-exist"));
        assert_eq!(missing, Fingerprint::Unavailable);
        assert_ne!(missing, original);
        assert_ne!(missing, earlier);
    }

    fn spec_with_file_in_load_slot(slot: &str, path: PathBuf) -> LoadSpec {
        let source = WeightsSource::File(path.clone());
        let mut spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/base")));
        match slot {
            "weights" => spec.weights = source,
            "control" => spec.control = Some(source),
            "extra_control" => spec.extra_controls.push(source),
            "ip_adapter" => spec.ip_adapter = Some(source),
            "adapter" => {
                spec.adapters = vec![AdapterSpec::new(path, 1.0, AdapterKind::Lora)];
            }
            "pid_checkpoint" => {
                spec.pid = Some(gen_core::PidWeights {
                    checkpoint: source,
                    gemma: WeightsSource::Dir(PathBuf::from("/models/gemma")),
                });
            }
            "pid_gemma" => {
                spec.pid = Some(gen_core::PidWeights {
                    checkpoint: WeightsSource::File(PathBuf::from("/models/pid.safetensors")),
                    gemma: source,
                });
            }
            "identity_encoder" | "identity_eva" | "identity_face" => {
                let mut identity = gen_core::IdentityWeights::default();
                match slot {
                    "identity_encoder" => identity.encoder = Some(source),
                    "identity_eva" => identity.eva = Some(source),
                    "identity_face" => identity.face_dir = Some(source),
                    _ => unreachable!(),
                }
                spec.identity = Some(identity);
            }
            "text_encoder" => spec.text_encoder = Some(source),
            "component" => {
                spec.components.insert("overlay".to_owned(), source);
            }
            _ => panic!("unknown load slot {slot}"),
        }
        spec
    }

    #[test]
    fn every_weight_source_slot_uses_same_path_fingerprints() {
        for slot in [
            "weights",
            "control",
            "extra_control",
            "ip_adapter",
            "adapter",
            "pid_checkpoint",
            "pid_gemma",
            "identity_encoder",
            "identity_eva",
            "identity_face",
            "text_encoder",
            "component",
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("weights.safetensors");
            std::fs::write(&path, b"v1").expect("write v1");
            let before = LoadIdentity::from_load_spec(
                "provider",
                &spec_with_file_in_load_slot(slot, path.clone()),
            );
            std::fs::write(&path, b"version-two-is-longer").expect("write v2");
            let after =
                LoadIdentity::from_load_spec("provider", &spec_with_file_in_load_slot(slot, path));
            assert_ne!(
                before, after,
                "{slot} must invalidate the resident generator when its file is replaced"
            );
        }
    }

    // sc-8841 (F-039): the whole-key oracle. A LoRA re-imported at the SAME path (new bytes, same
    // name) must yield a DIFFERENT cache key so the resident generator reloads instead of silently
    // reusing the stale adapter within the 300 s idle window. An unchanged file must yield the SAME
    // key so the common case keeps hitting the cache (no perf regression from spurious misses).
    #[test]
    fn cache_key_changes_when_adapter_file_is_replaced_at_same_path() {
        use std::io::Write;

        let base_dir = tempfile::tempdir().expect("base tempdir");
        let lora_dir = tempfile::tempdir().expect("lora tempdir");
        let lora_path = lora_dir.path().join("style.safetensors");
        std::fs::write(&lora_path, b"v1-tensors").expect("write lora v1");

        let make_spec = || {
            let mut spec = LoadSpec::new(WeightsSource::Dir(base_dir.path().to_path_buf()));
            spec.adapters = vec![AdapterSpec::new(lora_path.clone(), 0.8, AdapterKind::Lora)];
            spec
        };

        let key_v1 = LoadIdentity::from_load_spec("z_image_turbo", &make_spec());
        // Same file, no change → identical key → cache still hits.
        assert_eq!(
            key_v1,
            LoadIdentity::from_load_spec("z_image_turbo", &make_spec()),
            "an unchanged adapter file must produce an identical cache key (cache hit preserved)"
        );

        // Re-import the LoRA at the same path with new, DIFFERENTLY-SIZED bytes (a re-import writes
        // a fresh file). The size delta alone busts the key regardless of clock granularity; the
        // mtime path is covered as a pure value comparison in `fingerprint_tracks_content_change_*`.
        {
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&lora_path)
                .expect("reopen lora");
            f.write_all(b"v2-completely-different-tensors-and-longer")
                .expect("write lora v2");
        }

        let key_v2 = LoadIdentity::from_load_spec("z_image_turbo", &make_spec());
        assert_ne!(
            key_v1, key_v2,
            "re-importing a LoRA at the same path must change the cache key so the stale adapter \
             is not served from cache"
        );
    }

    /// sc-9092 (epic 9083): the candle-lane A/B quant toggle must MISS the generator cache so the new
    /// tier is loaded rather than the resident one reused. On the candle lane (now routed through the
    /// shared `standard_tier_subdir`, sc-9092) toggling `advanced.mlxQuantize` changes BOTH the resolved
    /// tier subdir (`q4/` ↔ `q8/` ↔ `bf16/`) AND the load `quantize` — either alone flips the key, so a
    /// toggle can never collide with the cached generator (reload-always on toggle, epic 8506). This is
    /// the candle sibling of the MLX A/B behaviour: `LoadIdentity` already keys on both fields.
    #[test]
    fn cache_key_includes_quant_tier_toggle() {
        // q4 tier: `<root>/q4` weights + Q4 load quant.
        let mut q4 = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/lens/q4")));
        q4.quantize = Some(Quant::Q4);
        // q8 tier: `<root>/q8` weights + Q8 load quant (the A/B toggle target).
        let mut q8 = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/lens/q8")));
        q8.quantize = Some(Quant::Q8);
        // bf16 tier: `<root>/bf16` weights, dense (no quant).
        let bf16 = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/lens/bf16")));

        // Every pairwise toggle is a distinct cache entry → a miss → a reload, never a wrong-tier reuse.
        assert_ne!(
            LoadIdentity::from_load_spec("lens", &q4),
            LoadIdentity::from_load_spec("lens", &q8)
        );
        assert_ne!(
            LoadIdentity::from_load_spec("lens", &q8),
            LoadIdentity::from_load_spec("lens", &bf16)
        );
        assert_ne!(
            LoadIdentity::from_load_spec("lens", &q4),
            LoadIdentity::from_load_spec("lens", &bf16)
        );
        // The `quantize` field alone flips the key even if the tier dir were identical — the candle lane
        // has always keyed on it (generator_cache.rs), so the A/B toggle is safe regardless of layout.
        let mut same_dir_q8 = q4.clone();
        same_dir_q8.quantize = Some(Quant::Q8);
        assert_ne!(
            LoadIdentity::from_load_spec("lens", &q4),
            LoadIdentity::from_load_spec("lens", &same_dir_q8)
        );
    }

    #[test]
    fn cache_key_includes_exact_shared_route_identity() {
        let weights = WeightsSource::Dir(PathBuf::from("/models/shared-sdxl"));
        let realvis = LoadSpec::new(weights.clone()).with_resolved_route("realvisxl");
        let lightning = LoadSpec::new(weights).with_resolved_route("realvisxl_lightning");
        assert_ne!(
            LoadIdentity::from_load_spec("sdxl", &realvis),
            LoadIdentity::from_load_spec("sdxl", &lightning),
            "one shared engine must not reuse a sibling catalog route's loaded contract"
        );
    }

    // CI_IMPACT: one pure cache-key/transition regression; enum payloads replace generators,
    // so this executes no model, loads no checkpoint, and creates no CUDA/Metal context.
    #[test]
    fn sdxl_cuda_policy_transitions_reload_without_fragmenting_other_provider_caches() {
        let weights = tempfile::tempdir().expect("SDXL cache identity fixture");
        let base = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()))
            .with_resolved_route("sdxl")
            .with_quant(Quant::Q4);
        let key = |engine_id, policy, candle| {
            LoadIdentity::try_from_load_spec_for_backend(
                engine_id,
                &base.clone().with_offload_policy(policy),
                candle,
            )
            .unwrap()
        };
        let mut cache = CacheThread::new(false);
        let mut loads = 0;
        for (policy, expected_access) in [
            (OffloadPolicy::Resident, CacheAccess::Cold),
            (OffloadPolicy::Resident, CacheAccess::Warm),
            (OffloadPolicy::Sequential, CacheAccess::Cold),
            (OffloadPolicy::Sequential, CacheAccess::Warm),
            (OffloadPolicy::Resident, CacheAccess::Cold),
        ] {
            let access = cache
                .with_model_access(
                    key("sdxl", policy, true),
                    || {
                        loads += 1;
                        Ok(policy)
                    },
                    |loaded_policy, access| {
                        assert_eq!(
                            *loaded_policy, policy,
                            "a cached Sequential loader must not serve a literal Resident endpoint"
                        );
                        Ok(access)
                    },
                    "SDXL pure cache entry disappeared",
                )
                .unwrap();
            assert_eq!(access, expected_access);
        }
        assert_eq!(
            loads, 3,
            "both residency transitions reload, identical policies reuse"
        );
        for (engine_id, candle) in [("flux1_dev", true), ("sdxl", false)] {
            assert_eq!(
                key(engine_id, OffloadPolicy::Resident, candle),
                key(engine_id, OffloadPolicy::Sequential, candle),
                "the CUDA SDXL exception must not alter generic Candle or MLX policy reuse",
            );
        }
    }

    // CI_IMPACT: pure cache-key/transition regression with no model load or GPU context.
    #[test]
    fn starvector_offload_policy_transitions_produce_distinct_cache_keys_and_reload() {
        let weights = tempfile::tempdir().expect("StarVector cache identity fixture");
        let base = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));
        let key = |engine_id, policy, candle| {
            LoadIdentity::try_from_load_spec_for_backend(
                engine_id,
                &base.clone().with_offload_policy(policy),
                candle,
            )
            .unwrap()
        };

        for engine_id in ["starvector_1b", "starvector_8b"] {
            for candle in [false, true] {
                let resident = key(engine_id, OffloadPolicy::Resident, candle);
                let sequential = key(engine_id, OffloadPolicy::Sequential, candle);
                assert_ne!(
                    resident, sequential,
                    "SW-7428: {engine_id} (candle={candle}) Resident and Sequential must not collide"
                );
                assert_eq!(
                    resident.changed_fields(&sequential),
                    vec!["starvector_offload_policy"],
                    "only starvector_offload_policy should differ between Resident and Sequential"
                );
                assert_eq!(
                    sequential,
                    key(engine_id, OffloadPolicy::Sequential, candle),
                    "identical Sequential policy must hit warm"
                );
            }
        }

        let mut cache = CacheThread::new(false);
        let mut loads = 0;
        for (policy, expected_access) in [
            (OffloadPolicy::Resident, CacheAccess::Cold),
            (OffloadPolicy::Resident, CacheAccess::Warm),
            (OffloadPolicy::Sequential, CacheAccess::Cold),
            (OffloadPolicy::Sequential, CacheAccess::Warm),
            (OffloadPolicy::Resident, CacheAccess::Cold),
        ] {
            let access = cache
                .with_model_access(
                    key("starvector_8b", policy, false),
                    || {
                        loads += 1;
                        Ok(policy)
                    },
                    |loaded_policy, access| {
                        assert_eq!(
                            *loaded_policy, policy,
                            "cached StarVector policy must match requested residency"
                        );
                        Ok(access)
                    },
                    "StarVector pure cache entry disappeared",
                )
                .unwrap();
            assert_eq!(access, expected_access);
        }
        assert_eq!(
            loads, 3,
            "Resident <-> Sequential transitions must reload; matching policy hits warm"
        );
    }

    #[test]
    fn flux2_klein_cache_identity_binds_alias_packed_tier_edit_provider_pid_and_adapter() {
        let root = tempfile::tempdir().expect("Klein cache fixture");
        let tier = |route: &str, name: &str| {
            let path = root.path().join(route).join(name);
            std::fs::create_dir_all(&path).expect("tier dir");
            path
        };
        let base_q4 = LoadSpec::new(WeightsSource::Dir(tier("base", "q4")))
            .with_resolved_route("flux2_klein_9b");
        let base_q8 = LoadSpec::new(WeightsSource::Dir(tier("base", "q8")))
            .with_resolved_route("flux2_klein_9b");
        let kv_q4 = LoadSpec::new(WeightsSource::Dir(tier("kv", "q4")))
            .with_resolved_route("flux2_klein_9b_kv");
        let true_v2 = LoadSpec::new(WeightsSource::Dir(tier("true-v2", "bf16")))
            .with_resolved_route("flux2_klein_9b_true_v2");
        for spec in [&base_q4, &base_q8, &kv_q4, &true_v2] {
            assert_eq!(
                spec.quantize, None,
                "packed artifact tier is a path/route identity, never load-time quantization"
            );
        }
        let identities = [&base_q4, &base_q8, &kv_q4, &true_v2]
            .map(|spec| LoadIdentity::from_load_spec("flux2_klein_9b", spec));
        for left in 0..identities.len() {
            for right in left + 1..identities.len() {
                assert_ne!(identities[left], identities[right]);
            }
        }

        let edit = LoadIdentity::from_load_spec("flux2_klein_9b_edit", &base_q4);
        let kv_edit = LoadIdentity::from_load_spec("flux2_klein_9b_kv_edit", &kv_q4);
        assert_ne!(
            edit, kv_edit,
            "ordinary and KV edit providers cannot share a cache entry"
        );

        let pid_checkpoint = root.path().join("pid.safetensors");
        let adapter = root.path().join("style.safetensors");
        std::fs::write(&pid_checkpoint, b"pid").expect("PiD fixture");
        std::fs::write(&adapter, b"adapter").expect("adapter fixture");
        let with_pid = base_q4.clone().with_pid(
            WeightsSource::File(pid_checkpoint),
            WeightsSource::Dir(tier("pid", "gemma")),
        );
        let with_adapter = base_q4.clone().with_adapters(vec![AdapterSpec::new(
            adapter.clone(),
            0.8,
            AdapterKind::Lora,
        )]);
        let with_lokr =
            base_q4
                .clone()
                .with_adapters(vec![AdapterSpec::new(adapter, 0.8, AdapterKind::Lokr)]);
        assert_ne!(
            LoadIdentity::from_load_spec("flux2_klein_9b", &base_q4),
            LoadIdentity::from_load_spec("flux2_klein_9b", &with_pid)
        );
        assert_ne!(
            LoadIdentity::from_load_spec("flux2_klein_9b", &base_q4),
            LoadIdentity::from_load_spec("flux2_klein_9b", &with_adapter)
        );
        assert_ne!(
            LoadIdentity::from_load_spec("flux2_klein_9b", &with_adapter),
            LoadIdentity::from_load_spec("flux2_klein_9b", &with_lokr),
            "LoRA and LoKr remain distinct executable eager cache compositions"
        );
    }

    #[test]
    fn cache_key_includes_control_and_ip_components() {
        let mut control = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/base")));
        control.control = Some(WeightsSource::File(PathBuf::from(
            "/controls/pose.safetensors",
        )));
        let mut ip = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/base")));
        ip.ip_adapter = Some(WeightsSource::Dir(PathBuf::from("/ip-adapter")));

        assert_ne!(
            LoadIdentity::from_load_spec("sdxl", &control),
            LoadIdentity::from_load_spec("sdxl", &ip)
        );
    }

    #[test]
    fn load_identity_includes_identity_text_encoder_and_named_components() {
        let component_dir = tempfile::tempdir().expect("component tempdir");
        let vae_path = component_dir.path().join("model.safetensors");
        std::fs::write(&vae_path, b"vae").expect("write vae component");
        let base = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/base")));

        let mut identity = base.clone();
        identity.identity = Some(gen_core::IdentityWeights {
            encoder: Some(WeightsSource::File(PathBuf::from(
                "/identity/encoder.safetensors",
            ))),
            eva: Some(WeightsSource::File(PathBuf::from(
                "/identity/eva.safetensors",
            ))),
            face_dir: Some(WeightsSource::Dir(PathBuf::from("/identity/face"))),
        });

        let mut text_encoder = base.clone();
        text_encoder.text_encoder = Some(WeightsSource::Dir(PathBuf::from("/text-encoder")));

        let components = base
            .clone()
            .with_component("tokenizer", WeightsSource::Dir(PathBuf::from("/tokenizer")))
            .with_component("vae", WeightsSource::File(vae_path.clone()));
        let components_reversed = base
            .clone()
            .with_component("vae", WeightsSource::File(vae_path))
            .with_component("tokenizer", WeightsSource::Dir(PathBuf::from("/tokenizer")));

        let base_identity = LoadIdentity::from_load_spec("provider", &base);
        assert_ne!(
            base_identity,
            LoadIdentity::from_load_spec("provider", &identity)
        );
        assert_ne!(
            base_identity,
            LoadIdentity::from_load_spec("provider", &text_encoder)
        );
        assert_ne!(
            base_identity,
            LoadIdentity::from_load_spec("provider", &components)
        );
        assert_eq!(
            LoadIdentity::from_load_spec("provider", &components),
            LoadIdentity::from_load_spec("provider", &components_reversed),
            "component insertion order must not perturb load identity"
        );
    }

    #[test]
    fn pulid_cache_identity_binds_route_tier_and_each_identity_component() {
        let root = tempfile::tempdir().expect("PuLID cache fixture");
        let base = root.path().join("base-q4");
        let face = root.path().join("face");
        let other_face = root.path().join("other-face");
        std::fs::create_dir_all(&base).expect("base dir");
        std::fs::create_dir_all(&face).expect("face dir");
        std::fs::create_dir_all(&other_face).expect("other face dir");
        let encoder = root.path().join("pulid.safetensors");
        let other_encoder = root.path().join("other-pulid.safetensors");
        let eva = root.path().join("eva.safetensors");
        let other_eva = root.path().join("other-eva.safetensors");
        for (path, bytes) in [
            (&encoder, b"pulid".as_slice()),
            (&other_encoder, b"other-pulid".as_slice()),
            (&eva, b"eva".as_slice()),
            (&other_eva, b"other-eva".as_slice()),
        ] {
            std::fs::write(path, bytes).expect("identity component");
        }
        let exact = || {
            let mut spec = LoadSpec::new(WeightsSource::Dir(base.clone()))
                .with_quant(Quant::Q4)
                .with_resolved_route("pulid_flux_dev");
            spec.identity = Some(gen_core::IdentityWeights {
                encoder: Some(WeightsSource::File(encoder.clone())),
                eva: Some(WeightsSource::File(eva.clone())),
                face_dir: Some(WeightsSource::Dir(face.clone())),
            });
            spec
        };
        let key = LoadIdentity::from_load_spec("pulid_flux", &exact());
        assert_eq!(key, LoadIdentity::from_load_spec("pulid_flux", &exact()));

        let mut crossed_route = exact();
        crossed_route.resolved_route = Some("flux_dev".to_owned());
        let mut crossed_tier = exact();
        crossed_tier.quantize = Some(Quant::Q8);
        let mut crossed_encoder = exact();
        crossed_encoder.identity.as_mut().expect("identity").encoder =
            Some(WeightsSource::File(other_encoder));
        let mut crossed_eva = exact();
        crossed_eva.identity.as_mut().expect("identity").eva = Some(WeightsSource::File(other_eva));
        let mut crossed_face = exact();
        crossed_face.identity.as_mut().expect("identity").face_dir =
            Some(WeightsSource::Dir(other_face));
        for (label, crossed) in [
            ("route", crossed_route),
            ("tier", crossed_tier),
            ("PuLID encoder", crossed_encoder),
            ("EVA", crossed_eva),
            ("face stack", crossed_face),
        ] {
            assert_ne!(
                key,
                LoadIdentity::from_load_spec("pulid_flux", &crossed),
                "{label} must be cache-distinct"
            );
        }
    }

    #[test]
    fn load_identity_fingerprints_named_component_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let component = dir.path().join("component.safetensors");
        std::fs::write(&component, b"v1").expect("write component v1");

        let make_spec = || {
            LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/base")))
                .with_component("optional_overlay", WeightsSource::File(component.clone()))
        };
        let before = LoadIdentity::from_load_spec("provider", &make_spec());
        std::fs::write(&component, b"version-two-is-longer").expect("write component v2");
        let after = LoadIdentity::from_load_spec("provider", &make_spec());

        assert_ne!(
            before, after,
            "replacing a named component at the same path must invalidate the resident generator"
        );
    }

    #[test]
    fn cache_key_includes_text_encoder_substitution() {
        let base = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/base")));
        let first = base
            .clone()
            .with_text_encoder(WeightsSource::Dir(PathBuf::from("/encoders/qwen-a")));
        let second = base
            .clone()
            .with_text_encoder(WeightsSource::File(PathBuf::from(
                "/encoders/qwen-b.safetensors",
            )));

        assert_ne!(
            LoadIdentity::from_load_spec("z_image_turbo", &base),
            LoadIdentity::from_load_spec("z_image_turbo", &first)
        );
        assert_ne!(
            LoadIdentity::from_load_spec("z_image_turbo", &first),
            LoadIdentity::from_load_spec("z_image_turbo", &second)
        );
    }

    #[test]
    fn cache_key_includes_every_prepared_encoder_companion() {
        let dir = tempfile::tempdir().expect("tempdir");
        let selected = dir.path().join("selected-encoder");
        let tokenizer = selected.join("tokenizer");
        std::fs::create_dir_all(&tokenizer).expect("create selected encoder");
        let shard = selected.join("model-00001-of-00001.safetensors");
        let config = selected.join("config.json");
        let tokenizer_json = tokenizer.join("tokenizer.json");
        std::fs::write(&shard, b"shard-v1").expect("write shard");
        std::fs::write(&config, br#"{"model_type":"qwen3"}"#).expect("write config");
        std::fs::write(&tokenizer_json, br#"{"model":{"vocab":{}}}"#).expect("write tokenizer");

        let make_spec = || {
            let mut spec = LoadSpec::new(WeightsSource::Dir(dir.path().join("base")))
                .with_text_encoder(WeightsSource::Dir(selected.clone()));
            spec.prepare_with_file_pins(
                [&shard, &config, &tokenizer_json]
                    .into_iter()
                    .map(|path| PinnedWeightsFile::pin(path).expect("pin encoder receipt")),
            )
            .expect("prepare exact encoder receipt");
            spec
        };

        let prepared_v1 = make_spec();
        let key_v1 = LoadIdentity::try_from_load_spec("qwen_image", &prepared_v1)
            .expect("first prepared encoder identity");
        assert_eq!(key_v1.prepared_files.len(), 3);

        std::fs::write(&config, br#"{"model_type":"qwen3","revision":2}"#).expect("replace config");
        LoadIdentity::try_from_load_spec("qwen_image", &prepared_v1)
            .expect_err("a mutated companion must fail before a warm cache lookup");

        let key_v2 = LoadIdentity::try_from_load_spec("qwen_image", &make_spec())
            .expect("replacement receipt identity");
        assert_ne!(
            key_v1, key_v2,
            "changing only the encoder config must invalidate the warm generator"
        );

        std::fs::write(&tokenizer_json, br#"{"model":{"vocab":{"replacement":1}}}"#)
            .expect("replace tokenizer");
        let key_v3 = LoadIdentity::try_from_load_spec("qwen_image", &make_spec())
            .expect("replacement tokenizer identity");
        assert_ne!(
            key_v2, key_v3,
            "changing only the selected tokenizer must invalidate the warm generator"
        );
    }

    #[test]
    fn cache_key_fingerprints_primary_file_and_named_companions() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dit = dir.path().join("dit.safetensors");
        let vae = dir.path().join("vae.safetensors");
        std::fs::write(&dit, b"dit-v1").expect("write dit");
        std::fs::write(&vae, b"vae-v1").expect("write vae");
        let make_spec = || {
            LoadSpec::new(WeightsSource::File(dit.clone()))
                .with_component(
                    gen_core::BASE_SNAPSHOT_COMPONENT,
                    WeightsSource::Dir(dir.path().join("base")),
                )
                .with_component(
                    gen_core::COMFYUI_VAE_COMPONENT,
                    WeightsSource::File(vae.clone()),
                )
        };

        let original = LoadIdentity::from_load_spec("qwen_image", &make_spec());
        assert_eq!(
            original,
            LoadIdentity::from_load_spec("qwen_image", &make_spec()),
            "an unchanged imported assembly must hit the cache"
        );
        std::fs::write(&vae, b"vae-v2-with-different-size").expect("replace vae");
        let companion_changed = LoadIdentity::from_load_spec("qwen_image", &make_spec());
        assert_ne!(
            original, companion_changed,
            "replacing a named companion must invalidate the imported generator"
        );
        std::fs::write(&dit, b"dit-v2-with-different-size").expect("replace dit");
        assert_ne!(
            companion_changed,
            LoadIdentity::from_load_spec("qwen_image", &make_spec()),
            "replacing the primary File must invalidate the imported generator"
        );
    }

    #[cfg(unix)]
    #[test]
    fn cache_keys_detect_same_metadata_symlink_retarget_for_files_and_adapters() {
        use std::fs::{File, FileTimes};
        use std::os::unix::fs::symlink;
        use std::time::{Duration, SystemTime};

        let dir = tempfile::tempdir().expect("tempdir");
        let first = dir.path().join("blob-a");
        let second = dir.path().join("blob-b");
        let selected = dir.path().join("model.safetensors");
        std::fs::write(&first, b"same-size-a").expect("write first blob");
        std::fs::write(&second, b"same-size-b").expect("write second blob");

        // Reproduce the collision the old target-only `(len, mtime)` fingerprint could not see.
        let common_mtime = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let times = FileTimes::new().set_modified(common_mtime);
        File::options()
            .write(true)
            .open(&first)
            .expect("open first blob")
            .set_times(times)
            .expect("set first mtime");
        File::options()
            .write(true)
            .open(&second)
            .expect("open second blob")
            .set_times(times)
            .expect("set second mtime");

        symlink(&first, &selected).expect("link first blob");
        let legacy_first = Fingerprint::of(&selected);
        let make_file_spec = || LoadSpec::new(WeightsSource::File(selected.clone()));
        let make_adapter_spec = || {
            let mut spec = LoadSpec::new(WeightsSource::Dir(dir.path().join("base-snapshot")));
            spec.adapters = vec![AdapterSpec::new(selected.clone(), 0.8, AdapterKind::Lora)];
            spec
        };
        let first_file_key = LoadIdentity::from_load_spec("krea_2_turbo", &make_file_spec());
        let first_adapter_key = LoadIdentity::from_load_spec("krea_2_turbo", &make_adapter_spec());

        std::fs::remove_file(&selected).expect("remove first link");
        symlink(&second, &selected).expect("link second blob");
        let legacy_second = Fingerprint::of(&selected);
        assert_eq!(
            legacy_first, legacy_second,
            "fixture must collide under the former target-only length/mtime fingerprint"
        );
        assert_ne!(
            first_file_key,
            LoadIdentity::from_load_spec("krea_2_turbo", &make_file_spec()),
            "retargeting the lexical checkpoint link must invalidate the resident generator"
        );
        assert_ne!(
            first_adapter_key,
            LoadIdentity::from_load_spec("krea_2_turbo", &make_adapter_spec()),
            "retargeting an adapter link must invalidate the resident generator"
        );
    }

    #[test]
    fn prepared_cache_identity_is_exact_for_warm_cold_stale_and_every_file_slot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("weights.safetensors");
        std::fs::write(&path, b"prepared-v1").expect("write v1");
        let pin_v1 = PinnedWeightsFile::pin(&path).expect("pin v1");

        let mut spec = LoadSpec::new(WeightsSource::File(path.clone()));
        spec.control = Some(WeightsSource::File(path.clone()));
        spec.extra_controls = vec![WeightsSource::File(path.clone())];
        spec.ip_adapter = Some(WeightsSource::File(path.clone()));
        spec.adapters = vec![AdapterSpec::new(path.clone(), 0.8, AdapterKind::Lora)];
        spec.pid = Some(gen_core::PidWeights {
            checkpoint: WeightsSource::File(path.clone()),
            gemma: WeightsSource::File(path.clone()),
        });
        spec.identity = Some(gen_core::IdentityWeights {
            encoder: Some(WeightsSource::File(path.clone())),
            eva: Some(WeightsSource::File(path.clone())),
            face_dir: Some(WeightsSource::File(path.clone())),
        });
        spec.text_encoder = Some(WeightsSource::File(path.clone()));
        spec.components
            .insert("overlay".to_owned(), WeightsSource::File(path.clone()));
        spec.prepare_with_file_pins([pin_v1.clone()])
            .expect("one deduplicated token covers every identical lexical File slot");

        let key_v1 = LoadIdentity::try_from_load_spec("provider", &spec).expect("cold key v1");
        assert_eq!(
            key_v1,
            LoadIdentity::try_from_load_spec("provider", &spec).expect("unchanged warm key"),
            "an unchanged prepared token is a warm cache identity"
        );
        let assert_exact = |source: &CacheWeightsSource| match source {
            CacheWeightsSource::File(_, identity) => match identity.as_ref() {
                CacheFileIdentity::Prepared(stored) => assert_eq!(
                    stored, &pin_v1,
                    "cache stores the full exact prepared token"
                ),
                other => panic!("expected prepared File identity, got {other:?}"),
            },
            other => panic!("expected File identity, got {other:?}"),
        };
        assert_exact(&key_v1.weights);
        assert_exact(key_v1.control.as_ref().expect("control"));
        assert_exact(&key_v1.extra_controls[0]);
        assert_exact(key_v1.ip_adapter.as_ref().expect("ip adapter"));
        assert!(matches!(
            &key_v1.adapters[0].fingerprint,
            CacheFileIdentity::Prepared(stored) if stored == &pin_v1
        ));
        let (pid_checkpoint, pid_gemma) = key_v1.pid.as_ref().expect("pid");
        assert_exact(pid_checkpoint);
        assert_exact(pid_gemma);
        let identity = key_v1.identity.as_ref().expect("identity");
        assert_exact(identity.encoder.as_ref().expect("identity encoder"));
        assert_exact(identity.eva.as_ref().expect("identity eva"));
        assert_exact(identity.face_dir.as_ref().expect("identity face"));
        assert_exact(key_v1.text_encoder.as_ref().expect("text encoder"));
        assert_exact(&key_v1.components[0].1);
        assert_eq!(key_v1.prepared_files, vec![pin_v1.clone()]);

        std::fs::write(&path, b"prepared-v2-is-longer").expect("replace weights");
        LoadIdentity::try_from_load_spec("provider", &spec)
            .expect_err("a stale prepared identity fails closed instead of falling back to re-pin");

        let pin_v2 = PinnedWeightsFile::pin(&path).expect("pin v2");
        // Prepared mode is intentionally sticky, so build the same load shape afresh for the new
        // file identity rather than attempting to replace a finalized token set.
        let mut new_spec = LoadSpec::new(WeightsSource::File(path.clone()));
        new_spec.control = Some(WeightsSource::File(path.clone()));
        new_spec.extra_controls = vec![WeightsSource::File(path.clone())];
        new_spec.ip_adapter = Some(WeightsSource::File(path.clone()));
        new_spec.adapters = vec![AdapterSpec::new(path.clone(), 0.8, AdapterKind::Lora)];
        new_spec.pid = Some(gen_core::PidWeights {
            checkpoint: WeightsSource::File(path.clone()),
            gemma: WeightsSource::File(path.clone()),
        });
        new_spec.identity = Some(gen_core::IdentityWeights {
            encoder: Some(WeightsSource::File(path.clone())),
            eva: Some(WeightsSource::File(path.clone())),
            face_dir: Some(WeightsSource::File(path.clone())),
        });
        new_spec.text_encoder = Some(WeightsSource::File(path.clone()));
        new_spec
            .components
            .insert("overlay".to_owned(), WeightsSource::File(path));
        new_spec
            .prepare_with_file_pins([pin_v2])
            .expect("new request prepares the new source identity");
        let key_v2 = LoadIdentity::try_from_load_spec("provider", &new_spec).expect("cold key v2");
        assert_ne!(key_v1, key_v2, "the replacement is a cold cache identity");
    }

    #[test]
    fn prepared_directory_members_participate_in_cache_identity() {
        use std::fs::{File, FileTimes};
        use std::time::{Duration, SystemTime};

        let root = tempfile::tempdir().expect("temp dir");
        let transformer = root.path().join("transformer");
        std::fs::create_dir(&transformer).expect("create transformer dir");
        let config = transformer.join("config.json");
        let weights = transformer.join("diffusion_pytorch_model.safetensors");
        std::fs::write(&config, b"{\"kind\":\"mage\"}").expect("write config");
        std::fs::write(&weights, b"weights-v1").expect("write weights");
        let initial_mtime = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let replacement_mtime = initial_mtime + Duration::from_secs(120);
        let set_weights_mtime = |mtime| {
            File::options()
                .write(true)
                .open(&weights)
                .expect("open weights for timestamp fixture")
                .set_times(FileTimes::new().set_modified(mtime))
                .expect("set weights timestamp");
        };
        set_weights_mtime(initial_mtime);
        let original_metadata = std::fs::metadata(&weights).expect("original metadata");

        let make_spec = || {
            let mut spec = LoadSpec::new(WeightsSource::Dir(transformer.clone()));
            spec.prepare_with_file_pins([
                PinnedWeightsFile::pin(&config).expect("pin config"),
                PinnedWeightsFile::pin(&weights).expect("pin weights"),
            ])
            .expect("prepare directory members");
            spec
        };
        let key_v1 = LoadIdentity::try_from_load_spec("mage_flow_base", &make_spec())
            .expect("first directory identity");
        match &key_v1.weights {
            CacheWeightsSource::Dir(_, _, members) => assert_eq!(members.len(), 2),
            other => panic!("expected prepared directory identity, got {other:?}"),
        }

        std::fs::write(&weights, b"weights-v2").expect("replace child in place");
        // Preserve the same-size overwrite while making the metadata change deterministic:
        // two immediate writes can share both mtime and ctime on a coarse clock.
        set_weights_mtime(replacement_mtime);
        let replacement_metadata = std::fs::metadata(&weights).expect("replacement metadata");
        assert_eq!(original_metadata.len(), replacement_metadata.len());
        assert_ne!(
            original_metadata.modified().expect("original mtime"),
            replacement_metadata.modified().expect("replacement mtime"),
            "the same-size replacement fixture must have a distinct mtime"
        );
        let key_v2 = LoadIdentity::try_from_load_spec("mage_flow_base", &make_spec())
            .expect("replacement directory identity");
        assert_ne!(
            key_v1, key_v2,
            "a child-file replacement must invalidate a warm directory generator"
        );
    }

    // -------------------------------------------------------------------------
    // Backend-neutral acceptance seam (epic 3720, sc-3724). A pure-`gen_core`
    // `Generator` injected through the cache's explicit loader seam. It links NO tensor backend,
    // so these tests run on Linux/Windows AND macOS, proving
    // the load→progress→cancel→output contract that `with_cached_generator` is the production seam
    // for without mutating process-global discovery state.
    struct StubGenerator {
        descriptor: gen_core::ModelDescriptor,
        /// The per-instance memory contract this stub publishes, if any. sc-18317 reads staged-residency
        /// support from HERE rather than from the descriptor, because the descriptor bit is static
        /// per-engine while rebuildability is a property of the loaded instance.
        contract: Option<gen_core::MemoryProviderContract>,
    }

    impl Generator for StubGenerator {
        fn descriptor(&self) -> &gen_core::ModelDescriptor {
            &self.descriptor
        }

        fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
            self.contract.as_ref()
        }

        fn validate(&self, _req: &gen_core::GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            req: &gen_core::GenerationRequest,
            on_progress: &mut dyn FnMut(gen_core::Progress),
        ) -> gen_core::Result<gen_core::GenerationOutput> {
            on_progress(gen_core::Progress::Step {
                current: 1,
                total: 2,
            });
            if req.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
            on_progress(gen_core::Progress::Step {
                current: 2,
                total: 2,
            });
            Ok(gen_core::GenerationOutput::Images(vec![gen_core::Image {
                width: 2,
                height: 2,
                pixels: vec![0u8; 12],
            }]))
        }
    }

    fn stub_descriptor() -> gen_core::ModelDescriptor {
        gen_core::ModelDescriptor {
            id: "sc3724_stub",
            family: "test",
            backend: "stub",
            modality: gen_core::Modality::Image,
            capabilities: gen_core::Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            required_components: &[],
            control_kinds: None,
        }
    }

    fn stub_load(_spec: &gen_core::LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
        Ok(Box::new(StubGenerator {
            descriptor: stub_descriptor(),
            contract: None,
        }))
    }

    fn stub_cache_key() -> LoadIdentity {
        let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/stub")));
        LoadIdentity::from_load_spec("sc3724_stub", &spec)
    }

    /// Seed the generic cache with a resident stub generator (the test replacement for directly
    /// assigning the old `GeneratorCache.entry`, now that the entry lives in `cache_thread`).
    fn seed_stub_entry(cache: &mut GeneratorCache) {
        cache.install(
            stub_cache_key(),
            CachedGenerator {
                generator: Box::new(StubGenerator {
                    descriptor: stub_descriptor(),
                    contract: None,
                }),
                loaded_policy: ExecutionPolicy {
                    offload_policy: OffloadPolicy::Resident,
                    load_shape: LoadShape::EagerMaterialization,
                    load_shape_declaration_result: LoadShapeDeclarationResult::NotEvaluated,
                },
                external_committed_bytes: 0,
                reclaimable_weight_bytes: 0,
                provider_resident_bytes: 0,
            },
        );
    }

    #[cfg(native_lane)]
    #[tokio::test]
    async fn preparation_panic_aborts_before_cache_eviction_or_local_drop() {
        if let Some(dir) = std::env::var_os("SCENEWORKS_PREPARE_PANIC_CHILD") {
            let dir = PathBuf::from(dir);
            crate::generator_panic::install(Some(dir.join("diagnostic")));
            let (cache, _owner) = GeneratorCacheHandle::isolated();
            let (seed_tx, seed_rx) = std::sync::mpsc::channel();
            cache
                .worker
                .send(Box::new(move |resident| {
                    seed_stub_entry(resident);
                    seed_tx.send(()).unwrap();
                }))
                .unwrap();
            seed_rx.recv().unwrap();
            struct DropMarker(PathBuf);
            impl Drop for DropMarker {
                fn drop(&mut self) {
                    std::fs::write(&self.0, b"dropped").unwrap();
                }
            }
            let marker = dir.join("dropped");
            let result = with_cached_generator_for_request_using_cache_prepared(
                cache,
                "sc3724_stub",
                LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/stub"))),
                "prepare panic proof",
                move || -> WorkerResult<()> {
                    let _local = DropMarker(marker);
                    panic!("owner preparation fault");
                },
                |_engine_id, spec| stub_load(spec),
                |_generator, _state, _policy, _warm, _external, _resident, ()| Ok(()),
            )
            .await;
            std::fs::write(dir.join("caught"), format!("{result:?}")).unwrap();
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "generator_cache::tests::preparation_panic_aborts_before_cache_eviction_or_local_drop", "--nocapture"])
            .env("SCENEWORKS_PREPARE_PANIC_CHILD", dir.path())
            .output()
            .unwrap();
        assert!(!output.status.success());
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(
                output.status.signal(),
                Some(6),
                "owner preparation must abort"
            );
        }
        assert!(
            !dir.path().join("caught").exists(),
            "prepare catch path must not run"
        );
        assert!(
            !dir.path().join("dropped").exists(),
            "owner locals must not unwind"
        );
        assert_eq!(
            crate::generator_panic::read_diagnostic(&dir.path().join("diagnostic")).as_deref(),
            Some("owner preparation fault")
        );
    }

    #[test]
    fn generator_cache_idle_timeout_defaults_parses_and_disables() {
        assert_eq!(
            generator_cache_idle_timeout(None),
            Some(Duration::from_secs(DEFAULT_GENERATOR_CACHE_IDLE_SECONDS))
        );
        assert_eq!(
            generator_cache_idle_timeout(Some("")),
            Some(Duration::from_secs(DEFAULT_GENERATOR_CACHE_IDLE_SECONDS))
        );
        assert_eq!(
            generator_cache_idle_timeout(Some("not-a-number")),
            Some(Duration::from_secs(DEFAULT_GENERATOR_CACHE_IDLE_SECONDS))
        );
        assert_eq!(generator_cache_idle_timeout(Some("0")), None);
        assert_eq!(
            generator_cache_idle_timeout(Some("42")),
            Some(Duration::from_secs(42))
        );
    }

    #[test]
    fn warm_hit_keeps_cold_load_policy_and_provider_delta_but_gets_fresh_access_state() {
        use std::cell::Cell;
        let mut cache = GeneratorCache::new(false);
        let loads = Cell::new(0);
        let key = stub_cache_key();
        let run = |cache: &mut GeneratorCache| {
            cache
                .with_model_access(
                    key.clone(),
                    || {
                        loads.set(loads.get() + 1);
                        Ok(CachedGenerator {
                            generator: Box::new(StubGenerator {
                                descriptor: stub_descriptor(),
                                contract: None,
                            }),
                            loaded_policy: ExecutionPolicy {
                                offload_policy: OffloadPolicy::Sequential,
                                load_shape: LoadShape::DeferredMaterialization,
                                load_shape_declaration_result:
                                    LoadShapeDeclarationResult::NotEvaluated,
                            },
                            external_committed_bytes: 0,
                            reclaimable_weight_bytes: 0,
                            provider_resident_bytes: 20,
                        })
                    },
                    |cached, access| {
                        Ok((access, cached.loaded_policy, cached.provider_resident_bytes))
                    },
                    "missing",
                )
                .unwrap()
        };

        assert_eq!(
            run(&mut cache),
            (
                CacheAccess::Cold,
                ExecutionPolicy {
                    offload_policy: OffloadPolicy::Sequential,
                    load_shape: LoadShape::DeferredMaterialization,
                    load_shape_declaration_result: LoadShapeDeclarationResult::NotEvaluated,
                },
                20
            )
        );
        assert_eq!(
            run(&mut cache),
            (
                CacheAccess::Warm,
                ExecutionPolicy {
                    offload_policy: OffloadPolicy::Sequential,
                    load_shape: LoadShape::DeferredMaterialization,
                    load_shape_declaration_result: LoadShapeDeclarationResult::NotEvaluated,
                },
                20
            )
        );
        assert_eq!(loads.get(), 1, "geometry-independent key loads only once");
    }

    #[derive(Clone, Default)]
    struct Capture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for Capture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Capture {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).expect("utf-8 tracing")
        }
    }

    /// A cache worker whose events are captured at INFO, so both the granted (info) and the refused
    /// (warn) warm-policy decisions are observable through one seam.
    fn start_capturing_cache_worker(
    ) -> (mpsc::Sender<GeneratorJob>, Capture, thread::JoinHandle<()>) {
        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let capture = Capture::default();
        let writer = capture.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .with_writer(move || writer.clone())
            .with_ansi(false)
            .with_target(false)
            .without_time()
            .finish();
        let dispatch = tracing::Dispatch::new(subscriber);
        let worker = thread::spawn(move || {
            tracing::dispatcher::with_default(&dispatch, || run_generator_cache_worker(rx, None))
        });
        (tx, capture, worker)
    }

    #[tokio::test]
    async fn prepared_request_keeps_plan_load_run_and_cancel_on_one_owner_turn() {
        use std::sync::{Arc, Mutex};

        let (tx, _capture, worker) = start_capturing_cache_worker();
        let cache = GeneratorCacheHandle {
            worker: tx.clone(),
            evict_transform: false,
        };
        let weights = tempfile::tempdir().expect("weights tempdir");
        let spec = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));
        let trace = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let prepare_trace = Arc::clone(&trace);
        let load_trace = Arc::clone(&trace);
        let run_trace = Arc::clone(&trace);
        let first = tokio::spawn(async move {
            with_cached_generator_for_request_using_cache_prepared(
                cache,
                "sc3724_stub",
                spec,
                "stub load",
                move || {
                    prepare_trace.lock().unwrap().push("prepare");
                    ready_tx
                        .send(thread::current().id())
                        .expect("tell caller owner id");
                    release_rx.recv().expect("release preparation");
                    Ok(7_u32)
                },
                move |_id, spec| {
                    load_trace.lock().unwrap().push("load");
                    staging_stub_load(spec)
                },
                move |_, _, _, warm, _, _, plan| {
                    warm.decline(
                        crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory,
                    );
                    assert_eq!(plan, 7);
                    run_trace.lock().unwrap().push("run");
                    Ok(())
                },
            )
            .await
        });
        let owner_id = ready_rx.await.expect("preparation started");
        let queued_trace = Arc::clone(&trace);
        let (other_done_tx, other_done_rx) = tokio::sync::oneshot::channel();
        tx.send(Box::new(move |_cache| {
            assert_eq!(thread::current().id(), owner_id);
            queued_trace.lock().unwrap().push("other job");
            let _ = other_done_tx.send(());
        }))
        .expect("queue competing job");
        release_tx.send(()).expect("release first request");
        first.await.expect("first task").expect("first request");
        other_done_rx.await.expect("competing job completed");
        assert_eq!(
            *trace.lock().unwrap(),
            ["prepare", "load", "run", "other job"]
        );

        // A cancellation during owner preparation refuses the load while the next queue command
        // remains behind this request. No backend object is created for the canceled request.
        let cancel = gen_core::CancelFlag::new();
        let (cancel_ready_tx, cancel_ready_rx) = tokio::sync::oneshot::channel();
        let (cancel_release_tx, cancel_release_rx) = mpsc::channel();
        let cancel_for_prepare = cancel.clone();
        let canceled_trace = Arc::clone(&trace);
        let canceled = tokio::spawn(async move {
            let (request_tx, request_rx) = mpsc::channel::<GeneratorJob>();
            let owner = thread::spawn(move || run_generator_cache_worker(request_rx, None));
            let result = with_cached_generator_for_request_using_cache_prepared(
                GeneratorCacheHandle {
                    worker: request_tx.clone(),
                    evict_transform: false,
                },
                "sc3724_stub",
                LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf())),
                "stub load",
                move || {
                    canceled_trace.lock().unwrap().push("cancel prepare");
                    cancel_ready_tx.send(()).expect("signal cancellation seam");
                    cancel_release_rx.recv().expect("release cancellation seam");
                    if cancel_for_prepare.is_cancelled() {
                        return Err(WorkerError::Canceled("canceled before load".to_owned()));
                    }
                    Ok(())
                },
                |_id, _spec| panic!("canceled request must not load"),
                |_, _, _, _, _, _, ()| -> WorkerResult<()> {
                    panic!("canceled request must not run")
                },
            )
            .await;
            drop(request_tx);
            owner.join().expect("canceled owner exits");
            result
        });
        cancel_ready_rx.await.expect("cancellation seam reached");
        cancel.cancel();
        cancel_release_tx
            .send(())
            .expect("release canceled request");
        assert!(matches!(
            canceled.await.expect("canceled task"),
            Err(WorkerError::Canceled(_))
        ));
        assert_eq!(trace.lock().unwrap().last(), Some(&"cancel prepare"));
        drop(tx);
        worker.join().expect("cache owner exits");
    }

    /// A stub that attests the staged-residency lifecycle, which is what makes a warm switch
    /// grantable at all (`OffloadPolicy::Sequential` is advisory in gen-core).
    pub(super) fn staging_stub_load(
        _spec: &gen_core::LoadSpec,
    ) -> gen_core::Result<Box<dyn Generator>> {
        let mut descriptor = stub_descriptor();
        descriptor.capabilities.supports_sequential_offload = true;
        // The descriptor bit alone is NOT what sc-18317 consults — a granted switch needs the loaded
        // instance's own contract to declare staged residency implemented, because the descriptor is
        // static per-engine while rebuildability is per-instance. Publish one that does.
        let mut contract = gen_core::MemoryProviderContract::compatibility_default(
            "sc3724_stub",
            gen_core::MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: false,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: false,
                cache_eviction: true,
            },
        );
        for capability in &mut contract.strategies {
            if capability.strategy == gen_core::MemoryStrategy::StagedResidency {
                capability.support = gen_core::MemoryStrategySupport::Implemented;
            }
        }
        Ok(Box::new(StubGenerator {
            descriptor,
            contract: Some(contract),
        }))
    }

    /// The transform-eviction seam for tests on a local cache worker: never touches the
    /// process-global transform cache another test may be asserting on.
    fn no_transform_eviction() -> std::future::Ready<WorkerResult<bool>> {
        std::future::ready(Ok(false))
    }

    /// sc-25683: one resident engine across the generator and transform caches — a generator load
    /// first drops a resident restoration transform (the transform side's cold load evicts the
    /// generator; see `transform_cache`).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_generator_load_evicts_a_resident_transform() {
        // A dedicated transform cache: the eviction is the injected seam, so no other test's
        // generator load can race this one through the process-global transform cache.
        let export = tempfile::tempdir().expect("export tempdir");
        let transforms =
            crate::transform_cache::IsolatedTransformCache::with_stub(export.path()).await;
        assert!(transforms.resident().await);

        let (tx, _capture, _worker) = start_capturing_cache_worker();
        let weights = tempfile::tempdir().expect("weights tempdir");
        with_cached_generator_for_request_using_on(
            &tx,
            transforms.evict(),
            "sc3724_stub",
            LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf())),
            "stub load",
            |_id, spec| staging_stub_load(spec),
            |_, _, _, warm_policy: crate::execution_planner::WarmPolicyProposal, _, _| {
                warm_policy.decline(
                    crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory,
                );
                Ok(())
            },
        )
        .await
        .expect("the generator loads");
        assert!(
            !transforms.resident().await,
            "the generator load must evict the resident transform"
        );
    }

    /// sc-18317: a warm hit whose request asks for a strictly tighter execution shape than the load
    /// chose is GRANTED — the provider re-materializes components inside the already-loaded generator
    /// — and the decision is reported exactly once. The previous behavior warned and silently
    /// substituted the cold-load policy, so no caller could tell a granted switch from a dropped one.
    #[tokio::test]
    async fn production_seam_grants_a_tighter_warm_switch_without_constructing_a_generator() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let (tx, capture, worker) = start_capturing_cache_worker();
        let weights = tempfile::tempdir().expect("weights tempdir");
        let resident = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));
        let loaded_policy = ExecutionPolicy::from_load_spec(&resident);
        let staged = resident
            .clone()
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization);
        let requested_staged = ExecutionPolicy::from_load_spec(&staged);
        let loads = Arc::new(AtomicUsize::new(0));

        let cold_loads = Arc::clone(&loads);
        let cold = with_cached_generator_for_request_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            resident,
            "stub load",
            move |_id, spec| {
                cold_loads.fetch_add(1, Ordering::SeqCst);
                staging_stub_load(spec)
            },
            |_,
             cache_state,
             loaded,
             warm_policy: crate::execution_planner::WarmPolicyProposal,
             _,
             _| {
                // The seam no longer logs; the consumer settles. These tests stand in for the MLX
                // planner, whose selection would normally decide the grant outcome.
                let decision = warm_policy.decision();
                let effective = warm_policy.effective_policy();
                warm_policy.settle_with_selection(
                    crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                );
                Ok((cache_state, loaded, effective, decision))
            },
        )
        .await
        .expect("cold request succeeds");

        let warm_loads = Arc::clone(&loads);
        let warm = with_cached_generator_for_request_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            staged,
            "stub load",
            move |_id, spec| {
                warm_loads.fetch_add(1, Ordering::SeqCst);
                staging_stub_load(spec)
            },
            |_,
             cache_state,
             loaded,
             warm_policy: crate::execution_planner::WarmPolicyProposal,
             _,
             _| {
                // The seam no longer logs; the consumer settles. These tests stand in for the MLX
                // planner, whose selection would normally decide the grant outcome.
                let decision = warm_policy.decision();
                let effective = warm_policy.effective_policy();
                warm_policy.settle_with_selection(
                    crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                );
                Ok((cache_state, loaded, effective, decision))
            },
        )
        .await
        .expect("warm request succeeds");

        assert_eq!(
            cold,
            (
                MemoryCacheState::Cold,
                loaded_policy,
                loaded_policy,
                crate::execution_planner::WarmPolicyDecision::Unchanged
            ),
            "a cold load has no switch to decide: it ran under exactly the selected policy"
        );
        assert_eq!(
            warm,
            (
                MemoryCacheState::Warm,
                loaded_policy,
                requested_staged,
                crate::execution_planner::WarmPolicyDecision::Rematerialized
            ),
            "the granted switch must reach the caller as the effective policy, while admission keeps \
             the loaded one"
        );
        assert_eq!(
            loads.load(Ordering::SeqCst),
            1,
            "a granted switch is component re-materialization, never another generator"
        );

        drop(tx);
        worker.join().expect("cache worker exits");
        let text = capture.text();
        assert_eq!(
            text.matches("generator_cache_warm_policy_decision").count(),
            1,
            "exactly one decision event per warm hit: {text:?}"
        );
        for expected in [
            "engine=\"sc3724_stub\"",
            "decision=\"rematerialized\"",
            "reason=\"components_rematerialized_in_place\"",
            "source=\"reopenable\"",
            "loadedOffloadPolicy=Resident",
            "loadedLoadShape=EagerMaterialization",
            "requestedOffloadPolicy=Sequential",
            "requestedLoadShape=DeferredMaterialization",
        ] {
            assert!(text.contains(expected), "missing {expected:?} in {text:?}");
        }
    }

    /// sc-18317 single-file interlock: an imported checkpoint has no re-openable source, so
    /// `gen_core::Residency::resident` answers any staging request with `Error::Unsupported`
    /// part-way through generation. The switch is refused HERE instead and the request still runs.
    #[tokio::test]
    async fn production_seam_refuses_a_warm_switch_on_a_non_reopenable_imported_source() {
        let (tx, capture, worker) = start_capturing_cache_worker();
        let weights = tempfile::tempdir().expect("weights tempdir");
        let checkpoint = weights.path().join("imported.safetensors");
        std::fs::write(&checkpoint, b"imported checkpoint bytes").expect("write checkpoint");
        let resident = LoadSpec::new(WeightsSource::File(checkpoint.clone()));
        let loaded_policy = ExecutionPolicy::from_load_spec(&resident);
        let staged = resident
            .clone()
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization);

        let cold = with_cached_generator_for_request_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            resident,
            "stub load",
            |_id, spec| staging_stub_load(spec),
            |_,
             cache_state,
             loaded,
             warm_policy: crate::execution_planner::WarmPolicyProposal,
             _,
             _| {
                // The seam no longer logs; the consumer settles. These tests stand in for the MLX
                // planner, whose selection would normally decide the grant outcome.
                let decision = warm_policy.decision();
                let effective = warm_policy.effective_policy();
                warm_policy.settle_with_selection(
                    crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                );
                Ok((cache_state, loaded, effective, decision))
            },
        )
        .await
        .expect("cold request succeeds");
        assert_eq!(
            cold,
            (
                MemoryCacheState::Cold,
                loaded_policy,
                loaded_policy,
                crate::execution_planner::WarmPolicyDecision::Unchanged
            )
        );

        let warm = with_cached_generator_for_request_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            staged,
            "stub load",
            |_id, spec| staging_stub_load(spec),
            |_,
             cache_state,
             loaded,
             warm_policy: crate::execution_planner::WarmPolicyProposal,
             _,
             _| {
                // The seam no longer logs; the consumer settles. These tests stand in for the MLX
                // planner, whose selection would normally decide the grant outcome.
                let decision = warm_policy.decision();
                let effective = warm_policy.effective_policy();
                warm_policy.settle_with_selection(
                    crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                );
                Ok((cache_state, loaded, effective, decision))
            },
        )
        .await
        .expect("a refused switch must still serve the request, never fail it");
        assert_eq!(
            warm,
            (
                MemoryCacheState::Warm,
                loaded_policy,
                loaded_policy,
                crate::execution_planner::WarmPolicyDecision::RefusedSwitch(
                    crate::execution_planner::RefusalReason::SourceNotReopenable
                )
            ),
            "a refused switch must leave the effective policy at the loaded one"
        );

        drop(tx);
        worker.join().expect("cache worker exits");
        let text = capture.text();
        assert_eq!(
            text.matches("generator_cache_warm_policy_decision").count(),
            1
        );
        for expected in [
            "decision=\"refused_switch\"",
            "reason=\"source_not_reopenable\"",
            "source=\"single_file_not_reopenable\"",
        ] {
            assert!(text.contains(expected), "missing {expected:?} in {text:?}");
        }
    }

    /// A provider that does not declare selectable staged residency is not offered a switch it would
    /// silently ignore, and the reason names that rather than blaming the source.
    #[tokio::test]
    async fn production_seam_declines_a_switch_a_non_staging_provider_would_ignore() {
        let (tx, capture, worker) = start_capturing_cache_worker();
        let weights = tempfile::tempdir().expect("weights tempdir");
        let resident = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));
        let loaded_policy = ExecutionPolicy::from_load_spec(&resident);
        let staged = resident
            .clone()
            .with_offload_policy(OffloadPolicy::Sequential);

        with_cached_generator_for_request_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            resident,
            "stub load",
            |_id, spec| stub_load(spec),
            |_, cache_state, _, warm_policy: crate::execution_planner::WarmPolicyProposal, _, _| {
                warm_policy.settle_with_selection(
                    crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                );
                Ok(cache_state)
            },
        )
        .await
        .expect("cold request succeeds");
        let warm = with_cached_generator_for_request_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            staged,
            "stub load",
            |_id, spec| stub_load(spec),
            |_,
             cache_state,
             loaded,
             warm_policy: crate::execution_planner::WarmPolicyProposal,
             _,
             _| {
                // The seam no longer logs; the consumer settles. These tests stand in for the MLX
                // planner, whose selection would normally decide the grant outcome.
                let decision = warm_policy.decision();
                let effective = warm_policy.effective_policy();
                warm_policy.settle_with_selection(
                    crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                );
                Ok((cache_state, loaded, effective, decision))
            },
        )
        .await
        .expect("warm request succeeds");
        assert_eq!(
            warm,
            (
                MemoryCacheState::Warm,
                loaded_policy,
                loaded_policy,
                crate::execution_planner::WarmPolicyDecision::ServedAsIs(
                    crate::execution_planner::ServedAsIsReason::LoadedContractDoesNotImplementStaging
                )
            )
        );

        drop(tx);
        worker.join().expect("cache worker exits");
        let text = capture.text();
        for expected in [
            "decision=\"served_as_is\"",
            "reason=\"loaded_contract_does_not_implement_staging\"",
        ] {
            assert!(text.contains(expected), "missing {expected:?} in {text:?}");
        }
    }

    /// The common case must stay silent: an identical warm request logs nothing, so the decision event
    /// cannot become per-request noise.
    #[tokio::test]
    async fn an_identical_warm_request_emits_no_decision_event() {
        let (tx, capture, worker) = start_capturing_cache_worker();
        let weights = tempfile::tempdir().expect("weights tempdir");
        let spec = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));
        for _ in 0..2 {
            with_cached_generator_for_request_using_on(
                &tx,
                no_transform_eviction(),
                "sc3724_stub",
                spec.clone(),
                "stub load",
                |_id, spec| staging_stub_load(spec),
                |_,
                 cache_state,
                 _,
                 warm_policy: crate::execution_planner::WarmPolicyProposal,
                 _,
                 _| {
                    warm_policy.settle_with_selection(
                        crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                    );
                    Ok(cache_state)
                },
            )
            .await
            .expect("request succeeds");
        }
        drop(tx);
        worker.join().expect("cache worker exits");
        let text = capture.text();
        assert!(
            !text.contains("generator_cache_warm_policy_decision"),
            "an unchanged policy must not log: {text:?}"
        );
    }

    #[tokio::test]
    async fn cold_admission_uses_exact_resident_credit_and_preserves_rejected_entry() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let worker = thread::spawn(move || run_generator_cache_worker(rx, None));
        let roots = tempfile::tempdir().expect("weights roots");
        let first = roots.path().join("first");
        let second = roots.path().join("second");
        let sequential = roots.path().join("sequential");
        let after_sequential = roots.path().join("after-sequential");
        std::fs::create_dir_all(&first).expect("first weights");
        std::fs::create_dir_all(&second).expect("second weights");
        std::fs::create_dir_all(&sequential).expect("sequential weights");
        std::fs::create_dir_all(&after_sequential).expect("post-sequential weights");
        // A preselected policy keeps this cache-lifecycle test backend-neutral: the loader skips the
        // macOS live-device fit probe, which is unavailable on headless CI.
        let first_spec =
            LoadSpec::new(WeightsSource::Dir(first)).with_offload_policy(OffloadPolicy::Resident);
        let second_spec =
            LoadSpec::new(WeightsSource::Dir(second)).with_offload_policy(OffloadPolicy::Resident);
        let admissions = Arc::new(AtomicUsize::new(0));
        let loads = Arc::new(AtomicUsize::new(0));

        let cold_admissions = Arc::clone(&admissions);
        let cold_loads = Arc::clone(&loads);
        let first_access = with_cached_generator_for_request_after_cold_admission_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            first_spec.clone(),
            "stub load",
            20,
            move |resident_reclaimable_weight_bytes| {
                assert_eq!(
                    resident_reclaimable_weight_bytes, 0,
                    "first load starts from an empty cache"
                );
                cold_admissions.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            move |_id, spec| {
                cold_loads.fetch_add(1, Ordering::SeqCst);
                stub_load(spec)
            },
            |_, cache_state, _, warm_policy: crate::execution_planner::WarmPolicyProposal, _, _| {
                warm_policy.settle_with_selection(
                    crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                );
                Ok(cache_state)
            },
        )
        .await
        .expect("first cold request");
        assert_eq!(first_access, MemoryCacheState::Cold);

        let warm_admissions = Arc::clone(&admissions);
        let warm_loads = Arc::clone(&loads);
        let warm_access = with_cached_generator_for_request_after_cold_admission_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            first_spec.clone(),
            "stub load",
            20,
            move |_| {
                warm_admissions.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            move |_id, spec| {
                warm_loads.fetch_add(1, Ordering::SeqCst);
                stub_load(spec)
            },
            |_, cache_state, _, warm_policy: crate::execution_planner::WarmPolicyProposal, _, _| {
                warm_policy.settle_with_selection(
                    crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                );
                Ok(cache_state)
            },
        )
        .await
        .expect("exact warm request");
        assert_eq!(warm_access, MemoryCacheState::Warm);
        assert_eq!(admissions.load(Ordering::SeqCst), 1);
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        let rejected_admissions = Arc::clone(&admissions);
        let rejected_loads = Arc::clone(&loads);
        let rejected = with_cached_generator_for_request_after_cold_admission_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            second_spec.clone(),
            "stub load",
            7,
            move |resident_reclaimable_weight_bytes| {
                assert_eq!(
                    resident_reclaimable_weight_bytes, 20,
                    "different-key admission sees only the exact resident entry's credit"
                );
                rejected_admissions.fetch_add(1, Ordering::SeqCst);
                Err(WorkerError::Engine(
                    "fixture admission rejection".to_owned(),
                ))
            },
            move |_id, spec| {
                rejected_loads.fetch_add(1, Ordering::SeqCst);
                stub_load(spec)
            },
            |_, cache_state, _, warm_policy: crate::execution_planner::WarmPolicyProposal, _, _| {
                warm_policy.settle_with_selection(
                    crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                );
                Ok(cache_state)
            },
        )
        .await;
        assert!(rejected.is_err(), "fixture admission rejects");
        assert_eq!(loads.load(Ordering::SeqCst), 1, "rejection never loads");

        let retained_loads = Arc::clone(&loads);
        let retained_access = with_cached_generator_for_request_after_cold_admission_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            first_spec,
            "stub load",
            20,
            |_| panic!("the rejected replacement must leave the exact resident warm"),
            move |_id, spec| {
                retained_loads.fetch_add(1, Ordering::SeqCst);
                stub_load(spec)
            },
            |_, cache_state, _, warm_policy: crate::execution_planner::WarmPolicyProposal, _, _| {
                warm_policy.settle_with_selection(
                    crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                );
                Ok(cache_state)
            },
        )
        .await
        .expect("resident survives rejected replacement");
        assert_eq!(retained_access, MemoryCacheState::Warm);
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        let replacement_admissions = Arc::clone(&admissions);
        let replacement_loads = Arc::clone(&loads);
        let replacement_access = with_cached_generator_for_request_after_cold_admission_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            second_spec,
            "stub load",
            7,
            move |resident_reclaimable_weight_bytes| {
                assert_eq!(
                    resident_reclaimable_weight_bytes, 20,
                    "accepted replacement receives the exact current entry's credit"
                );
                replacement_admissions.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            move |_id, spec| {
                replacement_loads.fetch_add(1, Ordering::SeqCst);
                stub_load(spec)
            },
            |_, cache_state, _, warm_policy: crate::execution_planner::WarmPolicyProposal, _, _| {
                warm_policy.settle_with_selection(
                    crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                );
                Ok(cache_state)
            },
        )
        .await
        .expect("different-key replacement request");
        assert_eq!(replacement_access, MemoryCacheState::Cold);
        assert_eq!(admissions.load(Ordering::SeqCst), 3);
        assert_eq!(loads.load(Ordering::SeqCst), 2);

        let sequential_admissions = Arc::clone(&admissions);
        let sequential_loads = Arc::clone(&loads);
        let sequential_access = with_cached_generator_for_request_after_cold_admission_using_on(
            &tx,
            no_transform_eviction(),
            "sc3724_stub",
            LoadSpec::new(WeightsSource::Dir(sequential))
                .with_offload_policy(OffloadPolicy::Sequential),
            "stub load",
            100,
            move |resident_reclaimable_weight_bytes| {
                assert_eq!(
                    resident_reclaimable_weight_bytes, 7,
                    "the outgoing resident entry retains its exact credit"
                );
                sequential_admissions.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            move |_id, spec| {
                sequential_loads.fetch_add(1, Ordering::SeqCst);
                stub_load(spec)
            },
            |_, cache_state, loaded_policy, _, _, _| {
                assert_eq!(loaded_policy.offload_policy, OffloadPolicy::Sequential);
                Ok(cache_state)
            },
        )
        .await
        .expect("sequential replacement request");
        assert_eq!(sequential_access, MemoryCacheState::Cold);

        let post_sequential_loads = Arc::clone(&loads);
        let rejected_after_sequential =
            with_cached_generator_for_request_after_cold_admission_using_on(
                &tx,
                no_transform_eviction(),
                "sc3724_stub",
                LoadSpec::new(WeightsSource::Dir(after_sequential))
                    .with_offload_policy(OffloadPolicy::Resident),
                "stub load",
                5,
                move |resident_reclaimable_weight_bytes| {
                    assert_eq!(
                        resident_reclaimable_weight_bytes, 0,
                        "a sequential entry must never expose its complete staged source floor"
                    );
                    Err(WorkerError::Engine(
                        "fixture post-sequential rejection".to_owned(),
                    ))
                },
                move |_id, spec| {
                    post_sequential_loads.fetch_add(1, Ordering::SeqCst);
                    stub_load(spec)
                },
                |_,
                 cache_state,
                 _,
                 warm_policy: crate::execution_planner::WarmPolicyProposal,
                 _,
                 _| {
                    warm_policy.settle_with_selection(
                        crate::execution_planner::GrantOutcome::SelectionMovedToStaged,
                    );
                    Ok(cache_state)
                },
            )
            .await;
        assert!(rejected_after_sequential.is_err());
        assert_eq!(loads.load(Ordering::SeqCst), 3, "rejection never loads");

        drop(tx);
        worker.join().expect("cache worker exits");
    }

    #[tokio::test]
    async fn prepared_h3_uses_original_request_callback_for_cold_warm_and_changed_identity() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let worker = thread::spawn(move || run_generator_cache_worker(rx, None));
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("transformer")).unwrap();
        std::fs::write(
            root.path().join("transformer/model.safetensors"),
            b"sealed fixture",
        )
        .unwrap();
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.path().to_owned()))
            .with_offload_policy(OffloadPolicy::Sequential);
        let receipt = sceneworks_core::minimax_h3_load::PreparedH3Load::prepare(&mut spec).unwrap();
        let loads = Arc::new(AtomicUsize::new(0));
        for (identity, expected) in [
            ("source-bound-schedule-17", MemoryCacheState::Cold),
            ("source-bound-schedule-17", MemoryCacheState::Warm),
            ("source-bound-schedule-23", MemoryCacheState::Cold),
        ] {
            let expected_pins = spec.prepared_file_pins().clone();
            let loads = loads.clone();
            let context = PreparedH3CacheContext {
                identity: identity.to_owned(),
                receipt: receipt.clone(),
            };
            let state = with_cached_generator_for_request_using_on(
                &tx,
                no_transform_eviction(),
                "sc3724_stub",
                (spec.clone(), Some(context)),
                "stub load",
                move |_, received| {
                    assert_eq!(received.prepared_file_pins(), &expected_pins);
                    loads.fetch_add(1, Ordering::SeqCst);
                    stub_load(received)
                },
                |_, state, policy, warm_policy, external, provider| {
                    assert_eq!(policy.offload_policy, OffloadPolicy::Sequential);
                    // Unit-cache backend probes are deliberately zero and create no device.
                    assert_eq!((external, provider), (0, 0));
                    warm_policy.decline(
                        crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory,
                    );
                    Ok(state)
                },
            )
            .await
            .unwrap();
            assert_eq!(
                state, expected,
                "the original callback must retain the sealed semantic identity"
            );
        }
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        drop(tx);
        worker.join().unwrap();
    }

    #[tokio::test]
    async fn prepared_spec_reaches_loader_exactly_and_drives_cold_warm_stale_new_identity() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let worker = thread::spawn(move || run_generator_cache_worker(rx, None));
        let temp = tempfile::tempdir().expect("weights root");
        let path = temp.path().join("model.safetensors");
        std::fs::write(&path, b"v1").expect("v1 writes");
        let pin_v1 = PinnedWeightsFile::pin(&path).expect("v1 pins");
        let mut spec_v1 = LoadSpec::new(WeightsSource::File(path.clone()))
            .with_offload_policy(OffloadPolicy::Sequential);
        spec_v1
            .prepare_with_file_pins([pin_v1.clone()])
            .expect("v1 spec prepares");
        let loads = Arc::new(AtomicUsize::new(0));

        let run_once = |spec: LoadSpec, expected: PinnedWeightsFile| {
            let loads = Arc::clone(&loads);
            async {
                with_cached_generator_for_request_after_cold_admission_using_on(
                    &tx,
                    no_transform_eviction(),
                    "sc3724_stub",
                    spec,
                    "stub load",
                    0,
                    |_| Ok(()),
                    move |_id, received| {
                        loads.fetch_add(1, Ordering::SeqCst);
                        assert_eq!(
                            received.prepared_file_pins().get(expected.loader_path()),
                            Some(&expected),
                            "residency policy must preserve the exact token into runtime load"
                        );
                        stub_load(received)
                    },
                    |_, state, _, _, _, _| Ok(state),
                )
                .await
            }
        };

        assert_eq!(
            run_once(spec_v1.clone(), pin_v1.clone())
                .await
                .expect("v1 cold request"),
            MemoryCacheState::Cold
        );
        assert_eq!(
            run_once(spec_v1.clone(), pin_v1.clone())
                .await
                .expect("v1 warm request"),
            MemoryCacheState::Warm
        );
        assert_eq!(
            loads.load(Ordering::SeqCst),
            1,
            "warm request does not reload"
        );

        std::fs::write(&path, b"v2-is-longer").expect("v2 replaces source");
        let stale = run_once(spec_v1, pin_v1).await;
        assert!(stale.is_err(), "stale prepared request fails closed");
        assert_eq!(loads.load(Ordering::SeqCst), 1, "stale request never loads");

        let pin_v2 = PinnedWeightsFile::pin(&path).expect("v2 pins");
        let mut spec_v2 =
            LoadSpec::new(WeightsSource::File(path)).with_offload_policy(OffloadPolicy::Sequential);
        spec_v2
            .prepare_with_file_pins([pin_v2.clone()])
            .expect("v2 spec prepares");
        assert_eq!(
            run_once(spec_v2, pin_v2).await.expect("v2 cold request"),
            MemoryCacheState::Cold
        );
        assert_eq!(loads.load(Ordering::SeqCst), 2, "new identity reloads");

        drop(tx);
        worker.join().expect("cache worker exits");
    }

    fn start_isolated_generator_worker() -> (mpsc::Sender<GeneratorJob>, thread::JoinHandle<()>) {
        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let worker = thread::spawn(move || run_generator_cache_worker(rx, None));
        (tx, worker)
    }

    fn stub_box() -> Box<dyn Generator> {
        Box::new(StubGenerator {
            descriptor: stub_descriptor(),
            contract: None,
        })
    }

    fn cold_load_transaction(
        gate: impl FnOnce() -> WorkerResult<()> + Send + 'static,
    ) -> GeneratorColdLoadTransaction {
        GeneratorColdLoadTransaction::new(
            gen_core::CancelFlag::new(),
            GeneratorColdLoadAdmission::new(gate),
        )
    }

    /// Renamed from `..._adapters_and_load_layout`: load layout is no longer part of the key, so a
    /// name promising that coverage would advertise a guarantee this test cannot make.
    #[test]
    fn cold_admission_exact_key_covers_scail_precision_and_adapters() {
        let weights = tempfile::tempdir().expect("weights");
        let adapter = weights.path().join("style.safetensors");
        std::fs::write(&adapter, b"adapter").expect("adapter fixture");
        let base = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));
        let key = LoadIdentity::from_load_spec("scail2", &base);
        assert_eq!(
            key,
            LoadIdentity::from_load_spec("scail2", &base),
            "an identical resident identity is the only warm-hit shape"
        );

        let mut precision = base.clone();
        precision.precision = Precision::Fp32;
        let mut adapted = base.clone();
        adapted.adapters = vec![AdapterSpec::new(adapter, 0.75, AdapterKind::Lora)];
        // Load shape and offload policy are deliberately NOT here. They describe how a resident
        // generator was materialized, not which weights it is, so they moved onto `ExecutionPolicy`
        // and out of the reusable cache key — see `execution_policy_does_not_change_load_identity`
        // for that contract, `warm_hit_keeps_cold_load_policy_but_gets_fresh_access_state` for what
        // a warm hit then reports, and `propose_warm_policy` for the seam that DECIDES a request
        // whose policy differs from the resident's. Only fields that change WHICH TENSORS become
        // resident belong in this list.
        for (field, changed) in [("precision", precision), ("adapters", adapted)] {
            assert_ne!(
                key,
                LoadIdentity::from_load_spec("scail2", &changed),
                "changing {field} must force cold admission before a different resident loads"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn request_aware_cold_admission_reports_fresh_access_and_stable_load_accounting() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let weights = tempfile::tempdir().expect("weights");
        let spec = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()))
            .with_offload_policy(OffloadPolicy::Sequential);
        let (tx, worker) = start_isolated_generator_worker();
        let gates = Arc::new(AtomicUsize::new(0));
        let loads = Arc::new(AtomicUsize::new(0));

        let first_gates = gates.clone();
        let first_loads = loads.clone();
        let cold = with_cached_generator_for_request_using_cold_admission_on(
            tx.clone(),
            no_transform_eviction(),
            "scail2",
            spec.clone(),
            "stub load",
            cold_load_transaction(move || {
                first_gates.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }),
            move |_id, _spec| {
                first_loads.fetch_add(1, Ordering::SeqCst);
                Ok(stub_box())
            },
            |_generator, state, policy, warm_policy, external, provider| {
                warm_policy.decline(
                    crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory,
                );
                Ok((state, policy.offload_policy, external, provider))
            },
        )
        .await
        .expect("cold request");
        assert_eq!(cold.0, MemoryCacheState::Cold);
        assert_eq!(cold.1, OffloadPolicy::Sequential);

        let warm = with_cached_generator_for_request_using_cold_admission_on(
            tx.clone(),
            no_transform_eviction(),
            "scail2",
            spec,
            "stub load",
            cold_load_transaction(|| panic!("warm hit must bypass cold admission")),
            |_id, _spec| panic!("warm hit must not reload"),
            |_generator, state, policy, warm_policy, external, provider| {
                warm_policy.decline(
                    crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory,
                );
                Ok((state, policy.offload_policy, external, provider))
            },
        )
        .await
        .expect("warm request");
        assert_eq!(warm.0, MemoryCacheState::Warm);
        assert_eq!(warm.1, cold.1);
        assert_eq!(warm.2, cold.2, "external baseline belongs to the cold load");
        assert_eq!(warm.3, cold.3, "provider delta belongs to the cold load");
        assert_eq!(gates.load(Ordering::SeqCst), 1);
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        drop(tx);
        worker.join().expect("isolated cache worker exits");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cold_admission_sequence_loads_then_reuses_warm_and_rejects_a_different_key() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let weights = tempfile::tempdir().expect("weights");
        let base = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));
        let mut different = base.clone();
        different.precision = Precision::Fp32;
        let (tx, worker) = start_isolated_generator_worker();
        let gates = Arc::new(AtomicUsize::new(0));
        let loads = Arc::new(AtomicUsize::new(0));

        let first_gates = gates.clone();
        let first_loads = loads.clone();
        with_cached_generator_using_cold_admission_on(
            tx.clone(),
            no_transform_eviction(),
            "scail2",
            base.clone(),
            "stub load",
            cold_load_transaction(move || {
                first_gates.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }),
            move |_id, _spec| {
                first_loads.fetch_add(1, Ordering::SeqCst);
                Ok(stub_box())
            },
            |_generator| Ok(()),
        )
        .await
        .expect("first cold request is admitted and loaded");

        with_cached_generator_using_cold_admission_on(
            tx.clone(),
            no_transform_eviction(),
            "scail2",
            base,
            "stub load",
            cold_load_transaction(|| {
                Err(WorkerError::InvalidPayload(
                    "synthetic low-free budget".to_owned(),
                ))
            }),
            |_id, _spec| panic!("same exact key must not reload"),
            |_generator| Ok(()),
        )
        .await
        .expect("same-key warm request bypasses cold-load admission");

        let rejected_loads = loads.clone();
        let rejected = with_cached_generator_using_cold_admission_on(
            tx.clone(),
            no_transform_eviction(),
            "scail2",
            different,
            "stub load",
            cold_load_transaction(|| {
                Err(WorkerError::InvalidPayload(
                    "synthetic low-free budget".to_owned(),
                ))
            }),
            move |_id, _spec| {
                rejected_loads.fetch_add(1, Ordering::SeqCst);
                Ok(stub_box())
            },
            |_generator| Ok(()),
        )
        .await;
        assert!(matches!(rejected, Err(WorkerError::InvalidPayload(_))));
        assert_eq!(
            gates.load(Ordering::SeqCst),
            1,
            "warm hit bypassed its gate"
        );
        assert_eq!(
            loads.load(Ordering::SeqCst),
            1,
            "rejected miss never loaded"
        );

        let (state_tx, state_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            state_tx.send(cache.is_empty()).expect("cache state");
        }))
        .expect("inspect cache");
        assert!(state_rx.recv().expect("cache state reply"));
        drop(tx);
        worker.join().expect("isolated cache worker exits");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn canceled_queued_cold_miss_preserves_resident_without_gate_load_or_run() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let weights = tempfile::tempdir().expect("weights");
        let base = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));
        let resident_key = LoadIdentity::from_load_spec("scail2", &base);
        let mut different = base.clone();
        different.precision = Precision::Fp32;
        let (tx, worker) = start_isolated_generator_worker();

        with_cached_generator_using_cold_admission_on(
            tx.clone(),
            no_transform_eviction(),
            "scail2",
            base,
            "stub load",
            cold_load_transaction(|| Ok(())),
            |_id, _spec| Ok(stub_box()),
            |_generator| Ok(()),
        )
        .await
        .expect("seed resident generator");

        // Hold the cache thread so the canceled request is definitely an abandoned queued job,
        // matching a Tokio waiter aborted by the video cancel/join guard before std::mpsc receives
        // its closure.
        let (block_started_tx, block_started_rx) = mpsc::channel();
        let (block_release_tx, block_release_rx) = mpsc::channel();
        tx.send(Box::new(move |_cache: &mut GeneratorCache| {
            block_started_tx.send(()).expect("blocker started");
            block_release_rx
                .recv_timeout(WORKER_EVENT_TIMEOUT)
                .expect("release cache blocker");
        }))
        .expect("queue cache blocker");
        block_started_rx
            .recv_timeout(WORKER_EVENT_TIMEOUT)
            .expect("cache worker is blocked");

        let gates = Arc::new(AtomicUsize::new(0));
        let loads = Arc::new(AtomicUsize::new(0));
        let runs = Arc::new(AtomicUsize::new(0));
        let gate_count = gates.clone();
        let load_count = loads.clone();
        let run_count = runs.clone();
        let request_cancel = gen_core::CancelFlag::new();
        let mut queued = Box::pin(with_cached_generator_using_cold_admission_on(
            tx.clone(),
            no_transform_eviction(),
            "scail2",
            different,
            "stub load",
            GeneratorColdLoadTransaction::new(
                request_cancel.clone(),
                GeneratorColdLoadAdmission::new(move || {
                    gate_count.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }),
            ),
            move |_id, _spec| {
                load_count.fetch_add(1, Ordering::SeqCst);
                Ok(stub_box())
            },
            move |_generator| {
                run_count.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        ));
        // The first poll runs through the unbounded send and parks on the oneshot reply. Trip the
        // request flag while its std::mpsc job remains queued, then keep the waiter alive so this
        // case proves the explicit typed-cancel path independently of receiver abandonment.
        tokio::select! {
            biased;
            result = &mut queued => panic!("blocked cache job resolved unexpectedly: {result:?}"),
            _ = tokio::task::yield_now() => {}
        }
        request_cancel.cancel();
        block_release_tx.send(()).expect("release cache worker");
        assert!(matches!(queued.await, Err(WorkerError::Canceled(_))));

        let (state_tx, state_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            state_tx
                .send(cache.resident_key().cloned())
                .expect("cache state");
        }))
        .expect("inspect cache after canceled queued job");
        assert_eq!(
            state_rx.recv().expect("cache state reply"),
            Some(resident_key),
            "a canceled queued miss must not evict or replace the useful resident"
        );
        assert_eq!(gates.load(Ordering::SeqCst), 0, "admission must not run");
        assert_eq!(loads.load(Ordering::SeqCst), 0, "loader must not run");
        assert_eq!(runs.load(Ordering::SeqCst), 0, "generation must not run");

        drop(tx);
        worker.join().expect("isolated cache worker exits");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn abandoned_queued_cold_miss_preserves_resident_without_gate_load_or_run() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let weights = tempfile::tempdir().expect("weights");
        let base = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));
        let resident_key = LoadIdentity::from_load_spec("scail2", &base);
        let mut different = base.clone();
        different.precision = Precision::Fp32;
        let (tx, worker) = start_isolated_generator_worker();
        with_cached_generator_using_cold_admission_on(
            tx.clone(),
            no_transform_eviction(),
            "scail2",
            base,
            "stub load",
            cold_load_transaction(|| Ok(())),
            |_id, _spec| Ok(stub_box()),
            |_generator| Ok(()),
        )
        .await
        .expect("seed resident generator");

        let (block_started_tx, block_started_rx) = mpsc::channel();
        let (block_release_tx, block_release_rx) = mpsc::channel();
        tx.send(Box::new(move |_cache: &mut GeneratorCache| {
            block_started_tx.send(()).expect("blocker started");
            block_release_rx
                .recv_timeout(WORKER_EVENT_TIMEOUT)
                .expect("release cache blocker");
        }))
        .expect("queue cache blocker");
        block_started_rx
            .recv_timeout(WORKER_EVENT_TIMEOUT)
            .expect("cache worker is blocked");

        let gates = Arc::new(AtomicUsize::new(0));
        let loads = Arc::new(AtomicUsize::new(0));
        let runs = Arc::new(AtomicUsize::new(0));
        let gate_count = gates.clone();
        let load_count = loads.clone();
        let run_count = runs.clone();
        let mut queued = Box::pin(with_cached_generator_using_cold_admission_on(
            tx.clone(),
            no_transform_eviction(),
            "scail2",
            different,
            "stub load",
            cold_load_transaction(move || {
                gate_count.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }),
            move |_id, _spec| {
                load_count.fetch_add(1, Ordering::SeqCst);
                Ok(stub_box())
            },
            move |_generator| {
                run_count.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        ));
        tokio::select! {
            biased;
            result = &mut queued => panic!("blocked cache job resolved unexpectedly: {result:?}"),
            _ = tokio::task::yield_now() => {}
        }
        // Simulate task abort/panic/drop without a cooperative CancelFlag trip. Dropping the future
        // closes the oneshot receiver while leaving the already-enqueued std::mpsc closure alive.
        drop(queued);
        block_release_tx.send(()).expect("release cache worker");

        let (state_tx, state_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            state_tx
                .send(cache.resident_key().cloned())
                .expect("cache state");
        }))
        .expect("inspect cache after abandoned queued job");
        assert_eq!(
            state_rx.recv().expect("cache state reply"),
            Some(resident_key),
            "an abandoned queued miss must not evict or replace the useful resident"
        );
        assert_eq!(gates.load(Ordering::SeqCst), 0, "admission must not run");
        assert_eq!(loads.load(Ordering::SeqCst), 0, "loader must not run");
        assert_eq!(runs.load(Ordering::SeqCst), 0, "generation must not run");

        drop(tx);
        worker.join().expect("isolated cache worker exits");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cold_admission_is_serialized_behind_an_in_flight_warm_request() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let weights = tempfile::tempdir().expect("weights");
        let base = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));
        let mut different = base.clone();
        different.precision = Precision::Fp32;
        let (tx, worker) = start_isolated_generator_worker();
        with_cached_generator_using_cold_admission_on(
            tx.clone(),
            no_transform_eviction(),
            "scail2",
            base.clone(),
            "stub load",
            cold_load_transaction(|| Ok(())),
            |_id, _spec| Ok(stub_box()),
            |_generator| Ok(()),
        )
        .await
        .expect("seed cold load");

        let (warm_started_tx, warm_started_rx) = mpsc::channel();
        let (warm_release_tx, warm_release_rx) = mpsc::channel();
        let warm_tx = tx.clone();
        let warm = crate::load_progress::spawn(async move {
            with_cached_generator_using_cold_admission_on(
                warm_tx,
                no_transform_eviction(),
                "scail2",
                base,
                "stub load",
                cold_load_transaction(|| panic!("the queued exact warm hit must bypass admission")),
                |_id, _spec| panic!("the queued exact warm hit must not reload"),
                move |_generator| {
                    warm_started_tx.send(()).expect("warm started");
                    warm_release_rx
                        .recv_timeout(WORKER_EVENT_TIMEOUT)
                        .expect("release warm run");
                    Ok(())
                },
            )
            .await
        });
        warm_started_rx
            .recv_timeout(WORKER_EVENT_TIMEOUT)
            .expect("warm request owns the cache transaction");

        let gate_called = Arc::new(AtomicBool::new(false));
        let cold_gate_called = gate_called.clone();
        let cold_tx = tx.clone();
        let cold = crate::load_progress::spawn(async move {
            with_cached_generator_using_cold_admission_on(
                cold_tx,
                no_transform_eviction(),
                "scail2",
                different,
                "stub load",
                cold_load_transaction(move || {
                    cold_gate_called.store(true, Ordering::SeqCst);
                    Err(WorkerError::InvalidPayload(
                        "synthetic low-free budget".to_owned(),
                    ))
                }),
                |_id, _spec| panic!("rejected queued miss must not load"),
                |_generator| Ok(()),
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !gate_called.load(Ordering::SeqCst),
            "a queued miss cannot peek/admit while a warm run owns the cache"
        );
        warm_release_tx.send(()).expect("release warm request");
        warm.await.expect("warm task joins").expect("warm succeeds");
        let rejected = cold.await.expect("cold task joins");
        assert!(matches!(rejected, Err(WorkerError::InvalidPayload(_))));
        assert!(gate_called.load(Ordering::SeqCst));

        let (state_tx, state_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            state_tx.send(cache.is_empty()).expect("cache state");
        }))
        .expect("inspect cache");
        assert!(state_rx.recv().expect("cache state reply"));
        drop(tx);
        worker.join().expect("isolated cache worker exits");
    }

    #[test]
    fn cache_worker_evicts_resident_generator_after_idle_timeout() {
        // A test-local residency observer (any non-zero measure marks "resident"; nothing touches the
        // process-wide residency) is the eviction event to wait on.
        let (observer, reports) = forwarding_residency_observer(|_| 1, false);
        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let worker = thread::spawn(move || {
            run_generator_cache_worker_with_residency(
                rx,
                Some(Duration::from_millis(20)),
                Some(observer),
                Default::default(),
            );
        });
        let (seed_tx, seed_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            seed_stub_entry(cache);
            seed_tx.send(()).expect("ack cache seed");
        }))
        .expect("seed cache entry");
        seed_rx
            .recv_timeout(WORKER_EVENT_TIMEOUT)
            .expect("cache seed ack");

        // Wait for the worker's own eviction report without sending anything on `tx`: a job queued
        // before the idle `recv_timeout` fires is returned as `Ok` and resets the idle window, so
        // probing early (or polling) can only delay the eviction this test is waiting for.
        wait_for_reported_eviction(&reports);
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            reply_tx.send(cache.is_empty()).expect("send cache state");
        }))
        .expect("check cache state");
        assert!(
            reply_rx
                .recv_timeout(WORKER_EVENT_TIMEOUT)
                .expect("cache state reply"),
            "expected idle timeout to evict the resident generator"
        );
        drop(tx);
        worker.join().expect("cache worker exits");
    }

    #[test]
    fn cache_worker_keeps_resident_generator_when_idle_eviction_disabled() {
        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let worker = thread::spawn(move || {
            run_generator_cache_worker(rx, None);
        });
        let (seed_tx, seed_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            seed_stub_entry(cache);
            seed_tx.send(()).expect("ack cache seed");
        }))
        .expect("seed cache entry");
        seed_rx
            .recv_timeout(WORKER_EVENT_TIMEOUT)
            .expect("cache seed ack");

        thread::sleep(Duration::from_millis(80));

        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            reply_tx.send(!cache.is_empty()).expect("send cache state");
        }))
        .expect("check cache state");

        assert!(
            reply_rx
                .recv_timeout(WORKER_EVENT_TIMEOUT)
                .expect("cache state reply"),
            "expected disabled idle timeout to keep the resident generator"
        );
        drop(tx);
        worker.join().expect("cache worker exits");
    }

    // sc-13960: the evict-then-reclaim primitive frees the single resident slot on demand (the
    // bespoke edit/control lanes call it before folding `with_reclaimable`). It must (1) evict a
    // resident generator and report `true`, (2) leave the slot empty, and (3) no-op with `false` when
    // the slot is already empty — so a lane that evicts on an already-cold worker neither errors nor
    // lies about having freed pages. Drives a locally-seeded worker through the `_on` seam rather than
    // the process-global cache. Gated to match the primitive (CUDA, and macOS for YuE2, sc-23001).
    /// sc-23001: the YuE2 Metal admission reads what the cached MLX generator's own load holds and
    /// evicts it on macOS: a resident entry reports its `provider_resident_bytes`, an evict frees it,
    /// an empty slot reports `None`. Mutation: report the external baseline instead, or skip the evict.
    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn the_cached_generator_reports_its_own_bytes_and_evicts_on_macos() {
        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let worker = thread::spawn(move || {
            run_generator_cache_worker(rx, None);
        });
        let (seed_tx, seed_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            seed_stub_entry(cache);
            if let Some(entry) = cache.resident_model() {
                assert_eq!(entry.provider_resident_bytes, 0);
            }
            // Re-install with a known attribution.
            cache.install(
                stub_cache_key(),
                CachedGenerator {
                    generator: Box::new(StubGenerator {
                        descriptor: stub_descriptor(),
                        contract: None,
                    }),
                    loaded_policy: ExecutionPolicy {
                        offload_policy: OffloadPolicy::Resident,
                        load_shape: LoadShape::EagerMaterialization,
                        load_shape_declaration_result: LoadShapeDeclarationResult::NotEvaluated,
                    },
                    external_committed_bytes: 7,
                    reclaimable_weight_bytes: 0,
                    provider_resident_bytes: 6 << 30,
                },
            );
            seed_tx.send(()).expect("ack cache seed");
        }))
        .expect("seed cache entry");
        seed_rx
            .recv_timeout(WORKER_EVENT_TIMEOUT)
            .expect("cache seed ack");
        assert_eq!(
            cached_generator_resident_bytes_on(&tx).await.unwrap(),
            Some(6 << 30)
        );
        assert!(evict_cached_generator_on(&tx).await.unwrap());
        assert_eq!(cached_generator_resident_bytes_on(&tx).await.unwrap(), None);
        drop(tx);
        worker.join().expect("cache worker exits");
    }

    /// A provider that keeps its shared components across loads: 60 GiB of them while it accepts.
    struct Reconfigurable {
        stub: StubGenerator,
        accept: bool,
        log: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }
    impl Generator for Reconfigurable {
        fn descriptor(&self) -> &gen_core::ModelDescriptor {
            self.stub.descriptor()
        }
        fn validate(&self, req: &gen_core::GenerationRequest) -> gen_core::Result<()> {
            self.stub.validate(req)
        }
        fn generate(
            &self,
            req: &gen_core::GenerationRequest,
            on_progress: &mut dyn FnMut(gen_core::Progress),
        ) -> gen_core::Result<gen_core::GenerationOutput> {
            self.stub.generate(req, on_progress)
        }
        fn retained_weight_bytes(&self) -> Option<u64> {
            Some(60 << 30)
        }
        fn supports_source_reconfiguration(&self) -> bool {
            true
        }
        fn try_reconfigure_sources(&mut self, spec: &LoadSpec) -> gen_core::Result<bool> {
            let source = match &spec.weights {
                WeightsSource::Dir(path) | WeightsSource::File(path) => path,
            };
            let name = source.file_name().unwrap().to_string_lossy().into_owned();
            self.log.lock().unwrap().push(format!("reconfigure {name}"));
            Ok(self.accept)
        }
    }
    impl Drop for Reconfigurable {
        fn drop(&mut self) {
            self.log.lock().unwrap().push("drop".into());
        }
    }

    /// One request through the production cache seam, against a resident [`Reconfigurable`]
    /// `engine_a`/`/models/a`. Returns the access state, what the run closure was told the cold load
    /// had allocated, and the ordered provider and admission log, then whether an entry was left.
    async fn request_against_reconfigurable(
        accept: bool,
        engine: &'static str,
        spec: LoadSpec,
    ) -> (MemoryCacheState, u64, Vec<String>, bool) {
        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let worker = thread::spawn(move || run_generator_cache_worker(rx, None));
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let resident = Reconfigurable {
            stub: StubGenerator {
                descriptor: stub_descriptor(),
                contract: None,
            },
            accept,
            log: log.clone(),
        };
        let (seed_tx, seed_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/a")));
            cache.install(
                LoadIdentity::from_load_spec("engine_a", &spec),
                CachedGenerator {
                    generator: Box::new(resident),
                    loaded_policy: ExecutionPolicy::from_load_spec(&spec),
                    external_committed_bytes: 0,
                    reclaimable_weight_bytes: 1 << 30,
                    provider_resident_bytes: 2 << 30,
                },
            );
            seed_tx.send(()).expect("ack cache seed");
        }))
        .expect("seed cache entry");
        seed_rx.recv().expect("cache seed ack");
        let (admission, load) = (log.clone(), log.clone());
        let (state, allocated) =
            with_cached_generator_for_request_after_cold_admission_using_on_with_h3_prepared(
                &tx,
                async { Ok(false) },
                engine,
                GeneratorRequestLoad {
                    spec,
                    prepared_h3: None,
                    #[cfg(target_os = "macos")]
                    scail2_fit: None,
                    #[cfg(target_os = "macos")]
                    minimum: None,
                },
                "reconfiguration test",
                0,
                move |credit| {
                    let gib = credit >> 30;
                    admission.lock().unwrap().push(format!("admit {gib}"));
                    Ok(())
                },
                || Ok(()),
                move |_, spec| {
                    load.lock().unwrap().push("load".into());
                    stub_load(spec)
                },
                |_, state, _, _, _, allocated, ()| Ok((state, allocated)),
            )
            .await
            .expect("request");
        let left = evict_cached_generator_on(&tx).await.unwrap();
        drop(tx);
        worker.join().expect("cache worker exits");
        let log = log.lock().unwrap().clone();
        (state, allocated, log, left)
    }

    fn model_spec(path: &str) -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir(PathBuf::from(path)))
    }

    #[tokio::test]
    async fn a_mode_switch_reuses_the_provider_and_keeps_its_weights_evictable() {
        let (state, allocated, log, left) =
            request_against_reconfigurable(true, "engine_a", model_spec("/models/b")).await;
        assert_eq!(state, MemoryCacheState::Warm);
        assert_eq!(
            allocated, 0,
            "the first load's allocation no longer describes the entry"
        );
        // No cold admission and no load; the kept weights go when the slot is evicted.
        assert_eq!(log, ["reconfigure b", "drop"]);
        assert!(left);
    }

    #[tokio::test]
    async fn a_refused_switch_or_another_model_evicts_the_kept_weights_before_loading() {
        let mut staged = model_spec("/models/b");
        staged.offload_policy = OffloadPolicy::Sequential;
        for (accept, engine, spec, asked) in [
            (false, "engine_a", model_spec("/models/b"), true),
            (true, "engine_b", model_spec("/models/b"), false),
            (true, "engine_a", staged, false),
        ] {
            let (state, _, log, left) = request_against_reconfigurable(accept, engine, spec).await;
            assert_eq!(state, MemoryCacheState::Cold);
            let asked: &[&str] = if asked { &["reconfigure b"] } else { &[] };
            // Admission credits the whole census, because eviction frees it before the load.
            assert_eq!(log, [asked, &["admit 60", "drop", "load"]].concat());
            assert!(left);
        }
    }

    /// Auto-GPU dispatch reads this key from the heartbeat. It must follow what is resident through a
    /// warm reuse, a replacement by a job that names no generator, and an eviction, and it must never
    /// pick up the prompt-expansion LLM's key from the same job.
    #[tokio::test]
    async fn the_resident_generator_key_follows_the_cache_slot() {
        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let resident = ResidentGeneratorKey::default();
        let published = resident.clone();
        let worker = thread::spawn(move || {
            run_generator_cache_worker_with_residency(rx, None, None, published)
        });
        let api = crate::ApiClient::new(&crate::tests::test_settings(
            crate::test_env::OFFLINE_URL.to_owned(),
            None,
        ));
        let weights = tempfile::tempdir().expect("weights tempdir");
        let other = tempfile::tempdir().expect("weights tempdir");
        let h3 = Some("minimax_h3_image:q8".to_owned());
        for (job, path, key, expected) in [
            ("cold", weights.path(), h3.clone(), MemoryCacheState::Cold),
            ("warm", weights.path(), h3.clone(), MemoryCacheState::Warm),
            ("upscale", other.path(), None, MemoryCacheState::Cold),
            ("reload", weights.path(), h3.clone(), MemoryCacheState::Cold),
        ] {
            let state = crate::load_progress::with_job_model_keys(
                &api,
                job,
                vec!["llm:prompt-expander".to_owned()],
                key.clone(),
                with_cached_generator_for_request_using_on(
                    &tx,
                    no_transform_eviction(),
                    "sc3724_stub",
                    LoadSpec::new(WeightsSource::Dir(path.to_path_buf())),
                    "stub load",
                    |_id, spec| stub_load(spec),
                    |_, state, _, warm_policy: crate::execution_planner::WarmPolicyProposal, _, _| {
                        warm_policy.decline(
                            crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory,
                        );
                        Ok(state)
                    },
                ),
            )
            .await
            .expect("request");
            assert_eq!(state, expected, "{job}");
            assert_eq!(*resident.read().unwrap(), key, "{job}");
        }
        assert!(evict_cached_generator_on(&tx).await.unwrap());
        assert_eq!(*resident.read().unwrap(), None);
        drop(tx);
        worker.join().expect("cache worker exits");
    }

    /// A resident provider's warm set (`Generator::retained_weight_bytes`) is what the pre-load
    /// image gate credits; an empty slot or a provider that retains nothing reports `None`.
    #[tokio::test]
    async fn the_cached_generator_reports_its_retained_warm_set() {
        struct Retaining(StubGenerator);
        impl Generator for Retaining {
            fn descriptor(&self) -> &gen_core::ModelDescriptor {
                self.0.descriptor()
            }
            fn validate(&self, req: &gen_core::GenerationRequest) -> gen_core::Result<()> {
                self.0.validate(req)
            }
            fn generate(
                &self,
                req: &gen_core::GenerationRequest,
                on_progress: &mut dyn FnMut(gen_core::Progress),
            ) -> gen_core::Result<gen_core::GenerationOutput> {
                self.0.generate(req, on_progress)
            }
            fn retained_weight_bytes(&self) -> Option<u64> {
                Some(60 << 30)
            }
        }
        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let worker = thread::spawn(move || {
            run_generator_cache_worker(rx, None);
        });
        assert_eq!(cached_generator_retained_bytes_on(&tx).await.unwrap(), None);
        let (seed_tx, seed_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            seed_stub_entry(cache);
            seed_tx.send(()).expect("ack cache seed");
        }))
        .expect("seed cache entry");
        seed_rx
            .recv_timeout(WORKER_EVENT_TIMEOUT)
            .expect("cache seed ack");
        assert_eq!(
            cached_generator_retained_bytes_on(&tx).await.unwrap(),
            None,
            "a provider that retains nothing grants no credit"
        );
        let (seed_tx, seed_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            cache.install(
                stub_cache_key(),
                CachedGenerator {
                    generator: Box::new(Retaining(StubGenerator {
                        descriptor: stub_descriptor(),
                        contract: None,
                    })),
                    loaded_policy: ExecutionPolicy {
                        offload_policy: OffloadPolicy::Sequential,
                        load_shape: LoadShape::EagerMaterialization,
                        load_shape_declaration_result: LoadShapeDeclarationResult::NotEvaluated,
                    },
                    external_committed_bytes: 0,
                    reclaimable_weight_bytes: 0,
                    provider_resident_bytes: 0,
                },
            );
            seed_tx.send(()).expect("ack cache seed");
        }))
        .expect("seed retaining entry");
        seed_rx
            .recv_timeout(WORKER_EVENT_TIMEOUT)
            .expect("cache seed ack");
        assert_eq!(
            cached_generator_retained_bytes_on(&tx).await.unwrap(),
            Some(60 << 30)
        );
        drop(tx);
        worker.join().expect("cache worker exits");
    }

    #[cfg(native_lane)]
    #[tokio::test]
    async fn evict_cached_generator_frees_the_resident_slot_and_no_ops_when_empty() {
        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let worker = thread::spawn(move || {
            run_generator_cache_worker(rx, None);
        });

        // Seed a resident stub generator (the test replacement for a warm txt2img generator).
        let (seed_tx, seed_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            seed_stub_entry(cache);
            seed_tx.send(()).expect("ack cache seed");
        }))
        .expect("seed cache entry");
        seed_rx
            .recv_timeout(WORKER_EVENT_TIMEOUT)
            .expect("cache seed ack");

        // First evict frees the resident slot and reports it evicted something.
        assert!(
            evict_cached_generator_on(&tx)
                .await
                .expect("evict succeeds"),
            "evicting a resident generator must report true"
        );

        // The slot is now empty.
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send(Box::new(move |cache: &mut GeneratorCache| {
            reply_tx.send(cache.is_empty()).expect("send cache state");
        }))
        .expect("check cache state");
        assert!(
            reply_rx
                .recv_timeout(WORKER_EVENT_TIMEOUT)
                .expect("cache state reply"),
            "the resident generator must be gone after an evict"
        );

        // A second evict on the now-empty slot is a no-op that reports false (never an error).
        assert!(
            !evict_cached_generator_on(&tx)
                .await
                .expect("evict on empty succeeds"),
            "evicting an empty slot must report false, not error"
        );

        drop(tx);
        worker.join().expect("cache worker exits");
    }

    // load → progress → asset: drive the production cache seam end to end with a backend-neutral
    // generator. Collect progress, take the produced image, write a PNG, and build a minimal
    // asset-fact JSON — the same shape (load → generate → persist) the macOS image path follows.
    #[tokio::test]
    async fn cached_generator_loads_progresses_and_writes_asset() {
        let weights = tempfile::tempdir().expect("weights tempdir");
        let spec = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));
        let assets = tempfile::tempdir().expect("asset tempdir");
        let png_path = assets.path().join("stub.png");
        let png_path_for_run = png_path.clone();

        let fact = with_cached_generator_using(
            "sc3724_stub",
            spec,
            "stub load",
            |_id, spec| stub_load(spec),
            move |generator| {
                let req = gen_core::GenerationRequest {
                    width: 2,
                    height: 2,
                    ..Default::default()
                };
                let mut steps: Vec<gen_core::Progress> = Vec::new();
                let output = generator
                    .generate(&req, &mut |progress| steps.push(progress))
                    .map_err(|error| {
                        crate::provider_error(error, |error| WorkerError::Engine(error.to_string()))
                    })?;
                let image = match output {
                    gen_core::GenerationOutput::Images(mut images) => images.remove(0),
                    other => {
                        return Err(WorkerError::Engine(format!(
                            "expected images, got {other:?}"
                        )))
                    }
                };
                let buffer = image::RgbImage::from_raw(image.width, image.height, image.pixels)
                    .ok_or_else(|| {
                        WorkerError::Engine("stub image buffer size mismatch".to_owned())
                    })?;
                buffer
                    .save(&png_path_for_run)
                    .map_err(|error| WorkerError::Engine(error.to_string()))?;
                let step_count = steps
                    .iter()
                    .filter(|p| matches!(p, gen_core::Progress::Step { .. }))
                    .count();
                Ok(serde_json::json!({
                    "assetId": uuid::Uuid::new_v4().to_string(),
                    "path": png_path_for_run.display().to_string(),
                    "steps": step_count,
                }))
            },
        )
        .await
        .expect("stub generate succeeds");

        assert!(
            fact.get("steps")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0)
                >= 1,
            "expected at least one Progress::Step"
        );
        assert!(png_path.exists(), "expected the PNG asset to be written");
        assert!(
            fact.get("assetId")
                .and_then(serde_json::Value::as_str)
                .is_some(),
            "expected the asset fact to carry an asset id"
        );
    }

    // cancel honored: a pre-tripped CancelFlag makes the generator return `Error::Canceled`, which
    // the seam maps to `WorkerError::Canceled` (the typed cancellation the worker distinguishes
    // from generic failure).
    #[tokio::test]
    async fn cached_generator_honors_cancel() {
        let weights = tempfile::tempdir().expect("weights tempdir");
        let spec = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));

        let result = with_cached_generator_using(
            "sc3724_stub",
            spec,
            "stub load",
            |_id, spec| stub_load(spec),
            move |generator| {
                let cancel = gen_core::runtime::CancelFlag::new();
                cancel.cancel();
                let req = gen_core::GenerationRequest {
                    width: 2,
                    height: 2,
                    cancel,
                    ..Default::default()
                };
                generator
                    .generate(&req, &mut |_progress| {})
                    .map(|_| ())
                    .map_err(|error| match error {
                        gen_core::Error::Canceled => WorkerError::Canceled(error.to_string()),
                        other => crate::provider_error(other, |other| {
                            WorkerError::Engine(other.to_string())
                        }),
                    })
            },
        )
        .await;

        assert!(
            matches!(result, Err(WorkerError::Canceled(_))),
            "expected the cancel flag to map to WorkerError::Canceled, got {result:?}"
        );
    }

    // On macOS a fatal owner panic poisons the process-local cache. Run that case alone in a
    // child test process so the intentional fault cannot strand unrelated workspace tests.
    #[tokio::test]
    async fn panicking_job_preserves_platform_cache_fault_contract() {
        #[cfg(target_os = "macos")]
        if std::env::var_os("SCENEWORKS_CACHE_PANIC_CHILD").is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "generator_cache::tests::panicking_job_preserves_platform_cache_fault_contract",
                    "--nocapture",
                ])
                .env("SCENEWORKS_CACHE_PANIC_CHILD", "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "isolated cache fault test failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let weights = tempfile::tempdir().expect("weights tempdir");
        let spec = LoadSpec::new(WeightsSource::Dir(weights.path().to_path_buf()));

        // The error preserves the original fault. macOS also poisons the owner to avoid reusing
        // potentially invalid Metal state; other platforms contain the panic and keep serving.
        let panicked = with_cached_generator_using(
            "sc3724_stub",
            spec.clone(),
            "stub load",
            |_id, spec| stub_load(spec),
            move |_generator| -> WorkerResult<()> {
                panic!("simulated mlx-rs Metal allocation panic");
            },
        )
        .await;
        let msg = match &panicked {
            #[cfg(target_os = "macos")]
            Err(WorkerError::ProcessPoisoned(msg)) => msg,
            #[cfg(not(target_os = "macos"))]
            Err(WorkerError::Engine(msg)) => msg,
            _ => panic!("a job-closure panic used the wrong fault contract: {panicked:?}"),
        };
        assert!(
            msg.contains("was contained"),
            "contained-panic message: {msg}"
        );
        assert!(
            msg.contains("simulated mlx-rs Metal allocation panic"),
            "the original panic text must surface for diagnostics: {msg}"
        );

        // A second job cannot reuse a poisoned owner; non-Mac owners remain usable.
        let after = with_cached_generator_using(
            "sc3724_stub",
            spec,
            "stub load",
            |_id, spec| stub_load(spec),
            move |_generator| Ok(()),
        )
        .await;
        #[cfg(target_os = "macos")]
        assert!(
            matches!(&after, Err(WorkerError::Engine(_))),
            "a poisoned owner must refuse later work, got {after:?}"
        );
        #[cfg(not(target_os = "macos"))]
        assert!(
            after.is_ok(),
            "non-Mac owner should keep serving: {after:?}"
        );
    }

    #[test]
    fn sw7060_observed_cached_residency_bytes_takes_max_of_live_delta_floor_and_retained() {
        assert_eq!(observed_cached_residency_bytes(0, 0, None), 0);
        assert_eq!(
            observed_cached_residency_bytes(4_000, 2_000, Some(3_000)),
            4_000
        );
        assert_eq!(
            observed_cached_residency_bytes(1_000, 6_000, Some(3_000)),
            6_000
        );
        assert_eq!(
            observed_cached_residency_bytes(1_000, 2_000, Some(8_000)),
            8_000
        );
    }

    #[tokio::test]
    async fn sw7060_cache_residency_tracks_exact_resident_lowers_on_replace_and_clears_on_evict_idle_and_panic(
    ) {
        use crate::admission::budget::{
            cached_generator_residency_bytes, cached_residency_test_lock, reclaimable_pool_gb,
            record_cached_generator_residency_bytes, BYTES_PER_GIB_U64,
        };

        struct SizedGenerator {
            inner: StubGenerator,
            retained_bytes: u64,
        }
        impl Generator for SizedGenerator {
            fn descriptor(&self) -> &gen_core::ModelDescriptor {
                self.inner.descriptor()
            }
            fn validate(&self, req: &gen_core::GenerationRequest) -> gen_core::Result<()> {
                self.inner.validate(req)
            }
            fn generate(
                &self,
                req: &gen_core::GenerationRequest,
                on_progress: &mut dyn FnMut(gen_core::Progress),
            ) -> gen_core::Result<gen_core::GenerationOutput> {
                self.inner.generate(req, on_progress)
            }
            fn retained_weight_bytes(&self) -> Option<u64> {
                Some(self.retained_bytes)
            }
        }

        let _residency_guard = cached_residency_test_lock();
        let gpu = "sw7060-cache-residency-lifecycle-gpu";
        assert_eq!(reclaimable_pool_gb(gpu), 0.0);

        let dir_large = tempfile::tempdir().expect("large dir");
        let dir_small = tempfile::tempdir().expect("small dir");
        let dir_fail = tempfile::tempdir().expect("fail dir");
        let spec_large = LoadSpec::new(WeightsSource::Dir(dir_large.path().to_path_buf()))
            .with_offload_policy(OffloadPolicy::Resident);
        let spec_small = LoadSpec::new(WeightsSource::Dir(dir_small.path().to_path_buf()))
            .with_offload_policy(OffloadPolicy::Resident);
        let spec_fail = LoadSpec::new(WeightsSource::Dir(dir_fail.path().to_path_buf()))
            .with_offload_policy(OffloadPolicy::Resident);

        let (tx, rx) = mpsc::channel::<GeneratorJob>();
        let worker = thread::spawn(move || {
            run_generator_cache_worker_with_residency(
                rx,
                None,
                Some(cache_thread::ResidencyObserver::new(
                    CachedGenerator::observed_residency_bytes,
                    record_cached_generator_residency_bytes,
                )),
                Default::default(),
            );
        });

        // 1. Load Large (24 GiB) -> reclaimable_pool_gb reflects 24 GiB.
        with_cached_generator_for_request_after_cold_admission_using_on(
            &tx,
            no_transform_eviction(),
            "sw7060_large",
            spec_large.clone(),
            "large load",
            24 * BYTES_PER_GIB_U64,
            |_| Ok(()),
            |_id, _spec| {
                Ok(Box::new(SizedGenerator {
                    inner: StubGenerator {
                        descriptor: stub_descriptor(),
                        contract: None,
                    },
                    retained_bytes: 24 * BYTES_PER_GIB_U64,
                }))
            },
            |_gen, _cache, _loaded, _warm, _ext, _prov| Ok(()),
        )
        .await
        .expect("large load succeeds");
        assert_eq!(cached_generator_residency_bytes(), 24 * BYTES_PER_GIB_U64);
        assert!((reclaimable_pool_gb(gpu) - 24.0).abs() < 1e-6);

        // 2. Replace Large (24 GiB) with Small (6 GiB) -> drops down to 6 GiB (no monotonic phantom VRAM).
        with_cached_generator_for_request_after_cold_admission_using_on(
            &tx,
            no_transform_eviction(),
            "sw7060_small",
            spec_small.clone(),
            "small load",
            6 * BYTES_PER_GIB_U64,
            |_| Ok(()),
            |_id, _spec| {
                Ok(Box::new(SizedGenerator {
                    inner: StubGenerator {
                        descriptor: stub_descriptor(),
                        contract: None,
                    },
                    retained_bytes: 6 * BYTES_PER_GIB_U64,
                }))
            },
            |_gen, _cache, _loaded, _warm, _ext, _prov| Ok(()),
        )
        .await
        .expect("small load succeeds");
        assert_eq!(cached_generator_residency_bytes(), 6 * BYTES_PER_GIB_U64);
        assert!(
            (reclaimable_pool_gb(gpu) - 6.0).abs() < 1e-6,
            "replacing Large with Small must lower reclaimable_pool_gb, not keep 24 GiB high-water"
        );

        // 3. Explicit eviction resets residency to 0 immediately.
        assert!(evict_cached_generator_on(&tx).await.expect("evict"));
        assert_eq!(cached_generator_residency_bytes(), 0);
        assert_eq!(reclaimable_pool_gb(gpu), 0.0);

        // 4. Cold-miss `discard_entry()` before a failing replacement load leaves residency at 0.
        with_cached_generator_for_request_after_cold_admission_using_on(
            &tx,
            no_transform_eviction(),
            "sw7060_large",
            spec_large.clone(),
            "reload large",
            12 * BYTES_PER_GIB_U64,
            |_| Ok(()),
            |_id, _spec| {
                Ok(Box::new(SizedGenerator {
                    inner: StubGenerator {
                        descriptor: stub_descriptor(),
                        contract: None,
                    },
                    retained_bytes: 12 * BYTES_PER_GIB_U64,
                }))
            },
            |_gen, _cache, _loaded, _warm, _ext, _prov| Ok(()),
        )
        .await
        .expect("reload succeeds");
        assert_eq!(cached_generator_residency_bytes(), 12 * BYTES_PER_GIB_U64);

        let failed = with_cached_generator_for_request_after_cold_admission_using_on(
            &tx,
            no_transform_eviction(),
            "sw7060_fail",
            spec_fail,
            "failing load",
            8 * BYTES_PER_GIB_U64,
            |_| Ok(()),
            |_id, _spec| Err(gen_core::Error::backend(std::io::Error::other("boom"))),
            |_gen, _cache, _loaded, _warm, _ext, _prov| Ok(()),
        )
        .await;
        assert!(failed.is_err());
        assert_eq!(
            cached_generator_residency_bytes(),
            0,
            "cold-miss discard_entry() must clear residency to 0 even when the replacement load fails"
        );
        assert_eq!(reclaimable_pool_gb(gpu), 0.0);

        drop(tx);
        worker.join().expect("cache worker exits");

        // 5. Idle timeout eviction resets residency to 0.
        // The observer still records the process-wide residency (what the assertions read) and also
        // forwards this worker's reports, so the test waits on THIS worker's eviction event rather than
        // the process-wide value, which a parallel test's production-worker evict can reset to 0.
        let (idle_observer, idle_reports) =
            forwarding_residency_observer(CachedGenerator::observed_residency_bytes, true);
        let (idle_tx, idle_rx) = mpsc::channel::<GeneratorJob>();
        let idle_worker = thread::spawn(move || {
            run_generator_cache_worker_with_residency(
                idle_rx,
                Some(Duration::from_millis(25)),
                Some(idle_observer),
                Default::default(),
            );
        });
        with_cached_generator_for_request_after_cold_admission_using_on(
            &idle_tx,
            no_transform_eviction(),
            "sw7060_idle",
            spec_small.clone(),
            "idle load",
            10 * BYTES_PER_GIB_U64,
            |_| Ok(()),
            |_id, _spec| {
                Ok(Box::new(SizedGenerator {
                    inner: StubGenerator {
                        descriptor: stub_descriptor(),
                        contract: None,
                    },
                    retained_bytes: 10 * BYTES_PER_GIB_U64,
                }))
            },
            |_gen, _cache, _loaded, _warm, _ext, _prov| Ok(()),
        )
        .await
        .expect("idle load succeeds");
        assert_eq!(cached_generator_residency_bytes(), 10 * BYTES_PER_GIB_U64);
        // Wait for the idle worker's own eviction report WITHOUT sending on `idle_tx` (a job queued
        // before the idle `recv_timeout` fires resets the idle window). Polling the process-wide value
        // flaked: a parallel test's evict on the production generator worker reported 0 early, the
        // probe below then ran BEFORE the idle eviction, saw the model and acked `false`.
        wait_for_reported_eviction(&idle_reports);
        assert_eq!(
            cached_generator_residency_bytes(),
            0,
            "idle timeout eviction must reset residency to 0"
        );
        // The worker reported the eviction, so the probe must find the slot empty.
        let (ack_tx, ack_rx) = mpsc::channel();
        idle_tx
            .send(Box::new(move |cache: &mut GeneratorCache| {
                let _ = ack_tx.send(cache.is_empty());
            }))
            .expect("probe idle cache");
        assert!(ack_rx.recv_timeout(WORKER_EVENT_TIMEOUT).expect("idle ack"));
        assert_eq!(reclaimable_pool_gb(gpu), 0.0);
        drop(idle_tx);
        idle_worker.join().expect("idle worker exits");

        // 6. Panic containment (non-fatal CUDA worker policy) evicts and resets residency to 0.
        let (panic_tx, panic_rx) = mpsc::channel::<GeneratorJob>();
        let panic_worker = thread::spawn(move || {
            cache_thread::run_cache_worker_with_panic_policy_and_residency(
                panic_rx,
                None,
                GENERATOR_EVICT_BEFORE_LOAD,
                false,
                Some(cache_thread::ResidencyObserver::new(
                    CachedGenerator::observed_residency_bytes,
                    record_cached_generator_residency_bytes,
                )),
                |_key: &LoadIdentity, _secs| {},
            );
        });
        with_cached_generator_for_request_after_cold_admission_using_on(
            &panic_tx,
            no_transform_eviction(),
            "sw7060_panic",
            spec_small.clone(),
            "panic seed load",
            16 * BYTES_PER_GIB_U64,
            |_| Ok(()),
            |_id, _spec| {
                Ok(Box::new(SizedGenerator {
                    inner: StubGenerator {
                        descriptor: stub_descriptor(),
                        contract: None,
                    },
                    retained_bytes: 16 * BYTES_PER_GIB_U64,
                }))
            },
            |_gen, _cache, _loaded, _warm, _ext, _prov| Ok(()),
        )
        .await
        .expect("panic seed succeeds");
        assert_eq!(cached_generator_residency_bytes(), 16 * BYTES_PER_GIB_U64);

        let panicked = with_cached_generator_for_request_after_cold_admission_using_on(
            &panic_tx,
            no_transform_eviction(),
            "sw7060_panic",
            spec_small,
            "panic run",
            16 * BYTES_PER_GIB_U64,
            |_| Ok(()),
            |_id, _spec| unreachable!("warm hit"),
            |_gen, _cache, _loaded, _warm, _ext, _prov| -> WorkerResult<()> {
                panic!("simulated CUDA OOM panic");
            },
        )
        .await;
        assert!(panicked.is_err());
        assert_eq!(
            cached_generator_residency_bytes(),
            0,
            "panic containment must clear cached residency to 0"
        );
        assert_eq!(reclaimable_pool_gb(gpu), 0.0);
        drop(panic_tx);
        panic_worker.join().expect("panic worker exits");
    }
}
