//! MLX memory adapter binary (`SW-7068`).
//!
//! Drives `"probe"`, `"run"`, `"run_batch"`, and `"assess_batch"` generically through the
//! `runtime_macos::catalog()` registry (`RouteRecord` / `ProviderRegistry`) and
//! `sceneworks_core::registry` with zero per-family match arms.

#[cfg(test)]
#[allow(dead_code)]
mod adapter_test_support;

#[cfg(not(target_os = "macos"))]
compile_error!("memory-mlx-adapter is supported only on macOS");

#[path = "mlx_runtime_family.rs"]
mod mlx_runtime_family;
use mlx_runtime_family::*;

#[path = "mlx_ltx_family.rs"]
mod mlx_ltx_family;

#[allow(dead_code)]
#[path = "flux3_common.rs"]
mod flux3_common;

use mlx_rs::memory::{
    clear_cache, get_active_memory, get_cache_memory, get_memory_limit, get_peak_memory,
    reset_peak_memory,
};
use runtime_macos::gen_core::{
    GenerationMemory, GenerationOutput, GenerationRequest, Generator, Image, LoadShape, LoadSpec,
    MemoryBudget, MemoryCacheState, MemoryCalibrationIdentity, MemoryGeometry, MemoryMode,
    MemoryNumericTier, MemoryOptimizationAuthority, MemoryPhase, MemoryRunContext,
    MemoryRunOutcome, MemorySafetyDecision, MemorySelection, MemoryStrategy,
    MemoryStrategyParameters, OffloadPolicy, Precision, Progress, Quant, TransformerComponent,
    VideoMode, WeightsSource,
};
use sceneworks_memory_adapter as protocol;
use sceneworks_memory_adapter::generic_runner::{
    assess_registered_batch, run_probe, run_registered_batch, run_registered_route,
    BackendAdapterHooks, CaptureTelemetrySession, ObservedPhaseMemory, PhaseMemorySample,
};
use sceneworks_memory_adapter::registered_route::CatalogRef;
use serde_json::{json, Value};
use std::cell::Cell;
use std::io::Read;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;

const MIB: u64 = 1024 * 1024;
#[allow(dead_code)]
const MAX_THRESHOLD: f64 = 3e-2;
#[allow(dead_code)]
const MEAN_THRESHOLD: f64 = 3e-3;

#[derive(Debug, PartialEq, Eq)]
struct WiredLimit {
    bytes: u64,
    source: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
enum ScopedGenerationFailureKind {
    Canceled,
    Error,
    Finish,
}

#[allow(dead_code)]
type AfterConfigurationHook = fn(&mut GenerationRequest) -> Result<(), String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PhaseMemory {
    active: u64,
    cache: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
enum PredictedPeakBasis {
    HistoricalImageAllocatorBound,
    ResidentActive,
}

#[allow(dead_code)]
const VIDEO_PREDICTED_PEAK_BASIS: PredictedPeakBasis = PredictedPeakBasis::ResidentActive;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PredictedPhasePeaks {
    conditioning: u64,
    denoise: u64,
    decode: u64,
    overall: u64,
}

impl PredictedPhasePeaks {
    #[allow(dead_code)]
    fn json(self) -> Value {
        json!({
            "conditioning": self.conditioning,
            "denoise": self.denoise,
            "decode": self.decode,
            "overall": self.overall,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AllocatorState {
    active: u64,
    cache: u64,
}

impl AllocatorState {
    #[allow(dead_code)]
    fn capture_current() -> Self {
        Self {
            active: get_active_memory() as u64,
            cache: get_cache_memory() as u64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LifecycleMemoryBounds {
    clean_warm_peak: u64,
    clean_post_cleanup: AllocatorState,
    tolerance_bytes: u64,
}

#[allow(dead_code)]
impl LifecycleMemoryBounds {
    fn from_clean_warm(clean_warm_peak: u64, clean_post_cleanup: AllocatorState) -> Self {
        Self {
            clean_warm_peak,
            clean_post_cleanup,
            tolerance_bytes: clean_warm_peak / 50,
        }
    }

    fn allows_warm_peak(self, peak: u64) -> bool {
        peak <= self.clean_warm_peak.saturating_add(self.tolerance_bytes)
    }

    fn allows_retained(self, retained: AllocatorState) -> bool {
        retained.active
            <= self
                .clean_post_cleanup
                .active
                .saturating_add(self.tolerance_bytes)
            && retained.cache
                <= self
                    .clean_post_cleanup
                    .cache
                    .saturating_add(self.tolerance_bytes)
    }
}

impl PhaseMemory {
    fn allocator_bytes(self) -> u64 {
        self.active.saturating_add(self.cache)
    }

    fn overall(phases: &[Self]) -> Self {
        Self {
            active: phases.iter().map(|phase| phase.active).max().unwrap_or(0),
            cache: phases.iter().map(|phase| phase.cache).max().unwrap_or(0),
        }
    }

    fn capture() -> Self {
        Self {
            active: get_peak_memory() as u64,
            cache: get_cache_memory() as u64,
        }
    }

    fn to_sample(self) -> PhaseMemorySample {
        PhaseMemorySample {
            active_bytes: self.active,
            allocator_bytes: self.allocator_bytes(),
            reclaimable_bytes: self.cache,
        }
    }

    #[allow(dead_code)]
    fn json(self) -> Value {
        json!({
            "activeBytes": self.active,
            "allocatorBytes": self.allocator_bytes(),
            "reclaimableBytes": self.cache,
        })
    }
}

struct MlxTelemetrySession {
    current_phase: MemoryPhase,
    conditioning: Option<PhaseMemory>,
    denoise: Option<PhaseMemory>,
    decode: Option<PhaseMemory>,
    coherence_before: (u64, u64),
}

impl MlxTelemetrySession {
    fn new() -> Self {
        Self {
            current_phase: MemoryPhase::Conditioning,
            conditioning: None,
            denoise: None,
            decode: None,
            coherence_before: gpu_view_retries(),
        }
    }

    fn record_current_phase(&mut self) {
        let captured = PhaseMemory::capture();
        match self.current_phase {
            MemoryPhase::Conditioning => {
                self.conditioning = Some(
                    self.conditioning
                        .map_or(captured, |prev| PhaseMemory::overall(&[prev, captured])),
                );
            }
            MemoryPhase::Denoise => {
                self.denoise = Some(
                    self.denoise
                        .map_or(captured, |prev| PhaseMemory::overall(&[prev, captured])),
                );
            }
            MemoryPhase::Decode => {
                self.decode = Some(
                    self.decode
                        .map_or(captured, |prev| PhaseMemory::overall(&[prev, captured])),
                );
            }
        }
        reset_peak_memory();
    }
}

impl CaptureTelemetrySession for MlxTelemetrySession {
    fn begin_phase_window(&mut self) -> Result<(), String> {
        clear_cache();
        reset_peak_memory();
        self.current_phase = MemoryPhase::Conditioning;
        self.conditioning = None;
        self.denoise = None;
        self.decode = None;
        self.coherence_before = gpu_view_retries();
        Ok(())
    }

    fn on_progress(&mut self, progress: Progress) {
        let next = match progress {
            Progress::Step { current: 1, .. } => Some(MemoryPhase::Denoise),
            Progress::Decoding => Some(MemoryPhase::Decode),
            _ => None,
        };
        if let Some(next) = next {
            if self.current_phase != next {
                self.record_current_phase();
                self.current_phase = next;
            }
        }
    }

    fn finish_phase_window(&mut self) -> Result<ObservedPhaseMemory, String> {
        self.record_current_phase();
        report_gpu_view_retries(self.coherence_before);
        let fallback = PhaseMemory::capture();
        let conditioning = self.conditioning.unwrap_or(fallback);
        let denoise = self.denoise.unwrap_or(conditioning);
        let decode = self.decode.unwrap_or(denoise);
        let overall = PhaseMemory::overall(&[conditioning, denoise, decode]);
        Ok(ObservedPhaseMemory {
            conditioning: conditioning.to_sample(),
            denoise: denoise.to_sample(),
            decode: decode.to_sample(),
            overall: overall.to_sample(),
        })
    }

    fn clear_cache(&mut self) {
        clear_cache();
    }

    fn settled_bytes(&self) -> Result<u64, String> {
        Ok(get_active_memory() as u64)
    }
}

struct MlxAdapterHooks<'a> {
    store: Option<&'a sceneworks_core::memory_anchor::MemoryAnchorStore>,
    closures: &'a sceneworks_core::memory_anchor::AnchorLoaderClosures,
}

impl BackendAdapterHooks for MlxAdapterHooks<'_> {
    fn backend_name(&self) -> &'static str {
        runtime_macos::BACKEND
    }

    fn adapter_name(&self) -> &'static str {
        "memory-mlx-adapter"
    }

    fn probe_hardware(&self) -> Result<Value, String> {
        mlx_runtime_family::probe()
    }

    fn check_exceeded_bound(&self, request: &Value) -> Result<Option<String>, String> {
        match self.store {
            Some(store) => exceeded_bound_capture_refusal_in(store, self.closures, request),
            None => Ok(None),
        }
    }

    fn open_telemetry_session(
        &self,
        _request: &Value,
    ) -> Result<Box<dyn CaptureTelemetrySession>, String> {
        Ok(Box::new(MlxTelemetrySession::new()))
    }
}

fn build_catalog() -> Result<runtime_macos::RuntimeCatalog, String> {
    runtime_macos::catalog().map_err(|error| format!("build MLX catalog: {error}"))
}

fn catalog_ref(catalog: &runtime_macos::RuntimeCatalog) -> CatalogRef<'_> {
    CatalogRef {
        backend: catalog.backend(),
        platform: catalog.platform(),
        media: catalog.media(),
        audio: catalog.audio(),
    }
}

fn probe() -> Result<Value, String> {
    let closures = packaged_anchor_loader_closures()?;
    let hooks = MlxAdapterHooks {
        store: sceneworks_core::memory_anchor::packaged_memory_anchors(),
        closures: &closures,
    };
    let catalog = build_catalog()?;
    let view = catalog_ref(&catalog);
    run_probe(&hooks, &view)
}

fn run(request: &Value) -> Result<Value, String> {
    let closures = packaged_anchor_loader_closures()?;
    run_with(
        sceneworks_core::memory_anchor::packaged_memory_anchors(),
        &closures,
        request,
    )
}

/// [`run`] over a caller-supplied store and declarations, so exceeded-bound refusal wiring can be
/// tested deterministically without coupling to whatever the packaged store carries at the current
/// pin.
fn run_with(
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
    closures: &sceneworks_core::memory_anchor::AnchorLoaderClosures,
    request: &Value,
) -> Result<Value, String> {
    let hooks = MlxAdapterHooks { store, closures };
    let catalog = build_catalog()?;
    let view = catalog_ref(&catalog);
    run_registered_route(&hooks, &view, request)
}

fn run_batch(request: &Value) -> Result<Value, String> {
    let closures = packaged_anchor_loader_closures()?;
    let hooks = MlxAdapterHooks {
        store: sceneworks_core::memory_anchor::packaged_memory_anchors(),
        closures: &closures,
    };
    let catalog = build_catalog()?;
    let view = catalog_ref(&catalog);
    run_registered_batch(&hooks, &view, request)
}

fn assess_batch(request: &Value) -> Result<Value, String> {
    let catalog = build_catalog()?;
    let view = catalog_ref(&catalog);
    assess_registered_batch(&view, request)
}

fn main() {
    let request = protocol::request_from_stdin().unwrap_or_else(|error| protocol::fail(error));
    let response = match protocol::action(&request).unwrap_or_else(|error| protocol::fail(error)) {
        "probe" => probe(),
        "run" => run(&request),
        "run_batch" => run_batch(&request),
        "assess_batch" => assess_batch(&request),
        // Auxiliary special actions retained for SW-7069 retirement:
        "canary" => mlx_ltx_family::run_ltx_canary(&request),
        "product_envelope_canary" => mlx_ltx_family::run_ltx_product_envelope_canary(&request),
        mlx_ltx_family::LTX_CAMPAIGN_ENTRY_ACTION => {
            mlx_ltx_family::run_ltx_campaign_entry(&request)
        }
        mlx_ltx_family::LTX_BOUNDED_CARRIER_ACTION => {
            mlx_ltx_family::run_ltx_bounded_carrier_proof(&request)
        }
        mlx_ltx_family::LTX_BOUNDED_CAMPAIGN_ACTION => {
            mlx_ltx_family::run_ltx_bounded_campaign_entry(&request)
        }
        flux3_common::boundary_self_test::SELF_TEST_ACTION => {
            flux3_common::boundary_self_test::native_boundary_self_test(&request, "mlx")
        }
        protocol::SUPRA2_IMG_CONVERT_ACTION => protocol::supra2_convert(&request),
        other => Err(format!("unsupported action {other:?}")),
    }
    .unwrap_or_else(|error| protocol::fail(error));
    protocol::flush_deferred_notes();
    protocol::write_response(&response).unwrap_or_else(|error| protocol::fail(error));
}

#[cfg(test)]
#[path = "mlx_exceeded_bound_tests.rs"]
mod exceeded_bound_tests;

#[cfg(test)]
#[path = "mlx_registered_route_tests.rs"]
mod registered_route_tests;
