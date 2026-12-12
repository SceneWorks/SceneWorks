//! MLX memory adapter binary (`SW-7068`, `SW-7069`).
//!
//! Drives `"probe"`, `"run"`, `"run_batch"`, `"assess_batch"`, watched canary/campaign routes,
//! and `"native_boundary_self_test"` generically through `runtime_macos::catalog()` and
//! `sceneworks_core::registry` with zero per-family match arms or auxiliary family modules.

#[cfg(test)]
#[allow(dead_code)]
mod adapter_test_support;

#[cfg(not(target_os = "macos"))]
compile_error!("memory-mlx-adapter is supported only on macOS");

#[path = "mlx_runtime_family.rs"]
mod mlx_runtime_family;
use mlx_runtime_family::*;

use mlx_rs::memory::{
    clear_cache, get_active_memory, get_cache_memory, get_memory_limit, get_peak_memory,
    reset_peak_memory,
};
use runtime_macos::gen_core::{
    AudioTrack, GenerationRequest, Image, LoadSpec, MemoryPhase, MemoryRunContext,
    MemoryStructuralResidentEvidence, Progress,
};
use sceneworks_memory_adapter as protocol;
use sceneworks_memory_adapter::generic_runner::{
    assess_registered_batch, next_telemetry_phase, run_probe, run_registered_batch,
    run_registered_route, BackendAdapterHooks, CaptureTelemetrySession, ObservedPhaseMemory,
    PhaseMemorySample,
};
use sceneworks_memory_adapter::native_boundary;
use sceneworks_memory_adapter::registered_route::CatalogRef;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::process::Command;
use std::rc::Rc;
use std::time::Duration;

type SharedWatchdog = Rc<RefCell<Option<WatchdogSocketGuard>>>;

#[derive(Debug, PartialEq, Eq)]
struct WiredLimit {
    bytes: u64,
    source: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PhaseMemory {
    active: u64,
    cache: u64,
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
}

struct MlxTelemetrySession {
    current_phase: MemoryPhase,
    load_sample: Option<PhaseMemory>,
    conditioning: Option<PhaseMemory>,
    denoise: Option<PhaseMemory>,
    decode: Option<PhaseMemory>,
    coherence_before: (u64, u64),
    watchdog: Option<SharedWatchdog>,
    progress_error: Option<String>,
}

impl MlxTelemetrySession {
    fn with_watchdog(watchdog: Option<SharedWatchdog>) -> Self {
        Self {
            current_phase: MemoryPhase::Conditioning,
            load_sample: None,
            conditioning: None,
            denoise: None,
            decode: None,
            coherence_before: gpu_view_retries(),
            watchdog,
            progress_error: None,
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
    fn begin_load_window(&mut self) -> Result<(), String> {
        if let Some(watchdog) = &self.watchdog {
            if let Some(guard) = watchdog.borrow_mut().as_mut() {
                guard.mark_phase_if_next("common_load")?;
            }
        }
        clear_cache();
        reset_peak_memory();
        self.load_sample = None;
        Ok(())
    }

    fn end_load_window(&mut self) -> Result<Option<PhaseMemorySample>, String> {
        let captured = PhaseMemory::capture();
        self.load_sample = Some(captured);
        Ok(Some(captured.to_sample()))
    }

    fn begin_phase_window(&mut self) -> Result<(), String> {
        clear_cache();
        reset_peak_memory();
        self.current_phase = MemoryPhase::Conditioning;
        self.conditioning = None;
        self.denoise = None;
        self.decode = None;
        self.progress_error = None;
        self.coherence_before = gpu_view_retries();
        if let Some(watchdog) = &self.watchdog {
            if let Some(guard) = watchdog.borrow_mut().as_mut() {
                guard.mark_phase("primary_conditioning")?;
            }
        }
        Ok(())
    }

    fn on_progress(&mut self, progress: Progress) {
        if self.progress_error.is_some() {
            return;
        }
        if let Some(next) = next_telemetry_phase(self.current_phase, progress) {
            self.record_current_phase();
            self.current_phase = next;
            let phase_name = match next {
                MemoryPhase::Conditioning => "primary_conditioning",
                MemoryPhase::Denoise => "primary_denoise",
                MemoryPhase::Decode => "primary_decode",
            };
            if let Some(watchdog) = &self.watchdog {
                if let Some(guard) = watchdog.borrow_mut().as_mut() {
                    if let Err(error) = guard.mark_phase(phase_name) {
                        self.progress_error = Some(error);
                    }
                }
            }
        }
    }

    fn has_progress_error(&self) -> bool {
        self.progress_error.is_some()
    }

    fn take_progress_error(&mut self) -> Option<String> {
        self.progress_error.take()
    }

    fn on_execution_boundary(&mut self, boundary: &str) -> Result<(), String> {
        if let Some(watchdog) = &self.watchdog {
            if let Some(guard) = watchdog.borrow_mut().as_mut() {
                guard.mark_phase_if_next(boundary)?;
            }
        }
        Ok(())
    }

    fn finish_phase_window(&mut self) -> Result<ObservedPhaseMemory, String> {
        if let Some(error) = self.progress_error.take() {
            return Err(error);
        }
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
    watchdog: Option<SharedWatchdog>,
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
        Ok(Box::new(MlxTelemetrySession::with_watchdog(
            self.watchdog.clone(),
        )))
    }

    fn on_measured_video(
        &self,
        request: &Value,
        frames: &[Image],
        fps: u32,
        audio: Option<&AudioTrack>,
    ) -> Result<Option<Value>, String> {
        if request.pointer("/planned/_watchdog").is_none() {
            return Ok(None);
        }
        Ok(Some(summarize_watched_video_output(frames, fps, audio)))
    }

    fn prepare_load_spec(&self, route_id: &str, spec: &mut LoadSpec) -> Result<(), String> {
        match route_id {
            "wan2_2_t2v_14b" | "wan2_2_i2v_14b" => {
                spec.resolved_route = Some(route_id.to_owned());
                runtime_macos::calibration::wan::i2v_memory_strategy::prepare_load_spec(
                    spec, route_id,
                )
                .map_err(|error| format!("prepare the {route_id} load spec: {error}"))
            }
            "scail2_14b" => {
                // `mlx-gen-scail2` reads its tier from the already-packed snapshot directory and
                // refuses/withholds its production memory receipt whenever `spec.quantize` is set
                // (unlike `candle-gen-scail2`, which requires `spec.quantize == packed_quant`).
                spec.quantize = None;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn project_loaded_memory_context(
        &self,
        route_id: &str,
        spec: &LoadSpec,
        structural_evidence: Option<&MemoryStructuralResidentEvidence>,
        request: &mut GenerationRequest,
        context: &mut MemoryRunContext,
    ) -> Result<(), String> {
        match route_id {
            "wan2_2_t2v_14b" | "wan2_2_i2v_14b" => {
                let prepared =
                    runtime_macos::calibration::wan::i2v_memory_strategy::prepare(spec, route_id)
                        .map_err(|error| format!("seal the {route_id} receipt: {error}"))?;
                let contract =
                    runtime_macos::calibration::wan::i2v_memory_strategy::request_contract_for_mode(
                        &prepared,
                        context.mode.as_key(),
                    )
                    .map_err(|error| format!("resolve the {route_id} request contract: {error}"))?;
                contract
                    .validate_selection(&context.selection)
                    .map_err(|error| format!("select the {route_id} request memory: {error}"))?;
                request.memory = contract.generation_memory(&context.selection);
                let revision =
                    runtime_macos::calibration::wan::i2v_memory_strategy::request_evidence_revision(
                        &prepared, request,
                    )
                    .map_err(|error| format!("mint the {route_id} request receipt: {error}"))?;
                context.overlay = Some(prepared.adapter_identity);
                context.evidence_revision = revision;
                Ok(())
            }
            "scail2_14b" => {
                let fallback_evidence;
                let evidence = match structural_evidence {
                    Some(evidence) => evidence,
                    None => {
                        fallback_evidence =
                            runtime_macos::calibration::scail2::memory_strategy::structural_resident_evidence(
                                spec,
                            )
                            .map_err(|error| format!("seal the {route_id} receipt: {error}"))?;
                        &fallback_evidence
                    }
                };
                let revision =
                    runtime_macos::calibration::scail2::memory_strategy::request_evidence_revision(
                        evidence,
                        request,
                        context.selection,
                    )
                    .map_err(|error| format!("mint the {route_id} request receipt: {error}"))?;
                context.evidence_revision = revision;
                Ok(())
            }
            _ => Ok(()),
        }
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
        watchdog: None,
    };
    let catalog = build_catalog()?;
    let view = catalog_ref(&catalog);
    run_probe(&hooks, &view)
}

fn run(request: &Value) -> Result<Value, String> {
    let closures = packaged_anchor_loader_closures()?;
    run_with_watchdog(
        sceneworks_core::memory_anchor::packaged_memory_anchors(),
        &closures,
        request,
        None,
    )
}

/// [`run`] over a caller-supplied store and declarations, so exceeded-bound refusal wiring can be
/// tested deterministically without coupling to whatever the packaged store carries at the current
/// pin.
#[cfg_attr(not(test), allow(dead_code))]
fn run_with(
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
    closures: &sceneworks_core::memory_anchor::AnchorLoaderClosures,
    request: &Value,
) -> Result<Value, String> {
    run_with_watchdog(store, closures, request, None)
}

fn run_with_watchdog(
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
    closures: &sceneworks_core::memory_anchor::AnchorLoaderClosures,
    request: &Value,
    watchdog: Option<SharedWatchdog>,
) -> Result<Value, String> {
    let hooks = MlxAdapterHooks {
        store,
        closures,
        watchdog,
    };
    let catalog = build_catalog()?;
    let view = catalog_ref(&catalog);
    run_registered_route(&hooks, &view, request)
}

fn run_batch(request: &Value) -> Result<Value, String> {
    let closures = packaged_anchor_loader_closures()?;
    let hooks = MlxAdapterHooks {
        store: sceneworks_core::memory_anchor::packaged_memory_anchors(),
        closures: &closures,
        watchdog: None,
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
        "provision_ideogram46_affine" => protocol::provision_ideogram46_affine(&request),
        "run" => run(&request),
        "run_batch" => run_batch(&request),
        "assess_batch" => assess_batch(&request),
        action @ ("canary"
        | "product_envelope_canary"
        | "campaign_entry"
        | "bounded_carrier_proof"
        | "bounded_campaign_entry") => run_watched_registered_route(action, &request),
        native_boundary::SELF_TEST_ACTION | native_boundary::LEGACY_FLUX3_SELF_TEST_ACTION => {
            native_boundary::native_boundary_self_test(&request, "mlx")
        }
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
