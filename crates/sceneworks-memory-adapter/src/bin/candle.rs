//! Candle CUDA memory adapter binary (`SW-7068`, `SW-7069`).
//!
//! Drives `"probe"`, `"run"`, `"run_batch"`, `"assess_batch"`, generic endpoint capture/probe/
//! output inspection, and `"native_boundary_self_test"` generically through
//! `runtime_cuda::catalog()` and `sceneworks_core::registry` with zero per-family dispatch arms
//! or auxiliary family modules.

#[cfg(test)]
#[allow(dead_code)]
mod adapter_test_support;

#[cfg(target_os = "macos")]
compile_error!("memory-candle-adapter is supported only on CUDA hosts");

#[path = "candle_runtime_family.rs"]
mod candle_runtime_family;
use candle_runtime_family::*;

use runtime_cuda::gen_core::{
    GenerationRequest, Image, LoadSpec, MemoryPhase, MemoryRunContext,
    MemoryStructuralResidentEvidence, Progress,
};
use runtime_cuda::media::testkit::{StableIdleConfig, VramProbe};
use sceneworks_memory_adapter as protocol;
use sceneworks_memory_adapter::generic_runner::{
    assess_registered_batch, next_telemetry_phase, run_probe, run_registered_batch,
    run_registered_route, validate_registered_artifact_plan, validate_registered_plan,
    BackendAdapterHooks, CaptureTelemetrySession, ObservedPhaseMemory, PhaseMemorySample,
};
use sceneworks_memory_adapter::native_boundary;
use sceneworks_memory_adapter::registered_route::CatalogRef;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

#[derive(Clone)]
struct NvidiaSmi {
    executable: PathBuf,
    physical_id: String,
}

impl NvidiaSmi {
    fn resolve() -> Result<Self, String> {
        let executable = if cfg!(windows) {
            let system_root =
                std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".to_owned());
            PathBuf::from(system_root)
                .join("System32")
                .join("nvidia-smi.exe")
        } else {
            PathBuf::from("/usr/bin/nvidia-smi")
        };
        if !executable.is_file() {
            return Err(format!(
                "trusted nvidia-smi path does not exist: {}",
                executable.display()
            ));
        }
        let physical_id = std::env::var("CUDA_VISIBLE_DEVICES")
            .ok()
            .and_then(|value| value.split(',').next().map(str::trim).map(str::to_owned))
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| "0".to_owned());
        Ok(Self {
            executable,
            physical_id,
        })
    }

    fn query(&self, fields: &str) -> Result<String, String> {
        let output = Command::new(&self.executable)
            .arg(format!("--id={}", self.physical_id))
            .arg(format!("--query-gpu={fields}"))
            .arg("--format=csv,noheader,nounits")
            .output()
            .map_err(|error| format!("start {}: {error}", self.executable.display()))?;
        if !output.status.success() {
            return Err(format!(
                "{} query failed: {}",
                self.executable.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    }

    fn used_bytes(&self) -> Result<u64, String> {
        self.query("memory.used")?
            .parse::<u64>()
            .map(|used_mib| used_mib * MIB)
            .map_err(|error| format!("parse nvidia-smi memory.used: {error}"))
    }

    fn query_bounded(&self, fields: &str, timeout: Duration) -> Result<String, String> {
        let started = Instant::now();
        let mut child = Command::new(&self.executable)
            .arg(format!("--id={}", self.physical_id))
            .arg(format!("--query-gpu={fields}"))
            .arg("--format=csv,noheader,nounits")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| format!("start {}: {error}", self.executable.display()))?;
        loop {
            let status = match child.try_wait() {
                Ok(status) => status,
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("poll telemetry child: {error}"));
                }
            };
            if status.is_some() {
                let output = child
                    .wait_with_output()
                    .map_err(|error| error.to_string())?;
                return if output.status.success() {
                    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
                } else {
                    Err(format!(
                        "nvidia-smi query failed: {}",
                        String::from_utf8_lossy(&output.stderr).trim()
                    ))
                };
            }
            if started.elapsed() >= timeout {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("selected GPU telemetry query exceeded {timeout:?}"));
            }
            std::thread::sleep(
                Duration::from_millis(10).min(timeout.saturating_sub(started.elapsed())),
            );
        }
    }
}

type VramPhaseCloser = Box<dyn FnOnce(&VramProbe) -> f64>;
type VramWindowCloser = Box<dyn FnOnce(&mut VramProbe) -> f64>;

fn start_vram_phase(vram: &VramProbe) -> VramPhaseCloser {
    let phase = vram.phase();
    Box::new(move |probe: &VramProbe| probe.end_observed(phase))
}

fn start_vram_load_phase(vram: &VramProbe) -> VramWindowCloser {
    let phase = vram.phase();
    Box::new(move |probe: &mut VramProbe| {
        probe.end_load(phase);
        probe.report().load_peak_gb
    })
}

fn start_vram_gen_phase(vram: &VramProbe) -> VramWindowCloser {
    let phase = vram.phase();
    Box::new(move |probe: &mut VramProbe| {
        probe.end_gen(phase);
        probe.report().peak_gb
    })
}

fn cuda_sample(device_bytes: u64) -> PhaseMemorySample {
    PhaseMemorySample {
        active_bytes: device_bytes,
        allocator_bytes: device_bytes,
        reclaimable_bytes: 0,
    }
}

struct CandleTelemetrySession {
    vram: VramProbe,
    smi: NvidiaSmi,
    current_phase: MemoryPhase,
    load_closer: Option<VramWindowCloser>,
    load_sample: Option<PhaseMemorySample>,
    overall_closer: Option<VramWindowCloser>,
    phase_closer: Option<VramPhaseCloser>,
    conditioning_bytes: Option<u64>,
    denoise_bytes: Option<u64>,
    decode_bytes: Option<u64>,
}

impl CandleTelemetrySession {
    fn open(request: &Value) -> Result<Self, String> {
        let smi = NvidiaSmi::resolve()?;
        let vram = if request.get("endpoint").is_some() || request.get("sdxlEndpoint").is_some() {
            endpoint_vram_probe()?
        } else {
            certifying_vram_probe()
        };
        Ok(Self {
            vram,
            smi,
            current_phase: MemoryPhase::Conditioning,
            load_closer: None,
            load_sample: None,
            overall_closer: None,
            phase_closer: None,
            conditioning_bytes: None,
            denoise_bytes: None,
            decode_bytes: None,
        })
    }

    fn close_current_phase(&mut self) {
        if let Some(closer) = self.phase_closer.take() {
            let bytes = decimal_gb_to_bytes(closer(&self.vram));
            match self.current_phase {
                MemoryPhase::Conditioning => {
                    self.conditioning_bytes = Some(self.conditioning_bytes.unwrap_or(0).max(bytes));
                }
                MemoryPhase::Denoise => {
                    self.denoise_bytes = Some(self.denoise_bytes.unwrap_or(0).max(bytes));
                }
                MemoryPhase::Decode => {
                    self.decode_bytes = Some(self.decode_bytes.unwrap_or(0).max(bytes));
                }
            }
        }
    }
}

impl CaptureTelemetrySession for CandleTelemetrySession {
    fn begin_load_window(&mut self) -> Result<(), String> {
        self.load_sample = None;
        self.load_closer = Some(start_vram_load_phase(&self.vram));
        Ok(())
    }

    fn end_load_window(&mut self) -> Result<Option<PhaseMemorySample>, String> {
        let sample = self
            .load_closer
            .take()
            .map(|closer| cuda_sample(decimal_gb_to_bytes(closer(&mut self.vram))));
        self.load_sample = sample;
        Ok(sample)
    }

    fn begin_phase_window(&mut self) -> Result<(), String> {
        self.current_phase = MemoryPhase::Conditioning;
        self.conditioning_bytes = None;
        self.denoise_bytes = None;
        self.decode_bytes = None;
        self.overall_closer = Some(start_vram_gen_phase(&self.vram));
        self.phase_closer = Some(start_vram_phase(&self.vram));
        Ok(())
    }

    fn on_progress(&mut self, progress: Progress) {
        if let Some(next) = next_telemetry_phase(self.current_phase, progress) {
            self.close_current_phase();
            self.current_phase = next;
            self.phase_closer = Some(start_vram_phase(&self.vram));
        }
    }

    fn finish_phase_window(&mut self) -> Result<ObservedPhaseMemory, String> {
        self.close_current_phase();
        let overall_bytes = self
            .overall_closer
            .take()
            .map(|closer| decimal_gb_to_bytes(closer(&mut self.vram)))
            .unwrap_or(0);
        let conditioning = self.conditioning_bytes.unwrap_or(overall_bytes);
        let denoise = self.denoise_bytes.unwrap_or(conditioning);
        let decode = self.decode_bytes.unwrap_or(denoise);
        let overall = overall_bytes
            .max(self.load_sample.map_or(0, |sample| sample.active_bytes))
            .max(conditioning)
            .max(denoise)
            .max(decode);
        Ok(ObservedPhaseMemory {
            conditioning: cuda_sample(conditioning),
            denoise: cuda_sample(denoise),
            decode: cuda_sample(decode),
            overall: cuda_sample(overall),
        })
    }

    fn clear_cache(&mut self) {}

    fn settled_bytes(&self) -> Result<u64, String> {
        self.smi.used_bytes()
    }
}

#[cfg(target_os = "windows")]
struct CandleOwnedProcessSession {
    _device: Box<dyn std::any::Any>,
    collector: Option<native_boundary::OwnedProcessMemory>,
    smi: NvidiaSmi,
    tracker: native_boundary::OwnedProcessPhaseTracker,
    progress_error: Option<String>,
    accounting_evidence: Option<Value>,
}

#[cfg(target_os = "windows")]
impl CandleOwnedProcessSession {
    fn open(request: &Value) -> Result<Self, String> {
        let smi = NvidiaSmi::resolve()?;
        // Acquire this process's CUDA context before counter READY so WDDM per-process
        // GPU Process Memory counters exist before any weights are loaded.
        let device = runtime_cuda::media::default_device()
            .map_err(|error| format!("initialize owned CUDA context: {error}"))?;
        let collector_script = std::env::var("SCENEWORKS_OWNED_MEMORY_COLLECTOR_SCRIPT")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../scripts/flux3-owned-process-memory.mjs")
            });
        let collector = native_boundary::OwnedProcessMemory::start(&collector_script)?;
        let pup_enabled = request
            .pointer("/resourceCase/generation/pup")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Ok(Self {
            _device: Box::new(device),
            collector: Some(collector),
            smi,
            tracker: native_boundary::OwnedProcessPhaseTracker::new(pup_enabled),
            progress_error: None,
            accounting_evidence: None,
        })
    }
}

#[cfg(target_os = "windows")]
impl CaptureTelemetrySession for CandleOwnedProcessSession {
    fn begin_load_window(&mut self) -> Result<(), String> {
        self.check_health()
    }

    fn end_load_window(&mut self) -> Result<Option<PhaseMemorySample>, String> {
        self.check_health()?;
        Ok(None)
    }

    fn begin_phase_window(&mut self) -> Result<(), String> {
        self.progress_error = None;
        let initial_phase = self.tracker.begin_phase_window();
        let collector = self
            .collector
            .as_mut()
            .ok_or_else(|| "owned memory collector already closed".to_owned())?;
        collector.boundary(Some(initial_phase))?;
        Ok(())
    }

    fn check_health(&mut self) -> Result<(), String> {
        if let Some(error) = &self.progress_error {
            return Err(error.clone());
        }
        if let Some(collector) = self.collector.as_mut() {
            collector.check_health()?;
        }
        Ok(())
    }

    fn on_progress(&mut self, progress: Progress) {
        if self.progress_error.is_some() {
            return;
        }
        let Some(collector) = self.collector.as_mut() else {
            self.progress_error = Some("owned memory collector already closed".to_owned());
            return;
        };
        if let Err(error) = collector.check_health() {
            self.progress_error = Some(error);
            return;
        }
        match self.tracker.on_progress(progress) {
            Ok(Some(phase)) => {
                if let Err(error) = collector.boundary(Some(phase)) {
                    self.progress_error = Some(error);
                }
            }
            Ok(None) => {}
            Err(error) => {
                self.progress_error = Some(error);
            }
        }
    }

    fn has_progress_error(&self) -> bool {
        self.progress_error.is_some()
    }

    fn take_progress_error(&mut self) -> Option<String> {
        self.progress_error.take()
    }

    fn finish_phase_window(&mut self) -> Result<ObservedPhaseMemory, String> {
        if let Some(error) = self.progress_error.take() {
            return Err(error);
        }
        self.tracker.finish_phase_window()?;
        let collector = self
            .collector
            .take()
            .ok_or_else(|| "owned memory collector already closed".to_owned())?;
        let evidence = collector.finish()?;
        self.accounting_evidence = Some(evidence);
        Ok(ObservedPhaseMemory::default())
    }

    fn take_owned_process_accounting(&mut self) -> Option<Value> {
        self.accounting_evidence.take()
    }

    fn clear_cache(&mut self) {}

    fn settled_bytes(&self) -> Result<u64, String> {
        self.smi.used_bytes()
    }
}

struct CandleAdapterHooks<'a> {
    store: Option<&'a sceneworks_core::memory_anchor::MemoryAnchorStore>,
    closures: &'a sceneworks_core::memory_anchor::AnchorLoaderClosures,
}

fn project_instantid_context(
    spec: &LoadSpec,
    context: &mut MemoryRunContext,
) -> Result<runtime_cuda::calibration::instantid::memory_strategy::InstantIdMemoryIdentity, String>
{
    use runtime_cuda::calibration::instantid::memory_strategy::{
        InstantIdMemoryIdentity, InstantIdRoute, REQUEST_EVIDENCE_REVISION,
    };
    let identity = InstantIdMemoryIdentity {
        route: InstantIdRoute::Identity,
        adapter_count: spec.adapters.len(),
        use_pid: false,
        face_restore: false,
        artifact_fingerprint: protocol::instantid_artifact_fingerprint(spec)?,
    };
    context.overlay = Some(identity.overlay_key());
    context.evidence_revision = REQUEST_EVIDENCE_REVISION.into();
    Ok(identity)
}

impl BackendAdapterHooks for CandleAdapterHooks<'_> {
    fn backend_name(&self) -> &'static str {
        runtime_cuda::BACKEND
    }

    fn adapter_name(&self) -> &'static str {
        "memory-candle-adapter"
    }

    fn load_depth_estimator(
        &self,
        spec: &LoadSpec,
    ) -> Result<Box<dyn gen_core_iris::depth::IrisDepthEstimator>, String> {
        runtime_cuda::utilities::iris_depth::load(spec).map_err(|error| error.to_string())
    }

    fn probe_hardware(&self) -> Result<Value, String> {
        candle_runtime_family::probe_hardware()
    }

    fn check_exceeded_bound(&self, request: &Value) -> Result<Option<String>, String> {
        match self.store {
            Some(store) => exceeded_bound_capture_refusal_in(store, self.closures, request),
            None => Ok(None),
        }
    }

    fn open_telemetry_session(
        &self,
        request: &Value,
    ) -> Result<Box<dyn CaptureTelemetrySession>, String> {
        let use_owned = native_boundary::should_use_owned_process_accounting(
            cfg!(target_os = "windows"),
            request,
            &|key| std::env::var(key).ok(),
        );
        #[cfg(target_os = "windows")]
        if use_owned {
            return Ok(Box::new(CandleOwnedProcessSession::open(request)?));
        }
        #[cfg(not(target_os = "windows"))]
        let _ = use_owned;
        Ok(Box::new(CandleTelemetrySession::open(request)?))
    }

    fn on_measured_image(&self, request: &Value, image: &Image) -> Result<Option<Value>, String> {
        if request.get("outputPath").and_then(Value::as_str).is_some() {
            Ok(Some(retain_endpoint_output(request, image)?))
        } else {
            Ok(None)
        }
    }

    fn load_generator(
        &self,
        registry: &runtime_cuda::gen_core::ProviderRegistry,
        route_id: &str,
        spec: &LoadSpec,
        mut context: MemoryRunContext,
    ) -> Result<Box<dyn runtime_cuda::gen_core::Generator>, String> {
        match route_id {
            "instantid" => {
                use runtime_cuda::calibration::instantid::load_instantid_with_memory_context;
                let identity = project_instantid_context(spec, &mut context)?;
                load_instantid_with_memory_context(spec, identity, context)
                    .map_err(|error| error.to_string())
            }
            "pulid_flux" => {
                runtime_cuda::calibration::pulid::load_pulid_flux_with_memory_context(spec, context)
                    .map_err(|error| error.to_string())
            }
            _ => registry
                .load(route_id, spec)
                .map_err(|error| error.to_string()),
        }
    }

    fn prepare_load_spec(&self, route_id: &str, spec: &mut LoadSpec) -> Result<(), String> {
        match route_id {
            "wan2_2_t2v_14b" | "wan2_2_i2v_14b" | "wan2_2_vace_fun_14b" => {
                spec.resolved_route = Some(route_id.to_owned());
                runtime_cuda::calibration::wan::i2v_memory_strategy::prepare_load_spec(
                    spec, route_id,
                )
                .map_err(|error| format!("prepare the {route_id} load spec: {error}"))
            }
            _ => Ok(()),
        }
    }

    fn project_loaded_memory_context(
        &self,
        route_id: &str,
        spec: &LoadSpec,
        contract: Option<&runtime_cuda::gen_core::MemoryProviderContract>,
        structural_evidence: Option<&MemoryStructuralResidentEvidence>,
        request: &mut GenerationRequest,
        context: &mut MemoryRunContext,
    ) -> Result<(), String> {
        match route_id {
            "instantid" => project_instantid_context(spec, context).map(|_| ()),
            "sana_1600m" | "sana_sprint_1600m" => {
                context.evidence_revision =
                    runtime_cuda::memory_helpers::sana::memory_strategy::REQUEST_EVIDENCE_REVISION
                        .to_owned();
                Ok(())
            }
            "sd3_5_large" | "sd3_5_large_turbo" | "sd3_5_medium" => {
                context.evidence_revision =
                    runtime_cuda::memory_helpers::sd3::memory_strategy::REQUEST_EVIDENCE_REVISION
                        .to_owned();
                Ok(())
            }
            "kolors" => {
                use runtime_cuda::memory_helpers::kolors::memory_strategy::{
                    provider_overlay_identity, REQUEST_EVIDENCE_REVISION,
                };
                let contract = contract.ok_or_else(|| {
                    "Kolors requires its actual provider memory contract".to_owned()
                })?;
                context.overlay = provider_overlay_identity(contract);
                context.evidence_revision = REQUEST_EVIDENCE_REVISION.to_owned();
                Ok(())
            }
            "ltx_2_3_distilled" if context.mode.as_key() == "image_to_video" => {
                context.overlay = Some(
                    sceneworks_core::memory_contracts::ltx_reference_conditioning_receipt(
                        &request.conditioning,
                    )
                    .ok_or_else(|| {
                        "LTX-2.3 calibration requires one fitted image reference".to_owned()
                    })?,
                );
                Ok(())
            }
            "ltx_2_5_distilled" => {
                // The dev variant includes its official refinement LoRA in the sealed load
                // artifact. Carry the exact native stack identity into admission, including
                // the absent stack on the distilled variant.
                context.overlay = runtime_cuda::gen_core::adapter_stack_identity(&spec.adapters);
                Ok(())
            }
            "wan2_2_t2v_14b" | "wan2_2_i2v_14b" | "wan2_2_vace_fun_14b" => {
                let prepared =
                    runtime_cuda::calibration::wan::i2v_memory_strategy::prepare(spec, route_id)
                        .map_err(|error| format!("seal the {route_id} receipt: {error}"))?;
                let contract =
                    runtime_cuda::calibration::wan::i2v_memory_strategy::request_contract_for_mode(
                        &prepared,
                        context.mode.as_key(),
                    )
                    .map_err(|error| format!("resolve the {route_id} request contract: {error}"))?;
                contract
                    .validate_selection(&context.selection)
                    .map_err(|error| format!("select the {route_id} request memory: {error}"))?;
                request.memory = contract.generation_memory(&context.selection);
                let revision =
                    runtime_cuda::calibration::wan::i2v_memory_strategy::request_evidence_revision(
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
                            runtime_cuda::calibration::scail2::memory_strategy::structural_resident_evidence(
                                spec,
                            )
                            .map_err(|error| format!("seal the {route_id} receipt: {error}"))?;
                        &fallback_evidence
                    }
                };
                let revision =
                    runtime_cuda::calibration::scail2::memory_strategy::request_evidence_revision(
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

fn build_catalog() -> Result<runtime_cuda::RuntimeCatalog, String> {
    runtime_cuda::catalog().map_err(|error| format!("build CUDA catalog: {error}"))
}

fn catalog_ref(catalog: &runtime_cuda::RuntimeCatalog) -> CatalogRef<'_> {
    CatalogRef {
        backend: catalog.backend(),
        platform: catalog.platform(),
        media: catalog.media(),
        audio: catalog.audio(),
    }
}

fn probe() -> Result<Value, String> {
    let closures = packaged_anchor_loader_closures()?;
    let hooks = CandleAdapterHooks {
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

fn run_with(
    store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
    closures: &sceneworks_core::memory_anchor::AnchorLoaderClosures,
    request: &Value,
) -> Result<Value, String> {
    let hooks = CandleAdapterHooks { store, closures };
    let catalog = build_catalog()?;
    let view = catalog_ref(&catalog);
    run_registered_route(&hooks, &view, request)
}

fn run_batch(request: &Value) -> Result<Value, String> {
    let closures = packaged_anchor_loader_closures()?;
    let hooks = CandleAdapterHooks {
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
        "provision_vace_fun" => protocol::provision_candle_vace_fun(&request),
        "provision_ideogram46_affine" => protocol::provision_ideogram46_affine(&request),
        "provision_supra2_native" => protocol::provision_supra2_native(&request),
        "provision_flux3_native" => {
            protocol::provision_flux3_native(&request, |source, bits, destination| {
                let storage = match bits {
                    4 => gen_core_flux3::artifacts::NativeDitStorage::GgmlQ4_1,
                    8 => gen_core_flux3::artifacts::NativeDitStorage::GgmlQ8_0,
                    _ => return Err("unsupported FLUX 3 GGML tier".into()),
                };
                runtime_cuda::converters::flux3::convert::convert_ggml(
                    source,
                    storage,
                    destination,
                    &runtime_cuda::gen_core::CancelFlag::new(),
                )
                .map_err(|error| error.to_string())
            })
        }
        "run" => run(&request),
        "run_batch" => run_batch(&request),
        "assess_batch" => assess_batch(&request),
        "validate_plan" => build_catalog()
            .and_then(|catalog| validate_registered_plan(&catalog_ref(&catalog), &request)),
        "validate_artifact_plan" => (|| {
            let closures = packaged_anchor_loader_closures()?;
            let hooks = CandleAdapterHooks {
                store: None,
                closures: &closures,
            };
            let catalog = build_catalog()?;
            validate_registered_artifact_plan(&hooks, &catalog_ref(&catalog), &request)
        })(),
        "endpoint_capture" | "sdxl_endpoint" => run_endpoint_capture(&request),
        "endpoint_probe" | "sdxl_endpoint_probe" => probe_endpoint(),
        "inspect_output" | "sdxl_inspect_output" => inspect_output(&request),
        native_boundary::SELF_TEST_ACTION | native_boundary::LEGACY_FLUX3_SELF_TEST_ACTION => {
            native_boundary::native_boundary_self_test(&request, "candle")
        }
        other => Err(format!("unsupported action {other:?}")),
    }
    .unwrap_or_else(|error| protocol::fail(error));
    protocol::write_response(&response).unwrap_or_else(|error| protocol::fail(error));
}

#[cfg(test)]
#[path = "candle_registered_route_tests.rs"]
mod registered_route_tests;
