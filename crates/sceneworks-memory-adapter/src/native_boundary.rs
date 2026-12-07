//! Generic zero-budget native-boundary self-test and owned-process memory accounting transport
//! (`SW-7069`).
//!
//! Replaces the legacy FLUX3-specific `flux3_boundary_self_test.rs` and
//! `flux3_owned_process_memory.rs` modules with a backend- and model-agnostic implementation that
//! carries zero per-family model constants or loader arms.

use gen_core::{
    Capabilities, GenerationOutput, GenerationRequest, Generator, Image, MemoryBudget,
    MemoryCacheState, MemoryCalibrationIdentity, MemoryGeometry, MemoryMode, MemoryNumericTier,
    MemoryProviderContract, MemoryRunContext, MemoryRunHandle, MemoryRunOutcome, MemorySelection,
    MemoryStrategy, MemoryStrategyParameters, MemoryStrategySupport, Modality, ModelDescriptor,
    PhaseObserver, Precision, PreparedMemoryExecution, Progress, RenderPlan, RequestExecutionGuard,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::rc::Rc;
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Generic action name for the zero-budget native-boundary self-test.
pub const SELF_TEST_ACTION: &str = "native_boundary_self_test";
/// Legacy action alias retained for existing self-test callers.
pub const LEGACY_FLUX3_SELF_TEST_ACTION: &str = "flux3_native_boundary_self_test";

/// Generic environment guard for the hidden CPU self-test mode.
pub const SELF_TEST_ENV: &str = "SCENEWORKS_NATIVE_BOUNDARY_SELF_TEST";
/// Legacy environment guard alias retained for existing self-test callers.
pub const LEGACY_FLUX3_SELF_TEST_ENV: &str = "SCENEWORKS_FLUX3_BOUNDARY_SELF_TEST";

/// Generic environment variable carrying a single-use production resource permit binding.
pub const RESOURCE_INVOCATION_ENV: &str = "SCENEWORKS_RESOURCE_INVOCATION";
/// Legacy FLUX3 environment variable alias for the single-use production resource permit binding.
pub const LEGACY_FLUX3_INVOCATION_ENV: &str = "SCENEWORKS_FLUX3_INVOCATION";
/// Generic Node executable binding for the production inner-generate reservation transport.
pub const RESOURCE_BUDGET_NODE_ENV: &str = "SCENEWORKS_RESOURCE_BUDGET_NODE";
/// Legacy FLUX3 Node executable binding alias for the production reservation transport.
pub const LEGACY_FLUX3_BUDGET_NODE_ENV: &str = "SCENEWORKS_FLUX3_BUDGET_NODE";

/// Present on production resource runs; never allowed in self-test mode.
const PRODUCTION_ENV: [&str; 4] = [
    RESOURCE_INVOCATION_ENV,
    LEGACY_FLUX3_INVOCATION_ENV,
    LEGACY_FLUX3_BUDGET_NODE_ENV,
    "SCENEWORKS_FLUX3_KLEIN_ROOT",
];

/// Return the raw JSON resource invocation binding when a production resource permit is active.
pub fn active_invocation_env(env: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    env(RESOURCE_INVOCATION_ENV)
        .or_else(|| env(LEGACY_FLUX3_INVOCATION_ENV))
        .filter(|value| !value.trim().is_empty())
}

/// Return true when a run request explicitly demands guarded resource execution.
pub fn request_requires_resource_permit(request: &Value) -> bool {
    request.get("resourceEnvelope") == Some(&Value::Bool(true))
        || request.get("resourceCase").is_some()
}

fn blocked(detail: impl std::fmt::Display) -> String {
    format!("BLOCKED: native-boundary: {detail}")
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Canonical JSON byte encoding matching the shared Node canonical serializer.
pub fn canonical_bytes(value: &Value) -> Result<Vec<u8>, String> {
    fn write(value: &Value, out: &mut String) -> Result<(), String> {
        match value {
            Value::Object(object) => {
                out.push('{');
                for (index, (key, value)) in object
                    .iter()
                    .collect::<BTreeMap<_, _>>()
                    .into_iter()
                    .enumerate()
                {
                    if index != 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(key).map_err(blocked)?);
                    out.push(':');
                    write(value, out)?;
                }
                out.push('}');
            }
            Value::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index != 0 {
                        out.push(',');
                    }
                    write(item, out)?;
                }
                out.push(']');
            }
            Value::Number(number) => {
                if let Some(n) = number.as_i64() {
                    if n.unsigned_abs() > 9_007_199_254_740_991 {
                        return Err(blocked("canonical integer exceeds shared safe range"));
                    }
                    out.push_str(&n.to_string());
                } else if let Some(n) = number.as_u64() {
                    if n > 9_007_199_254_740_991 {
                        return Err(blocked("canonical integer exceeds shared safe range"));
                    }
                    out.push_str(&n.to_string());
                } else {
                    let n = number
                        .as_f64()
                        .ok_or_else(|| blocked("nonfinite canonical number"))?;
                    if n == 0.0 {
                        out.push('0');
                    } else if n.abs() < 1e-6 || n.abs() >= 1e21 {
                        let s = format!("{n:e}");
                        let (mantissa, exponent) = s
                            .split_once('e')
                            .ok_or_else(|| blocked("canonical exponent"))?;
                        let exponent: i32 = exponent.parse().map_err(blocked)?;
                        out.push_str(mantissa);
                        out.push('e');
                        if exponent >= 0 {
                            out.push('+');
                        }
                        out.push_str(&exponent.to_string());
                    } else {
                        out.push_str(&n.to_string());
                    }
                }
            }
            _ => out.push_str(&serde_json::to_string(value).map_err(blocked)?),
        }
        Ok(())
    }
    let mut out = String::new();
    write(value, &mut out)?;
    Ok(out.into_bytes())
}

/// Domain-separated SHA-256 over canonical JSON bytes.
pub fn json_digest(domain: &[u8], value: &Value) -> Result<String, String> {
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update(canonical_bytes(value)?);
    Ok(format!("{:x}", hash.finalize()))
}

/// Refuse unless an explicit self-test guard is set, the device is hidden, and no production
/// invocation/provider environment exists.
pub fn guard(env: &dyn Fn(&str) -> Option<String>) -> Result<(), String> {
    let enabled = env(SELF_TEST_ENV).as_deref() == Some("1")
        || env(LEGACY_FLUX3_SELF_TEST_ENV).as_deref() == Some("1");
    if !enabled {
        return Err(format!(
            "BLOCKED: native-boundary self-test is unreachable without {SELF_TEST_ENV}=1 (or {LEGACY_FLUX3_SELF_TEST_ENV}=1)"
        ));
    }
    if env("CUDA_VISIBLE_DEVICES").as_deref() != Some("-1") {
        return Err("BLOCKED: native-boundary self-test requires CUDA_VISIBLE_DEVICES=-1".into());
    }
    for key in PRODUCTION_ENV {
        if env(key).is_some() {
            return Err(format!(
                "BLOCKED: native-boundary self-test refused: production environment {key} is present"
            ));
        }
    }
    if env("SCENEWORKS_GPU_ID").is_some_and(|gpu| gpu != "cpu") {
        return Err("BLOCKED: native-boundary self-test refused: a GPU is selected".into());
    }
    Ok(())
}

fn current_exe_sha256() -> Result<String, String> {
    let path = std::env::current_exe().map_err(|e| format!("current executable: {e}"))?;
    let bytes = std::fs::read(&path).map_err(|e| format!("read current executable: {e}"))?;
    Ok(sha256_hex(&bytes))
}

fn exact_keys(value: &Value, keys: &[&str], label: &str) -> Result<(), String> {
    let mut actual: Vec<&str> = value
        .as_object()
        .ok_or_else(|| format!("{label} must be an object"))?
        .keys()
        .map(String::as_str)
        .collect();
    actual.sort_unstable();
    let mut expected = keys.to_vec();
    expected.sort_unstable();
    if actual != expected {
        return Err(format!("{label} must carry exactly {expected:?}"));
    }
    Ok(())
}

fn required_text<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| format!("{key} must be a non-empty string"))
}

struct GenericBoundaryPlan {
    lane: String,
    case_id: String,
    kind: String,
    request_sha256: String,
    width: u32,
    height: u32,
    calibration_fingerprint: String,
}

fn parse_boundary_case(case: &Value, lane: &str) -> Result<GenericBoundaryPlan, String> {
    exact_keys(
        case,
        &["invocationId", "caseId", "kind", "requestSha256", "request"],
        "self-test case",
    )?;
    let case_id = required_text(case, "caseId")?.to_owned();
    let kind = required_text(case, "kind")?.to_owned();
    let request_sha256 = required_text(case, "requestSha256")?.to_owned();
    crate::validate_lowercase_sha256(&request_sha256, "case.requestSha256")?;
    let inner_request = case
        .get("request")
        .ok_or_else(|| "self-test case.request must be an object".to_owned())?;
    let planned = crate::planned(inner_request)?;
    let backend = planned
        .get("backend")
        .and_then(Value::as_str)
        .ok_or_else(|| "self-test case.request.planned.backend must be a string".to_owned())?;
    if backend != lane {
        return Err(format!(
            "BLOCKED: self-test case {case_id} targets backend {backend:?}, expected {lane:?}"
        ));
    }
    let (width, height) = crate::target_geometry(inner_request).unwrap_or((512, 512));
    let calibration_fingerprint = planned
        .get("calibrationFingerprint")
        .and_then(Value::as_str)
        .unwrap_or("native-boundary-self-test-v1")
        .to_owned();
    Ok(GenericBoundaryPlan {
        lane: lane.to_owned(),
        case_id,
        kind,
        request_sha256,
        width,
        height,
        calibration_fingerprint,
    })
}

/// Counting, tensor-neutral generator stub used exclusively inside the zero-budget CPU self-test.
struct CountingGenerator {
    descriptor: ModelDescriptor,
    log: Rc<RefCell<Vec<&'static str>>>,
    generate_calls: Cell<usize>,
}

impl CountingGenerator {
    fn new(log: Rc<RefCell<Vec<&'static str>>>) -> Self {
        Self {
            descriptor: ModelDescriptor {
                encoder_contract: None,
                denoiser_output_latent_space: None,
                id: "native-boundary-self-test",
                family: "generic-self-test",
                backend: "self-test",
                modality: Modality::Image,
                capabilities: Capabilities::default(),
                required_components: &[],
                control_kinds: None,
            },
            log,
            generate_calls: Cell::new(0),
        }
    }
}

struct CountingGuard;

impl RequestExecutionGuard for CountingGuard {
    fn finish(&mut self, _: MemoryRunOutcome) -> gen_core::Result<()> {
        Ok(())
    }
}

impl Generator for CountingGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, _: &GenerationRequest) -> gen_core::Result<()> {
        Ok(())
    }

    fn prepare_memory_execution(
        &self,
        _: &GenerationRequest,
        context: &MemoryRunContext,
        _: Option<&RenderPlan>,
    ) -> gen_core::Result<Option<MemoryRunHandle<'_>>> {
        let mut contract = MemoryProviderContract::compatibility_default(
            self.descriptor.id,
            gen_core::MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        for capability in &mut contract.strategies {
            capability.support = MemoryStrategySupport::Implemented;
        }
        contract.calibration = Some(MemoryCalibrationIdentity::new(
            context.calibration_fingerprint.clone(),
            context.load_shape,
        ));
        let execution = PreparedMemoryExecution::from_contract(&contract, context)?;
        Ok(Some(MemoryRunHandle::new(execution, CountingGuard)))
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_calls.set(self.generate_calls.get() + 1);
        self.log.borrow_mut().push("generate");
        let total = request.steps.unwrap_or(1).max(1);
        progress(Progress::ConditioningComplete);
        progress(Progress::Step { current: 1, total });
        progress(Progress::Decoding);
        Ok(GenerationOutput::Images(vec![Image {
            width: request.width,
            height: request.height,
            pixels: vec![0; request.width as usize * request.height as usize * 3],
        }]))
    }
}

const RESERVATION_REQUIRED_KEYS: [&str; 12] = [
    "approvalFile",
    "admissionFile",
    "sourceSha",
    "binarySha256",
    "ledgerRoot",
    "ledgerId",
    "approvedPlanSha256",
    "invocationId",
    "backend",
    "caseId",
    "kind",
    "requestSha256",
];

const RESERVATION_ALLOWED_KEYS: [&str; 13] = [
    "approvalFile",
    "admissionFile",
    "adapterPid",
    "sourceSha",
    "binarySha256",
    "ledgerRoot",
    "ledgerId",
    "approvedPlanSha256",
    "invocationId",
    "backend",
    "caseId",
    "kind",
    "requestSha256",
];

/// Shared production + self-test reservation input validator: rejects unknown or missing fields,
/// checks backend/case/kind/digest bindings, and stamps the current adapter PID.
pub fn parse_production_reservation_input(
    invocation: &str,
    expected_backend: &str,
    expected_case_id: Option<&str>,
    expected_kind: Option<&str>,
    expected_request_sha256: Option<&str>,
) -> Result<Value, String> {
    let mut input: Value = serde_json::from_str(invocation).map_err(blocked)?;
    let object = input
        .as_object()
        .ok_or_else(|| blocked("reservation invocation must be an object"))?;
    for key in object.keys() {
        if !RESERVATION_ALLOWED_KEYS.contains(&key.as_str()) {
            return Err(blocked(format!(
                "unknown reservation invocation field {key}"
            )));
        }
    }
    for key in RESERVATION_REQUIRED_KEYS {
        required_text(&input, key).map_err(blocked)?;
    }
    let kind = input["kind"].as_str().unwrap_or_default();
    if !matches!(kind, "resource_anchor" | "resource_supplemental") {
        return Err(blocked(format!(
            "unsupported reservation kind {kind:?}; expected resource_anchor or resource_supplemental"
        )));
    }
    let request_sha = input["requestSha256"].as_str().unwrap_or_default();
    crate::validate_lowercase_sha256(request_sha, "reservation.requestSha256").map_err(blocked)?;
    if input["backend"].as_str() != Some(expected_backend) {
        return Err(blocked(
            "reservation target backend differs from actual native invocation",
        ));
    }
    if let Some(case_id) = expected_case_id {
        if input["caseId"].as_str() != Some(case_id) {
            return Err(blocked(
                "reservation target/request differs from actual native invocation",
            ));
        }
    }
    if let Some(expected_kind) = expected_kind {
        if kind != expected_kind {
            return Err(blocked(
                "reservation target/request differs from actual native invocation",
            ));
        }
    }
    if let Some(expected_sha) = expected_request_sha256 {
        if request_sha != expected_sha {
            return Err(blocked(
                "reservation target/request differs from actual native invocation",
            ));
        }
    }
    input["adapterPid"] = json!(std::process::id());
    Ok(input)
}

fn validate_reservation_input(
    plan: &GenericBoundaryPlan,
    invocation: &str,
) -> Result<Value, String> {
    parse_production_reservation_input(
        invocation,
        &plan.lane,
        Some(&plan.case_id),
        Some(&plan.kind),
        Some(&plan.request_sha256),
    )
}

/// Shared production + self-test reservation transport wrapper: invokes the ledger transport and
/// verifies every returned identity and hardware/build/PID observation field.
pub fn spawn_reservation(
    input: Value,
    transport: impl FnOnce(&Value) -> Result<Value, String>,
) -> Result<Value, String> {
    let event = transport(&input)?;
    for field in [
        "ledgerId",
        "approvedPlanSha256",
        "invocationId",
        "backend",
        "caseId",
        "kind",
        "requestSha256",
    ] {
        if event[field] != input[field] {
            return Err(blocked("reservation response identity mismatch"));
        }
    }
    required_text(&event, "eventSha256")?;
    for field in [
        "adapterPid",
        "sourceSha",
        "binarySha256",
        "approvedPlanSha256",
        "invocationId",
        "caseId",
        "requestSha256",
    ] {
        if event["hardwareObservation"][field] != input[field] {
            return Err(blocked("observed hardware/build/PID binding mismatch"));
        }
    }
    Ok(event)
}

/// Production single-use permit reservation transport backed by `scripts/flux3-resource-reserve.mjs`.
pub fn reserve_with_node_script(
    input: &Value,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Value, String> {
    let node = env(RESOURCE_BUDGET_NODE_ENV)
        .or_else(|| env(LEGACY_FLUX3_BUDGET_NODE_ENV))
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| {
            blocked(format!(
                "missing required Node executable binding ({RESOURCE_BUDGET_NODE_ENV} or {LEGACY_FLUX3_BUDGET_NODE_ENV})"
            ))
        })?;
    let script = env("SCENEWORKS_RESOURCE_RESERVE_SCRIPT")
        .filter(|value| !value.trim().is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/flux3-resource-reserve.mjs")
        });
    let mut child = Command::new(node)
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(blocked)?;
    let write = child
        .stdin
        .take()
        .ok_or_else(|| blocked("reservation stdin unavailable"))?
        .write_all(&serde_json::to_vec(input).map_err(blocked)?);
    let result = child.wait_with_output().map_err(blocked)?;
    write.map_err(blocked)?;
    if !result.status.success() {
        return Err(blocked(String::from_utf8_lossy(&result.stderr).trim()));
    }
    serde_json::from_slice(&result.stdout).map_err(blocked)
}

fn scripted_ledger(permits: &RefCell<BTreeSet<String>>, input: &Value) -> Result<Value, String> {
    let id = input["invocationId"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    if !permits.borrow_mut().remove(&id) {
        return Err("BLOCKED: scripted permit missing or already spent".into());
    }
    let mut event = input.clone();
    let canonical = serde_json::to_vec(input).map_err(|e| e.to_string())?;
    event["eventSha256"] = json!(sha256_hex(&canonical));
    event["selfTest"] = json!(true);
    event["hardwareObservation"] = json!({
        "adapterPid": input["adapterPid"],
        "sourceSha": input["sourceSha"],
        "binarySha256": input["binarySha256"],
        "approvedPlanSha256": input["approvedPlanSha256"],
        "invocationId": input["invocationId"],
        "caseId": input["caseId"],
        "requestSha256": input["requestSha256"],
        "selfTest": true,
    });
    Ok(event)
}

fn render_guarded(
    plan: &GenericBoundaryPlan,
    generator: &dyn Generator,
    reserve: &mut dyn FnMut() -> Result<Value, String>,
) -> Result<Value, String> {
    let mut request = GenerationRequest {
        prompt: "native boundary self-test".to_owned(),
        width: plan.width,
        height: plan.height,
        count: 1,
        seed: Some(1),
        steps: Some(1),
        ..Default::default()
    };
    let context = MemoryRunContext {
        selection: MemorySelection {
            strategy: MemoryStrategy::Resident,
            parameters: MemoryStrategyParameters::default(),
            tier: MemoryNumericTier {
                precision: Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
        },
        optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
        calibration_abi: 1,
        calibration_fingerprint: plan.calibration_fingerprint.clone(),
        load_shape: gen_core::LoadShape::EagerMaterialization,
        mode: MemoryMode::TextToImage,
        has_reference: false,
        use_pid: false,
        has_phases: false,
        geometry: MemoryGeometry {
            width: plan.width,
            height: plan.height,
            batch: 1,
            frames: 1,
            reference_count: 0,
        },
        reference_resources: None,
        overlay: None,
        budget: MemoryBudget {
            total_bytes: 1_u64 << 34,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        predicted_peak_bytes: 1,
        cache_state: MemoryCacheState::Cold,
        evidence_revision: format!("native-boundary-self-test@{}", crate::INFERENCE_PIN),
        low_res_start: None,
    };
    let mut handle = generator
        .prepare_memory_execution(&request, &context, None)
        .map_err(|e| format!("prepare memory execution: {e}"))?
        .ok_or_else(|| "generator returned no memory run handle".to_owned())?;
    handle
        .apply_to_request(&mut request)
        .map_err(|e| format!("apply memory execution: {e}"))?;
    let (execution, mut guard) = handle.into_parts();
    let mut observer = execution.observer();
    let phase_identity = gen_core::render::RenderPhaseIdentity {
        pass: 0,
        phase: 0,
        geometry: execution.geometry,
    };
    // Reserve MUST precede `Generator::generate` unconditionally.
    let reservation = match reserve() {
        Ok(event) => event,
        Err(error) => {
            let _ = guard.finish(MemoryRunOutcome::Error {
                message: error.clone(),
            });
            return Err(error);
        }
    };
    observer
        .on_enter_phase(gen_core::MemoryPhase::Conditioning, &phase_identity)
        .map_err(|e| e.to_string())?;
    let outcome = generator.generate(&request, &mut |_| {});
    let _ = observer.on_leave_phase(gen_core::MemoryPhase::Conditioning);
    let run_outcome = match &outcome {
        Ok(_) => MemoryRunOutcome::Complete,
        Err(error) => MemoryRunOutcome::Error {
            message: error.to_string(),
        },
    };
    guard.finish(run_outcome).map_err(|e| e.to_string())?;
    outcome.map_err(|e| e.to_string())?;
    Ok(reservation)
}

struct AttemptOutcome {
    ok: bool,
    reserve_calls: usize,
    generate_calls: usize,
    order: Vec<&'static str>,
}

fn attempt(
    plan: &GenericBoundaryPlan,
    permits: &RefCell<BTreeSet<String>>,
    invocation: &str,
) -> AttemptOutcome {
    let log = Rc::new(RefCell::new(Vec::new()));
    let generator = CountingGenerator::new(log.clone());
    let reserve_calls = Cell::new(0usize);
    let mut reserve = || -> Result<Value, String> {
        reserve_calls.set(reserve_calls.get() + 1);
        log.borrow_mut().push("reserve");
        let input = validate_reservation_input(plan, invocation)?;
        spawn_reservation(input, |input| scripted_ledger(permits, input))
    };
    let ok = render_guarded(plan, &generator, &mut reserve).is_ok();
    let order = log.borrow().clone();
    AttemptOutcome {
        ok,
        reserve_calls: reserve_calls.get(),
        generate_calls: generator.generate_calls.get(),
        order,
    }
}

/// Execute the zero-budget CPU native-boundary self-test for any registered backend binary.
pub fn native_boundary_self_test(request: &Value, lane: &str) -> Result<Value, String> {
    guard(&|key| std::env::var(key).ok())?;
    run_self_test_with_sha(request, lane, &current_exe_sha256()?)
}

/// Deterministic unit-testable entry point taking an explicit `binary_sha`.
pub fn run_self_test_with_sha(
    request: &Value,
    lane: &str,
    binary_sha: &str,
) -> Result<Value, String> {
    exact_keys(
        request,
        &[
            "action",
            "lane",
            "expectedBinarySha256",
            "buildReceiptSha256",
            "buildReceiptBinarySha256",
            "sourceSha",
            "inferenceMainSha",
            "cases",
        ],
        "self-test request",
    )?;
    let action = required_text(request, "action")?;
    if (action != SELF_TEST_ACTION && action != LEGACY_FLUX3_SELF_TEST_ACTION)
        || required_text(request, "lane")? != lane
    {
        return Err("BLOCKED: self-test action/lane differs from this sealed binary".into());
    }
    let expected = required_text(request, "expectedBinarySha256")?;
    if expected != binary_sha || required_text(request, "buildReceiptBinarySha256")? != binary_sha {
        return Err(
            "BLOCKED: sealed binary hash mismatch: this executable is not the approved build"
                .into(),
        );
    }
    let build_receipt = required_text(request, "buildReceiptSha256")?;
    let source = required_text(request, "sourceSha")?;
    if required_text(request, "inferenceMainSha")? != crate::INFERENCE_PIN {
        return Err("BLOCKED: self-test inference identity differs from this binary's pin".into());
    }
    let cases = request["cases"]
        .as_array()
        .filter(|cases| !cases.is_empty())
        .ok_or_else(|| "self-test requires at least one resource case".to_owned())?;
    let mut seen = BTreeSet::new();
    let mut proofs = Vec::new();
    for case in cases {
        let plan = parse_boundary_case(case, lane)?;
        let invocation_id = required_text(case, "invocationId")?.to_owned();
        if !seen.insert(invocation_id.clone()) {
            return Err("BLOCKED: duplicate self-test invocation".into());
        }
        let binding = |request_sha: &str, case_id: &str| {
            json!({
                "approvalFile": "SELF-TEST-NO-APPROVAL-FILE",
                "admissionFile": "SELF-TEST-NO-ADMISSION-FILE",
                "adapterPid": 0,
                "sourceSha": source,
                "binarySha256": binary_sha,
                "ledgerRoot": "SELF-TEST-SCRIPTED-LEDGER",
                "ledgerId": "SELF-TEST-SCRIPTED-LEDGER",
                "approvedPlanSha256": "SELF-TEST-NOT-A-CAMPAIGN-PLAN",
                "invocationId": invocation_id,
                "backend": lane,
                "caseId": case_id,
                "kind": plan.kind,
                "requestSha256": request_sha,
            })
            .to_string()
        };
        let valid = binding(&plan.request_sha256, &plan.case_id);
        let fresh = || RefCell::new(BTreeSet::from([invocation_id.clone()]));

        let ledger = fresh();
        let first = attempt(&plan, &ledger, &valid);
        if !first.ok
            || first.reserve_calls != 1
            || first.generate_calls != 1
            || first.order != ["reserve", "generate"]
        {
            return Err(format!(
                "BLOCKED: {}: expected one reservation before exactly one generate, observed ok={} reserve={} generate={} order={:?}",
                plan.case_id, first.ok, first.reserve_calls, first.generate_calls, first.order
            ));
        }
        let reused = attempt(&plan, &ledger, &valid);
        let missing = attempt(&plan, &RefCell::new(BTreeSet::new()), &valid);
        let wrong_digest = attempt(&plan, &fresh(), &binding(&"0".repeat(64), &plan.case_id));
        let wrong_case = attempt(
            &plan,
            &fresh(),
            &binding(&plan.request_sha256, "not-this-case"),
        );
        for (label, outcome) in [
            ("reused", &reused),
            ("missing", &missing),
            ("mismatched-digest", &wrong_digest),
            ("mismatched-case", &wrong_case),
        ] {
            if outcome.ok || outcome.generate_calls != 0 {
                return Err(format!(
                    "BLOCKED: {}: {label} permit must refuse before any generate (generate={})",
                    plan.case_id, outcome.generate_calls
                ));
            }
        }
        proofs.push(json!({
            "invocationId": invocation_id,
            "caseId": plan.case_id,
            "kind": plan.kind,
            "requestSha256": plan.request_sha256,
            "valid": { "reserveCalls": 1, "generateCalls": 1, "order": ["reserve", "generate"] },
            "reused": { "refused": true, "generateCalls": 0 },
            "missing": { "refused": true, "generateCalls": 0 },
            "mismatchedDigest": { "refused": true, "generateCalls": 0 },
            "mismatchedCase": { "refused": true, "generateCalls": 0 },
        }));
    }
    let kind = if action == LEGACY_FLUX3_SELF_TEST_ACTION {
        "flux3-native-boundary-self-test-receipt"
    } else {
        "native-boundary-self-test-receipt"
    };
    Ok(json!({
        "schemaVersion": 1,
        "kind": kind,
        "mode": "zero-budget-cpu-self-test: generic permit/render/reservation path, counting generator, scripted single-use ledger; no weights, device or provider",
        "lane": lane,
        "binarySha256": binary_sha,
        "buildReceiptSha256": build_receipt,
        "sourceSha": source,
        "inferenceMainSha": crate::INFERENCE_PIN,
        "campaignPermitsConsumed": 0,
        "cases": proofs,
    }))
}

// ---------------------------------------------------------------------------------------------
// Generic owned-process memory accounting transport (Windows WDDM)
// ---------------------------------------------------------------------------------------------

pub fn bounded_remaining(
    deadline_ms: u64,
    timeout_seconds: u64,
    now_ms: u64,
) -> Result<Duration, String> {
    if !(60..=10800).contains(&timeout_seconds) {
        return Err("owned collector fixed timeout is invalid".to_owned());
    }
    let remaining = deadline_ms
        .checked_sub(now_ms)
        .filter(|remaining| *remaining > 0 && *remaining <= timeout_seconds * 1000)
        .ok_or("owned collector fixed deadline expired or extended")?;
    Ok(Duration::from_millis(remaining))
}

fn fixed_admission_deadline() -> Result<(u64, Instant), String> {
    let raw_invocation = std::env::var("SCENEWORKS_RESOURCE_INVOCATION")
        .or_else(|_| std::env::var("SCENEWORKS_FLUX3_INVOCATION"))
        .map_err(|_| "owned collector invocation binding missing")?;
    let invocation: Value = serde_json::from_str(&raw_invocation)
        .map_err(|_| "owned collector invocation binding invalid")?;
    let file = invocation["admissionFile"]
        .as_str()
        .ok_or("owned collector admission path missing")?;
    let admission: Value = serde_json::from_slice(
        &std::fs::read(file).map_err(|_| "owned collector admission unreadable")?,
    )
    .map_err(|_| "owned collector admission invalid")?;
    let deadline_ms = admission["runDeadline"]
        .as_u64()
        .ok_or("owned collector fixed deadline missing")?;
    let timeout_seconds = admission["timeoutSeconds"]
        .as_u64()
        .ok_or("owned collector fixed timeout missing")?;
    let origin = Instant::now();
    let now_ms = u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| "owned collector wall clock invalid")?
            .as_millis(),
    )
    .map_err(|_| "owned collector wall clock overflow")?;
    let remaining = bounded_remaining(deadline_ms, timeout_seconds, now_ms)?;
    let deadline = origin
        .checked_add(remaining)
        .ok_or("owned collector deadline overflow")?;
    Ok((deadline_ms, deadline))
}

pub fn safe_protocol_refusal(response: &Value) -> String {
    let code = match response["failureCode"].as_str() {
        Some("OWNED_MEMORY_CAPTURE_REFUSED") => "OWNED_MEMORY_CAPTURE_REFUSED",
        Some("FLUX3_OWNED_MEMORY_CAPTURE_REFUSED") => "FLUX3_OWNED_MEMORY_CAPTURE_REFUSED",
        _ => "INVALID_OWNED_COLLECTOR_FAILURE",
    };
    let phase = response["phase"]
        .as_str()
        .filter(|value| {
            [
                "startup",
                "capture",
                "hardware_monitor",
                "counter_sampler",
                "terminal_guard",
            ]
            .contains(value)
        })
        .unwrap_or("capture");
    let class = response["errorClass"]
        .as_str()
        .filter(|value| {
            [
                "Error",
                "AssertionError",
                "AbortError",
                "TypeError",
                "SyntaxError",
            ]
            .contains(value)
        })
        .unwrap_or("Error");
    format!("owned memory accounting refused: code={code} phase={phase} class={class}")
}

/// Generic Windows owned-process memory accounting transport.
pub struct OwnedProcessMemory {
    child: Child,
    input: ChildStdin,
    responses: Receiver<Result<Value, String>>,
    sequence: u64,
    finished: bool,
    run_deadline: Instant,
}

impl OwnedProcessMemory {
    pub fn start(collector_script: &Path) -> Result<Self, String> {
        if !cfg!(target_os = "windows") {
            return Err("owned-process accounting requires Windows WDDM".to_owned());
        }
        let (deadline_ms, run_deadline) = fixed_admission_deadline()?;
        let node = std::env::var("SCENEWORKS_RESOURCE_BUDGET_NODE")
            .or_else(|_| std::env::var("SCENEWORKS_FLUX3_BUDGET_NODE"))
            .map_err(|error| format!("owned sampler Node binding: {error}"))?;
        let mut child = Command::new(node)
            .arg(collector_script)
            .arg(std::process::id().to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| format!("start owned memory collector: {error}"))?;
        let input = child.stdin.take().ok_or("owned collector stdin missing")?;
        let output = child
            .stdout
            .take()
            .ok_or("owned collector stdout missing")?;
        let (sender, responses) = mpsc::sync_channel(2);
        std::thread::spawn(move || {
            let mut reader = BufReader::new(output);
            loop {
                let mut bytes = Vec::new();
                let response = match reader
                    .by_ref()
                    .take(1024 * 1024 + 1)
                    .read_until(b'\n', &mut bytes)
                {
                    Ok(0) => break,
                    Ok(_) if bytes.len() > 1024 * 1024 || bytes.last() != Some(&b'\n') => {
                        Err("owned collector response bound/truncation".to_owned())
                    }
                    Ok(_) => serde_json::from_slice(&bytes)
                        .map_err(|error| format!("owned collector invalid response: {error}")),
                    Err(error) => Err(format!("owned collector read: {error}")),
                };
                let failed = response.is_err();
                if sender.send(response).is_err() || failed {
                    break;
                }
            }
        });
        let mut collector = Self {
            child,
            input,
            responses,
            sequence: 0,
            finished: false,
            run_deadline,
        };
        let startup_wait = collector.remaining_wait()?.min(Duration::from_secs(45));
        let ready = collector.receive(startup_wait)?;
        if ready["ready"] != true
            || ready["identity"]["pid"] != std::process::id()
            || ready["runDeadline"] != deadline_ms
        {
            return Err("owned collector READY/PID/deadline mismatch".to_owned());
        }
        collector.boundary(Some("load"))?;
        Ok(collector)
    }

    fn remaining_wait(&self) -> Result<Duration, String> {
        self.run_deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or_else(|| "owned collector fixed deadline expired".to_owned())
    }

    fn receive(&mut self, timeout: Duration) -> Result<Value, String> {
        let response = self
            .responses
            .recv_timeout(timeout)
            .map_err(|error| format!("owned collector missing response: {error}"))??;
        if response["ok"] != true {
            return Err(safe_protocol_refusal(&response));
        }
        Ok(response)
    }

    pub fn check_health(&mut self) -> Result<(), String> {
        match self.responses.try_recv() {
            Err(mpsc::TryRecvError::Empty) => Ok(()),
            Err(mpsc::TryRecvError::Disconnected) => Err("owned collector disconnected".to_owned()),
            Ok(Err(error)) => Err(error),
            Ok(Ok(response)) => Err(safe_protocol_refusal(&response)),
        }
    }

    pub fn boundary(&mut self, phase: Option<&str>) -> Result<Value, String> {
        if self.finished {
            return Err("owned collector already finished".to_owned());
        }
        self.sequence += 1;
        let command = json!({ "op": "boundary", "phase": phase, "id": self.sequence });
        serde_json::to_writer(&mut self.input, &command)
            .map_err(|error| format!("owned collector command: {error}"))?;
        self.input
            .write_all(b"\n")
            .and_then(|()| self.input.flush())
            .map_err(|error| format!("owned collector stdin: {error}"))?;
        let remaining = self.remaining_wait()?;
        let timeout = if phase.is_none() {
            remaining
        } else {
            remaining.min(Duration::from_secs(10))
        };
        let response = self.receive(timeout)?;
        if response["id"] != self.sequence {
            return Err("owned collector boundary identity mismatch".to_owned());
        }
        Ok(response)
    }

    pub fn finish(mut self) -> Result<Value, String> {
        let response = self.boundary(None)?;
        let evidence = response["evidence"].clone();
        if evidence["physicalResidencyClaim"] != false
            || evidence["allocatorActivityClaim"] != false
        {
            return Err("owned collector typed accounting evidence missing".to_owned());
        }
        self.finished = true;
        Ok(evidence)
    }
}

impl Drop for OwnedProcessMemory {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_accepts_generic_and_legacy_self_test_env_and_refuses_production() {
        let base = |key: &str| match key {
            "SCENEWORKS_NATIVE_BOUNDARY_SELF_TEST" => Some("1".to_owned()),
            "CUDA_VISIBLE_DEVICES" => Some("-1".to_owned()),
            _ => None,
        };
        assert!(guard(&base).is_ok());

        let legacy = |key: &str| match key {
            "SCENEWORKS_FLUX3_BOUNDARY_SELF_TEST" => Some("1".to_owned()),
            "CUDA_VISIBLE_DEVICES" => Some("-1".to_owned()),
            _ => None,
        };
        assert!(guard(&legacy).is_ok());

        let missing_guard = |key: &str| match key {
            "CUDA_VISIBLE_DEVICES" => Some("-1".to_owned()),
            _ => None,
        };
        assert!(guard(&missing_guard).is_err());

        let with_gpu = |key: &str| match key {
            "SCENEWORKS_NATIVE_BOUNDARY_SELF_TEST" => Some("1".to_owned()),
            "CUDA_VISIBLE_DEVICES" => Some("0".to_owned()),
            _ => None,
        };
        assert!(guard(&with_gpu).is_err());

        let with_prod = |key: &str| match key {
            "SCENEWORKS_NATIVE_BOUNDARY_SELF_TEST" => Some("1".to_owned()),
            "CUDA_VISIBLE_DEVICES" => Some("-1".to_owned()),
            "SCENEWORKS_FLUX3_INVOCATION" => Some("{}".to_owned()),
            _ => None,
        };
        assert!(guard(&with_prod).is_err());
    }

    #[test]
    fn self_test_proves_permit_before_generate_for_both_generic_and_legacy_actions() {
        let sha = "a".repeat(64);
        let receipt_sha = "b".repeat(64);
        let req_sha = "c".repeat(64);
        for (action, expected_kind) in [
            (SELF_TEST_ACTION, "native-boundary-self-test-receipt"),
            (
                LEGACY_FLUX3_SELF_TEST_ACTION,
                "flux3-native-boundary-self-test-receipt",
            ),
        ] {
            let request = json!({
                "action": action,
                "lane": "mlx",
                "expectedBinarySha256": sha,
                "buildReceiptSha256": receipt_sha,
                "buildReceiptBinarySha256": sha,
                "sourceSha": "1".repeat(40),
                "inferenceMainSha": crate::INFERENCE_PIN,
                "cases": [{
                    "invocationId": "inv-1",
                    "caseId": "mlx.generic.case.bf16",
                    "kind": "resource_anchor",
                    "requestSha256": req_sha,
                    "request": {
                        "action": "run",
                        "planned": {
                            "backend": "mlx",
                            "calibrationFingerprint": "fp-v1",
                            "target": {
                                "geometry": { "width": 64, "height": 64, "batch": 1, "frames": 1 }
                            }
                        }
                    }
                }]
            });
            let receipt = run_self_test_with_sha(&request, "mlx", &sha).unwrap();
            assert_eq!(receipt["kind"], expected_kind);
            assert_eq!(receipt["campaignPermitsConsumed"], 0);
            assert_eq!(
                receipt["cases"][0]["valid"]["order"],
                json!(["reserve", "generate"])
            );
            assert_eq!(receipt["cases"][0]["reused"]["generateCalls"], 0);
            assert_eq!(receipt["cases"][0]["missing"]["generateCalls"], 0);
            assert_eq!(receipt["cases"][0]["mismatchedDigest"]["generateCalls"], 0);
            assert_eq!(receipt["cases"][0]["mismatchedCase"]["generateCalls"], 0);
        }
    }

    #[test]
    fn fixed_deadline_wait_never_extends_the_approved_timeout() {
        assert_eq!(
            bounded_remaining(61000, 60, 1000).unwrap(),
            Duration::from_secs(60)
        );
        assert_eq!(
            bounded_remaining(61000, 60, 56000).unwrap(),
            Duration::from_secs(5)
        );
        for (deadline, timeout, now) in [
            (0, 60, 1000),
            (1000, 60, 1000),
            (999, 60, 1000),
            (61001, 60, 1000),
            (61000, 0, 1000),
            (61000, 59, 1000),
            (61000, 10801, 1000),
            (u64::MAX, 60, 1000),
        ] {
            assert!(bounded_remaining(deadline, timeout, now).is_err());
        }
    }

    #[test]
    fn protocol_failures_retain_safe_diagnosis_without_raw_data() {
        let response = json!({
            "ok": false,
            "failureCode": "FLUX3_OWNED_MEMORY_CAPTURE_REFUSED",
            "phase": "hardware_monitor",
            "errorClass": "AssertionError",
            "error": "DECLARED_PRIVATE_SENTINEL"
        });
        let message = safe_protocol_refusal(&response);
        assert!(message.contains("FLUX3_OWNED_MEMORY_CAPTURE_REFUSED"));
        assert!(message.contains("hardware_monitor"));
        assert!(message.contains("AssertionError"));
        assert!(!message.contains("DECLARED_PRIVATE_SENTINEL"));
        let hostile = json!({
            "failureCode": "DECLARED_PRIVATE_SENTINEL",
            "phase": "DECLARED_PRIVATE_SENTINEL",
            "errorClass": "DECLARED_PRIVATE_SENTINEL"
        });
        assert!(!safe_protocol_refusal(&hostile).contains("DECLARED_PRIVATE_SENTINEL"));
    }
}
