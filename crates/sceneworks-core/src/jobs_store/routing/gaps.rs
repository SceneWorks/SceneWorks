//! Backend-gap classification, unavailability/unsupported errors, and the mac/candle
//! "can the Rust flow run this?" oracles. Moved out of `jobs_store.rs` (sc-8816) with no
//! behavior change.

use serde_json::{Map, Value};

use crate::contracts::{JobSnapshot, JobType};
use crate::jobs_store::routing::candle::{
    candle_family_serves_quant, candle_image_refusals, candle_requested_quant_bits,
    image_job_is_candle_eligible, model_has_candle_pose_lane, training_job_is_candle_eligible,
    upscale_job_is_candle_eligible, video_job_is_candle_eligible, video_request_is_candle_eligible,
    video_upscale_job_is_candle_eligible, CandleImageRefusal, CANDLE_POSE_MODELS,
};
use crate::jobs_store::routing::catalog::{
    CANDLE_VIDEO_ROUTED_MODELS, MLX_ROUTED_MODELS, VIDEO_MLX_ROUTED_MODELS,
};
use crate::jobs_store::routing::mlx::{
    caption_job_is_mlx_eligible, job_is_mlx_eligible, training_job_is_mlx_eligible,
    understanding_job_is_mlx_eligible, upscale_job_is_mlx_eligible, video_job_is_mlx_eligible,
    video_mode_is_mlx_eligible, video_request_is_mlx_eligible, video_upscale_job_is_mlx_eligible,
};
use crate::jobs_store::routing::SENSENOVA_MODEL_IDS;
use crate::jobs_store::routing::{
    has_malformed_optional_string, has_nonempty_string, has_nonempty_string_array,
};

/// True when *any* MLX-routing predicate (image/detail, video, or training) claims this
/// job — the union an `mlx` worker would want. Used both to classify a claim for routing
/// observability (sc-3449) and to identify the jobs the macOS grace sweep must fail when
/// no `mlx` worker is alive (sc-3483).
pub(crate) fn job_is_any_mlx_eligible(job: &JobSnapshot) -> bool {
    job_is_mlx_eligible(job)
        || video_job_is_mlx_eligible(job)
        || video_upscale_job_is_mlx_eligible(job)
        || training_job_is_mlx_eligible(job)
        || caption_job_is_mlx_eligible(job)
        || understanding_job_is_mlx_eligible(job)
}

/// True when *any* candle-routing predicate (image, video, image/video upscale, caption,
/// understanding, training) claims this job — the union a candle (Windows/CUDA) worker would want,
/// the off-Mac twin of [`job_is_any_mlx_eligible`] (sc-5502, epic 5483). Used to identify the jobs
/// the Phase-7 candle grace sweep must fail when no live candle worker is alive
/// ([`JobsStore::fail_stranded_candle_jobs`]). Deliberately excludes the unsupported-pose shapes
/// the candle worker only *owns to reject* ([`image_job_candle_pose_reject`]) — those are gaps,
/// not served, so they must strand/enforce-fail rather than wait for a candle worker. Training
/// (sc-7817) is included only for the candle-trainable kernels; unsupported kernels remain queued.
pub(crate) fn job_is_any_candle_eligible(job: &JobSnapshot) -> bool {
    image_job_is_candle_eligible(job)
        || video_job_is_candle_eligible(job)
        || upscale_job_is_candle_eligible(job)
        || video_upscale_job_is_candle_eligible(job)
        || caption_job_is_mlx_eligible(job)
        || understanding_job_is_mlx_eligible(job)
        || training_job_is_candle_eligible(job)
}

/// **The enqueue-time no-lane gate (sc-19504).** True when SOME lane's real claim predicate would
/// accept this video request — the exact union `worker_supports_job` consults, asked one layer
/// earlier, from the `(job_type, payload)` pair `create_video_job` holds before a [`JobSnapshot`]
/// exists.
///
/// `false` is not "unavailable on this host", it is **unclaimable by every backend that exists**:
/// neither an `mlx` worker on macOS nor a candle worker off-Mac will ever take it, so the job does
/// not fail — it sits `queued` / "Waiting for an available worker." forever next to an idle worker,
/// with no error and no terminal state. That is the sc-15328 / GH #2074 / sc-19504 failure mode, and
/// it is strictly worse than a rejection. The enforce sweeps cannot save it either: both
/// [`super::super::JobsStore::fail_unsupported_mlx_jobs`] and its candle twin no-op unless the
/// deployment opts into `enforce`, whose default is **warn**.
///
/// Rejecting on this predicate can never refuse work that would otherwise have RENDERED — by
/// construction the refused set is exactly the set that would have hung. It deliberately does NOT
/// look at the manifest's declared `capabilities`: several shipped pairs are claimable without being
/// advertised (`wan_2_2_t2v_14b` + `extend_clip` is candle-VACE-served, `wan_2_2_i2v_14b` +
/// `replace_person` likewise), and a capability-shaped gate would 400 those working shapes.
///
/// Nor is it a platform gate: a job one lane claims stays enqueued for that lane's worker even on a
/// host that has none, which is how the two shipped topologies (macOS ⇒ mlx only, Windows/Linux ⇒
/// candle only) share one queue.
pub fn video_request_is_claimable_by_any_lane(
    job_type: &JobType,
    payload: &Map<String, Value>,
) -> bool {
    video_request_is_mlx_eligible(job_type, payload)
        || video_request_is_candle_eligible(job_type, payload)
}

/// **The PLATFORM reachability predicate (sc-19570).** True when a lane that can exist on an `os`
/// host would claim this video request.
///
/// [`video_request_is_claimable_by_any_lane`] asks whether ANY backend anywhere claims the job, and
/// is deliberately platform-independent: refusing a pair one lane serves would break that lane's
/// host. That leaves the *other* half of the same defect open, which is what sc-19570 measured.
/// Off-Mac there is no `mlx` worker — MLX is an Apple-silicon runtime, and the settings contract
/// records the topology explicitly (`mlx_required` is "absent on Windows/Linux/Docker",
/// `candle_required` is "absent on macOS") — so an MLX-only request submitted on Windows or Linux
/// is claimed by nothing that can ever register there. It does not fail: it sits `queued` /
/// "Waiting for an available worker." forever, exactly the sc-19504 / GH #2074 symptom, and both
/// enforce sweeps default to **warn** so neither rescues it.
///
/// **THIS IS NOT AN HTTP GATE, AND MUST NEVER BECOME ONE.** sc-19570 first shipped it inside
/// `create_video_job`, so `POST /api/v1/video/jobs` answered `400` off-Mac for a body it answered
/// `201` for on a Mac. That was ruled out: an HTTP contract is not platform-dependent. The published
/// surface — status codes, response shape, error envelope — answers identically on every host, and
/// only the job's *execution outcome* varies. So this predicate is consumed by
/// [`super::super::JobsStore::fail_platform_unreachable_jobs`], a job-lifecycle sweep, and the
/// request is ACCEPTED (201) everywhere; off-Mac the job it creates reaches a terminal `failed`
/// state with a legible reason instead of queueing forever.
///
/// Keep it distinct from [`video_request_is_claimable_by_any_lane`], which IS a correct 400: a mode
/// no lane serves *anywhere* is a malformed request on every host, so refusing it is
/// platform-independent. "Nothing serves this" and "nothing serves this HERE" are different
/// verdicts and belong at different layers.
///
/// **Asymmetric on purpose.** On macOS this returns `true` unconditionally and makes NO claim: the
/// platform-independent gate is the whole gate there, so every pair that works on a Mac today keeps
/// working byte-for-byte. Only the off-Mac branch is new. The tradeoff that buys: a deployment that
/// somehow paired a Windows/Linux API host with a remote macOS `mlx` worker would now have MLX-only
/// pairs failed by the sweep. That topology is not one SceneWorks ships or documents — every
/// platform decision in this codebase reads the API host's OS the same way
/// (`mac_capabilities(std::env::consts::OS, …)`, `host_capabilities`, `retain_downloads_for_os`) —
/// and the alternative, keying off live worker presence, would fail legitimate work whenever the
/// local worker happened to be restarting.
///
/// `os` is a parameter rather than `std::env::consts::OS` so the guard can be exercised with a
/// FOREIGN OS fixture. macOS structurally cannot detect this class of defect by running on itself.
pub fn video_request_is_claimable_on_platform(
    job_type: &JobType,
    payload: &Map<String, Value>,
    os: &str,
) -> bool {
    if matches!(os, "macos" | "darwin") {
        return true;
    }
    video_request_is_candle_eligible(job_type, payload)
}

/// The [`JobSnapshot`] form of [`video_request_is_claimable_on_platform`], negated and **scoped to
/// the four video job types that predicate actually reasons about** (sc-19570).
///
/// The scoping is load-bearing, not defensive. `video_request_is_candle_eligible` answers `false`
/// for every job type outside `{VideoGenerate, PersonReplace, VideoExtend, VideoBridge}` — its
/// match arm is `_ => false` — so handing it an image, training or upscale job would report
/// "unreachable" for work the candle lane runs perfectly well, and the sweep that consumes this
/// would fail the entire off-Mac queue. The set is exactly the range of
/// [`super::catalog::video_job_type_for_mode`], which is what `create_video_job` enqueues, so the
/// sweep's reach is identical to the enqueue path's reach by construction.
pub(crate) fn video_job_is_platform_unreachable(job: &JobSnapshot, os: &str) -> bool {
    if !matches!(
        job.job_type,
        JobType::VideoGenerate
            | JobType::PersonReplace
            | JobType::VideoExtend
            | JobType::VideoBridge
    ) {
        return false;
    }
    !video_request_is_claimable_on_platform(&job.job_type, &job.payload, os)
}

/// Actionable terminal error for a video job whose mode has no lane on THIS host (sc-19570) — the
/// reason text the job card and System → Logs show instead of "Waiting for an available worker."
/// forever.
///
/// Prefixed `platform_unreachable:` so it is greppable and distinguishable from its three
/// neighbours, which describe different situations and must not be collapsed with it:
/// `mlx_unavailable` / `candle_unavailable` mean the right worker exists in principle but none
/// checked in (transient — they carry a grace window), and `mlx_unsupported` /
/// `candle_unsupported` mean a native surface is unported (opt-in, `enforce`-gated). This one is
/// structural and permanent: no worker that could claim this job can ever register on this OS, so
/// there is no window to wait out and nothing to enable.
pub(crate) fn platform_unreachable_error(job: &JobSnapshot, os: &str) -> String {
    let model = job
        .payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("(unknown)");
    let mode = job
        .payload
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or(job.job_type.as_str());
    format!(
        "platform_unreachable: {model} cannot render the \"{mode}\" mode on {os} — that combination \
         runs only on the macOS MLX backend, and no worker that will ever claim it can register on \
         this host (model={model}, type={job_type}). Choose a mode this model serves here, or a \
         model that serves this mode on Windows/Linux.",
        job_type = job.job_type.as_str()
    )
}

/// Actionable terminal error for an MLX-eligible job stranded on macOS with no live `mlx`
/// worker (sc-3483). Names the model + job type so the job card and the System → Logs
/// surface point at the real gap, never a generic failure. Prefixed `mlx_unavailable:` so
/// the cause is greppable in logs and distinguishable from `mlx_unsupported` (sc-3484).
pub(crate) fn mlx_unavailable_error(job: &JobSnapshot, grace_seconds: u64) -> String {
    let model = job
        .payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("(unknown)");
    format!(
        "mlx_unavailable: the MLX GPU worker is required on macOS but no live worker \
         claimed this job within {grace_seconds}s (model={model}, type={job_type}). There \
         is no fallback worker on Mac — check System → Logs and confirm the MLX \
         worker is running.",
        job_type = job.job_type.as_str()
    )
}

/// Actionable terminal error for a candle-eligible job stranded off-Mac with no live candle
/// (CUDA) worker (sc-5502, epic 5483) — the Windows/Linux twin of [`mlx_unavailable_error`].
/// Names the model + job type and is prefixed `candle_unavailable:` so the cause is greppable in
/// logs and distinguishable from `candle_unsupported`.
pub(crate) fn candle_unavailable_error(job: &JobSnapshot, grace_seconds: u64) -> String {
    let model = job
        .payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("(unknown)");
    format!(
        "candle_unavailable: the candle GPU worker is required off-Mac but no live worker \
         claimed this job within {grace_seconds}s (model={model}, type={job_type}). There is no \
         fallback worker on this deployment — check System → Logs and confirm the \
         candle worker is running.",
        job_type = job.job_type.as_str()
    )
}

/// Human, actionable terminal error attributing a worker's abnormal death to its
/// terminating signal or non-zero exit code (sc-4881 signals; sc-6320 non-signal
/// exits). Signal 9 (an uncatchable SIGKILL — almost always an OS memory-pressure
/// OOM kill) carries a remediation hint tailored to the dead job's kind (sc-5567):
/// training points at gradient checkpointing (the sc-4874 first-step OOM),
/// image/video generation at the knobs that actually shrink the working set (batch
/// count, resolution, frame count). Other uncatchable deaths (SIGABRT GPU/Metal
/// abort, SIGSEGV) name themselves. A non-signal non-zero exit is a self-terminated
/// process — exit code 101 is the Rust panic code and self-names; other codes report
/// the raw code — so the job card and System → Logs show a real cause instead of a
/// frozen progress bar. A signal takes precedence when both are somehow present.
/// `job_type` is the failed job's kind when one was active (`None` when the worker
/// died idle).
pub(crate) fn termination_failure_error(
    signal: Option<i32>,
    exit_code: Option<i32>,
    job_type: Option<&JobType>,
) -> String {
    if let Some(signal) = signal {
        let hint = match signal {
            9 => oom_remediation_hint(job_type),
            6 => ", likely a GPU/Metal command-buffer abort or assertion",
            11 => " (segmentation fault)",
            _ => "",
        };
        return match signal_name(signal) {
            Some(name) => format!("Worker terminated by signal {signal} ({name}){hint}."),
            None => format!("Worker terminated by signal {signal}{hint}."),
        };
    }
    match exit_code {
        // 101 is the Rust panic exit code — a panic that unwound to a process exit
        // rather than aborting on a signal. Name it so the cause is unmistakable.
        Some(101) => "Worker process panicked and exited (code 101). \
                      Check System → Logs for the panic message."
            .to_owned(),
        Some(code) => format!(
            "Worker process exited unexpectedly (code {code}). Check System → Logs for the cause."
        ),
        // Defensive: the supervisor only calls this for an abnormal exit (a signal
        // or a non-zero code), so neither-present shouldn't reach here — report it
        // generically rather than fabricate a signal or code.
        None => {
            "Worker process terminated unexpectedly. Check System → Logs for the cause.".to_owned()
        }
    }
}

/// Signal-9 (SIGKILL/OOM) remediation hint keyed to the dead job's kind so the guidance
/// is actionable rather than training-centric (sc-5567). The `_` arm covers the long tail
/// of non-generation job types (and is required anyway — `JobType` is `#[non_exhaustive]`).
pub(crate) fn oom_remediation_hint(job_type: Option<&JobType>) -> &'static str {
    match job_type {
        // LoRA / ControlNet-branch training: the sc-4874 first-training-step OOM — gradient
        // checkpointing is the real lever; resolution is secondary.
        Some(JobType::LoraTrain | JobType::ControlTraining) => {
            ", likely out-of-memory during the first training step \
             — enable Gradient Checkpointing or reduce resolution"
        }
        // Video generation/edit: working set scales with resolution AND frame count.
        Some(
            JobType::VideoGenerate
            | JobType::VideoExtend
            | JobType::VideoBridge
            | JobType::VideoUpscale
            | JobType::PersonReplace,
        ) => ", likely out-of-memory — reduce the resolution, frame count, or batch count",
        // Image generation/edit: a multi-image batch stacks per-image working set — count
        // is the first knob, then resolution (sc-5567).
        Some(
            JobType::ImageGenerate
            | JobType::ImageEdit
            | JobType::ImageUpscale
            | JobType::ImageDetail
            | JobType::ImageSegment
            | JobType::ImageDepth
            | JobType::ImageDlss5
            | JobType::ImageVqa
            | JobType::ImageInterleave,
        ) => ", likely out-of-memory — reduce the image count or resolution",
        _ => ", likely out-of-memory — reduce the resolution or batch count",
    }
}

/// Conventional name for the common terminating signals we attribute (sc-4881).
pub(crate) fn signal_name(signal: i32) -> Option<&'static str> {
    Some(match signal {
        1 => "SIGHUP",
        2 => "SIGINT",
        6 => "SIGABRT",
        9 => "SIGKILL",
        11 => "SIGSEGV",
        15 => "SIGTERM",
        _ => return None,
    })
}

/// Why the Rust/MLX flow can't run a job on macOS (epic 3482 / sc-3484) — the inverse of the
/// `*_mlx_eligible` predicates, extended across every job type. Feature-precise so the
/// `mlx_unsupported` Logs event + the gap inventory name the exact surface to port or drop.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UnsupportedReason {
    /// Model id involved, when the gap is model-specific (e.g. "kolors", "qwen_image").
    pub model: Option<String>,
    /// The specific capability that isn't in the Rust/MLX flow (e.g. "strict-pose ControlNet",
    /// "third-party LyCORIS LoRA", "image_upscale (Real-ESRGAN)").
    pub feature: String,
    /// Actionable human-readable explanation.
    pub detail: String,
    /// Closing story/epic ("epic 3401", "sc-3489"), `"drop-candidate"`, or `None` when not yet
    /// triaged — the roadmap pointer. "where known" per the story.
    pub suggested_epic: Option<String>,
}

impl UnsupportedReason {
    pub(crate) fn new(
        model: Option<&str>,
        feature: &str,
        detail: &str,
        suggested_epic: Option<&str>,
    ) -> Self {
        Self {
            model: model.map(str::to_owned),
            feature: feature.to_owned(),
            detail: detail.to_owned(),
            suggested_epic: suggested_epic.map(str::to_owned),
        }
    }

    /// Terminal job error for an enforced `mlx_unsupported` failure (sc-3484): greppable
    /// prefix, names feature + model + roadmap pointer.
    pub fn error_message(&self) -> String {
        let model = self
            .model
            .as_deref()
            .map(|m| format!(" ({m})"))
            .unwrap_or_default();
        let pointer = self
            .suggested_epic
            .as_deref()
            .map(|epic| format!(" [{epic}]"))
            .unwrap_or_default();
        format!(
            "mlx_unsupported: {feature}{model} is not in the MLX flow on macOS — {detail}{pointer}",
            feature = self.feature,
            detail = self.detail,
        )
    }

    /// Terminal job error for an enforced `candle_unsupported` failure (sc-5502, epic 5483) — the
    /// off-Mac twin of [`Self::error_message`]: same feature/model/detail/pointer, a candle-flavored
    /// prefix and flow name so the two backends' gap events are independently greppable.
    pub fn candle_error_message(&self) -> String {
        let model = self
            .model
            .as_deref()
            .map(|m| format!(" ({m})"))
            .unwrap_or_default();
        let pointer = self
            .suggested_epic
            .as_deref()
            .map(|epic| format!(" [{epic}]"))
            .unwrap_or_default();
        format!(
            "candle_unsupported: {feature}{model} is not in the candle/CUDA flow off-Mac — {detail}{pointer}",
            feature = self.feature,
            detail = self.detail,
        )
    }
}

fn retired_image_reason(model: &str) -> Option<UnsupportedReason> {
    crate::model_family::retired_image_detail(model)
        .map(|detail| UnsupportedReason::new(Some(model), "retired model", &detail, None))
}

/// SW-6132: an image or video job that opted in to a lossy attention kernel
/// (`advanced.lossyAttention`) is a native MLX gap for every model: the INT8 QK and Sol-Attn kernels
/// exist only in the candle (CUDA) runtime, and the MLX worker never claims such a job.
pub(crate) fn lossy_attention_mlx_gap(job: &JobSnapshot) -> Option<UnsupportedReason> {
    let visual = matches!(
        job.job_type,
        JobType::ImageGenerate
            | JobType::ImageEdit
            | JobType::ImageDetail
            | JobType::VideoGenerate
            | JobType::VideoExtend
            | JobType::VideoBridge
            | JobType::PersonReplace
    );
    (visual && sceneworks_options::lossy_attention::payload_requests_lossy_attention(&job.payload))
        .then(|| {
            UnsupportedReason::new(
                job.payload.get("model").and_then(Value::as_str),
                "lossy attention (advanced.lossyAttention)",
                "the INT8 QK and Sol-Attn attention kernels run only on the CUDA (candle) backend; \
                 the MLX backend has neither, so the job is refused rather than rendered on the \
                 exact attention path. Remove advanced.lossyAttention to run it on Mac.",
                Some("SW-6132"),
            )
        })
}

/// macOS "can the Rust/MLX flow run this?" oracle (sc-3484). `Ok(())` = the in-process mlx
/// worker — or an MLX-agnostic in-process path (downloads, ffmpeg, prompt refine) — runs it
/// natively. `Err` names the exact native gap. This is the epic's
/// *forcing function*: under mlx-required **enforce** mode an `Err` job fails terminal with
/// `mlx_unsupported`, and the set of `Err`s IS the port-or-drop roadmap. Consistent with
/// routing by construction — anything `job_is_any_mlx_eligible` accepts is `Ok`.
pub fn mac_rust_supported(job: &JobSnapshot) -> Result<(), UnsupportedReason> {
    let model = job.payload.get("model").and_then(Value::as_str);
    if let Some(reason) = model
        .filter(|_| matches!(job.job_type, JobType::ImageGenerate | JobType::ImageEdit))
        .and_then(retired_image_reason)
    {
        return Err(reason);
    }
    if let Some(gap) = lossy_attention_mlx_gap(job) {
        return Err(gap);
    }
    if job_is_any_mlx_eligible(job) {
        return Ok(());
    }
    match job.job_type {
        // In-process macOS job types with native implementations: MLX-agnostic metadata/utility
        // work + ffmpeg, plus prompt refine — now served by the native MLX `prompt_refine` TextLlm
        // provider (sc-5552, the mlx twin of the candle sc-5525 cutover), so the worker advertises +
        // claims it and this `Ok` is backed by a real capability (no longer the pre-sc-5552 strand).
        JobType::Placeholder
        | JobType::ModelDownload
        | JobType::ModelImport
        | JobType::LoraImport
        // SW-6058: ref_mod_import is a CPU utility download + validation job, like lora_import.
        | JobType::RefModImport
        | JobType::LoraDownload
        | JobType::FrameExtract
        | JobType::TimelineExport
        | JobType::PromptRefine
        | JobType::ImageAiAnalysis
        | JobType::DatasetParquetImport
        // sc-6535: dataset_analysis is a native Rust/MLX job (the CLIP image embedder), not a
        // native-flow gap — so it's `Ok` here. Its real capability is gated by the worker's
        // advertisement once `mlx-gen-clip` is linked; until then it queues, never enforce-fails.
        | JobType::DatasetAnalysis
        | JobType::CatalogAnalysis
        // sc-6539: dataset_upscale runs the Real-ESRGAN ONNX engine natively in the Rust worker
        // (the same engine as image_upscale) — not a native-flow gap. Its real availability is the
        // worker's capability advertisement, so it queues rather than enforce-fails here.
        | JobType::DatasetUpscale
        // sc-6538: dataset_face_analysis runs the native SCRFD+ArcFace stack (mlx-gen-face) in the Rust
        // worker — not a native-flow gap. Gated by the worker's capability advertisement, so it queues
        // rather than enforce-fails here.
        | JobType::DatasetFaceAnalysis
        // sc-2126: dataset_subject_mask runs the native SAM3 person segmenter (the smart-select
        // checkpoint) in the Rust worker — not a native-flow gap. It routes by the `image_segment`
        // capability advertisement, so it queues rather than enforce-fails here.
        | JobType::DatasetSubjectMask
        // SW-7082/SW-7083: dataset_batch_describe runs the Vision Captioner on the native TextLlm
        // provider that serves prompt_refine, or JoyCaption on the training_caption captioner — not
        // a native-flow gap; it routes by the capability of its model.
        | JobType::DatasetBatchDescribe
        // sc-4415: face_likeness_compare runs the same native SCRFD+ArcFace stack to score two existing
        // assets on demand — a native Rust/MLX job, not a native-flow gap. Gated by the worker's
        // capability advertisement, so it queues rather than enforce-fails here.
        | JobType::FaceLikenessCompare
        // SW-6056: ref_mod_create runs the H3 video VAE encoder in the native worker and routes by
        // the `ref_mod_create` capability advertisement, so it queues rather than enforce-fails.
        | JobType::RefModCreate
        // SW-6061: ref_mod_batch_create runs the same extraction and routes by that capability.
        | JobType::RefModBatchCreate
        | JobType::VectorGenerate => Ok(()),

        // Forward-compat: an unrecognized job type isn't a known native-flow gap, so don't
        // enforce-fail it (it would otherwise break a newer job type this build doesn't model).
        JobType::Unknown(_) => Ok(()),

        JobType::ImageGenerate | JobType::ImageEdit => Err(classify_image_gap(&job.payload)),

        JobType::ImageDetail => Err(UnsupportedReason::new(
            model,
            "non-SDXL tile-detail refine",
            "image_detail runs on the native MLX/Candle SDXL-family tile provider for SDXL, RealVisXL, and Illustrious backbones; this model is outside that family.",
            Some("sc-18480"),
        )),

        // SenseNova-U1 VQA + Document-Studio interleave are ported to the Rust MLX worker
        // (sc-3905, via the concrete `T2iModel` — the `Generator` contract can't express
        // text / text+image output); eligible jobs early-return `Ok` above. This arm is
        // reached only for an understanding job on a model with no in-process path.
        JobType::ImageVqa | JobType::ImageInterleave => Err(UnsupportedReason::new(
            model,
            "image understanding / interleave on this model",
            "image VQA / interleaved generation runs on MLX for the SenseNova-U1 model (sensenova_u1_8b[_fast]); other models have no in-process understanding path and are not available in the native flow on Mac.",
            Some("epic 3180"),
        )),

        JobType::VideoGenerate => Err(classify_video_gap(&job.payload)),

        // Reached only for ineligible extend/bridge jobs (the eligible LTX IC-LoRA path + the Wan
        // TI2V-5B boundary-keyframe path early-return `Ok` via `job_is_any_mlx_eligible`). The
        // remaining gap is an engine with no in-context / keyframe path: the 14B Wan MoE engines
        // and any non-MLX video model (sc-3522 / sc-3357).
        JobType::VideoExtend | JobType::VideoBridge => Err(UnsupportedReason::new(
            model,
            "extend / bridge on this engine",
            "extend_clip / video_bridge run on MLX on the LTX IC-LoRA path (ltx_2_3 / ltx_2_3_eros) \
             and Wan TI2V-5B (wan_2_2, single-frame boundary keyframe conditioning); other engines \
             (the 14B Wan MoE) have no keyframe path, so they are not available in the native flow on Mac.",
            Some("epic 3040"),
        )),

        // replace_person → native Wan-VACE (the replace-capable models) or native SCAIL-2
        // (scail2_14b, sc-5452) is MLX-eligible (handled by the early `job_is_any_mlx_eligible` Ok
        // above). This arm is only reached for a replace_person job on a model with no MLX video
        // engine — that remains unsupported on Mac.
        JobType::PersonReplace => Err(UnsupportedReason::new(
            model,
            "replace_person",
            "person replacement runs on native Wan-VACE (the replace-capable MLX video models) or native SCAIL-2 (scail2_14b); this model has no MLX video engine, so it is not available in the native flow on Mac.",
            Some("epic 3040"),
        )),

        // Person detection + tracking are now ported to the Rust worker (epic 3482,
        // sc-3488): native-MLX YOLO11 detection (sc-3633), SORT/ByteTrack track assembly
        // (sc-3634), and SAM2 per-frame segmentation (sc-3709) all run in-process on the
        // macOS MLX worker, so the Replace-Person detect → track → mask flow is native.
        // Eligible replacement then runs through native Wan-VACE or SCAIL-2.
        JobType::PersonDetect | JobType::PersonTrack => Ok(()),

        // DWPose pose detection is now ported to the Rust worker (sc-3487): RTMW
        // whole-body via `ort`/CoreML on the macOS MLX worker, so the Pose Library
        // "create from photo" flow + InstantID pose conditioning run Python-free.
        JobType::PoseDetect => Ok(()),

        // SCRFD 5-point landmark extraction is native-MLX on the Rust worker (sc-4433,
        // epic 4422): the same SCRFD detector the InstantID face stack already runs
        // in-process, so the Key Point Library "extract kps from this image" flow is
        // Python-free on Mac.
        JobType::KpsExtract => Ok(()),

        // Smart-select segmentation (epic 6087, sc-6105): native-MLX SAM3 box-prompt
        // segmentation runs in-process on the macOS Rust worker (the box-PVS path of the
        // sc-4926 SAM3 stack — `segment_jobs::run_image_segment_job`), so the Image Editor
        // smart-select tool is native on Mac. The off-Mac Candle sibling is advertised and
        // dispatched separately; this oracle intentionally describes only the Mac path.
        JobType::ImageSegment => Ok(()),

        // Iris-3B monocular depth (sc-25682): the `iris_3b_depth` task export runs in-process on
        // the macOS Rust worker (`depth_jobs::run_image_depth_job`, native MLX) and on the Candle
        // worker off-Mac. Its availability is the worker's `image_depth` advertisement plus the
        // installed task export, so it queues by capability rather than enforce-failing here.
        JobType::ImageDepth => Ok(()),

        // SW-F396: DLSS 5 needs an NVIDIA Blackwell card on Windows; there is no Mac path.
        JobType::ImageDlss5 => Err(UnsupportedReason::new(
            None,
            "image_dlss5 (DLSS 5)",
            "DLSS 5 runs only on Windows with an RTX 50-series-generation NVIDIA card, so it is not available on Mac.",
            Some("SW-F396"),
        )),

        // Pure audio synthesis (SceneWorks Audio Studio, epic 13400 / sc-13404): Kokoro TTS runs
        // in-process on the runtime's candle audio lane (`catalog().audio()`, shipped default-on in
        // `runtime-macos`) — audio is candle-native on every platform, so it is not a native-flow
        // gap. Its real availability is the worker's `audio_generate` capability advertisement, so it
        // queues rather than enforce-fails here.
        JobType::AudioGenerate => Ok(()),

        // Real-ESRGAN image upscaling is ported to the Rust worker (sc-3489) and SeedVR2 (the
        // native-MLX one-step diffusion upscaler, epic 4811 / sc-4815) runs in-process via
        // `mlx-gen-seedvr2`, so the upscale tool runs Python-free. The AuraSR engine (`aura-sr`,
        // a 617M-param legacy GigaGAN) was DROPPED on Mac after the sc-3668 port-or-drop
        // spike (no viable Rust path; only a marginal, ~35-50x-slower quality difference vs
        // Real-ESRGAN x4) and is now dropped as an offered engine off-Mac too (sc-5499 — the
        // historical Python backend that served it has been retired). The UI hides the AuraSR
        // engine option on every platform, so this Err is a defensive submit-time guard.
        JobType::ImageUpscale => {
            if upscale_job_is_mlx_eligible(job) {
                Ok(())
            } else {
                Err(UnsupportedReason::new(
                    model,
                    "image_upscale (AuraSR)",
                    "the upscaler runs Real-ESRGAN (+ SeedVR2); the AuraSR engine is dropped as an offered engine (sc-3668 / sc-5499).",
                    Some("sc-5499"),
                ))
            }
        }

        // Video upscaling is net-new on Mac (epic 4811 / sc-4816): the native-MLX SeedVR2
        // engine is the only path, so a SeedVR2 job is
        // supported and anything else has no in-process engine. Eligible jobs early-return
        // `Ok` above via `job_is_any_mlx_eligible`; this arm is the defensive guard.
        JobType::VideoUpscale => {
            if video_upscale_job_is_mlx_eligible(job) {
                Ok(())
            } else {
                Err(UnsupportedReason::new(
                    model,
                    "video_upscale (non-SeedVR2 engine)",
                    "video upscaling runs on the native-MLX SeedVR2 engine (seedvr2); no other engine is available.",
                    Some("epic 4811"),
                ))
            }
        }

        JobType::ModelConvert => classify_convert_gap(&job.payload),

        JobType::LoraTrain => Err(classify_training_gap(&job.payload)),

        // ControlNet Training Studio (epic 10159): the control-branch trainer is candle-only — there is
        // no MLX control trainer yet (that is B5/sc-10177) — so a `control_training` job stranded on Mac
        // with no candle worker is a real gap, not a fallback.
        JobType::ControlTraining => Err(UnsupportedReason::new(
            None,
            "ControlNet branch training",
            "ControlNet training runs on the candle/CUDA control trainer (krea_control); there is no native MLX control trainer yet, so it is not available in the flow on Mac.",
            Some("epic 10159"),
        )),

        JobType::TrainingCaption => Err(UnsupportedReason::new(
            None,
            "dataset captioning",
            "this dataset captioning job is not in the MLX JoyCaption flow.",
            Some("sc-3556"),
        )),
    }
}

/// Off-Mac "can the candle/CUDA flow run this?" oracle (sc-5502, epic 5483) — the Windows/Linux
/// twin of [`mac_rust_supported`]. `Ok(())` = the candle worker (or an MLX-agnostic in-process
/// Rust path: downloads, ffmpeg, prompt refine — sc-5525) runs it natively; `Err` names the
/// exact native gap. Under `candle_required` **enforce** an `Err` job fails terminal with
/// `candle_unsupported`, so the set of `Err`s is the off-Mac port-or-drop roadmap. Consistent with
/// routing by construction — anything [`job_is_any_candle_eligible`] accepts is `Ok`.
///
/// **Scope (this slice):** biased toward `Ok` exactly like the MLX oracle ("never over-gate a
/// valid combination"). It enforce-fails only the **generation** gaps that have crisp candle
/// eligibility predicates — the shapes that would otherwise silently mis-serve as an unconditioned
/// T2I (the sc-5968 concern, generalized from poses to the whole image/video surface). The
/// CV-aux / segment / detail / training / convert / infra job types route by capability and their
/// candle parity is still landing (Phase 5, epic 5482; the training cutover); they stay `Ok` here
/// so capability routing can leave unsupported work queued rather than force-failing it. Each
/// converts to an `Err` arm when that surface's enforcement contract is explicit (sc-5503).
pub fn candle_supported(job: &JobSnapshot) -> Result<(), UnsupportedReason> {
    if job_is_any_candle_eligible(job) {
        return Ok(());
    }
    let model = job.payload.get("model").and_then(Value::as_str);
    match job.job_type {
        // Reached only for an ineligible image shape (the eligible candle lanes early-return `Ok`
        // above): an unsupported family, or a conditioned shape with no candle lane — incl. the
        // sc-5968 strict-pose-on-an-unwired-family trap.
        JobType::ImageGenerate | JobType::ImageEdit => Err(classify_candle_image_gap(&job.payload)),

        // SenseNova-U1 VQA / interleave run on candle (sc-5501); eligible jobs early-return `Ok`.
        // This arm is reached only for an understanding job on a model with no candle path.
        JobType::ImageVqa | JobType::ImageInterleave => Err(UnsupportedReason::new(
            model,
            "image understanding / interleave on this model",
            "image VQA / interleaved generation runs on candle for the SenseNova-U1 model \
             (sensenova_u1_8b[_fast]); other models have no candle understanding path off-Mac.",
            Some("epic 3180"),
        )),

        JobType::VideoGenerate => Err(classify_candle_video_gap(&job.payload)),

        // Wan-VACE extend/bridge/replace run on candle (sc-5494); eligible jobs early-return `Ok`.
        // This arm is the gap: an engine with no candle keyframe/clip path.
        JobType::VideoExtend | JobType::VideoBridge => Err(UnsupportedReason::new(
            model,
            "extend / bridge on this engine",
            "extend_clip / video_bridge run on candle only on the Wan-VACE path (the \
             replace-capable Wan models); other engines have no candle keyframe/clip path off-Mac.",
            Some("epic 5481"),
        )),

        JobType::PersonReplace => Err(UnsupportedReason::new(
            model,
            "person replacement on this engine",
            "replace_person runs on candle via native Wan-VACE (the replace-capable Wan models); \
             this model has no candle video engine off-Mac.",
            Some("epic 5481"),
        )),

        // image_upscale eligible engines (Real-ESRGAN + SeedVR2) early-return `Ok`; this arm is the
        // dropped AuraSR engine (sc-3668 / sc-5499 — a defensive submit-time guard, the UI hides it).
        JobType::ImageUpscale => Err(UnsupportedReason::new(
            model,
            "image_upscale (AuraSR)",
            "the candle upscaler runs Real-ESRGAN (+ SeedVR2); the AuraSR engine is dropped as an \
             offered engine (sc-3668 / sc-5499).",
            Some("sc-5499"),
        )),

        // video_upscale SeedVR2 early-returns `Ok`; this arm is the defensive non-SeedVR2 guard.
        JobType::VideoUpscale => Err(UnsupportedReason::new(
            model,
            "video_upscale (non-SeedVR2 engine)",
            "video upscaling runs on the candle SeedVR2 engine (seedvr2); no other engine is \
             available off-Mac.",
            Some("epic 5482"),
        )),

        // JoyCaption early-returns `Ok`; this arm is a non-JoyCaption captioner.
        JobType::TrainingCaption => Err(UnsupportedReason::new(
            None,
            "dataset captioning",
            "this dataset captioning job is not in the candle JoyCaption flow.",
            Some("sc-5098"),
        )),

        // Not enforce-failed by this slice (biased to `Ok`). The MLX-agnostic in-process job types
        // (downloads, model import/convert, ffmpeg, prompt refine — sc-5525) run natively off-Mac.
        // The CV-aux / segment / tile-detail / training surfaces route by capability; leaving them
        // `Ok` lets unsupported work remain queued instead of being force-failed. An unrecognized
        // job type is never a known gap (forward-compat).
        JobType::Placeholder
        | JobType::ModelDownload
        | JobType::ModelImport
        | JobType::ModelConvert
        | JobType::LoraImport
        // SW-6058: ref_mod_import is a CPU utility download + validation job, like lora_import.
        | JobType::RefModImport
        | JobType::LoraDownload
        | JobType::FrameExtract
        | JobType::TimelineExport
        | JobType::PromptRefine
        | JobType::ImageAiAnalysis
        | JobType::DatasetParquetImport
        | JobType::ImageDetail
        | JobType::PersonDetect
        | JobType::PersonTrack
        | JobType::PoseDetect
        | JobType::KpsExtract
        | JobType::ImageSegment
        // sc-25682: Iris depth on the Candle lane routes by the `image_depth` capability.
        | JobType::ImageDepth
        // SW-F396: DLSS 5 routes by the `image_dlss5` capability of a worker whose setup check passed.
        | JobType::ImageDlss5
        | JobType::LoraTrain
        // epic 10159: control_training routes by capability (only a candle worker with the
        // krea_control trainer advertises it); candle-eligible ones already early-returned Ok via
        // `job_is_any_candle_eligible`, so reaching here means "no candle worker yet" — leave Ok
        // rather than enforce-fail, the same "parity landing later" treatment as lora_train.
        | JobType::ControlTraining
        // Dataset CLIP analysis routes by capability. Both native runtimes now register the paired
        // image/text CLIP providers; a build missing either half withholds the advertisement.
        | JobType::DatasetAnalysis
        | JobType::CatalogAnalysis
        // sc-6539: dataset_upscale parity on candle routes by capability, like dataset_analysis.
        | JobType::DatasetUpscale
        // sc-6538: dataset_face_analysis on the candle lane (candle-gen-face) routes by capability too.
        | JobType::DatasetFaceAnalysis
        // sc-2126: dataset_subject_mask on the candle lane (candle SAM3) routes by `image_segment` too.
        | JobType::DatasetSubjectMask
        // SW-7082/SW-7083: dataset_batch_describe on the candle lane (candle-llama Qwen3-VL, or
        // candle-gen-joycaption) routes by the capability of its model too.
        | JobType::DatasetBatchDescribe
        // sc-4415: face_likeness_compare on the candle lane (candle-gen-face) routes by capability too.
        | JobType::FaceLikenessCompare
        // SW-6056: ref_mod_create on the candle lane (candle H3 video VAE) routes by capability too.
        | JobType::RefModCreate
        | JobType::RefModBatchCreate
        // sc-13404: pure audio synthesis (Kokoro TTS) runs on the runtime's candle audio lane off-Mac
        // too (audio is candle-native on every platform); it routes by the `audio_generate` capability
        // advertisement rather than enforce-failing here.
        | JobType::AudioGenerate
        | JobType::VectorGenerate
        | JobType::Unknown(_) => Ok(()),
    }
}

/// Name the precise gap for a candle-ineligible image job (sc-5502) — the candle-worded,
/// candle-parity twin of [`classify_image_gap`].
///
/// **sc-20530.** This used to end in a single catch-all that listed five possible causes
/// ("the requested edit / reference / inpaint / LoRA / quant shape") and identified none. The
/// 2026-08-18 sweep rejected `chroma1_{base,flash,hd}`, `flux_dev` and `flux_schnell` with
/// "conditioned shape on a txt2img candle family" for payloads that were plain
/// `mode: "text_to_image"` with every carrier null and no LoRA or pose — the real cause was
/// `advanced.mlxQuantize` on families that advertise `supported_quants: &[]`. The refusal itself is
/// correct (candle refuses rather than silently running dense — sc-5099); only the wording was,
/// sending triage after a conditioning bug that did not exist.
///
/// **The invariant, and how it is kept.** The reported cause is the FIRST check that actually
/// refused, in `image_request_candle_eligible`'s own evaluation order. That is not maintained by
/// hand here: the order comes from [`candle_image_refusals`], which walks the same
/// `CANDLE_IMAGE_CHECKS` table the gate itself walks, so there is no second copy of the order to
/// drift. The `match` below is exhaustive over [`CandleImageRefusal`], so a new gate check cannot
/// land without wording — the classifier stops compiling until it has some. Remediation advice
/// ("re-submit without X") is only offered when X is the ONLY check that refused; when other checks
/// refuse too they are named, because "remove the quant tier and it routes" was measurably false
/// for a payload that also carried `advanced.phases`.
///
/// **Classification only:** nothing here decides routing, and every branch returns an
/// `UnsupportedReason` for a payload the gates had already refused.
pub(crate) fn classify_candle_image_gap(payload: &Map<String, Value>) -> UnsupportedReason {
    let Some(model) = payload.get("model").and_then(Value::as_str) else {
        return UnsupportedReason::new(None, "image generation", "no model specified.", None);
    };
    if let Some(reason) = retired_image_reason(model) {
        return reason;
    }
    let refusals = candle_image_refusals(model, payload);
    let Some(&cause) = refusals.first() else {
        // No check in the candle image gate refuses this payload, so nothing here can name a gap.
        // Unreachable from `candle_supported` (an accepted payload is `Ok`), but reachable from a
        // direct probe — and the honest answer is "this is not a conditioning gap".
        return UnsupportedReason::new(
            Some(model),
            "candle-routed family refused an unconditioned request",
            "this candle family is routed off-Mac and the request carries no reference / source / \
             mask / LoRA / pose / phase / quant conditioning the candle image gate refuses, so no \
             conditioning gap explains the refusal — some other shape check outside that gate \
             declined it. Treat this as a routing defect worth filing rather than a missing engine \
             feature.",
            Some("sc-20530"),
        );
    };
    // "…and it is ALSO refused by X + Y", or empty when `cause` is the only refusal. Every
    // remediation below is guarded on this being empty.
    let also: String = {
        let rest: Vec<&str> = refusals
            .iter()
            .skip(1)
            .map(|refusal| refusal.label())
            .collect();
        if rest.is_empty() {
            String::new()
        } else {
            format!(
                " This request is ALSO refused by {rest}, so removing only the cause named above \
                 will not route it.",
                rest = rest.join(" + ")
            )
        }
    };
    let mode = payload.get("mode").and_then(Value::as_str).unwrap_or("");
    const SCALAR_CARRIERS: [&str; 3] = ["sourceAssetId", "referenceAssetId", "maskAssetId"];
    let malformed: Vec<&str> = SCALAR_CARRIERS
        .into_iter()
        .filter(|key| has_malformed_optional_string(payload, key))
        .collect();
    let carriers: Vec<&str> = SCALAR_CARRIERS
        .into_iter()
        .filter(|key| has_nonempty_string(payload, key))
        .chain(
            has_nonempty_string_array(payload, "referenceAssetIds").then_some("referenceAssetIds"),
        )
        .collect();

    match cause {
        // sc-24109 REMOVED the `qwen_image_2_1` "macOS-only model" arm sc-24108 added here. It was
        // correct for exactly as long as the id had no candle lane of any shape; the native
        // Candle/CUDA port now serves it, so `candle_routed` is true and this classifier is never
        // reached for a plain 2.1 txt2img at all. A conditioned 2.1 request off-Mac is refused for
        // the reason it is really refused — the carrier — which the generic arms below already say.
        CandleImageRefusal::UnroutedFamily => UnsupportedReason::new(
            Some(model),
            "unsupported image model / shape",
            "this model (or its requested conditioning shape) has no candle/CUDA lane off-Mac \
             until its port lands.",
            Some("epic 3692"),
        ),
        // The SANA lane is the one place a MALFORMED carrier refuses on its own — everywhere else a
        // number/bool/object where an asset id belongs reads as "absent" to the gate, so if such a
        // payload is refused at all, something later in the table is what refused it and that is
        // what gets reported (sc-20525's message must not promise "fix the carrier and it routes"
        // for a request the carrier never blocked).
        CandleImageRefusal::SanaCarrier if !malformed.is_empty() => UnsupportedReason::new(
            Some(model),
            "malformed conditioning carrier",
            &format!(
                "the request carries {names} in a shape that is neither an asset id string nor \
                 null, so every candle lane fails it closed. This is a malformed payload, not a \
                 missing candle lane.{remediation}{also}",
                names = malformed.join(" / "),
                remediation = if also.is_empty() {
                    " The same request with a valid or absent carrier may well route."
                } else {
                    ""
                }
            ),
            Some("sc-20525"),
        ),
        CandleImageRefusal::SanaCarrier => UnsupportedReason::new(
            Some(model),
            "conditioning carrier the candle SANA lane cannot consume",
            &format!(
                "the candle SANA lane accepts a single img2img asset (a `referenceAssetId`, or \
                 `sourceAssetId` on base SANA in text-to-image mode). The lane cannot combine it \
                 with a second asset, a mask, plural references, controls, user LoRA, a pose or \
                 phase schedule, or a quant tier. This request carries {carried}.{also}",
                carried = if carriers.is_empty() {
                    "one of those carriers".to_owned()
                } else {
                    carriers.join(" + ")
                }
            ),
            Some("sc-18475"),
        ),
        // Gated on the SAME family predicate the gate uses: only the families that reserve these
        // modes for a specialized lane refuse them here. On every other candle family the mode is
        // NOT what refused, so blaming a missing conditioning image would be a fabricated cause.
        CandleImageRefusal::ReferenceOnlyMode if carriers.is_empty() => UnsupportedReason::new(
            Some(model),
            "conditioning mode with no conditioning image",
            &format!(
                "the request declares mode {mode:?}, which needs a source/reference image, but \
                 carries none — this family reserves that mode for its specialized candle lane, \
                 which has no request to serve. Re-submit with the asset the mode requires, or as \
                 plain text_to_image.{also}"
            ),
            Some("epic 5480"),
        ),
        CandleImageRefusal::ReferenceOnlyMode => UnsupportedReason::new(
            Some(model),
            "reference mode this candle family reserves for a specialized lane",
            &format!(
                "the request declares mode {mode:?} carrying {names}; this family's specialized \
                 candle lane owns that mode and did not accept this request's shape, and the \
                 generic text-to-image lane refuses the mode outright rather than silently \
                 dropping the conditioning.{also}",
                names = carriers.join(" + ")
            ),
            Some("epic 5480"),
        ),
        CandleImageRefusal::EditMode => UnsupportedReason::new(
            Some(model),
            "edit_image (img2img / inpaint / outpaint) with no candle edit lane on this family",
            &format!(
                "the request declares mode \"edit_image\"{carrying}; this candle family has no \
                 img2img / inpaint / outpaint lane off-Mac, so the whole edit family is refused \
                 here rather than reinterpreted as an unconditioned text-to-image.{also}",
                carrying = if carriers.is_empty() {
                    String::new()
                } else {
                    format!(" carrying {}", carriers.join(" + "))
                }
            ),
            Some("epic 5480"),
        ),
        CandleImageRefusal::ConditioningCarrier => UnsupportedReason::new(
            Some(model),
            "conditioning carrier with no candle lane on this family",
            &format!(
                "the request carries {names} (mode {mode:?}); this candle family has no lane \
                 that serves that conditioning shape off-Mac.{also}",
                names = carriers.join(" + "),
            ),
            Some("epic 5480"),
        ),
        CandleImageRefusal::UserLora => UnsupportedReason::new(
            Some(model),
            "user LoRA on a candle family with no adapter lane",
            &format!(
                "this candle family advertises no inference adapter slot off-Mac, so a user LoRA / \
                 LyCORIS cannot be folded onto it; the request is refused rather than rendered \
                 with the adapter silently dropped.{remediation}{also}",
                remediation = if also.is_empty() {
                    " The same prompt without adapters routes to candle."
                } else {
                    ""
                }
            ),
            Some("epic 5480"),
        ),
        CandleImageRefusal::Flux1PackedTier => UnsupportedReason::new(
            Some(model),
            "FLUX.1 Candle packed-tier selection is not admitted",
            &format!(
                "FLUX.1 packed-tier product admission remains staged pending terminal CUDA \
                 evidence. Its exact-artifact resolver has no bf16, q6, or malformed \
                 advanced.mlxQuantize fallback, so this request is refused instead of loading a \
                 different tier.{also}"
            ),
            Some("sc-20742"),
        ),
        CandleImageRefusal::QuantLoraCombination => UnsupportedReason::new(
            Some(model),
            "user adapter on an explicitly selected packed Candle tier",
            &format!(
                "this request combines an explicit packed tier (advanced.mlxQuantize) with a user \
                 LoRA / LyCORIS. Candle serves the family's published q4/q8 tiers and its dense \
                 adapter route separately, but packed-tier-plus-adapter support is not admitted, \
                 so the request is refused rather than silently dropping the adapter or changing \
                 the selected tier.{remediation}{also}",
                remediation = if also.is_empty() {
                    " Re-submit either the dense adapter request or the packed-tier request alone."
                } else {
                    ""
                }
            ),
            Some("sc-20741 / sc-20742"),
        ),
        // The sc-5968 case generalized: a candle family with no strict-pose lane asked for poses —
        // it would otherwise silently render an unconditioned image, so it is a hard gap off-Mac.
        // A family that DOES have a pose lane reaches here only when that specialized lane already
        // refused the request's shape, so it gets its own wording rather than the "no lane" claim.
        CandleImageRefusal::Poses if !model_has_candle_pose_lane(model) => {
            let supported = CANDLE_POSE_MODELS.join(" / ");
            UnsupportedReason::new(
                Some(model),
                "strict-pose ControlNet",
                &format!(
                    "this model has no candle strict-pose lane (candle serves strict pose for \
                     {supported}); the pose request would otherwise silently render an \
                     unconditioned image, so it is rejected off-Mac.{also}"
                ),
                Some("sc-5489"),
            )
        }
        CandleImageRefusal::Poses => UnsupportedReason::new(
            Some(model),
            "strict-pose request this family's candle pose lane did not accept",
            &format!(
                "this model HAS a candle strict-pose lane, but it did not accept this request's \
                 shape, and the generic text-to-image lane refuses any pose set rather than \
                 silently rendering an unconditioned image.{also}"
            ),
            Some("sc-5489"),
        ),
        CandleImageRefusal::Phases if model == "krea_2_raw" => UnsupportedReason::new(
            Some(model),
            "unsupported Krea 2 Raw multi-phase combination",
            &format!(
                "Candle runs Krea 2 Raw multi-phase text-to-image from pure noise with a non-empty \
                 phase list on BF16, Q4, or Q8. Multi-phase cannot be combined with image inputs, \
                 character or control conditioning, PiD, Hires.fix, or Low Resolution Start.{also}"
            ),
            Some("SW-7257"),
        ),
        CandleImageRefusal::Phases => UnsupportedReason::new(
            Some(model),
            "multi-phase schedule (advanced.phases) with no candle lane on this family",
            &format!(
                "the request carries a multi-phase schedule (advanced.phases — the web \
                 Multi-Phase editor); the candle text-to-image lane renders a single schedule, so \
                 it is refused rather than silently collapsing every phase but the \
                 first.{remediation}{also}",
                remediation = if also.is_empty() {
                    " This is NOT a conditioning gap: re-submit without advanced.phases and the \
                     same request routes to candle."
                } else {
                    ""
                }
            ),
            Some("epic 5480"),
        ),
        CandleImageRefusal::Flux3Surface => UnsupportedReason::new(
            Some(model),
            "FLUX 3 request outside supported text-to-image",
            &format!(
                "FLUX 3 Image Klein base and distilled checkpoints serve text_to_image on both \
                 native backends, including exact-identity compatible LoRA. References, boxes, \
                 controls and hires fix are not supported by this route. Select one installed \
                 package: bf16, q4 or q8 on both backends, or publisher fp8r / nvfp4 on Candle. \
                 Use an explicit adapter id for each LoRA and select the model's pinned checkpoint. \
                 Adapter base_model/base_revision must match that checkpoint.{also}"
            ),
            Some("sc-26239"),
        ),
        CandleImageRefusal::Fp8rTier => UnsupportedReason::new(
            Some(model),
            "fp8r quant tier request this model cannot load",
            &format!(
                "{reason}. Candle refuses rather than silently rendering at a precision the \
                 request did not name.{also}",
                reason = crate::jobs_store::routing::probe_image_precision_options(payload)
                    .ok()
                    .and_then(|options| {
                        crate::image_request::image_quant_tier_refusal_resolved(model, &options)
                    })
                    .unwrap_or_else(|| "advanced.quantTier \"fp8r\" is not loadable here".to_owned()),
            ),
            Some("sc-26241"),
        ),
        CandleImageRefusal::IrisSurface => UnsupportedReason::new(
            Some(model),
            "Iris-3B request outside plain text-to-image",
            &format!(
                "Iris-3B serves text-to-image only — no source/reference/mask, controls, poses, \
                 advanced.quantTier, an advanced.mlxQuantize other than its bf16 / q8 / q4 tiers \
                 (0 / 8 / 4 on both native backends) or hires fix \
                 (generation-task LoRA / LoKr adapters do apply). This request (mode {mode:?}) carries one of those, so it is \
                 refused rather than rendered with the carrier silently dropped.{remediation}{also}",
                remediation = if also.is_empty() {
                    " Re-submit as plain text_to_image without it and the same prompt routes."
                } else {
                    ""
                }
            ),
            Some("sc-25680"),
        ),
        CandleImageRefusal::Supra2Surface => UnsupportedReason::new(
            Some(model),
            "Supra2-IMG request outside plain text-to-image",
            &format!(
                "Supra2-IMG serves 256x256 text-to-image only — no source/reference/mask, controls, \
                 poses, user LoRA, quant tier (advanced.mlxQuantize / advanced.quantTier) or hires \
                 fix, on either backend. This request (mode {mode:?}) carries one of those, so it is \
                 refused rather than rendered with the carrier silently dropped.{remediation}{also}",
                remediation = if also.is_empty() {
                    " Re-submit as plain text_to_image without it and the same prompt routes."
                } else {
                    ""
                }
            ),
            Some("sc-24214"),
        ),
        CandleImageRefusal::MinimaxH3ImageSurface => UnsupportedReason::new(
            Some(model),
            "MiniMax-H3-Image request outside text-to-image and edit",
            &format!(
                "MiniMax-H3-Image serves text-to-image and edit from up to 16 ordered reference \
                 images (LoRAs and tiers included) — no control, pose, multi-phase schedule, hires \
                 fix, or image-to-image / character mode, on either backend. This request (mode \
                 {mode:?}) carries one of those, so it is refused rather than rendered with the \
                 carrier silently dropped.{remediation}{also}",
                remediation = if also.is_empty() {
                    " Re-submit as text_to_image or edit_image without it and the same prompt routes."
                } else {
                    ""
                }
            ),
            Some("SW-7100"),
        ),
        CandleImageRefusal::QuantTier => {
            let bits = candle_requested_quant_bits(payload).unwrap_or_default();
            if matches!(model, "chroma1_base" | "chroma1_flash" | "chroma1_hd")
                && candle_family_serves_quant(model)
            {
                return UnsupportedReason::new(
                    Some(model),
                    &format!("unsupported q{bits} packed Candle tier"),
                    &format!(
                        "the request asks for q{bits} (advanced.mlxQuantize = {bits}), but this \
                         model's hosted Candle snapshot publishes only q4 and q8 packed directories. \
                         Candle refuses rather than silently remapping the requested tier.{remediation}{also}",
                        remediation = if also.is_empty() {
                            " This is NOT a conditioning gap: re-submit with advanced.mlxQuantize \
                             set to 4 or 8 and the same request routes to Candle."
                        } else {
                            ""
                        }
                    ),
                    Some("sc-20741"),
                );
            }
            UnsupportedReason::new(
                Some(model),
                &format!("q{bits} quant tier request on a dense-only candle family"),
                &format!(
                    "the request asks for q{bits} (advanced.mlxQuantize = {bits}), but this candle \
                     family serves dense bf16/fp16 only — it ships no packed q4/q8 tier and does no \
                     load-time quantization off-Mac. Candle refuses rather than silently rendering \
                     dense at a tier you did not ask for (sc-5099).{remediation}{also}",
                    remediation = if also.is_empty() {
                        " This is NOT a conditioning gap: re-submit without advanced.mlxQuantize \
                         and the same request routes to candle."
                    } else {
                        ""
                    }
                ),
                Some("sc-5099"),
            )
        }
    }
}

/// Name the precise gap for a candle-ineligible `video_generate` job (sc-5502) — the candle-worded
/// twin of [`classify_video_gap`]: an unsupported video model or an advanced/conditioned mode with no
/// candle lane.
pub(crate) fn classify_candle_video_gap(payload: &Map<String, Value>) -> UnsupportedReason {
    let Some(model) = payload.get("model").and_then(Value::as_str) else {
        return UnsupportedReason::new(None, "video generation", "no model specified.", None);
    };
    if !CANDLE_VIDEO_ROUTED_MODELS.contains(&model) {
        return UnsupportedReason::new(
            Some(model),
            "unsupported video model",
            "this video model has no candle/CUDA engine off-Mac.",
            Some("epic 5095"),
        );
    }
    UnsupportedReason::new(
        Some(model),
        "advanced / conditioned video mode",
        "this video_generate mode is not candle-eligible on this model (candle serves base \
         text-to-video, LTX + Wan-14B user LoRAs, the 14B I2V + SVD image-to-video, and Wan-VACE \
         extend/bridge/replace); other conditioned modes and provider-incompatible LoRAs have no \
         candle path off-Mac.",
        Some("epic 5481"),
    )
}

/// Name the precise gap for an ineligible `image_generate` / `image_edit` job: an unsupported
/// model, or an unsupported feature on an otherwise-MLX family. Mirrors the per-family
/// `*_mlx_eligible` gates so the reason matches why routing refused it.
pub(crate) fn classify_image_gap(payload: &Map<String, Value>) -> UnsupportedReason {
    let Some(model) = payload.get("model").and_then(Value::as_str) else {
        return UnsupportedReason::new(None, "image generation", "no model specified.", None);
    };
    if let Some(reason) = retired_image_reason(model) {
        return reason;
    }
    if !MLX_ROUTED_MODELS.contains(&model) {
        // No whole-model legacy-only image family remains: every one was ported to MLX and moved
        // into `MLX_ROUTED_MODELS`, so anything reaching here is an unported model with no port
        // epic yet. Kolors (epic 3090 / sc-3875), InstantID (epic 3109 / sc-3345), PuLID-FLUX
        // (epic 3069 / sc-3344), z_image_edit (epic 3529 / sc-3923), Chroma (epic 3531 /
        // sc-3843), SenseNova-U1 (epic 3180 / sc-3900), and finally Lens / Lens-Turbo (epic 3164
        // / sc-5105 — the LAST one) all routed. Models with a partial surface (e.g. InstantID
        // pose-library, PuLID reference-less) are named per-feature below, not here. The old
        // `torch_only_image_model_epic` seam was retired once it became permanently `None`
        // (sc-8951); a future unsupported image model reintroduces per-model epic mapping here.
        // Keep in sync with `docs/mac-rust-gaps.md` §1.
        return UnsupportedReason::new(
            Some(model),
            "unsupported image model",
            "this model has no MLX engine and no port epic yet — file a porting epic and drop it on Mac (epic 3482 policy).",
            None,
        );
    }
    // Third-party LyCORIS (LoHa / non-peft LoKr) now applies on every MLX provider (epic 3641,
    // sc-3642/3643/3671), so it is no longer an image gap.
    match model {
        "qwen_image" => UnsupportedReason::new(
            Some(model),
            "reference / edit conditioning",
            "base Qwen-Image reference / edit_image conditioning is not available in the native flow on Mac unless it is the strict-pose ControlNet tier.",
            Some("epic 3401"),
        ),
        // sc-24110 narrows the sc-24108 arm. It said "text-to-image only", which was true for
        // exactly as long as the provider declared an empty conditioning set; the engine now
        // declares Reference AND MultiReference on both backends, so the editor's working image,
        // the single-reference flows, the plural set AND a mask image (an ORDINARY ordered
        // reference on this model) all route normally. Only the carriers 2.1 genuinely has no shape
        // for land here.
        //
        // The message names the WORKAROUND rather than just the refusal, because for this family
        // there is a real one and it is not obvious: 2.1 has no mask tensor at all, so a local edit
        // is an annotation drawn into the reference itself (which the Image Editor's paint tools
        // already produce), or a separate mask attached as another ordered reference the prompt
        // names. Sending the user to a different model would be the wrong advice.
        //
        // An over-cap or empty conditioning set never reaches here: the API refuses it at enqueue
        // with a message that names the cap.
        "qwen_image_2_1" | "qwen_image_2_1_turbo" => UnsupportedReason::new(
            Some(model),
            "pose / strict-control conditioning",
            "Qwen Image 2.1 takes up to 10 ordered reference images, but no pose or ControlNet input — it has no strict-control tier. To constrain an edit, draw the marking into the reference image itself, or attach a mask as another reference and name it in the prompt (\"use the second image as a mask\").",
            Some("epic 24107"),
        ),
        "flux_schnell" | "flux_dev" => UnsupportedReason::new(
            Some(model),
            "reference (XLabs IP-Adapter)",
            "FLUX.1 reference is the XLabs IP-Adapter (not img2img-init); it is not available in the native flow on Mac until the MLX port lands. (FLUX.1 edit_image has no path on any platform — a future Kontext capability, not an eradication gap; see sc-3535.)",
            Some("epic 3621"),
        ),
        "qwen_image_edit"
        | "qwen_image_edit_2509"
        | "qwen_image_edit_2511"
        | "qwen_image_edit_2511_lightning" => UnsupportedReason::new(
            Some(model),
            "edit without a reference/source image",
            "the Qwen-Image-Edit model needs edit_image+sourceAssetId or character_image+referenceAssetId to route to MLX.",
            None,
        ),
        model if SENSENOVA_MODEL_IDS.contains(&model) => {
            let has_poses = matches!(
                crate::resolved_options::RouteOptionFacts::from_payload_syntax(payload).poses,
                crate::resolved_options::RouteField::Valid(count) if count > 0
            );
            if has_poses {
                UnsupportedReason::new(
                    Some(model),
                    "strict pose (ControlNet)",
                    "SenseNova-U1 has no ControlNet/skeleton conditioning — the strict-pose tier is not an MLX path; it is not available in the native flow on Mac (dropped on Mac).",
                    Some("epic 3180"),
                )
            } else {
                UnsupportedReason::new(
                    Some(model),
                    "edit/character without a reference",
                    "SenseNova-U1 edit needs edit_image+sourceAssetId, and Character Studio needs character_image+referenceAssetId, to route to MLX.",
                    None,
                )
            }
        }
        // InstantID (sc-3345 identity + angle set; sc-3381 pose mode + face-restore): the full
        // surface runs on MLX for `character_image` + `referenceAssetId`. Only a non-character /
        // reference-less job has no InstantID path. Mirrors `instantid_mlx_eligible`.
        "instantid_realvisxl" => UnsupportedReason::new(
            Some(model),
            "InstantID without a character reference",
            "InstantID runs on MLX for character_image with a referenceAssetId (single identity, the 11-view angle set, pose-library mode, and face-restore); a non-character / reference-less job has no InstantID path.",
            None,
        ),
        // PuLID-FLUX (sc-3344): runs on MLX only for character_image with a referenceAssetId (the
        // face it injects). A non-character / reference-less job has no PuLID path. Mirrors
        // `pulid_flux_mlx_eligible`.
        "pulid_flux_dev" => UnsupportedReason::new(
            Some(model),
            "PuLID-FLUX without a character reference",
            "PuLID-FLUX runs on MLX for character_image with a referenceAssetId (the reference face drives the identity injection); a non-character / reference-less job has no PuLID-FLUX path.",
            None,
        ),
        // SW-7100 / SW-7101: MiniMax-H3-Image renders text-to-image and the ordered-reference edit.
        // Mirrors `minimax_h3_image_mlx_eligible`.
        "minimax_h3_image" => UnsupportedReason::new(
            Some(model),
            "MiniMax-H3-Image request outside text-to-image and edit",
            "MiniMax-H3-Image renders text-to-image and edits from up to 16 ordered reference images (with LoRAs), but takes no control, pose, multi-phase schedule or hires fix, and no image-to-image or character mode.",
            Some("SW-7101"),
        ),
        // Kolors (epic 3090) runs its full surface on MLX now — T2I (sc-3875), img2img (sc-4765),
        // the IP-Adapter-Plus reference (sc-4767) and the strict-pose tier (sc-4766 / engine sc-5012)
        // — so a kolors job is never gap-classified; any residual falls to the defensive arm below.
        // flux2 / sdxl / realvisxl only fall out via LyCORIS (handled above) — defensive.
        _ => UnsupportedReason::new(
            Some(model),
            "unsupported configuration",
            "this model/feature combination is not in the MLX flow.",
            None,
        ),
    }
}

/// Name the precise gap for an ineligible `video_generate` job: an unsupported model (incl. SVD) or
/// an advanced mode. Mirrors `video_job_is_mlx_eligible`. (Third-party LyCORIS and LoKr-on-Wan now
/// apply on the MLX Wan/LTX paths — epic 3641 sc-3671 — so neither is a video gap anymore.)
pub(crate) fn classify_video_gap(payload: &Map<String, Value>) -> UnsupportedReason {
    let Some(model) = payload.get("model").and_then(Value::as_str) else {
        return UnsupportedReason::new(None, "video generation", "no model specified.", None);
    };
    if !VIDEO_MLX_ROUTED_MODELS.contains(&model) {
        return UnsupportedReason::new(
            Some(model),
            "unsupported video model",
            "this video model has no MLX engine; it is not available in the native flow on Mac.",
            Some("epic 3040"),
        );
    }
    let mode = payload
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("image_to_video");
    if !video_mode_is_mlx_eligible(model, mode) {
        return UnsupportedReason::new(
            Some(model),
            "advanced video mode",
            "this video_generate mode is not MLX-eligible on this model (first_last_frame / \
             extend_clip / video_bridge / replace_person route to MLX only on the capable engines — \
             LTX + Wan TI2V-5B for the keyframe/clip modes, Wan-VACE for replace_person).",
            Some("epic 3040"),
        );
    }
    UnsupportedReason::new(
        Some(model),
        "unsupported video configuration",
        "this video configuration is not in the MLX flow.",
        None,
    )
}

/// Name the precise gap for an ineligible `lora_train` job. Mirrors `training_job_is_mlx_eligible`:
/// a kernel with no native mlx-gen Rust trainer, or LoKr-on-Wan.
pub(crate) fn classify_training_gap(payload: &Map<String, Value>) -> UnsupportedReason {
    let kernel = payload
        .get("plan")
        .and_then(Value::as_object)
        .and_then(|plan| plan.get("target"))
        .and_then(Value::as_object)
        .and_then(|target| target.get("kernel"))
        .and_then(Value::as_str);
    match kernel {
        // `kolors_lora` (sc-4568/sc-4732) and `lens_lora` (sc-5148/sc-5180) are no longer gaps —
        // both have native mlx-gen Rust trainers and route to the mlx worker, so they never reach
        // this classifier.
        Some("wan_lora") | Some("wan_moe_lora") => UnsupportedReason::new(
            None,
            "LoKr-on-Wan training",
            "Wan LoKr training is not available in the native flow on Mac (no Kronecker merge in the mlx Wan path).",
            Some("epic 3039"),
        ),
        _ => UnsupportedReason::new(
            None,
            "LoRA/LoKr training",
            "this training kernel has no native mlx-gen trainer.",
            Some("epic 3039"),
        ),
    }
}

/// The `mlx.converter` discriminators the native, in-process mlx-gen converters handle — the single
/// source of truth the convert-gap gate derives its allow-list from, mirroring the
/// `resolve_convert_plan` match arms in `sceneworks-worker` (each id here is a real arm there).
///
/// A `model_convert` job copies its `converter` payload verbatim from a model's `mlx.converter`
/// manifest field (`create_model_convert_job` in `apps/rust-api`), so every reachable converter — a
/// builtin model's OR a user model's — is either named here or is genuinely unsupported. Deriving the
/// gate from this const (rather than a second, hand-maintained copy of the list inside the gate) is
/// what fixes sc-10573: `ltx_video` was a live, shipped converter (the LTX-2.3 "10 Eros"
/// install-convert) yet the gate's old hardcoded list omitted it, so `mac_rust_supported`
/// mis-classified a valid LTX conversion as an mlx gap — a spurious `mlx_unsupported` warn event
/// today, and a wrongful terminal failure once enforce mode ships (sc-3492).
///
/// Two drift guards (see their tests) keep this list honest so it can't go stale again:
/// - `sceneworks-core` (`every_builtin_manifest_converter_is_in_the_convert_gap_allowlist`): every
///   `mlx.converter` in the embedded `builtin.models.jsonc` is listed here.
/// - `sceneworks-worker` (`native_converters_match_resolve_convert_plan_arms`): every id here is a
///   real `resolve_convert_plan` arm (not its "Unknown MLX converter." fallback), and a bogus id is
///   rejected — so the list can neither omit a live arm nor over-claim a nonexistent one.
pub const NATIVE_CONVERTERS: &[&str] = &[
    "flux2_klein_diffusers",
    "ltx_video",
    "flux2_dev_quant",
    "sd3_5_large_quant",
    "sd3_5_large_turbo_quant",
    "sd3_5_medium_quant",
    "anima_quant",
    // sc-24213: Supra2-IMG `.pt` checkpoint -> native bundle through inference's backend-neutral
    // `gen_core_checkpoint::supra2::convert_pinned_checkpoint`.
    "supra2_img",
];

/// The subset of [`NATIVE_CONVERTERS`] that has a REAL implementation **off macOS** — i.e. a candle
/// (`backend-candle`) twin of the MLX converter, not the `Err("… requires macOS")` stub every other
/// converter compiles to on Windows/Linux (`sceneworks-worker`'s `convert_*` cfg arms).
///
/// Today that is two:
/// - `flux2_klein_diffusers`, whose candle twin (`runtime_cuda::providers::flux2::convert_and_assemble`,
///   sc-7459) performs the same single-file → diffusers key remap as the macOS converter so
///   `flux2_klein_9b_true_v2` installs + converts off-Mac;
/// - `supra2_img` (sc-24214), which needs no twin at all: its converter is inference's
///   backend-neutral `gen_core_checkpoint::supra2::convert_pinned_checkpoint` (no MLX or Candle code), compiled
///   on every platform, and `candle-gen-supra2` loads the very bundle it writes. Off-Mac Supra2 has
///   no raw-source fallback (the upstream `.pt` pickle is not loadable), so the converted bundle is
///   required here exactly as on macOS.
///
/// This const exists because "does this model require a CONVERTED artifact here?" is a
/// **per-platform** question, and answering it with [`NATIVE_CONVERTERS`] alone is wrong in a way
/// that silently breaks a shipped model (sc-20529). Anima is the counter-example: `anima_base` /
/// `anima_aesthetic` / `anima_turbo` all declare `mlx.requiresConversion` AND ship windows/linux
/// downloads, but their `anima_quant` converter is macOS-only — off-Mac they legitimately load the
/// raw `circlestone-labs/Anima` `split_files/` tree with NO converted dir and NO injected
/// `modelPath` (see `sceneworks-worker`'s `resolve_weights_dir`). Treating them as
/// "needs conversion" off-Mac would flip three installed models to missing and refuse renders that
/// work today.
///
/// Drift guards (see their tests): the contents are pinned by
/// `candle_native_converters_registry_contents_are_pinned`, and every id here must also be in
/// [`NATIVE_CONVERTERS`] (`candle_native_converters_are_a_subset_of_native_converters`).
pub const CANDLE_NATIVE_CONVERTERS: &[&str] = &["flux2_klein_diffusers", "supra2_img"];

/// Whether a model declaring `mlx.converter = converter` loads from a **converted artifact** on the
/// platform this build targets, so an absent conversion is a hard, actionable install gap rather
/// than a fall-through to the raw source snapshot.
///
/// macOS: every native converter produces the artifact the loader reads. Off macOS: only the
/// converters in [`CANDLE_NATIVE_CONVERTERS`] do — everything else has no off-Mac convert lane, and
/// its model either loads from a raw repo directly (Anima) or is macOS-only anyway (LTX).
pub fn convert_artifact_required_here(converter: &str) -> bool {
    if cfg!(target_os = "macos") {
        NATIVE_CONVERTERS.contains(&converter)
    } else {
        CANDLE_NATIVE_CONVERTERS.contains(&converter)
    }
}

#[cfg(test)]
#[test]
fn converter_policy_covers_shipped_products_and_preserves_platform_fallbacks() {
    for spec in crate::registry::builtin_model_specs() {
        if let Some(converter) = spec
            .product
            .fields
            .get("mlx")
            .and_then(|mlx| mlx.get("converter"))
            .and_then(Value::as_str)
        {
            assert!(
                NATIVE_CONVERTERS.contains(&converter),
                "{} declares unknown converter {converter}",
                spec.product.id
            );
        }
    }
    for converter in CANDLE_NATIVE_CONVERTERS {
        assert!(NATIVE_CONVERTERS.contains(converter));
    }
    assert!(!convert_artifact_required_here("not_a_converter"));
    assert!(convert_artifact_required_here("supra2_img"));
    assert_eq!(
        convert_artifact_required_here("anima_quant"),
        cfg!(target_os = "macos")
    );
    assert!(convert_artifact_required_here("flux2_klein_diffusers"));
}

/// `model_convert` is supported for the in-process Rust converters enumerated in
/// [`NATIVE_CONVERTERS`] (FLUX.2-klein `flux2_klein_diffusers` sc-3136; LTX-2.3 `ltx_video` sc-3240;
/// FLUX.2-dev `flux2_dev_quant` sc-5921; the SD3.5 `sd3_5_*_quant` variants sc-7871; Anima
/// `anima_quant` sc-10517). The allow-list is derived from that const so it can never drift from the
/// worker's real converter set again (sc-10573). The default/absent converter is the retired Python
/// mlx-video path (sc-3491 / sc-3224) — still a gap.
pub(crate) fn classify_convert_gap(payload: &Map<String, Value>) -> Result<(), UnsupportedReason> {
    let converter = payload
        .get("converter")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if NATIVE_CONVERTERS.contains(&converter) {
        return Ok(());
    }
    Err(UnsupportedReason::new(
        payload.get("model").and_then(Value::as_str),
        "Wan/LTX model conversion (mlx_video)",
        "installing a non-turnkey Wan/LTX checkpoint converts via the native mlx_video path.",
        Some("sc-3491 / sc-3224"),
    ))
}
