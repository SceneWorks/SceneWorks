//! The SceneWorks MCP tool surface (epic 10231, sc-10233 catalog + sc-10234
//! generate_image + sc-10235 video submit/poll).
//!
//! `SceneWorksMcp` is the rmcp server/service struct: a `#[tool_router]` impl
//! holds one method per MCP tool, and `#[tool_handler]` wires that router into
//! the `ServerHandler` the streamable-HTTP transport serves. Every tool is a
//! thin wrapper over an existing `/api/v1/*` route via [`ApiClient`] — later
//! stories add methods to the `#[tool_router]` block, nothing else.
//!
//! The catalog endpoints return large manifest-derived objects (multi-KB per
//! model: downloads, footprints, platform notes …). Tools re-shape them into
//! compact JSON an LLM can actually use — ids/names plus the values a job
//! request needs — via the pure `compact_*` mappers below (unit-tested).
//!
//! `generate_image` (sc-10234) is the first BLOCKING job tool: it submits a
//! real `POST /api/v1/image/jobs`, polls `GET /api/v1/jobs/:id` to a terminal
//! status (relaying JobSnapshot progress as MCP progress notifications), then
//! fetches the produced media through the project files route and returns it
//! inline as base64 image content.
//!
//! Video generation runs minutes and outlives a single blocking call, so
//! sc-10235 adds a NON-blocking submit/poll trio instead: `submit_video_job`
//! (`POST /api/v1/video/jobs` → job id + initial snapshot), `get_job_status`
//! (a generic `GET /api/v1/jobs/:id` view usable for image jobs too), and
//! `get_job_result` (ticketed download links via `POST /api/v1/files/ticket`
//! — media bytes are never inlined for these).

use std::time::Duration;

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use rmcp::{
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{
        CallToolResult, ContentBlock, Extensions, ProgressNotificationParam, ProgressToken,
        Resource, ServerCapabilities, ServerConfig,
    },
    schemars,
    service::{RequestContext, RoleServer},
    tool, tool_handler, tool_router, ErrorData, Peer, ServerHandler,
};
use sceneworks_core::video_request::{classify_reference_set_with_ref_mods, ReferenceSetVerdict};
use serde_json::{json, Map, Value};

use crate::api_client::{ApiClient, ApiClientError};

/// How long a continuous `GET /api/v1/jobs/:id` outage is tolerated. Counting
/// failures made tolerance accidentally depend on the configured poll cadence:
/// a faster poller abandoned the same server outage much sooner.
const MAX_POLL_OUTAGE: Duration = Duration::from_secs(15);

fn poll_outage_exceeded(outage_started: tokio::time::Instant, now: tokio::time::Instant) -> bool {
    now.duration_since(outage_started) >= MAX_POLL_OUTAGE
}

/// F-041 (sc-11236) — inline-payload caps for `generate_image`. The tool
/// base64-inlines every produced image into the JSON-RPC tool result. base64
/// inflates the bytes by ~33% and the encoded response is held twice in memory,
/// so a large batch (`count` up to 8, caller-chosen dimensions up to 2048²) can
/// balloon to tens of MB — enough to exceed an MCP client's message-size limit or
/// blow the model's context window. When a single image exceeds
/// [`MAX_INLINE_IMAGE_BYTES`] OR the running total exceeds
/// [`MAX_INLINE_TOTAL_BYTES`], `generate_image` returns the exact same
/// ticketed-download-link shape as `get_job_result` (resource links + a JSON
/// summary, no inline bytes) instead of inlining. Thresholds are on the RAW
/// (pre-base64) byte count and picked conservatively: a typical 1–2 image job of a
/// few-MP PNG still inlines; only genuinely heavy batches spill to links.
const MAX_INLINE_IMAGE_BYTES: usize = 4 * 1024 * 1024;
const MAX_INLINE_TOTAL_BYTES: usize = 10 * 1024 * 1024;

/// MCP image egress is privacy-first by default (sc-16202). Unlike a person choosing Save As, an
/// MCP recipient is commonly model-provider infrastructure, so silently forwarding authored
/// prompts, model settings, LoRA repositories, and pose/face coordinates is the riskier default.
/// Agents that deliberately need recipe inspection can opt in per result with `includeWorkflow`.
const DEFAULT_INCLUDE_WORKFLOW: bool = false;

fn workflow_policy(include_workflow: bool) -> &'static str {
    if include_workflow {
        "preserve-if-present"
    } else {
        "strip-requested"
    }
}

/// How the blocking job tools (generate_image) wait for a terminal JobSnapshot:
/// poll `GET /api/v1/jobs/:id` every `poll_interval` until terminal, and give up
/// with a clear tool error after `timeout` so a stuck job can never hang the MCP
/// call forever. Tests shrink both; production uses the defaults.
#[derive(Debug, Clone)]
pub struct JobWaitConfig {
    pub poll_interval: Duration,
    pub timeout: Duration,
}

impl Default for JobWaitConfig {
    fn default() -> Self {
        Self {
            poll_interval: Duration::from_secs(1),
            // Generous: a cold first run legitimately spends minutes in
            // `downloading`/`loading_model` before it ever renders.
            timeout: Duration::from_secs(30 * 60),
        }
    }
}

impl JobWaitConfig {
    /// Build a config from deployment-supplied values (sc-10277), enforcing the
    /// invariants the poll loop relies on: a zero/absent poll interval would spin
    /// the CPU (or, as a `sleep(0)`, hammer the API), and a timeout below the
    /// interval would fire before the first poll. A zero interval falls back to
    /// the default cadence; the timeout is raised to at least one interval.
    pub fn clamped(poll_interval: Duration, timeout: Duration) -> Self {
        let poll_interval = if poll_interval.is_zero() {
            Self::default().poll_interval
        } else {
            poll_interval
        };
        Self {
            poll_interval,
            timeout: timeout.max(poll_interval),
        }
    }
}

/// A domain failure remains an MCP tool result; transport failures remain JSON-RPC errors.
enum JobWaitOutcome {
    Completed(Value),
    Stopped(CallToolResult),
}

#[derive(Clone)]
pub struct SceneWorksMcp {
    api: ApiClient,
    job_wait: JobWaitConfig,
    allowed_hosts: Vec<String>,
    tool_router: ToolRouter<Self>,
}

impl SceneWorksMcp {
    /// Await one submitted job using the existing cancellation, outage and deadline policy.
    async fn wait_for_job(
        &self,
        job_id: &str,
        ctx: &RequestContext<RoleServer>,
        reporter: &mut ProgressReporter,
    ) -> Result<JobWaitOutcome, ErrorData> {
        let started = tokio::time::Instant::now();
        let mut poll_outage_started: Option<tokio::time::Instant> = None;
        let job = loop {
            // Cooperative cancellation (sc-10276): rmcp cancels `ctx.ct` when the
            // client sends `notifications/cancelled` (it does NOT abort the tool
            // future, so a drop-guard would never fire). Catch it at the top of the
            // wait and ask the job to stop, freeing the worker/GPU instead of
            // letting a canceled render run to completion.
            tokio::select! {
                biased;
                () = ctx.ct.cancelled() => {
                    // Best-effort: the job may already be terminal, in which case the
                    // cancel route is a harmless no-op.
                    let _ = self
                        .api
                        .post_json(&format!("/api/v1/jobs/{job_id}/cancel"), &json!({}))
                        .await;
                    return tool_error(format!(
                        "Image job {job_id} was canceled: the client canceled the \
                         request, so the job was asked to stop."
                    )).map(JobWaitOutcome::Stopped);
                }
                () = tokio::time::sleep(self.job_wait.poll_interval) => {}
            }
            // Tolerate transient poll failures (sc-10279): the render keeps running
            // server-side, so a single blip must not abort the whole tool call.
            let job = match self
                .api
                .get_json(&format!("/api/v1/jobs/{job_id}"), &[])
                .await
            {
                Ok(job) => {
                    poll_outage_started = None;
                    job
                }
                Err(error) => {
                    let now = tokio::time::Instant::now();
                    let outage_started = *poll_outage_started.get_or_insert(now);
                    if poll_outage_exceeded(outage_started, now) {
                        return Err(api_error(error));
                    }
                    if started.elapsed() >= self.job_wait.timeout {
                        return tool_error(format!(
                            "Image job {job_id} status polling kept failing (last error: \
                             {error}) and the {}s deadline elapsed. The job may still be \
                             running; it was not canceled.",
                            self.job_wait.timeout.as_secs()
                        ))
                        .map(JobWaitOutcome::Stopped);
                    }
                    continue;
                }
            };
            reporter.report(&job).await;
            let status = job.get("status").and_then(Value::as_str).unwrap_or("");
            match status {
                "completed" => break job,
                "failed" => {
                    let detail = job_error_detail(&job);
                    return tool_error(format!("Image job {job_id} failed: {detail}"))
                        .map(JobWaitOutcome::Stopped);
                }
                "canceled" => {
                    return tool_error(format!(
                        "Image job {job_id} was canceled before it finished."
                    ))
                    .map(JobWaitOutcome::Stopped);
                }
                "interrupted" => {
                    return tool_error(format!(
                        "Image job {job_id} was interrupted (worker restarted mid-run); \
                         call generate_image again to retry."
                    ))
                    .map(JobWaitOutcome::Stopped);
                }
                _ => {}
            }
            if started.elapsed() >= self.job_wait.timeout {
                return tool_error(format!(
                    "Image job {job_id} did not reach a terminal state within {}s \
                     (last status: {status}). The job may still be running; it was \
                     not canceled.",
                    self.job_wait.timeout.as_secs()
                ))
                .map(JobWaitOutcome::Stopped);
            }
        };

        Ok(JobWaitOutcome::Completed(job))
    }

    pub fn new(api: ApiClient) -> Self {
        Self {
            api,
            job_wait: JobWaitConfig::default(),
            allowed_hosts: crate::loopback_allowed_hosts(),
            tool_router: Self::tool_router(),
        }
    }

    /// Override the blocking-job polling cadence/deadline (tests).
    pub fn with_job_wait(mut self, job_wait: JobWaitConfig) -> Self {
        self.job_wait = job_wait;
        self
    }

    pub fn with_allowed_hosts(mut self, allowed_hosts: Vec<String>) -> Self {
        self.allowed_hosts = allowed_hosts;
        self
    }
}

/// One RefMod selection on a video or image submission (SW-6056, SW-6059, SW-7367).
#[derive(Debug, Clone, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModSelectionArg {
    #[schemars(description = "RefMod id from list_ref_mods.")]
    pub id: String,
    #[schemars(description = "0..1, default 1.0; 0 removes this RefMod's contribution.")]
    pub strength: Option<f64>,
    /// SW-6059: the engine's per-RefMod options object, passed to the API unchanged (it is typed
    /// and validated there by the engine's own `RefModEntryOptions`).
    #[schemars(
        description = "Optional per-RefMod composition: {\"copies\": 1..10 (each copy repeats the RefMod's full token count), \"axis\": {\"axis\": axis id from refModComposition.axes, \"side\": \"a\" (selected by a negative axis value) or \"b\" (positive)}, \"frameCurve\": reference-frame curve over a video RefMod's latent frames — {\"type\":\"envelope\",\"direction\": constant|concept_at_start|concept_at_middle|concept_at_end|concept_at_ends, \"shape\": linear|ease|sigmoid|tanh|quadratic|cubic|exponential|stair|elastic|bump|dip, \"value\": 0..1} or {\"type\":\"controlPoints\",\"points\":[[x,y],...]} or {\"type\":\"perFrame\",\"values\":[one per latent frame]}}. Omit for one copy, no axis and a flat curve."
    )]
    pub options: Option<Map<String, Value>>,
    /// SW-6059: pin the exact RefMod file (from a saved request's record).
    #[schemars(
        description = "Optional SHA-256 of the RefMod file to render (artifactSha256 from list_ref_mods or a previous job). The job is refused if the RefMod's file no longer matches; omit to use its current file (the API records the pin on the job)."
    )]
    pub artifact_sha256: Option<String>,
    /// SW-7369: accepted so a previous job's `refModIds` can be sent back unchanged.
    #[schemars(
        description = "Optional label from a previous job's record, used only to name a RefMod that is no longer in the catalog. The API records the current name on the job."
    )]
    pub name: Option<String>,
    /// SW-7369: accepted for the same reason.
    #[schemars(
        description = "Recorded by the API on a previous job. Ignored on submission: the API records the current value."
    )]
    pub latent_sha256: Option<String>,
}

impl RefModSelectionArg {
    /// The shared typed selection this argument names (an omitted strength is the API's default).
    fn selection(&self) -> sceneworks_core::refmod::RefModSelection {
        sceneworks_core::refmod::RefModSelection {
            id: self.id.clone(),
            strength: self
                .strength
                .unwrap_or(sceneworks_core::refmod::DEFAULT_REF_MOD_STRENGTH),
            options: self.options.clone(),
            artifact_sha256: self.artifact_sha256.clone(),
            name: self.name.clone(),
            latent_sha256: self.latent_sha256.clone(),
        }
    }
}

/// SW-6056: `refModIds` as the video and image submissions send it: `{id, strength}` objects, an
/// omitted strength stays omitted (the API's 1.0). SW-6059: the per-RefMod `options` and an
/// `artifactSha256` pin ride along unchanged.
fn ref_mod_ids_json(selections: &[RefModSelectionArg]) -> Value {
    Value::Array(
        selections
            .iter()
            .map(|selection| {
                let mut entry = json!({ "id": selection.id });
                if let Some(strength) = selection.strength {
                    entry["strength"] = json!(strength);
                }
                if let Some(options) = &selection.options {
                    entry["options"] = Value::Object(options.clone());
                }
                if let Some(sha) = &selection.artifact_sha256 {
                    entry["artifactSha256"] = json!(sha);
                }
                if let Some(name) = &selection.name {
                    entry["name"] = json!(name);
                }
                if let Some(sha) = &selection.latent_sha256 {
                    entry["latentSha256"] = json!(sha);
                }
                entry
            })
            .collect(),
    )
}

/// `create_ref_mod` / `preview_ref_mod` arguments (SW-6056, SW-6057): the API's creation request.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateRefModArgs {
    #[schemars(description = "Project id (from list_projects) that owns the sources.")]
    pub project_id: String,
    #[schemars(
        description = "Ordered sources (1 to 256); order is the RefMod's latent frame order. Each is {\"kind\":\"asset\",\"assetId\"} (a still, video or GIF from the project library), {\"kind\":\"dataset\",\"datasetId\",\"itemIds\"?} (the items of a training dataset, in dataset order: every one, or only those in itemIds) or {\"kind\":\"folder\",\"path\"} (a project folder under assets/ or training/datasets/, expanded like upstream's folder loader: images by name, then videos, up to load.maxItems)."
    )]
    pub inputs: Vec<Value>,
    #[schemars(
        description = "Optional subject mask: {\"kind\":\"broadcast\",\"assetId\"} (one image for every source) or {\"kind\":\"perSource\",\"assetIds\":[...]} (one image per readable source, in order) or {\"kind\":\"datasetSubjectMasks\"} (each dataset item uses its subject mask from the dataset editor; a source without one is extracted unmasked and the preview lists it in maskWarnings; refused if no source has a mask). White keeps, black suppresses toward a blurred copy; backgroundRetention sets how much is kept outside."
    )]
    pub mask: Option<Value>,
    #[schemars(
        description = "Optional load caps: {maxItems (folder, 1-256, default 32), maxFrames (per video/GIF, 2-4800, default 240), maxEdge (video/GIF/folder files, 256-4096 step 64, default 1024), gifFrames: \"first\" (default, a GIF is a still) | \"all\" (a GIF is a video)}."
    )]
    pub load: Option<Value>,
    #[schemars(description = "RefMod name (required to create; optional to preview).")]
    pub name: Option<String>,
    #[schemars(
        description = "Library the created RefMod is saved to: \"global\" (default, every project) or \"project\" (this project only)."
    )]
    pub scope: Option<String>,
    #[schemars(
        description = "The extraction recipe; every omitted field takes the identity preset (mode encode, conceptType identity, shortEdge 1024, maxTokens 8192). Fields: description, conceptType (an id from ref_mod_options concepts), tags, mode (encode|training; training with refineSteps 0 = pooled, >0 = refined), shortEdge (256-2048 step 64), canvas ({\"kind\":\"firstSource\"}|{\"kind\":\"fixed\",\"width\",\"height\"}, encode only), crop (center|stretch), poolH/poolW (2-64 even), latentFrames (1-16), frameSnap (causal4k1|none|clip17k5), refineSteps (0-2000), refineLr (0-1], multiplier (1-10), maxTokens (0 = off, up to 65536), dedupThreshold (0-1), backgroundRetention (0-1). Unknown fields are refused; ref_mod_options lists every bound, and list_ref_mod_presets gives complete recipes."
    )]
    pub recipe: Option<Value>,
}

/// One dataset of a RefMod batch (SW-6061).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModBatchItemArg {
    #[schemars(
        description = "Training dataset id (from the project's training datasets); each dataset makes one RefMod."
    )]
    pub dataset_id: String,
    #[schemars(
        description = "Ids of the dataset items to use, in dataset order; every item when omitted."
    )]
    pub item_ids: Option<Vec<String>>,
    #[schemars(description = "RefMod name for this dataset; the dataset's name when omitted.")]
    pub name: Option<String>,
}

/// `create_ref_mod_batch` / `preview_ref_mod_batch` arguments (SW-6061): the API's batch request.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateRefModBatchArgs {
    #[schemars(description = "Project id (from list_projects) that owns the datasets.")]
    pub project_id: String,
    #[schemars(
        description = "Datasets to turn into RefMods (1 to 64, each at most once): [{datasetId, itemIds?, name?}]."
    )]
    pub items: Vec<RefModBatchItemArg>,
    #[schemars(
        description = "Optional subject mask shared by every item: {\"kind\":\"datasetSubjectMasks\"} (each dataset item's own subject mask) or {\"kind\":\"broadcast\",\"assetId\"}. perSource is refused (each dataset has its own sources)."
    )]
    pub mask: Option<Value>,
    #[schemars(description = "Optional load caps shared by every item (as create_ref_mod).")]
    pub load: Option<Value>,
    #[schemars(
        description = "The extraction recipe every item shares (as create_ref_mod; its name is ignored — each item is named by its own name or its dataset's)."
    )]
    pub recipe: Option<Value>,
    #[schemars(
        description = "Library the created RefMods are saved to: \"global\" (default) or \"project\"."
    )]
    pub scope: Option<String>,
}

/// One RefMod file to import or relink (SW-6058): a local path on the SceneWorks host, inline base64
/// content, explicit files of a Hugging Face repo, or a URL. The API's
/// `POST /api/v1/ref-mods/import` source shape.
#[derive(Debug, Clone, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModImportSourceArg {
    #[schemars(
        description = "Absolute path on the SceneWorks host to a RefMod .safetensors file or a folder of them, inside <data>/refmods or a configured external model root (e.g. ComfyUI/models/refmods). A legacy <stem>.json sidecar beside a file is read automatically."
    )]
    pub path: Option<String>,
    #[schemars(description = "File name for contentBase64, e.g. adele_refmod.safetensors.")]
    pub file_name: Option<String>,
    #[schemars(description = "The .safetensors file, base64-encoded (at most 32 MiB decoded).")]
    pub content_base64: Option<String>,
    #[schemars(
        description = "Optional legacy sidecar (<stem>.json holding refmod_meta), base64-encoded; used only when the file's header carries no refmod_meta."
    )]
    pub sidecar_base64: Option<String>,
    #[schemars(
        description = "Hugging Face repo (owner/name) to download RefMods from; requires files. Downloaded by a ref_mod_import job."
    )]
    pub repo: Option<String>,
    #[schemars(description = "Repo branch, tag or commit (default main).")]
    pub revision: Option<String>,
    #[schemars(
        description = "The repo's .safetensors RefMod files to import, listed explicitly (whole-repo downloads are refused; RefLoRA bundles in the same repo are ~150 MB and not RefMods). <stem>.json sidecars are fetched automatically."
    )]
    pub files: Option<Vec<String>>,
    #[schemars(
        description = "Public https URL of one RefMod .safetensors file (private/loopback hosts are refused). Downloaded by a ref_mod_import job."
    )]
    pub source_url: Option<String>,
    #[schemars(
        description = "Catalog name for a single file (default: the file's refmod_meta name). A name already in the library becomes \"name (2)\"."
    )]
    pub name: Option<String>,
}

/// `import_ref_mods` arguments (SW-6058).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ImportRefModsArgs {
    #[schemars(description = "RefMod files to import (1 to 64 files in all).")]
    pub sources: Vec<RefModImportSourceArg>,
    #[schemars(
        description = "Library to import into: \"global\" (default) or \"project\" (requires projectId)."
    )]
    pub scope: Option<String>,
    #[schemars(description = "Project id for a project-scoped import.")]
    pub project_id: Option<String>,
    #[schemars(
        description = "Acknowledge the licence of a gated repo or URL (required only for those, as for LoRA imports)."
    )]
    pub license_acknowledged: Option<bool>,
}

/// `list_ref_mods` arguments (SW-6058).
#[derive(Debug, Default, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ListRefModsArgs {
    #[schemars(
        description = "Project id whose RefMod library is searched together with the global one (omit for a global RefMod)."
    )]
    pub project_id: Option<String>,
}

/// One saved RefMod by id (SW-6058).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModIdArgs {
    #[schemars(description = "RefMod id from list_ref_mods.")]
    pub ref_mod_id: String,
    #[schemars(
        description = "Project id whose RefMod library is searched together with the global one (omit for a global RefMod)."
    )]
    pub project_id: Option<String>,
}

/// `export_ref_mod` arguments (SW-6058).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExportRefModArgs {
    #[schemars(description = "RefMod id from list_ref_mods.")]
    pub ref_mod_id: String,
    #[schemars(
        description = "Project id whose RefMod library is searched together with the global one (omit for a global RefMod)."
    )]
    pub project_id: Option<String>,
    #[schemars(
        description = "Drop SceneWorks provenance (source hashes, recipe, import records) from the exported header. Default false: kept under the namespaced \"sceneworks\" key upstream's loader ignores."
    )]
    pub strip_provenance: Option<bool>,
    #[schemars(
        description = "\"safetensors\" (default): the upstream-loadable <name>.safetensors. \"sidecar\": the legacy <name>.json holding the same refmod_meta."
    )]
    pub format: Option<String>,
}

/// `rename_ref_mod` arguments (SW-6058).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RenameRefModArgs {
    #[schemars(description = "RefMod id from list_ref_mods.")]
    pub ref_mod_id: String,
    #[schemars(
        description = "Project id whose RefMod library is searched together with the global one (omit for a global RefMod)."
    )]
    pub project_id: Option<String>,
    #[schemars(description = "New name (unique in its library, at most 120 characters).")]
    pub name: String,
}

/// `relink_ref_mod` arguments (SW-6058).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RelinkRefModArgs {
    #[schemars(description = "RefMod id whose file is missing or stale (installState).")]
    pub ref_mod_id: String,
    #[schemars(
        description = "Project id whose RefMod library is searched together with the global one (omit for a global RefMod)."
    )]
    pub project_id: Option<String>,
    #[schemars(
        description = "The RefMod's file (path or contentBase64): its exact saved file, or any file carrying the same latent (e.g. the original community file). Without name."
    )]
    pub source: RefModImportSourceArg,
}

/// Optional filters for `list_loras`, forwarded verbatim to the
/// `GET /api/v1/loras` query params (`LorasQuery` in the API is camelCase).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ListLorasArgs {
    #[schemars(
        description = "Only return LoRAs compatible with this model family (e.g. \"sdxl\", \"z-image\", \"flux\")."
    )]
    pub model_family: Option<String>,
    #[schemars(
        description = "Also include LoRAs trained/imported in this project (by project id)."
    )]
    pub project_id: Option<String>,
}

/// Keep the published tool schema while checking raw registered fields before typed decoding.
#[derive(Debug, serde::Deserialize)]
#[serde(transparent)]
pub struct GenerateImageInput(Map<String, Value>);
impl schemars::JsonSchema for GenerateImageInput {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        GenerateImageArgs::schema_name()
    }
    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        GenerateImageArgs::json_schema(generator)
    }
}
impl GenerateImageInput {
    fn decode(self) -> Result<GenerateImageArgs, ErrorData> {
        let mut canonical = self.0.clone();
        // Optional tool arguments decode JSON null as None, and image_job_body omits them.
        // Apply that transport rule before validating the projected HTTP request.
        for key in [
            "optionsSchemaVersion",
            "appearance",
            "mossImageAdvanced",
            "mode",
            "negativePrompt",
            "model",
            "count",
            "seed",
            "width",
            "height",
            "stylePreset",
            "loras",
            "characterId",
            "sourceAssetId",
            "referenceAssetId",
            "referenceAssetIds",
            "maskAssetId",
            "refModIds",
            "refModComposition",
            "includeWorkflow",
            "advanced",
            "steps",
            "guidanceScale",
            "sampler",
            "schedulerShift",
            "cfgInterval",
            "captionOverflow",
            "prompts",
            "mossImage",
            "mossImageEdit",
        ] {
            if canonical.get(key).is_some_and(Value::is_null) {
                canonical.remove(key);
            }
        }
        if canonical
            .get("mode")
            .and_then(Value::as_str)
            .is_some_and(|mode| matches!(mode.trim(), "" | "generate"))
        {
            canonical.insert("mode".into(), json!("text_to_image"));
        }
        // Project the tool's flat controls onto its HTTP carrier before the shared gate.
        // This is transport mapping only: the portable owner decides shape and compatibility.
        // mossImageAdvanced is also an HTTP top-level carrier. Keep its authored value there
        // until shared shape validation has checked it; the typed mapper folds it afterward.
        let explicit: Map<String, Value> = [
            "mossImage",
            "mossImageEdit",
            "steps",
            "guidanceScale",
            "sampler",
            "schedulerShift",
            "cfgInterval",
            "captionOverflow",
        ]
        .into_iter()
        .filter_map(|key| {
            canonical
                .remove(key)
                .filter(|value| !value.is_null())
                .map(|value| (key.to_owned(), value))
        })
        .collect();
        // The explicit MOSS tool argument remains top-level for shape validation. Its nested
        // counterpart yields to it here just as it does in the final body.
        let moss_explicit = canonical.contains_key("mossImageAdvanced");
        match canonical.get_mut("advanced") {
            Some(Value::Object(advanced)) => {
                if moss_explicit {
                    advanced.remove("mossImageAdvanced");
                }
                advanced.extend(explicit);
            }
            None if !explicit.is_empty() => {
                canonical.insert("advanced".into(), Value::Object(explicit));
            }
            // Leave an invalid authored carrier intact for the shared shape validator.
            _ => {}
        }
        sceneworks_core::request_validation::validate_shape("image", &canonical).map_err(
            |error| {
                ErrorData::invalid_params(
                    error.detail.clone(),
                    Some(serde_json::to_value(error).expect("typed refusal")),
                )
            },
        )?;
        serde_json::from_value(Value::Object(self.0))
            .map_err(|error| ErrorData::invalid_params(error.to_string(), None))
    }
}

/// Arguments for `generate_image`, mapped 1:1 onto the API's `ImageJobRequest`
/// (`apps/rust-api/src/dto.rs`). Only the provided fields are sent, so the API's
/// serde defaults stay authoritative — except `count`, which defaults to 1 here
/// (the API's default of 4 is a web-UI batch size; 4 inline base64 images is a
/// lot of tokens to return unasked).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct GenerateImageArgs {
    pub options_schema_version: Option<u64>,
    #[schemars(
        schema_with = "appearance_schema",
        description = "Camera, film, multiple looks and lighting recipe IDs from list_appearance. The API resolves model-specific prompt directives and MOSS negatives; incompatible selections are refused."
    )]
    pub appearance: Option<Value>,

    #[schemars(description = "Project to generate into (from list_projects).")]
    pub project_id: String,
    #[schemars(
        description = "The image prompt (1-4000 characters); omit/empty only when edit positive embedding artifacts replace both prompt carriers."
    )]
    #[serde(default)]
    pub prompt: String,
    #[schemars(
        schema_with = "moss_image_advanced_schema",
        description = "MOSS edit-only native advanced inputs. Use exact project tensor assetId+sha256 from list_tensor_assets: FP32 positive/negative [B,S,4096], optional binary U8 masks[B,S], per-prompt negativePrompts, exact FP32 initial noise[B×count,128,H/16,W/16], output images or latents. These replace text inputs as documented; supplied noise yields seed:null. Latents return real downloadable FP32 NPY artifacts, never PNGs. No input-latents, strength, dtype or quantization option."
    )]
    pub moss_image_advanced: Option<Value>,
    #[schemars(
        description = "\"generate\" (default, text-to-image) or \"edit_image\" (image-to-image; needs sourceAssetId or referenceAssetIds)."
    )]
    pub mode: Option<String>,
    #[schemars(description = "Things to avoid in the image.")]
    pub negative_prompt: Option<String>,
    #[schemars(description = "Model id from list_models. Omit for the server default.")]
    pub model: Option<String>,
    #[schemars(description = "How many images to generate (1-8, default 1).")]
    pub count: Option<u32>,
    #[schemars(description = "Seed for reproducible output. Omit for random per-image seeds.")]
    pub seed: Option<i64>,
    #[schemars(description = "Output width in pixels (MOSS edit default 512; otherwise 1024).")]
    pub width: Option<u32>,
    #[schemars(description = "Output height in pixels (MOSS edit default 512; otherwise 1024).")]
    pub height: Option<u32>,
    #[schemars(description = "Style preset name (default \"cinematic\").")]
    pub style_preset: Option<String>,
    #[schemars(
        description = "LoRA adapters to apply: [{\"id\": <from list_loras>, \"weight\": 0.0-2.0}]."
    )]
    pub loras: Option<Vec<Value>>,
    #[schemars(description = "Character to condition on (character id).")]
    pub character_id: Option<String>,
    #[schemars(description = "Edit base image asset id (edit_image mode).")]
    pub source_asset_id: Option<String>,
    #[schemars(
        description = "Reference image asset id for IP-Adapter style/identity conditioning."
    )]
    pub reference_asset_id: Option<String>,
    #[schemars(
        description = "Multi-image reference set for a multi-reference edit (each id jointly conditions the edit)."
    )]
    pub reference_asset_ids: Option<Vec<String>>,
    #[schemars(
        description = "Inpaint mask asset id (white = edit region; inpaint-capable models only)."
    )]
    pub mask_asset_id: Option<String>,
    /// SW-7367. Saved RefMods, the same shape as `submit_video_job`'s. Only a model declaring
    /// `limits.maxRefMods` (MiniMax-H3-Image) accepts them.
    #[schemars(
        description = "Saved RefMods to condition a MiniMax-H3-Image (minimax_h3_image) render on: [{id, strength?, options?, artifactSha256?}] with ids from list_ref_mods and strength 0..1 (default 1; 0 removes that RefMod's contribution and its slots). Works alone in generate mode, or beside referenceAssetIds and loras. Each contributing RefMod takes one reference slot per latent frame (latent.t in list_ref_mods), times options.copies, after the native reference images; together they may use at most the model's maxReferenceAssets (16). Every other image model rejects a non-empty list."
    )]
    pub ref_mod_ids: Option<Vec<RefModSelectionArg>>,
    #[schemars(
        description = "Optional RefMod composition for MiniMax-H3-Image, as submit_video_job's refModComposition (retention, axes, scrambleSeed, stepCurve). The stepCurve also re-mixes the native reference images of the same request. compose_ref_mods previews the slots, tokens and per-step mixes. Every other image model rejects it."
    )]
    pub ref_mod_composition: Option<Map<String, Value>>,
    #[schemars(
        description = "Include SceneWorks workflow metadata in returned images. Default false: MCP outputs often travel to model-provider infrastructure, so workflow metadata is stripped unless explicitly requested."
    )]
    pub include_workflow: Option<bool>,
    #[schemars(
        description = "Model-specific advanced options, forwarded to the image API. Explicit non-null top-level convenience controls override the same keys here. For models reporting a nag capability in list_models, use nag {negativePrompt, phi, tau, alpha} with that model's CFG-off guidance scale. The NAG negative prompt is separate from the ordinary CFG negativePrompt."
    )]
    pub advanced: Option<Map<String, Value>>,
    // sc-25681: the per-model sampling controls, carried in `advanced` — the only keys the API
    // and worker read them from. Each is validated at enqueue against the model's catalog row (a
    // control the model does not declare is refused by name, never dropped), so the descriptions
    // say where to find what a model offers rather than restating a menu.
    #[schemars(description = "Denoise steps. Omit for the model's own default.")]
    pub steps: Option<u32>,
    #[schemars(
        description = "Classifier-free guidance scale. Omit for the model's default. The CFG-off value depends on the model. Krea 2 and Z-Image Turbo use 0. For models supporting NAG, see nag.cfgOffGuidance in list_models."
    )]
    pub guidance_scale: Option<f64>,
    #[schemars(
        description = "Sampler / solver name from the model's samplers menu (list_models). Iris-3B: \"dpmpp_2m\" (DPM-Solver++ order 2, default) or \"euler\" (order 1). Omit for the model default."
    )]
    pub sampler: Option<String>,
    #[schemars(
        description = "Schedule (timestep) shift, > 0, for a model with a shift axis (Iris-3B's default is its checkpoint's 4.0). Omit for the model default."
    )]
    pub scheduler_shift: Option<f64>,
    #[schemars(
        description = "Guidance interval [start, end] with 0 <= start < end <= 1 (model time: 1 = noise, 0 = clean): classifier-free guidance runs only inside it. Only for a model that offers one (Iris-3B); refused at guidance 1.0."
    )]
    pub cfg_interval: Option<[f64; 2]>,
    #[schemars(
        description = "What to do with a prompt longer than the text encoder's caption budget: \"warn\" (truncate and report a caption_truncated warning on the job and image), \"error\" (refuse the render) or \"silent\" (truncate quietly). Only for a model that offers it (Iris-3B); omit for the checkpoint's own policy."
    )]
    pub caption_overflow: Option<String>,
    #[schemars(
        description = "A native prompt batch: 2+ prompts rendered together in ONE pass, prompts × count <= the model's imageControls.maxPromptBatchImages (Iris-3B: 8). `prompt` must equal prompts[0]. Output order depends on the model: Iris-3B is round-robin, image k renders prompts[k % len]; MOSS-Image is prompt-major, image k renders prompts[k / count] using integer division. Both use seed + k. Only for a model declaring maxPromptBatchImages; omit otherwise."
    )]
    pub prompts: Option<Vec<String>>,
    #[schemars(
        description = "MOSS-Image controls, passed as advanced.mossImage. Canonical keys: acceleration (off default, turbo8_bf16, turbo8_fp32, turbo4_bf16, turbo4_fp32, unmerged_bf16, full_fp32; SFT only), max_sequence_length (1–4096), uncond_skip_layers (null author default [22], [] disables), training_shift, slg {layers,scale,start,stop}. For 8 steps use turbo8_bf16 (less memory) or turbo8_fp32 (full precision): Euler, CFG 1, default 8 steps. unmerged_bf16 and full_fp32 are the original 8-step DMD sampler, for images up to about 2 megapixels; larger ones can repeat subjects. DMD steps select prefix 1–8 (default 8). turbo4_bf16 (less memory, faster) and turbo4_fp32 (full precision) are the same 4-step distillation: release Euler, CFG 1, default 4 steps (4–8 for larger images). Omit guidance/negative/sampler/scheduler/shift/SLG when accelerated. Ordinary/DMD controls are text-to-image only; edit_image also accepts max_sequence_length with acceleration off and no SLG/skip layers. Tag and JSON prompts are preserved."
    )]
    #[schemars(schema_with = "moss_image_options_schema")]
    pub moss_image: Option<Value>,
    #[schemars(
        description = "Native MOSS Base/SFT edit controls, mapped to advanced.mossImageEdit: reference_max_edge (16–4096, default 512, Lanczos resize without crop) and use_kv_cache (default true). Requires edit_image and ordered referenceAssetIds. Edit defaults: 512×512, 30 steps, CFG 4, schedulerShift 5. DMD, SLG, skip layers, masks and generic LoRAs are unsupported; max_sequence_length remains available through mossImage."
    )]
    #[schemars(schema_with = "moss_image_edit_options_schema")]
    pub moss_image_edit: Option<Value>,
}

fn moss_image_edit_options_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    sceneworks_core::moss_image::edit_options_schema()
        .try_into()
        .expect("MOSS edit options schema object")
}

fn appearance_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    sceneworks_core::appearance::selection_schema()
        .try_into()
        .expect("appearance schema")
}

fn moss_image_advanced_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    sceneworks_core::moss_image_advanced::schema()
        .try_into()
        .expect("MOSS advanced schema")
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TensorAssetsArgs {
    pub project_id: String,
}

fn moss_image_options_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    sceneworks_core::moss_image::options_schema()
        .try_into()
        .expect("MOSS options schema object")
}

/// Arguments for `submit_video_job`, mapped onto the API's `VideoJobRequest`
/// (`apps/rust-api/src/dto.rs`). The tool exposes task-level modes and maps them to the API's wire
/// modes in [`video_job_body`]; only provided fields are sent so the API's serde defaults
/// (duration 6s, 25fps, 768x512, ltx_2_3 …) stay authoritative.
///
/// sc-19576 completed the mapping: every mode `VIDEO_JOB_MODES` admits is now reachable from here,
/// pinned by [`VIDEO_TOOL_MODES`] and the round-trip tests, so the count cannot drift back.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SubmitVideoJobArgs {
    pub options_schema_version: Option<u64>,
    #[schemars(description = "Project to generate into (from list_projects).")]
    pub project_id: String,
    #[schemars(description = "The video prompt (1-4000 characters).")]
    pub prompt: String,
    #[schemars(
        description = "\"generate\" (default: text-to-video, or image-to-video when sourceAssetId is set, or first/last-frame when lastFrameAssetId is also set), \"reference\" (render from reference media; needs at least one referenceAssetIds or sourceClipAssetIds entry, with optional referenceAudioAssetIds — on MiniMax-H3 References (minimax_h3_ref) the references are optional and sourceAssetId/lastFrameAssetId keyframes may ride along), \"extend\" (continue a clip; needs sourceClipAssetId — on MiniMax-H3 its last motionAnchorFrames frames and soundtrack guide the continuation), \"bridge\" (fill between two clips; needs sourceClipAssetId + bridgeRightClipAssetId), \"person_replace\" (swap a tracked person; needs sourceClipAssetId + personTrackId + characterId), \"video_to_video\" (edit a clip; needs sourceClipAssetId), \"reference_video_to_video\" (edit a clip guided by reference images; needs sourceClipAssetId + referenceAssetIds), \"multi_video_to_video\" (blend several clips; needs 2+ sourceClipAssetIds), \"ads2v\" (edit a clip using a reference video + reference images; needs sourceClipAssetId + referenceClipAssetId + referenceAssetIds), or \"animate_character\" (animate a character with a driving video; needs sourceClipAssetId + referenceAssetIds or sourceAssetId)."
    )]
    pub mode: Option<String>,
    #[schemars(description = "Things to avoid in the video.")]
    pub negative_prompt: Option<String>,
    #[schemars(
        description = "Video model id from list_models (type \"video\"). Omit for the server default."
    )]
    pub model: Option<String>,
    #[schemars(description = "Clip length in seconds (1-30, default 6).")]
    pub duration: Option<f64>,
    #[schemars(description = "Frames per second (1-60, default 25).")]
    pub fps: Option<u32>,
    #[schemars(description = "Output width in pixels (256-1920, default 768).")]
    pub width: Option<u32>,
    #[schemars(description = "Output height in pixels (256-1920, default 512).")]
    pub height: Option<u32>,
    #[schemars(description = "Quality preset (\"draft\", \"balanced\" (default) or \"high\").")]
    pub quality: Option<String>,
    #[schemars(description = "Seed for reproducible output. Omit for a random seed.")]
    pub seed: Option<i64>,
    /// sc-17161. Denoise step count, carried in `advanced.steps` — the ONLY key the API reads it
    /// from (`sceneworks_core::video_request::requested_steps`). Without it this tool could only
    /// ever submit the model's `defaults.steps`, which for MiniMax-H3 is 50 and measured in HOURS
    /// at the default canvas; the cheap draft an agent would reach for was unreachable.
    /// Per-model floors are real (`limits.hardMinSteps`), so `list_models` reports them.
    #[schemars(
        description = "Denoise steps. Omit for the model's own default. Fewer steps render proportionally faster; a model may declare a minimum (minSteps from list_models) below which the request is refused rather than raised. If a step-distill adapter is attached (see loras), omitting this runs that adapter's own trained step count; setting it overrides that count."
    )]
    pub steps: Option<u32>,
    /// sc-18727. The turbo variant selector IS this field — a step-distill adapter is selected the
    /// same way any other LoRA is, which is what keeps the MCP surface, the Video Studio control and
    /// the generic picker on one payload key and one server-side resolver. The description says so
    /// explicitly because the effect is not guessable from an id: attaching
    /// `minimax_h3_turbo_4step_768p` changes the schedule, not just the weights.
    #[schemars(
        description = "LoRA adapters to apply: [{\"id\": <from list_loras>, \"weight\": 0.0-2.0}]. An adapter whose list_loras entry carries role=\"accelerator\" and a sampling block is a step-distill accelerator: attaching it also switches the render to that adapter's trained schedule (its sampling.steps and sampling.schedulerShift), which is how a MiniMax-H3 job renders in 4-8 steps instead of 50. Attach at most one accelerator per job — two asking for different schedules are refused."
    )]
    pub loras: Option<Vec<Value>>,
    /// SW-7523. Classifier-free guidance, carried in `advanced.guidanceScale`. NAG needs the
    /// model's CFG-off value here when the mode's default guidance is on.
    #[schemars(
        description = "Classifier-free guidance scale (advanced.guidanceScale). Omit for the model's default. NAG requires CFG off: send the mode's nagModes.<mode>.cfgOffGuidance from list_models when its defaultGuidance differs."
    )]
    pub guidance_scale: Option<f64>,
    /// SW-7523. Normalized Attention Guidance, carried verbatim in `advanced.nag` (the same wire
    /// object the image tool takes); validated at enqueue against the model's declared per-mode
    /// capability.
    #[schemars(
        description = "Normalized Attention Guidance {negativePrompt, phi, tau, alpha} (advanced.nag) for a video model whose list_models entry lists the requested mode under nagModes (for an entry with nagVariants, under nagVariants.variants[nagVariants.default].nagModes: this tool sets no checkpoint-variant option, so its jobs always run the default variant); other modes and models refuse it. Runs with CFG off (see guidanceScale); the NAG negative prompt is separate from negativePrompt, which must be empty while NAG is active. phi 0 or alpha 0 turns NAG off."
    )]
    pub nag: Option<Value>,
    #[schemars(
        description = "Character to condition on (character id; required for person_replace)."
    )]
    pub character_id: Option<String>,
    #[schemars(description = "Starting image asset id (generate mode: makes it image-to-video).")]
    pub source_asset_id: Option<String>,
    #[schemars(
        description = "Ending image asset id (generate mode: with sourceAssetId, makes it a first/last-frame generation)."
    )]
    pub last_frame_asset_id: Option<String>,
    #[schemars(
        description = "Source video clip asset id (extend: the clip to continue; bridge: the LEFT clip; person_replace: the clip to edit)."
    )]
    pub source_clip_asset_id: Option<String>,
    #[schemars(description = "RIGHT video clip asset id for bridge mode.")]
    pub bridge_right_clip_asset_id: Option<String>,
    /// sc-19576. The `ads2v` reference-VIDEO slot — a second source video, distinct from
    /// `sourceClipAssetId` (the clip being edited) and from `sourceClipAssetIds` (the reference
    /// clips of `reference` mode). Without this field `ads2v` was unreachable at the FIELD level,
    /// not merely the mode level: `validate_video_job` hard-requires `referenceClipAssetId` for it,
    /// so no combination of the existing arguments could have produced a valid payload.
    #[schemars(
        description = "Reference video clip asset id for \"ads2v\" mode — the video whose look/motion guides the edit, distinct from sourceClipAssetId (the clip being edited)."
    )]
    pub reference_clip_asset_id: Option<String>,
    /// sc-17161. `reference` mode's subject images. The API's `reference_to_video` arm takes them
    /// as a LIST (Bernini encodes each as a subject reference; MiniMax-H3 Ref2VA labels them
    /// `<Picture 1>`, `<Picture 2>` … IN THE ORDER GIVEN, so the order is part of the request).
    #[schemars(
        description = "Reference image asset ids for \"reference\" mode (subjects, characters, wardrobe, locations). Order is meaningful for models that label references in the prompt."
    )]
    pub reference_asset_ids: Option<Vec<String>>,
    /// sc-17161. Reference video clips for `reference` mode. Distinct from `sourceClipAssetId`,
    /// which is the single clip extend/bridge/person_replace edit.
    #[schemars(
        description = "Reference video clip asset ids for \"reference\" mode, on a model whose reference modes take motion clips as well as images. Models that do not take reference clips reject a non-empty list."
    )]
    pub source_clip_asset_ids: Option<Vec<String>>,
    /// sc-17160. Only models that DECLARE `limits.maxReferenceAudioAssets` accept these; every
    /// other video model refuses a non-empty list at enqueue, which is why the description says
    /// so rather than letting the caller discover it from a 400.
    #[schemars(
        description = "Audio clip asset ids to condition the render on (up to 3), for a model whose reference modes take audio as well as images. Every other video model rejects a non-empty list."
    )]
    pub reference_audio_asset_ids: Option<Vec<String>>,
    /// SW-6056. Saved MiniMax-H3 RefMods (stored reference latents). Only a model declaring
    /// `limits.maxRefMods` accepts them, including imported MiniMax-H3 fine-tunes.
    #[schemars(
        description = "Saved RefMods to condition a MiniMax-H3 render on: [{id, strength}] with ids from list_ref_mods and strength 0..1 (default 1; 0 removes that RefMod's contribution). MiniMax-H3 (minimax_h3: generate and extend), MiniMax-H3 References (minimax_h3_ref: reference and extend), and imported FL2VA, Ref2VA and hybrid fine-tunes (their declared modes) accept them. Use the selected model ID, including the import's own ID. On reference-capable checkpoints a contributing RefMod counts as a visual reference, including when paired with audio."
    )]
    pub ref_mod_ids: Option<Vec<RefModSelectionArg>>,
    /// SW-6059. The request-level RefMod composition, passed to the API unchanged (typed and
    /// resolved there by the engine).
    #[schemars(
        description = "Optional MiniMax-H3 RefMod composition: {\"retention\": 0..1 master strength multiplied into every RefMod (or fully_preserved=1, partially_preserved=0.7, attribute_transfer=0.4, weak_reference=0.15), \"axes\": [{\"id\", \"value\": -1..1}] signed A/B axes the RefMods' options.axis refer to (negative selects side a, positive side b, the magnitude scales strength, 0 selects neither), \"scrambleSeed\": 0..2147483647 deterministically shuffles the expanded RefMods and keeps a seeded subset (-1 or omit = off), \"stepCurve\": {\"direction\", \"shape\", \"value\"} re-mixes every condition latent per denoising step}. MiniMax-H3 video models accept it in their supported modes, including imported fine-tunes."
    )]
    pub ref_mod_composition: Option<Map<String, Value>>,
    /// SW-6060. MiniMax-H3 continuation guide length, carried in `advanced.motionAnchorFrames`.
    #[schemars(
        description = "MiniMax-H3 extend: how many of the source clip's last frames (and their audio) guide the continuation — 1, or 5, 22, 39, 56, … (17k + 5). Default 22."
    )]
    pub motion_anchor_frames: Option<u32>,
    /// SW-6060. Whether the continuation's guided overlap is trimmed from the output.
    #[schemars(
        description = "MiniMax-H3 extend: drop the guided overlap (video and audio) from the output so it follows the source clip without a repeat. Default true."
    )]
    pub trim_overlap: Option<bool>,
    #[schemars(description = "Person track id to replace (person_replace mode).")]
    pub person_track_id: Option<String>,
    #[schemars(description = "person_replace scope: \"face_only\" (default) or \"full_body\".")]
    pub replacement_mode: Option<String>,
}

/// Arguments for `estimate_depth` (Iris-3B monocular depth, sc-25682): the typed
/// `POST /api/v1/image/depth/jobs` request.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct EstimateDepthArgs {
    pub options_schema_version: Option<u64>,
    #[schemars(description = "Project id (from list_projects).")]
    pub project_id: String,
    #[schemars(description = "The image asset to estimate depth from. It is not modified.")]
    pub source_asset_id: String,
    #[schemars(
        description = "\"capped\" (default) downscales the model input so its long side is at most maxSide; \"native\" runs at the source resolution (much more memory on a large photo; refused if it does not fit)."
    )]
    pub resolution_mode: Option<String>,
    #[schemars(description = "Max side in pixels for \"capped\" (64-8192, default 1024).")]
    pub max_side: Option<u32>,
    #[schemars(
        description = "A trained Iris depth model to run instead of the release \"Iris 3B Depth\": the id of a list_models entry whose trainedCheckpoint.task is \"depth\". Omit for the release model."
    )]
    pub iris_model: Option<String>,
}

/// Arguments for `restore_image` (Iris-3B restoration, sc-25683): an `image_upscale` job on the
/// `iris` engine, through the generic `POST /api/v1/jobs` route the Image Editor and Library use.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct RestoreImageArgs {
    pub options_schema_version: Option<u64>,
    #[schemars(description = "Project id (from list_projects).")]
    pub project_id: String,
    #[schemars(
        description = "The image asset to restore. It is not modified; the result is a new linked asset."
    )]
    pub source_asset_id: String,
    #[schemars(
        description = "Output scale, any positive factor (default 4; 1 = restore without enlarging). The output is floor(input x scale) per side of the PROCESSED input (see inputSizing)."
    )]
    pub scale: Option<f64>,
    #[schemars(
        description = "\"budgeted\" (default) first downscales a large source into the model's trained input budget (short side 512, long side 1024) — the result is then `scale`x of that budgeted input, NOT of the original; \"original\" processes the source at its own size (slower, more memory; refused rather than budgeted when it does not fit)."
    )]
    pub input_sizing: Option<String>,
    #[schemars(description = "Colour correction against the input (default true).")]
    pub color_fix: Option<bool>,
    #[schemars(
        description = "A trained Iris restoration model to run instead of the release \"Iris 3B Restoration\": the id of a list_models entry whose trainedCheckpoint.task is \"restoration\". Omit for the release model."
    )]
    pub iris_model: Option<String>,
}

/// The `POST /api/v1/jobs` body for [`RestoreImageArgs`]. Only provided controls are sent, so the
/// API's own defaults (4x, budgeted, colour fix on) stay authoritative.
pub(crate) fn restore_job_body(args: &RestoreImageArgs) -> Result<Value, String> {
    let mut payload = Map::new();
    if let Some(version) = args.options_schema_version {
        payload.insert("optionsSchemaVersion".to_owned(), json!(version));
    }
    payload.insert("projectId".to_owned(), json!(args.project_id));
    payload.insert("sourceAssetId".to_owned(), json!(args.source_asset_id));
    payload.insert("engine".to_owned(), json!("iris"));
    if let Some(scale) = args.scale {
        if !(scale.is_finite() && scale > 0.0) {
            return Err("scale must be a positive number".to_owned());
        }
        payload.insert("scale".to_owned(), json!(scale));
    }
    if let Some(sizing) = args.input_sizing.as_deref() {
        if !matches!(sizing, "budgeted" | "original") {
            return Err(format!(
                "inputSizing must be \"budgeted\" or \"original\", not {sizing:?}"
            ));
        }
        payload.insert("inputSizing".to_owned(), json!(sizing));
    }
    if let Some(color_fix) = args.color_fix {
        payload.insert("colorFix".to_owned(), json!(color_fix));
    }
    if let Some(model) = args.iris_model.as_deref().filter(|model| !model.is_empty()) {
        payload.insert("irisModel".to_owned(), json!(model));
    }
    Ok(json!({
        "type": "image_upscale",
        "projectId": args.project_id,
        // The generic jobs route requires it; "auto" is the scheduler's own choice, as the
        // typed image/video/depth routes default it.
        "requestedGpu": "auto",
        "payload": payload,
    }))
}

/// The `POST /api/v1/image/depth/jobs` body for [`EstimateDepthArgs`].
pub(crate) fn depth_job_body(args: &EstimateDepthArgs) -> Result<Value, String> {
    let resolution = match args.resolution_mode.as_deref().unwrap_or("capped") {
        "native" => {
            if args.max_side.is_some() {
                return Err("maxSide applies only to resolutionMode \"capped\"".to_owned());
            }
            json!({ "mode": "native" })
        }
        "capped" => json!({ "mode": "capped", "maxSide": args.max_side.unwrap_or(1024) }),
        other => {
            return Err(format!(
                "resolutionMode must be \"capped\" or \"native\", not {other:?}"
            ))
        }
    };
    let mut body = json!({
        "projectId": args.project_id,
        "sourceAssetId": args.source_asset_id,
        "resolution": resolution,
    });
    if let Some(version) = args.options_schema_version {
        body["optionsSchemaVersion"] = json!(version);
    }
    if let Some(model) = args.iris_model.as_deref().filter(|model| !model.is_empty()) {
        body["irisModel"] = json!(model);
    }
    Ok(body)
}

/// `get_ref_mod_preset` arguments (SW-6057).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModPresetIdArgs {
    #[schemars(description = "Preset id from list_ref_mod_presets (built-in ids start builtin_).")]
    pub preset_id: String,
}

/// `create_ref_mod_preset` arguments (SW-6062): a saved creation preset as authored.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateRefModPresetArgs {
    #[schemars(description = "Preset name (1 to 256 characters).")]
    pub name: String,
    #[schemars(
        description = "The full extraction recipe the preset saves (create_ref_mod's recipe fields; omitted fields take the identity preset). Its name is ignored."
    )]
    pub recipe: Option<Map<String, Value>>,
    #[schemars(
        description = "Load caps the preset saves: {maxItems, maxFrames, maxEdge} (bounds in ref_mod_options)."
    )]
    pub load: Option<Map<String, Value>>,
}

/// `update_ref_mod_preset` arguments (SW-6062): rename a saved preset and/or replace its recipe or
/// load caps.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UpdateRefModPresetArgs {
    #[schemars(
        description = "Saved preset id from list_ref_mod_presets (refmodpreset_...); built-ins are read-only."
    )]
    pub preset_id: String,
    #[schemars(description = "New name; omit to keep it.")]
    pub name: Option<String>,
    #[schemars(description = "Replacement recipe (all fields); omit to keep it.")]
    pub recipe: Option<Map<String, Value>>,
    #[schemars(description = "Replacement load caps; omit to keep them.")]
    pub load: Option<Map<String, Value>>,
}

/// `compose_ref_mods` arguments (SW-6062, SW-7368): a draft video or MiniMax-H3-Image request's
/// RefMods and composition, with the canvas and native references when known.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ComposeRefModsArgs {
    #[schemars(
        description = "Project id: its RefMod library is searched with the global one, and its reference assets are priced."
    )]
    pub project_id: Option<String>,
    #[schemars(
        description = "The model ID the draft targets: a MiniMax-H3 video model (including imported fine-tunes), or minimax_h3_image. Its limits.maxRefMods and composition rules apply. Omit to preview a video draft without a model."
    )]
    pub model: Option<String>,
    #[schemars(
        description = "The draft's video mode, as submit_video_job spells it (generate, reference, extend) or as the API does (text_to_video, reference_to_video, extend_clip, …). The MiniMax-H3 composition rule is checked for it exactly as at submission. Not used for an image model."
    )]
    pub mode: Option<String>,
    #[schemars(
        description = "Selected RefMods, as submit_video_job's and generate_image's refModIds: [{id, strength?, options?, artifactSha256?}]."
    )]
    pub ref_mod_ids: Vec<RefModSelectionArg>,
    #[schemars(
        description = "Optional request-level composition, as submit_video_job's refModComposition."
    )]
    pub ref_mod_composition: Option<Map<String, Value>>,
    #[schemars(
        description = "Canvas width; with height and duration, prices native references and keyframes."
    )]
    pub width: Option<u32>,
    #[schemars(description = "Canvas height.")]
    pub height: Option<u32>,
    #[schemars(description = "Clip length in seconds.")]
    pub duration: Option<f64>,
    #[schemars(description = "Frames per second.")]
    pub fps: Option<u32>,
    #[schemars(description = "Native reference image asset ids (priced by their size).")]
    pub reference_asset_ids: Option<Vec<String>>,
    #[schemars(
        description = "First keyframe for a video draft, or first native reference for an image draft."
    )]
    pub source_asset_id: Option<String>,
    #[schemars(description = "Last keyframe asset id for a video draft.")]
    pub last_frame_asset_id: Option<String>,
    #[schemars(description = "Native audio reference asset ids for a video draft.")]
    pub reference_audio_asset_ids: Option<Vec<String>>,
    #[schemars(description = "An image draft's mask asset id: the next native reference.")]
    pub mask_asset_id: Option<String>,
    #[schemars(
        description = "An image draft's advanced.scheduler, which sets the denoising steps imageSlots.stepMixes reports."
    )]
    pub scheduler: Option<String>,
    #[schemars(description = "Native reference clip asset ids.")]
    pub source_clip_asset_ids: Option<Vec<String>>,
    #[schemars(
        description = "advanced.referenceImageShortEdge of the draft: the short edge native reference images are resized to (prices their tokens)."
    )]
    pub reference_image_short_edge: Option<u32>,
    #[schemars(
        description = "advanced.referenceImageResizeMode of the draft: match, max or diffusers."
    )]
    pub reference_image_resize_mode: Option<String>,
}

/// `import_ref_mod_curve` arguments (SW-6062).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ImportRefModCurveArgs {
    #[schemars(
        description = "A curve preset file, base64: upstream's PNG graph (with its `graph` text chunk) or a JSON preset. Exactly one of data or legacyName."
    )]
    pub data: Option<String>,
    #[schemars(
        description = "A legacy single-name curve: flat, fade_in, fade_out, bump or dip. Exactly one of data or legacyName."
    )]
    pub legacy_name: Option<String>,
}

/// `export_ref_mod_curve` arguments (SW-6062).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExportRefModCurveArgs {
    #[schemars(
        description = "The envelope to export: {direction, shape, value} — direction one of constant, concept_at_start, concept_at_middle, concept_at_end, concept_at_ends; shape one of linear, ease, sigmoid, tanh, quadratic, cubic, exponential, stair, elastic, bump, dip; value 0..1 — as import_ref_mod_curve returns it (curve). No other fields are accepted."
    )]
    pub curve: Map<String, Value>,
    #[schemars(
        description = "\"json\" (upstream's preset JSON) or \"png\" (a rendered graph carrying the preset in its graph text chunk)."
    )]
    pub format: String,
    #[schemars(description = "File base name without extension (default refmod-curve).")]
    pub name: Option<String>,
}

/// Arguments for the generic job-polling tools (`get_job_status` /
/// `get_job_result`) — they work for any job type (video AND image).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct JobIdArgs {
    #[schemars(
        description = "The job id returned by submit_video_job (or any other job-submitting call)."
    )]
    pub job_id: String,
}

/// Arguments for `get_job_items` (SW-6061): one page of a job's per-item results.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct JobItemsArgs {
    #[schemars(description = "The job id (e.g. from create_ref_mod_batch).")]
    pub job_id: String,
    #[schemars(
        description = "First item to return (default 0); pass the previous page's nextOffset."
    )]
    pub offset: Option<u64>,
    #[schemars(description = "Most items to return (default 100, at most 500).")]
    pub limit: Option<u64>,
}

/// Arguments for `get_job_result`. Image links follow the same privacy-first workflow metadata
/// policy as inline `generate_image` results; video and other non-PNG bytes are unchanged.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct JobResultArgs {
    #[schemars(description = "The completed job id returned by a job-submitting call.")]
    pub job_id: String,
    #[schemars(
        description = "Include SceneWorks workflow metadata in linked images. Default false: MCP outputs often travel to model-provider infrastructure, so workflow metadata is stripped unless explicitly requested."
    )]
    pub include_workflow: Option<bool>,
}

#[tool_router]
impl SceneWorksMcp {
    #[tool(
        description = "Discover existing project-owned tensor artifacts for MOSS edit inputs. Upload inert C-order little-endian FP32 or binary U8 .npy through POST /api/v1/projects/:projectId/assets multipart file first. Returns exact assetId, SHA256, dtype and shape; no filesystem paths or inline arrays."
    )]
    async fn list_tensor_assets(
        &self,
        Parameters(args): Parameters<TensorAssetsArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if !valid_project_id(&args.project_id) {
            return tool_error("invalid projectId".into());
        }
        let assets = self
            .api
            .get_json(&format!("/api/v1/projects/{}/assets", args.project_id), &[])
            .await
            .map_err(api_error)?;
        json_result(Value::Array(assets.as_array().into_iter().flatten().filter(|a|a["type"]=="tensor").map(|a|json!({"assetId":a["id"],"displayName":a["displayName"],"sha256":a["tensor"]["sha256"],"dtype":a["tensor"]["dtype"],"shape":a["tensor"]["shape"],"byteLength":a["tensor"]["byteLength"]})).collect()))
    }
    #[tool(
        description = "List SceneWorks projects. Returns [{id, name, createdAt}]; use the id as projectId in other calls."
    )]
    async fn list_projects(&self) -> Result<CallToolResult, ErrorData> {
        let projects = self
            .api
            .get_json("/api/v1/projects", &[])
            .await
            .map_err(api_error)?;
        json_result(compact_projects(&projects))
    }

    #[tool(
        description = "List the generation model catalog. Returns compact entries: id (use as the model for a job), name, family, type (image/video), capabilities, installState, defaults (resolution/steps/guidanceScale/count), the supported resolutions/durations/fps menus, the sampler menu (samplers) and image sampling-control declarations (a nag capability with cfgOffGuidance for NAG-capable models, plus nagModes keyed by video mode on a video model, NAG being refused in a mode it does not list; imageControls: supportsSchedulerShift / supportsCfgInterval / captionOverflowPolicies / negativePromptRequiresGuidance / maxPromptBatchImages; MOSS Base/SFT accepts mossImage with acceleration default off; only SFT offers acceleration; see generate_image schema), minSteps, the reference-media caps (maxReferenceAssets / maxSourceClipAssets / maxReferenceAudioAssets / maxCombinedReferenceAssets), promptGuide, any licence-required attribution string, and for a trained model its trainedCheckpoint {task, engineModel, baseModel} (task \"generation\" → use the id as generate_image's model; \"depth\" / \"restoration\" → estimate_depth's / restore_image's irisModel). An fps menu is EXHAUSTIVE — an off-menu fps is refused, never rounded. A durations menu lists the model's exactly renderable clip lengths: a duration outside the model's hard min/max bounds is refused, but an in-range off-menu value is silently snapped onto the model's frame lattice (MiniMax-H3 rounds UP to the next 17n+5 rung) — send a menu value to get exactly the length you asked for."
    )]
    async fn list_models(&self) -> Result<CallToolResult, ErrorData> {
        let models = self
            .api
            .get_json("/api/v1/models", &[])
            .await
            .map_err(api_error)?;
        json_result(compact_models(&models))
    }

    #[tool(
        description = "List model-aware Camera, Film, Looks and Lighting recipes. Returns profile model IDs, descriptive prompts, MOSS negatives, provenance and limitations. Select IDs for generate_image.appearance; unsupported model/recipe combinations are refused."
    )]
    async fn list_appearance(&self) -> Result<CallToolResult, ErrorData> {
        let catalog = self
            .api
            .get_json("/api/v1/appearance", &[])
            .await
            .map_err(api_error)?;
        json_result(catalog)
    }

    #[tool(
        description = "List the LoRA adapter catalog (built-in, imported and trained). Returns compact entries: id, name, family, compatibleFamilies, triggerWords, defaultWeight, installState, checkpoint identity baseModel / baseRevision / networkType when recorded, and for an Iris adapter its irisTask (an Iris image job accepts only generation adapters trained on its engine — a trained full Iris checkpoint runs on iris_3b, so iris_3b adapters apply to it). Optionally filter by model family and/or project."
    )]
    async fn list_loras(
        &self,
        Parameters(args): Parameters<ListLorasArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let loras = self
            .api
            .get_json(
                "/api/v1/loras",
                &[
                    ("modelFamily", args.model_family.as_deref()),
                    ("projectId", args.project_id.as_deref()),
                ],
            )
            .await
            .map_err(api_error)?;
        json_result(compact_loras(&loras))
    }

    #[tool(
        description = "List saved MiniMax-H3 RefMods (stored reference latents built from project stills, videos, GIFs, datasets and folders). Returns compact entries: id (use in submit_video_job or generate_image refModIds), name, description, conceptType, tags, kind (image/video), mode, tokenCount, latentShape (the actual saved geometry), installState, artifactSha256 (pin it in refModIds), scope (global or project) with projectId, baseModel and createdAt. RefMods condition MiniMax-H3 video models, including imported fine-tunes, and minimax_h3_image. Create one with create_ref_mod."
    )]
    async fn list_ref_mods(
        &self,
        Parameters(args): Parameters<ListRefModsArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if args
            .project_id
            .as_deref()
            .is_some_and(|project| !valid_project_id(project))
        {
            return tool_error("invalid projectId".into());
        }
        let ref_mods = self
            .api
            .get_json(
                "/api/v1/ref-mods",
                &[("projectId", args.project_id.as_deref())],
            )
            .await
            .map_err(api_error)?;
        json_result(compact_ref_mods(&ref_mods))
    }

    #[tool(
        description = "RefMod creation options, read from the inference engine through the API: the concept categories (id + upstream's verbatim description, for create_ref_mod recipe.conceptType), the built-in presets (identity / pooled / refined), the identity-preset defaults, every recipe and load bound, and encoder: which model supplies the H3 VAE encoder creation loads (MiniMax-H3 References or MiniMax-H3-Image), whether it is installed, and the options with their download sizes and licenseRequired (true: the user must accept that model's license before a job may use it). The same list the Training Studio form shows."
    )]
    async fn ref_mod_options(&self) -> Result<CallToolResult, ErrorData> {
        json_result(
            self.api
                .get_json("/api/v1/ref-mod-options", &[])
                .await
                .map_err(api_error)?,
        )
    }

    #[tool(
        description = "List RefMod creation presets: the built-ins (builtin: true, read-only) then the saved ones, each with id, name, the full recipe and the load caps. Pass a preset's recipe and load to create_ref_mod or preview_ref_mod to reuse it."
    )]
    async fn list_ref_mod_presets(&self) -> Result<CallToolResult, ErrorData> {
        json_result(
            self.api
                .get_json("/api/v1/ref-mod-presets", &[])
                .await
                .map_err(api_error)?,
        )
    }

    #[tool(
        description = "Get one RefMod creation preset (built-in or saved) by id: its full recipe and load caps."
    )]
    async fn get_ref_mod_preset(
        &self,
        Parameters(args): Parameters<RefModPresetIdArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if !valid_project_id(&args.preset_id) {
            return tool_error("invalid presetId".into());
        }
        json_result(
            self.api
                .get_json(&format!("/api/v1/ref-mod-presets/{}", args.preset_id), &[])
                .await
                .map_err(api_error)?,
        )
    }

    #[tool(
        description = "Save a RefMod creation preset: a name, the full extraction recipe (create_ref_mod's recipe fields) and the load caps. Returns the saved preset (builtin: false) with its id."
    )]
    async fn create_ref_mod_preset(
        &self,
        Parameters(args): Parameters<CreateRefModPresetArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let mut body = json!({"name": args.name});
        if let Some(recipe) = args.recipe {
            body["recipe"] = Value::Object(recipe);
        }
        if let Some(load) = args.load {
            body["load"] = Value::Object(load);
        }
        json_result(
            self.api
                .post_json("/api/v1/ref-mod-presets", &body)
                .await
                .map_err(api_error)?,
        )
    }

    #[tool(
        description = "Update a saved RefMod creation preset: rename it and/or replace its recipe or load caps (omitted fields are kept). Built-in presets are read-only."
    )]
    async fn update_ref_mod_preset(
        &self,
        Parameters(args): Parameters<UpdateRefModPresetArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if !valid_project_id(&args.preset_id) {
            return tool_error("invalid presetId".into());
        }
        let body = ref_mod_preset_update_body(&args);
        json_result(
            self.api
                .patch_json(
                    &format!("/api/v1/ref-mod-presets/{}", args.preset_id),
                    &body,
                )
                .await
                .map_err(api_error)?,
        )
    }

    #[tool(description = "Delete a saved RefMod creation preset. Built-in presets are read-only.")]
    async fn delete_ref_mod_preset(
        &self,
        Parameters(args): Parameters<RefModPresetIdArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if !valid_project_id(&args.preset_id) {
            return tool_error("invalid presetId".into());
        }
        self.api
            .delete(&format!("/api/v1/ref-mod-presets/{}", args.preset_id))
            .await
            .map_err(api_error)?;
        json_result(json!({"presetId": args.preset_id, "deleted": true}))
    }

    #[tool(
        description = "Resolve a draft MiniMax-H3 video or MiniMax-H3-Image request's RefMods and composition exactly as the render will pack them, without queueing anything or loading a model: the effective blocks in packed order (after axes, copies and scrambling), the expanded RefMod token total (copies included) plus the native reference tokens when the canvas is known, frame-curve and step-curve preview samples, the effective composition and upstream's prompt hint (shown only, never applied to the prompt). For minimax_h3_image the answer also carries imageSlots {total, cap, native, perRefMod, stepMixes}: the reference slots the image packs (native images, then one per RefMod latent frame per copy) and the mix the step curve gives every slot, native images included, at each denoising step. Refuses what submission would refuse: unknown, missing or stale RefMods, the model's limits.maxRefMods, a composition on a model without RefMods, an expanded token total above the per-request ceiling, and more image reference slots than the model has."
    )]
    async fn compose_ref_mods(
        &self,
        Parameters(args): Parameters<ComposeRefModsArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if args
            .project_id
            .as_deref()
            .is_some_and(|project| !valid_project_id(project))
        {
            return tool_error("invalid projectId".into());
        }
        let body = compose_ref_mods_body(&args);
        json_result(
            self.api
                .post_json("/api/v1/video/ref-mods/compose", &body)
                .await
                .map_err(api_error)?,
        )
    }

    #[tool(
        description = "Import a RefMod curve preset: upstream's PNG graph or JSON preset file (base64 data), or a legacy single-name curve (legacyName). Returns the curve (use it as a frameCurve in refModIds options or as refModComposition.stepCurve), where it came from (png/json/legacyName) and the preset JSON it re-exports as."
    )]
    async fn import_ref_mod_curve(
        &self,
        Parameters(args): Parameters<ImportRefModCurveArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let body =
            match (args.data, args.legacy_name) {
                (Some(data), None) => json!({"data": data}),
                (None, Some(name)) => json!({"legacyName": name}),
                _ => return tool_error(
                    "Send exactly one of data (a PNG graph or JSON preset, base64) or legacyName."
                        .to_owned(),
                ),
            };
        json_result(
            self.api
                .post_json("/api/v1/video/ref-mods/curves/import", &body)
                .await
                .map_err(api_error)?,
        )
    }

    #[tool(
        description = "Export a RefMod curve as upstream's JSON preset (format json) or as a rendered graph PNG carrying the preset in its graph text chunk (format png). Returned as an embedded resource plus {fileName, mimeType, bytes}."
    )]
    async fn export_ref_mod_curve(
        &self,
        Parameters(args): Parameters<ExportRefModCurveArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if !matches!(args.format.as_str(), "json" | "png") {
            return tool_error("format must be \"json\" or \"png\"".to_owned());
        }
        let mut body = json!({"curve": args.curve, "format": args.format});
        if let Some(name) = args.name {
            body["name"] = json!(name);
        }
        let exported = self
            .api
            .post_json("/api/v1/video/ref-mods/curves/export", &body)
            .await
            .map_err(api_error)?;
        let file_name = exported["fileName"]
            .as_str()
            .unwrap_or("refmod-curve")
            .to_owned();
        let mime_type = exported["mimeType"]
            .as_str()
            .unwrap_or("application/octet-stream")
            .to_owned();
        let data = exported["data"].as_str().unwrap_or_default();
        let bytes = match BASE64.decode(data) {
            Ok(bytes) => bytes,
            Err(error) => return tool_error(format!("the exported curve is not base64: {error}")),
        };
        let uri = format!("sceneworks://ref-mod-curves/{file_name}");
        let resource = if args.format == "json" {
            rmcp::model::ResourceContents::TextResourceContents {
                uri,
                mime_type: Some(mime_type.clone()),
                text: String::from_utf8_lossy(&bytes).into_owned(),
                meta: None,
            }
        } else {
            rmcp::model::ResourceContents::blob(data.to_owned(), uri).with_mime_type(&mime_type)
        };
        Ok(CallToolResult::success(vec![
            ContentBlock::resource(resource),
            ContentBlock::json(json!({
                "fileName": file_name,
                "mimeType": mime_type,
                "bytes": bytes.len(),
            }))?,
        ]))
    }

    #[tool(
        description = "Preview a MiniMax-H3 RefMod before creating it (nothing is encoded, no model loads): resolves the ordered inputs (stills, videos, GIFs, datasets, folders), lists excluded/unreadable items and skipped folder entries with reasons, every per-source frame and crop decision, the latent shape and the estimated tokens. Same arguments as create_ref_mod; name is optional."
    )]
    async fn preview_ref_mod(
        &self,
        Parameters(args): Parameters<CreateRefModArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if !valid_project_id(&args.project_id) {
            return tool_error("invalid projectId".into());
        }
        let body = match ref_mod_request_body(&args, false) {
            Ok(body) => body,
            Err(message) => return tool_error(message),
        };
        let preview = self
            .api
            .post_json(
                &format!("/api/v1/projects/{}/ref-mods/preview", args.project_id),
                &body,
            )
            .await
            .map_err(api_error)?;
        json_result(preview)
    }

    #[tool(
        description = "Create a MiniMax-H3 RefMod WITHOUT waiting from an ordered mix of project stills, videos, GIFs, training datasets and folders, with optional subject masks (the H3 video VAE encodes the sources; no DiT or text encoder). Recipe fields default to the identity preset: encode mode, short edge 1024, token budget 8192, concept identity; mode training gives pooled (refineSteps 0) or refined RefMods. Returns the job id, the new refModId and the estimated token count; poll get_job_status, then list_ref_mods once completed. Use the RefMod with submit_video_job on a MiniMax-H3 video model in a supported mode, or with generate_image on minimax_h3_image."
    )]
    async fn create_ref_mod(
        &self,
        Parameters(args): Parameters<CreateRefModArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if !valid_project_id(&args.project_id) {
            return tool_error("invalid projectId".into());
        }
        let body = match ref_mod_request_body(&args, true) {
            Ok(body) => body,
            Err(message) => return tool_error(message),
        };
        let job = self
            .api
            .post_json(
                &format!("/api/v1/projects/{}/ref-mods/jobs", args.project_id),
                &body,
            )
            .await
            .map_err(api_error)?;
        if job.get("id").and_then(Value::as_str).is_none() {
            return Err(ErrorData::internal_error(
                "RefMod job submission returned no job id",
                None,
            ));
        }
        let mut snapshot = compact_job_status(&job);
        if let Some(out) = snapshot.as_object_mut() {
            out.insert(
                "refModId".to_owned(),
                job.pointer("/payload/refModId")
                    .cloned()
                    .unwrap_or(Value::Null),
            );
            out.insert(
                "estimatedTokens".to_owned(),
                job.pointer("/payload/plan/estimatedTokens")
                    .cloned()
                    .unwrap_or(Value::Null),
            );
            out.insert(
                "excluded".to_owned(),
                job.pointer("/payload/plan/excluded")
                    .cloned()
                    .unwrap_or(Value::Null),
            );
            out.insert(
                "next".to_owned(),
                json!(
                    "Poll get_job_status with this jobId; once status is \"completed\" the \
                     RefMod appears in list_ref_mods under refModId."
                ),
            );
        }
        json_result(snapshot)
    }

    #[tool(
        description = "Preview a batch of MiniMax-H3 RefMods, one per training dataset (nothing is encoded, no model loads): each item's plan (the same preview preview_ref_mod returns for that dataset) or why it is refused. Same arguments as create_ref_mod_batch."
    )]
    async fn preview_ref_mod_batch(
        &self,
        Parameters(args): Parameters<CreateRefModBatchArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if !valid_project_id(&args.project_id) {
            return tool_error("invalid projectId".into());
        }
        let body = match ref_mod_batch_request_body(&args) {
            Ok(body) => body,
            Err(message) => return tool_error(message),
        };
        json_result(
            self.api
                .post_json(
                    &format!(
                        "/api/v1/projects/{}/ref-mods/batch/preview",
                        args.project_id
                    ),
                    &body,
                )
                .await
                .map_err(api_error)?,
        )
    }

    #[tool(
        description = "Create MiniMax-H3 RefMods in one batch WITHOUT waiting: one RefMod per training dataset, with a shared recipe (identity preset by default) and per-item names. Every dataset must plan (see preview_ref_mod_batch) or nothing is queued. Returns the job id and each item's refModId; poll get_job_status for the batch and get_job_items for each item — each finished RefMod appears in list_ref_mods as it completes, a failed item does not stop the others, and a cancel or retry keeps the finished ones (a retry re-creates only unfinished or changed items)."
    )]
    async fn create_ref_mod_batch(
        &self,
        Parameters(args): Parameters<CreateRefModBatchArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if !valid_project_id(&args.project_id) {
            return tool_error("invalid projectId".into());
        }
        let body = match ref_mod_batch_request_body(&args) {
            Ok(body) => body,
            Err(message) => return tool_error(message),
        };
        let job = self
            .api
            .post_json(
                &format!("/api/v1/projects/{}/ref-mods/batch/jobs", args.project_id),
                &body,
            )
            .await
            .map_err(api_error)?;
        if job.get("id").and_then(Value::as_str).is_none() {
            return Err(ErrorData::internal_error(
                "RefMod batch submission returned no job id",
                None,
            ));
        }
        let mut snapshot = compact_job_status(&job);
        if let Some(out) = snapshot.as_object_mut() {
            let items: Vec<Value> = job
                .pointer("/payload/items")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|item| {
                    json!({
                        "refModId": item.get("refModId"),
                        "datasetId": item.get("datasetId"),
                        "name": item.pointer("/recipe/name"),
                        "estimatedTokens": item.pointer("/plan/estimatedTokens"),
                    })
                })
                .collect();
            out.insert("items".to_owned(), Value::Array(items));
            out.insert(
                "next".to_owned(),
                json!(
                    "Poll get_job_status with this jobId; each item's RefMod appears in \
                     list_ref_mods under its refModId as soon as it finishes."
                ),
            );
        }
        json_result(snapshot)
    }

    #[tool(
        description = "Import portable MiniMax-H3 RefMods (upstream ComfyUI-MiniMaxH3Mod / community .safetensors files) into the global RefMod library or a project's (scope + projectId). Sources: a host path (file or folder), base64 content, explicit .safetensors files of a Hugging Face repo ({repo, revision?, files}), or a public URL ({sourceUrl}); repo/URL sources are downloaded by one ref_mod_import job (returned as job; poll get_job_status, then list_ref_mods). Each file is validated by the inference reader before anything is written (tensor name/dtype/shape, finite values, metadata/geometry consistency, size and token bounds; RefLoRA bundles and unrelated safetensors are refused by name); legacy <stem>.json sidecars and the full/pooled mode aliases are read. Each accepted file is copied (never moved) under a fresh id; a name the library already uses becomes \"name (2)\". Returns {imported: [entries], rejected: [{fileName, code, error}], job?}."
    )]
    async fn import_ref_mods(
        &self,
        Parameters(args): Parameters<ImportRefModsArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let mut body = match ref_mod_import_body(&args.sources) {
            Ok(body) => body,
            Err(message) => return tool_error(message),
        };
        if let Some(scope) = &args.scope {
            body["scope"] = json!(scope);
        }
        if let Some(project_id) = &args.project_id {
            if !valid_project_id(project_id) {
                return tool_error("invalid projectId".into());
            }
            body["projectId"] = json!(project_id);
        }
        if args.license_acknowledged == Some(true) {
            body["licenseAcknowledged"] = json!(true);
        }
        let result = self
            .api
            .post_json("/api/v1/ref-mods/import", &body)
            .await
            .map_err(api_error)?;
        let mut out = json!({
            "imported": compact_ref_mods(&result["imported"]),
            "rejected": result["rejected"],
        });
        if let Some(job) = result.get("job").filter(|job| job.is_object()) {
            out["job"] = compact_job_status(job);
        }
        json_result(out)
    }

    #[tool(
        description = "Inspect a saved RefMod: its catalog entry with installState (installed / missing: the file was removed or moved / stale: the file changed since it was saved, with the remedy), and for an installed file every metadata field it declares — name, conceptType (+ upstream description), description, tags, mode (normalized, plus the legacy full/pooled spelling as written), kind, latentShape [1,24,T,H,W], dtype, tokenCount, the upstream promptHint (\"concept: description\", to append to a prompt yourself), SceneWorks provenance, the creation recipe and the import records."
    )]
    async fn inspect_ref_mod(
        &self,
        Parameters(args): Parameters<RefModIdArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let path = match ref_mod_route(&args.ref_mod_id, "/inspect", args.project_id.as_deref()) {
            Ok(path) => path,
            Err(message) => return tool_error(message),
        };
        json_result(self.api.get_json(&path, &[]).await.map_err(api_error)?)
    }

    #[tool(
        description = "Export a saved RefMod as a file upstream's ComfyUI loader accepts: <name>.safetensors with one `latent` tensor [1,24,T,H,W] in its stored dtype (F16 for everything upstream and SceneWorks write) and refmod_meta (format 2) in the header, named after the catalog name; or format \"sidecar\" for the legacy <name>.json. Returned as an embedded resource (base64 blob, or JSON text) plus a summary. A missing or stale RefMod is refused."
    )]
    async fn export_ref_mod(
        &self,
        Parameters(args): Parameters<ExportRefModArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let (path, sidecar) = match ref_mod_export_route(&args) {
            Ok(route) => route,
            Err(message) => return tool_error(message),
        };
        let (bytes, _) = self
            .api
            .get_bytes_bounded(&path, REF_MOD_EXPORT_MAX_BYTES)
            .await
            .map_err(api_error)?;
        let Some(bytes) = bytes else {
            return tool_error("the exported RefMod exceeded the RefMod size bound".to_owned());
        };
        let entry = self
            .api
            .get_json(
                &format!("/api/v1/ref-mods/{}", args.ref_mod_id),
                &[("projectId", args.project_id.as_deref())],
            )
            .await
            .map_err(api_error)?;
        let file_stem = entry["exportFileName"]
            .as_str()
            .and_then(|name| name.strip_suffix(".safetensors"))
            .unwrap_or("refmod")
            .to_owned();
        let file_name = format!(
            "{file_stem}.{}",
            if sidecar { "json" } else { "safetensors" }
        );
        let uri = format!("sceneworks://ref-mods/{}/{file_name}", args.ref_mod_id);
        let resource = if sidecar {
            rmcp::model::ResourceContents::TextResourceContents {
                uri,
                mime_type: Some("application/json".to_owned()),
                text: String::from_utf8_lossy(&bytes).into_owned(),
                meta: None,
            }
        } else {
            rmcp::model::ResourceContents::blob(BASE64.encode(&bytes), uri)
                .with_mime_type("application/octet-stream")
        };
        Ok(CallToolResult::success(vec![
            ContentBlock::resource(resource),
            ContentBlock::json(json!({
                "refModId": args.ref_mod_id,
                "fileName": file_name,
                "bytes": bytes.len(),
                "sha256": sceneworks_core::hashing::sha256_bytes(&bytes),
                "provenance": if args.strip_provenance.unwrap_or(false) { "stripped" } else { "kept" },
            }))?,
        ]))
    }

    #[tool(
        description = "Rename a saved RefMod (the name must be unique among RefMods). Exports write the new name into refmod_meta."
    )]
    async fn rename_ref_mod(
        &self,
        Parameters(args): Parameters<RenameRefModArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let path = match ref_mod_route(&args.ref_mod_id, "", args.project_id.as_deref()) {
            Ok(path) => path,
            Err(message) => return tool_error(message),
        };
        let updated = self
            .api
            .patch_json(&path, &json!({"name": args.name}))
            .await
            .map_err(api_error)?;
        json_result(compact_ref_mods(&json!([updated]))[0].clone())
    }

    #[tool(
        description = "Delete a saved RefMod: removes its catalog entry and its stored file (an imported RefMod's original source file is never touched)."
    )]
    async fn delete_ref_mod(
        &self,
        Parameters(args): Parameters<RefModIdArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let path = match ref_mod_route(&args.ref_mod_id, "", args.project_id.as_deref()) {
            Ok(path) => path,
            Err(message) => return tool_error(message),
        };
        self.api.delete(&path).await.map_err(api_error)?;
        json_result(json!({"refModId": args.ref_mod_id, "deleted": true}))
    }

    #[tool(
        description = "Relink a saved RefMod whose file is missing (removed or moved) or stale (changed since it was saved) to its file: the exact saved file, or any file carrying the same latent (such as the original community file). A file with a different latent is refused (import it instead). Returns the updated entry."
    )]
    async fn relink_ref_mod(
        &self,
        Parameters(args): Parameters<RelinkRefModArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let path = match ref_mod_route(&args.ref_mod_id, "/relink", args.project_id.as_deref()) {
            Ok(path) => path,
            Err(message) => return tool_error(message),
        };
        if args.source.name.is_some() {
            return tool_error("Relink keeps the RefMod's name; rename it separately".to_owned());
        }
        let body = match ref_mod_import_body(std::slice::from_ref(&args.source)) {
            Ok(body) => body,
            Err(message) => return tool_error(message),
        };
        let updated = self.api.post_json(&path, &body).await.map_err(api_error)?;
        json_result(compact_ref_mods(&json!([updated]))[0].clone())
    }

    #[tool(
        description = "Generate images (or edit an existing image) and return them inline. Submits an image job, waits for it to finish (emitting progress notifications while it runs), and returns each generated image as base64 image content plus a JSON summary with the asset ids. Workflow metadata is stripped by default because MCP outputs often travel to model-provider infrastructure; set includeWorkflow=true only when the recipient needs the embedded recipe. The same choice applies if an oversize result falls back to resource links. Long-running: seconds to minutes depending on the model."
    )]
    async fn generate_image(
        &self,
        Parameters(input): Parameters<GenerateImageInput>,
        ctx: RequestContext<RoleServer>,
        extensions: Extensions,
    ) -> Result<CallToolResult, ErrorData> {
        let args = input.decode()?;
        let body =
            image_job_body(&args).map_err(|message| ErrorData::invalid_params(message, None))?;
        let include_workflow = args.include_workflow.unwrap_or(DEFAULT_INCLUDE_WORKFLOW);
        let submitted = self
            .api
            .post_json("/api/v1/image/jobs", &body)
            .await
            .map_err(api_error)?;
        let job_id = submitted
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ErrorData::internal_error("image job submission returned no job id", None)
            })?
            .to_owned();

        // Progress notifications ride the client-supplied progressToken; without
        // one we just poll silently (the spec forbids inventing a token).
        let progress_token = ctx.meta.get_progress_token();
        let mut reporter = ProgressReporter::new(ctx.peer.clone(), progress_token);
        reporter.report(&submitted).await;

        let job = match self.wait_for_job(&job_id, &ctx, &mut reporter).await? {
            JobWaitOutcome::Completed(job) => job,
            JobWaitOutcome::Stopped(response) => return Ok(response),
        };

        // The job row is authoritative for the project id (mirrors the API).
        let project_id = job
            .get("projectId")
            .and_then(Value::as_str)
            .unwrap_or(&args.project_id)
            .to_owned();
        if !valid_project_id(&project_id) {
            return tool_error(format!(
                "Image job {job_id} returned an invalid project id, so its files cannot be located."
            ));
        }
        let assets: Vec<&Value> = job
            .pointer("/result/assets")
            .and_then(Value::as_array)
            .map(|assets| {
                assets
                    .iter()
                    .filter(|asset| is_image_asset(asset))
                    .collect()
            })
            .unwrap_or_default();
        if args
            .moss_image_advanced
            .as_ref()
            .and_then(|a| a.get("output"))
            .and_then(Value::as_str)
            == Some("latents")
        {
            let tensors = job.pointer("/result/assets").and_then(Value::as_array);
            if tensors.is_none_or(|a| {
                a.is_empty()
                    || a.iter()
                        .any(|v| v["type"] != "tensor" || v["tensor"]["dtype"] != "float32")
            }) {
                return tool_error(
                    "MOSS latent output did not return matching FP32 tensor artifacts".into(),
                );
            }
            return self
                .job_result_links(
                    &job_id,
                    &job,
                    self.request_link_base(&extensions),
                    include_workflow,
                )
                .await;
        }
        if assets.is_empty() {
            return tool_error(format!(
                "Image job {job_id} completed but reported no image assets."
            ));
        }

        let mut blocks = Vec::with_capacity(assets.len() + 1);
        let mut summary_assets = Vec::with_capacity(assets.len());
        let mut total_bytes = 0usize;
        for asset in assets {
            let Some(media_path) = asset_media_path(asset) else {
                continue;
            };
            // F-041 (sc-11236): an over-cap result must not be inlined — the
            // base64 JSON-RPC payload (held twice in memory) would exceed MCP
            // client message limits / the model context. Above EITHER the
            // per-image or running-total cap, switch the WHOLE response to the
            // get_job_result ticketed-link shape (bytes downloaded so far are
            // simply dropped). The ticket links reach the same media without
            // inlining, so no result is lost.
            let remaining_total = MAX_INLINE_TOTAL_BYTES.saturating_sub(total_bytes);
            let body_limit = MAX_INLINE_IMAGE_BYTES.min(remaining_total);
            let media_url = format!(
                "/api/v1/projects/{project_id}/files/{}{}",
                encode_media_path(&media_path),
                if include_workflow {
                    ""
                } else {
                    "?stripWorkflow=true"
                }
            );
            let (bytes, header_mime) = self
                .api
                .get_bytes_bounded(&media_url, body_limit)
                .await
                .map_err(api_error)?;
            let Some(bytes) = bytes else {
                let link_base = self.request_link_base(&extensions);
                return self
                    .job_result_links(&job_id, &job, link_base, include_workflow)
                    .await;
            };
            let mime_type = image_mime_type(
                &media_path,
                asset.pointer("/file/mimeType").and_then(Value::as_str),
                header_mime.as_deref(),
            );
            total_bytes += bytes.len();
            summary_assets.push(json!({
                "id": asset.get("id").cloned().unwrap_or(Value::Null),
                "path": &media_path,
                "mimeType": &mime_type,
                "workflowPolicy": workflow_policy(include_workflow),
            }));
            blocks.push(ContentBlock::image(BASE64.encode(&bytes), mime_type));
        }
        if blocks.is_empty() {
            return tool_error(format!(
                "Image job {job_id} completed but its assets carried no media paths."
            ));
        }
        blocks.push(ContentBlock::json(json!({
            "jobId": job_id,
            "projectId": project_id,
            "assets": summary_assets,
        }))?);
        Ok(CallToolResult::success(blocks))
    }

    #[tool(
        description = "Submit a video generation job WITHOUT waiting for it (video renders for minutes). Modes: \"generate\" (text-to-video; add sourceAssetId for image-to-video, plus lastFrameAssetId for first/last-frame), \"reference\" (render from reference media — images and/or video clips, optionally with audio clips), \"extend\" (continue a clip), \"bridge\" (fill between two clips), \"person_replace\" (swap a tracked person for a Character), \"video_to_video\" (edit a clip), \"reference_video_to_video\" (edit a clip guided by reference images), \"multi_video_to_video\" (blend two or more clips), \"ads2v\" (edit a clip using a reference video plus reference images), \"animate_character\" (animate a reference character with a driving video). Check list_models first: each model serves only some of these, its fps menu is exhaustive (an off-menu fps is refused, never rounded), its durations menu lists the exactly renderable clip lengths (out-of-bounds durations are refused; an in-range off-menu value is silently snapped onto the model's frame lattice — MiniMax-H3 rounds UP to the next rung — so send a menu value), and its resolutions menu lists the geometry buckets it renders at. Returns the job id + initial snapshot; poll get_job_status, then fetch links with get_job_result once completed."
    )]
    async fn submit_video_job(
        &self,
        Parameters(args): Parameters<SubmitVideoJobArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let body =
            video_job_body(&args).map_err(|message| ErrorData::invalid_params(message, None))?;
        let job = self
            .api
            .post_json("/api/v1/video/jobs", &body)
            .await
            .map_err(api_error)?;
        if job.get("id").and_then(Value::as_str).is_none() {
            return Err(ErrorData::internal_error(
                "video job submission returned no job id",
                None,
            ));
        }
        let mut snapshot = compact_job_status(&job);
        if let Some(out) = snapshot.as_object_mut() {
            out.insert(
                "next".to_owned(),
                json!(
                    "Video jobs run for minutes. Poll get_job_status with this jobId; \
                     once status is \"completed\", call get_job_result for download links."
                ),
            );
        }
        json_result(snapshot)
    }

    #[tool(
        description = "Estimate monocular depth (Iris-3B) for an existing image asset WITHOUT waiting. The result is a new depth asset: the raw float32 HxW relative log depth map (.npy, row-major <f4, affine-invariant: roughly -1 near to +1 far, NOT metric, not clamped) at the image's EXIF-corrected size, plus a separate colorized PNG preview, linked to the source image (which is not modified). Runs the release \"Iris 3B Depth\" model (which must be installed) or, with irisModel, an installed trained depth model (list_models entries with trainedCheckpoint.task \"depth\"; it needs no release install); a request too large for the GPU memory budget is refused, never downscaled. Returns the job id; poll get_job_status, then get_job_result for the .npy and preview links."
    )]
    async fn estimate_depth(
        &self,
        Parameters(args): Parameters<EstimateDepthArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let body =
            depth_job_body(&args).map_err(|message| ErrorData::invalid_params(message, None))?;
        let job = self
            .api
            .post_json("/api/v1/image/depth/jobs", &body)
            .await
            .map_err(api_error)?;
        if job.get("id").and_then(Value::as_str).is_none() {
            return Err(ErrorData::internal_error(
                "depth job submission returned no job id",
                None,
            ));
        }
        let mut snapshot = compact_job_status(&job);
        if let Some(out) = snapshot.as_object_mut() {
            out.insert(
                "next".to_owned(),
                json!(
                    "Poll get_job_status with this jobId; once status is \"completed\", call \
                     get_job_result for the raw .npy and its preview."
                ),
            );
        }
        json_result(snapshot)
    }

    #[tool(
        description = "Restore / upscale an existing image asset with Iris-3B WITHOUT waiting. Default 4x with the input budgeted (a large source is first downscaled to the model's 512/1024 input budget, so the result is 4x of THAT, not of the original — the result asset records the actual processing and output size); scale may be any positive factor (1 = restore only), inputSizing \"original\" processes the source at its own size, colorFix toggles colour correction, irisModel picks an installed trained restoration model (list_models entries with trainedCheckpoint.task \"restoration\"). Requires \"Iris 3B Restoration\" installed (or the trained model); a request that does not fit memory or the output bounds is refused, never silently rescaled. The source is not modified; the result is a new linked asset. Returns the job id; poll get_job_status, then get_job_result."
    )]
    async fn restore_image(
        &self,
        Parameters(args): Parameters<RestoreImageArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let body =
            restore_job_body(&args).map_err(|message| ErrorData::invalid_params(message, None))?;
        let job = self
            .api
            .post_json("/api/v1/jobs", &body)
            .await
            .map_err(api_error)?;
        if job.get("id").and_then(Value::as_str).is_none() {
            return Err(ErrorData::internal_error(
                "restoration job submission returned no job id",
                None,
            ));
        }
        let mut snapshot = compact_job_status(&job);
        if let Some(out) = snapshot.as_object_mut() {
            out.insert(
                "next".to_owned(),
                json!(
                    "Poll get_job_status with this jobId; once status is \"completed\", call \
                     get_job_result for the restored image."
                ),
            );
        }
        json_result(snapshot)
    }

    #[tool(
        description = "Get the current status of a submitted job (works for video AND image jobs): status (queued/running/completed/failed/canceled/interrupted), stage, progressPercent, etaSeconds, and the error message when the job failed."
    )]
    async fn get_job_status(
        &self,
        Parameters(args): Parameters<JobIdArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let job_id = valid_job_id(&args.job_id)
            .map_err(|message| ErrorData::invalid_params(message, None))?;
        let job = self
            .api
            .get_json(&format!("/api/v1/jobs/{job_id}"), &[])
            .await
            .map_err(api_error)?;
        json_result(compact_job_status(&job))
    }

    #[tool(
        description = "Get a job's per-item results, in order, one page at a time: for a RefMod batch (create_ref_mod_batch) each dataset's item — refModId, datasetId, name, status (pending/running/succeeded/failed/canceled/interrupted; an unfinished item of a batch that is over reads canceled or interrupted), progress, error, and once succeeded its artifactSha256, latent shape and tokens (the RefMod is then in list_ref_mods); for a dataset prompt batch each image's description. Returns {items, total, nextOffset} — pass nextOffset as offset for the next page; null means the last page."
    )]
    async fn get_job_items(
        &self,
        Parameters(args): Parameters<JobItemsArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let job_id = valid_job_id(&args.job_id)
            .map_err(|message| ErrorData::invalid_params(message, None))?;
        let offset = args.offset.unwrap_or(0).to_string();
        let limit = args.limit.map(|limit| limit.to_string());
        json_result(
            self.api
                .get_json(
                    &format!("/api/v1/jobs/{job_id}/result-items"),
                    &[
                        ("offset", Some(offset.as_str())),
                        ("limit", limit.as_deref()),
                    ],
                )
                .await
                .map_err(api_error)?,
        )
    }

    #[tool(
        description = "Read the completed execution receipt for a job. It records the accepted backend and device, the provider's effective choices and per-output artifact binding. A missing receipt returns typed replay_unavailable."
    )]
    async fn get_execution_receipt(
        &self,
        Parameters(args): Parameters<JobIdArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let job_id = valid_job_id(&args.job_id)
            .map_err(|message| ErrorData::invalid_params(message, None))?;
        match self
            .api
            .get_json(&format!("/api/v1/jobs/{job_id}/execution-receipt"), &[])
            .await
        {
            Ok(receipt) => json_result(receipt),
            Err(error) => replay_tool_error(error),
        }
    }

    #[tool(
        description = "Request exact replay of a completed job from its stored receipt. The API pins the original worker, device, source route, seed draws and provider execution choices. If any fact is unavailable or changed, returns a typed replay_unavailable refusal and starts no job. For a fresh generation use the ordinary submit tool."
    )]
    async fn exact_replay_job(
        &self,
        Parameters(args): Parameters<JobIdArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let job_id = valid_job_id(&args.job_id)
            .map_err(|message| ErrorData::invalid_params(message, None))?;
        match self
            .api
            .post_json(&format!("/api/v1/jobs/{job_id}/exact-replay"), &json!({}))
            .await
        {
            Ok(job) => json_result(compact_job_status(&job)),
            Err(error) => replay_tool_error(error),
        }
    }

    #[tool(
        description = "Fetch the result of a COMPLETED job (video or image) as downloadable links. Mints a short-lived media ticket and returns one resource link per result asset — the URL works from any machine that can reach the SceneWorks API (no auth header needed while the ticket is valid). Workflow metadata is stripped from linked images by default because MCP outputs often travel to model-provider infrastructure; set includeWorkflow=true only when the recipient needs the embedded recipe. Video/image bytes are never inlined by this tool. If the job is still running it reports ready=false; if it failed, the job error."
    )]
    async fn get_job_result(
        &self,
        Parameters(args): Parameters<JobResultArgs>,
        extensions: Extensions,
    ) -> Result<CallToolResult, ErrorData> {
        let job_id = valid_job_id(&args.job_id)
            .map_err(|message| ErrorData::invalid_params(message, None))?;
        let job = self
            .api
            .get_json(&format!("/api/v1/jobs/{job_id}"), &[])
            .await
            .map_err(api_error)?;
        match job.get("status").and_then(Value::as_str).unwrap_or("") {
            "completed" => {}
            "failed" => {
                let detail = job_error_detail(&job);
                return tool_error(format!("Job {job_id} failed: {detail}"));
            }
            "canceled" => {
                return tool_error(format!("Job {job_id} was canceled before it finished."));
            }
            "interrupted" => {
                return tool_error(format!(
                    "Job {job_id} was interrupted (worker restarted mid-run); resubmit it."
                ));
            }
            // Not terminal yet: a clear ready=false answer, NOT an error — the
            // caller simply keeps polling get_job_status.
            _ => {
                let mut snapshot = compact_job_status(&job);
                if let Some(out) = snapshot.as_object_mut() {
                    out.insert("ready".to_owned(), json!(false));
                    out.insert(
                        "note".to_owned(),
                        json!(
                            "The job has not completed yet — keep polling get_job_status \
                             and call get_job_result again once status is \"completed\"."
                        ),
                    );
                }
                return json_result(snapshot);
            }
        }

        let link_base = self.request_link_base(&extensions);
        self.job_result_links(
            job_id,
            &job,
            link_base,
            args.include_workflow.unwrap_or(DEFAULT_INCLUDE_WORKFLOW),
        )
        .await
    }

    #[tool(
        description = "YuE2 (experimental, noncommercial): inspect a score in the supported native two-voice ABC dialect — a stored version (projectId + versionId) or raw abc text. Returns exact events: per-voice sounding notes after merging ties (onset/duration in quarter notes, MIDI pitch), bar grids, chord symbols with onsets, key changes, sections and tempo. Notation outside the dialect (tuplets, grace notes, chord stacks, repeats, w: lyrics, unsupported chords/keys) is reported as unsupported, which does not mean the ABC is invalid in general."
    )]
    async fn yue2_inspect_score(
        &self,
        Parameters(args): Parameters<crate::yue2::Yue2InspectArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        crate::yue2::inspect(&self.api, args).await
    }

    #[tool(
        description = "YuE2: list a project's score versions (oldest first) with their lineage (parentVersionId/rootVersionId), origin, edit operation and brief, score hash, summary and render count. Every edit is a separate version; originals are never overwritten."
    )]
    async fn yue2_list_score_versions(
        &self,
        Parameters(args): Parameters<crate::yue2::Yue2ProjectArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        crate::yue2::list_versions(&self.api, args).await
    }

    #[tool(
        description = "YuE2: get one score version in full — its ABC score, request (style, lyrics, cot, seed), edit record (operation, brief, contract, invariant report), provenance, and every render of it (audio asset, model/decoder identity, truncation flags)."
    )]
    async fn yue2_get_score_version(
        &self,
        Parameters(args): Parameters<crate::yue2::Yue2VersionArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        crate::yue2::get_version(&self.api, args).await
    }

    #[tool(
        description = "YuE2: save a score (from a plan, a transcription or an import) as a new root version with its style, lyrics and cot. The score must be in the supported native ABC dialect; cot=melody requires a chord-free score."
    )]
    async fn yue2_create_score_version(
        &self,
        Parameters(args): Parameters<crate::yue2::Yue2CreateArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        crate::yue2::create_version(&self.api, args).await
    }

    #[tool(
        description = "YuE2: apply ONE bounded edit operation to a score version and save the result as a NEW version linked to its source (the source is never modified). Operations: reharmonize, strip_chords, set_tempo, arrange_sections, set_lyrics, set_style, replace_score. Each declares what it may change; the server re-parses the result and checks the parsed musical invariants — sounding notes, durations, bars, sections, tempo, chords, lyrics, style — against the source, and refuses the edit (isError with the invariant report) if anything undeclared changed. Use dryRun to check first. Rendering the new version later regenerates the WHOLE recording from score, style and lyrics; it does not edit or preserve the earlier waveform, so audio can differ outside the edited bars."
    )]
    async fn yue2_edit_score(
        &self,
        Parameters(args): Parameters<crate::yue2::Yue2EditArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        crate::yue2::edit(&self.api, args).await
    }

    #[tool(
        description = "YuE2: persist an A/B listening comparison between two score versions, optionally naming one completed render of each. Records both requests, scores, edit briefs, lineage, every symbolic difference (parsed events, not text), the edit's invariant report when B was edited from A, the renders' audio assets and truncation flags (truncated renders are flagged), and your listening notes. Each render is a complete regeneration, not a waveform-preserving edit — compare complete recordings, and do not report listening you did not do."
    )]
    async fn yue2_compare_versions(
        &self,
        Parameters(args): Parameters<crate::yue2::Yue2CompareArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        crate::yue2::compare(&self.api, args).await
    }

    #[tool(
        description = "YuE2: list a project's persisted A/B listening comparisons (oldest first), each with both versions' requests, scores and edit briefs, lineage, symbolic differences, renders with truncation flags, warnings and listening notes."
    )]
    async fn yue2_list_comparisons(
        &self,
        Parameters(args): Parameters<crate::yue2::Yue2ProjectArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        crate::yue2::list_comparisons(&self.api, args).await
    }

    #[tool(
        description = "YuE2: get one persisted A/B listening comparison by id. Each side's render is a complete regeneration of that version, not a waveform-preserving edit of the other."
    )]
    async fn yue2_get_comparison(
        &self,
        Parameters(args): Parameters<crate::yue2::Yue2ComparisonArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        crate::yue2::get_comparison(&self.api, args).await
    }

    #[tool(
        description = "YuE2 (EXPERIMENTAL, NONCOMMERCIAL — CC BY-NC 4.0): render one take of a score version through the Song Lab's job route. The version fixes the style, lyrics, planning, seed and guidance; you may choose steps, decoder, weight tier and required compute policy (auto, bf16 or fp32). Rendering regenerates the WHOLE recording from the score, style and lyrics — it does not edit or preserve an earlier waveform, so audio can differ everywhere. Requires that the USER has accepted YuE2's licence in SceneWorks: without it the call is refused with license_acknowledgment_required and nothing is queued (this tool never accepts the licence for them). Output is noncommercial. Returns the job id; poll yue2_get_render."
    )]
    async fn yue2_render_score_version(
        &self,
        Parameters(args): Parameters<crate::yue2::Yue2RenderArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        crate::yue2::render_version(&self.api, args).await
    }

    #[tool(
        description = "YuE2 (EXPERIMENTAL, NONCOMMERCIAL): render a zero-shot cover that follows a reviewed score version — mode \"melody\" (keep the melody) or \"full\" — singing the lyrics you give, in an optional style. A cover is a complete new recording, not an edit of an earlier one. Select a required compute policy (auto, bf16 or fp32) separately from weight tier. Requires the USER's licence acceptance in SceneWorks (refused with license_acknowledgment_required otherwise; never accepted by this tool). Returns the job id; poll yue2_get_render."
    )]
    async fn yue2_cover_score_version(
        &self,
        Parameters(args): Parameters<crate::yue2::Yue2CoverArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        crate::yue2::cover_version(&self.api, args).await
    }

    #[tool(
        description = "YuE2: poll a render or cover job — status, stage, progress and, once finished, its render record, truncation flags (a truncated take is cut short), warnings, errors, the noncommercial usage policy and the produced asset ids. Use get_job_result on a completed job for download links."
    )]
    async fn yue2_get_render(
        &self,
        Parameters(args): Parameters<crate::yue2::Yue2RenderStatusArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        crate::yue2::get_render(&self.api, args).await
    }

    /// Absolute URL base for ticketed media links (sc-10290). `/mcp` and
    /// `/api/v1` are the SAME axum app, so the host the client used to reach
    /// `/mcp` is exactly the host that serves the media — derive it from the
    /// incoming request so the URL is reachable by THIS client regardless of how
    /// `SCENEWORKS_API_URL` is configured (e.g. a loopback-default desktop
    /// answering a LAN client). Falls back to the configured API base when the
    /// request parts / Host aren't available. The Host is only reflected back to
    /// the caller that supplied it (never stored / shown to other users), and
    /// `/mcp` is already gated by access_control, so reflecting it is safe.
    fn request_link_base(&self, extensions: &Extensions) -> String {
        extensions
            .get::<http::request::Parts>()
            .and_then(|parts| request_base_url(&parts.headers, &parts.uri, &self.allowed_hosts))
            .unwrap_or_else(|| self.api.base_url().to_owned())
    }

    /// Build the ticketed-download-link result for a COMPLETED `job`: mint one
    /// sliding multi-use media ticket and emit one `resource_link` block per
    /// result asset plus a JSON summary, with `link_base` as the absolute URL
    /// base. This is the response shape `get_job_result` returns, and the
    /// oversize-payload fallback `generate_image` uses (F-041, sc-11236) instead
    /// of inlining tens of MB of base64.
    async fn job_result_links(
        &self,
        job_id: &str,
        job: &Value,
        link_base: String,
        include_workflow: bool,
    ) -> Result<CallToolResult, ErrorData> {
        let Some(project_id) = job
            .get("projectId")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        else {
            return tool_error(format!(
                "Job {job_id} completed but carries no project id, so its files \
                 cannot be located."
            ));
        };
        if !valid_project_id(project_id) {
            return tool_error(format!(
                "Job {job_id} returned an invalid project id, so its files cannot be located."
            ));
        }
        let assets: Vec<(&Value, String)> = job
            .pointer("/result/assets")
            .and_then(Value::as_array)
            .map(|assets| {
                assets
                    .iter()
                    .filter_map(|asset| asset_media_path(asset).map(|path| (asset, path)))
                    .collect()
            })
            .unwrap_or_default();
        if assets.is_empty() {
            return tool_error(format!(
                "Job {job_id} completed but reported no downloadable result assets."
            ));
        }

        // One sliding multi-use media ticket covers every link (sc-8810 flavor):
        // it authorizes GET /api/v1/projects/:id/files/* via `?ticket=` with no
        // auth header, so the URL is fetchable from any machine that can reach
        // the API — exactly what a remote MCP client needs.
        let ticket_response = self
            .api
            .post_json("/api/v1/files/ticket", &json!({}))
            .await
            .map_err(api_error)?;
        let Some(ticket) = ticket_response
            .get("ticket")
            .and_then(Value::as_str)
            .filter(|ticket| !ticket.is_empty())
        else {
            return Err(ErrorData::internal_error(
                "the media ticket endpoint returned no ticket",
                None,
            ));
        };
        let expires_in_seconds = ticket_response.get("expiresInSeconds").cloned();

        let mut blocks = Vec::with_capacity(assets.len() + 1);
        let mut summary_assets = Vec::with_capacity(assets.len());
        for (asset, media_path) in assets {
            let image_asset = is_image_asset(asset);
            let asset_workflow_policy = if image_asset {
                workflow_policy(include_workflow)
            } else {
                "not-applicable"
            };
            let workflow_query = if include_workflow || !image_asset {
                ""
            } else {
                "stripWorkflow=true&"
            };
            let relative_url = format!(
                "/api/v1/projects/{project_id}/files/{}?{workflow_query}ticket={ticket}",
                encode_media_path(&media_path)
            );
            let url = format!("{link_base}{relative_url}");
            let mime_type = media_mime_type(
                &media_path,
                asset.pointer("/file/mimeType").and_then(Value::as_str),
            );
            let name = media_path
                .rsplit('/')
                .next()
                .filter(|name| !name.is_empty())
                .unwrap_or(&media_path)
                .to_owned();
            let mut link = Resource::new(&url, name).with_description(format!(
                "SceneWorks {} asset {} from job {job_id}",
                asset.get("type").and_then(Value::as_str).unwrap_or("media"),
                asset.get("id").and_then(Value::as_str).unwrap_or("?"),
            ));
            if let Some(mime) = &mime_type {
                link = link.with_mime_type(mime);
            }
            blocks.push(ContentBlock::resource_link(link));
            // An asset whose stored file is not a picture (a depth map's raw .npy, a vector's
            // SVG) carries a separately stored PNG preview; link it too (sc-25682).
            let preview_url = asset
                .pointer("/preview/path")
                .and_then(Value::as_str)
                .filter(|path| !path.is_empty() && !path.starts_with('/') && !path.contains(".."))
                .map(|preview_path| {
                    let relative = format!(
                        "/api/v1/projects/{project_id}/files/{}?ticket={ticket}",
                        encode_media_path(preview_path)
                    );
                    let url = format!("{link_base}{relative}");
                    let name = preview_path
                        .rsplit('/')
                        .next()
                        .unwrap_or(preview_path)
                        .to_owned();
                    blocks.push(ContentBlock::resource_link(
                        Resource::new(&url, name)
                            .with_description(format!(
                                "Preview of SceneWorks asset {} from job {job_id}",
                                asset.get("id").and_then(Value::as_str).unwrap_or("?")
                            ))
                            .with_mime_type("image/png"),
                    ));
                    url
                });
            let mut summary = json!({
                "id": asset.get("id").cloned().unwrap_or(Value::Null),
                "type": asset.get("type").cloned().unwrap_or(Value::Null),
                "mimeType": mime_type,
                "url": url,
                "relativeUrl": relative_url,
                "workflowPolicy": asset_workflow_policy,
            });
            if let Some(tensor) = asset.get("tensor") {
                summary["tensor"] = tensor.clone();
                summary["seed"] = asset
                    .pointer("/recipe/seed")
                    .cloned()
                    .unwrap_or(Value::Null);
                if let Some(path) = asset
                    .pointer("/extra/workflowCompanion/path")
                    .and_then(Value::as_str)
                {
                    let relative = format!(
                        "/api/v1/projects/{project_id}/files/{}?ticket={ticket}",
                        encode_media_path(path)
                    );
                    let companion_url = format!("{link_base}{relative}");
                    blocks.push(ContentBlock::resource_link(Resource::new(&companion_url,"Portable MOSS edit workflow").with_mime_type("application/json").with_description("Bounded WorkflowShare JSON companion. Exact NPY inputs must be reacquired before replay.")));
                    summary["workflowCompanion"] = json!({"url":companion_url,"relativeUrl":relative,"sha256":asset.pointer("/extra/workflowCompanion/sha256")});
                }
            }
            if let (Some(object), Some(preview_url)) = (summary.as_object_mut(), preview_url) {
                object.insert("previewUrl".to_owned(), Value::String(preview_url));
            }
            summary_assets.push(summary);
        }
        blocks.push(ContentBlock::json(json!({
            "jobId": job_id,
            "projectId": project_id,
            "status": "completed",
            "assets": summary_assets,
            "ticketExpiresInSeconds": expires_in_seconds,
            "note": format!(
                "Each url embeds a short-lived media ticket — download promptly \
                 (call get_job_result again for fresh links). The urls use the base \
                 \"{link_base}\" (derived from the host you used to reach this MCP \
                 server, so they should be directly fetchable); if that base is not \
                 reachable, apply relativeUrl to the base you use to reach /mcp \
                 (everything before /mcp). Each asset's workflowPolicy reports the \
                 requested handling without claiming metadata was present."
            ),
        }))?);
        Ok(CallToolResult::success(blocks))
    }
}

/// Sends MCP progress notifications for JobSnapshot polls, deduplicated on
/// (percent, stage) so a queued job doesn't spam identical updates. A `None`
/// token (client sent no progressToken) makes every call a no-op. Notification
/// failures are ignored — progress is advisory, never worth failing the job for.
struct ProgressReporter {
    peer: Peer<RoleServer>,
    token: Option<ProgressToken>,
    last: Option<(u32, String)>,
}

impl ProgressReporter {
    fn new(peer: Peer<RoleServer>, token: Option<ProgressToken>) -> Self {
        Self {
            peer,
            token,
            last: None,
        }
    }

    async fn report(&mut self, job: &Value) {
        let Some(token) = &self.token else {
            return;
        };
        let (percent, message) = job_progress(job);
        let key = (percent, message.clone());
        if self.last.as_ref() == Some(&key) {
            return;
        }
        self.last = Some(key);
        let _ = self
            .peer
            .notify_progress(
                ProgressNotificationParam::new(token.clone(), f64::from(percent))
                    .with_total(100.0)
                    .with_message(message),
            )
            .await;
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for SceneWorksMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "SceneWorks local generation studio. Use list_projects for project ids, \
             list_models for the generation model catalog (model ids + job defaults), and \
             list_loras for LoRA adapters compatible with a model family. generate_image \
             blocks until the images are ready; video runs minutes, so use \
             submit_video_job, poll get_job_status, then get_job_result for ticketed \
             download links (get_job_status/get_job_result work for image jobs too). \
             YuE2 score tools (yue2_*) inspect native ABC scores, apply one bounded, \
             invariant-checked edit per new version, and persist A/B listening comparisons; \
             yue2_render_score_version / yue2_cover_score_version queue a render (after the \
             user has accepted YuE2's noncommercial licence in SceneWorks) and yue2_get_render \
             polls it; rendering a version regenerates the whole recording.",
        )
    }
}

/// A tool result whose single content block is the compact JSON payload. Plain
/// text-JSON (not `structured_content`) for the widest MCP-client compatibility.
fn json_result(value: Value) -> Result<CallToolResult, ErrorData> {
    Ok(CallToolResult::success(vec![ContentBlock::json(&value)?]))
}

/// Surface an API failure as a JSON-RPC internal error; the Display impl already
/// includes the upstream status + detail, and never the token.
fn api_error(error: ApiClientError) -> ErrorData {
    let data = match &error {
        ApiClientError::Api { detail, .. } => serde_json::from_str::<Value>(detail)
            .ok()
            .filter(Value::is_object),
        _ => None,
    };
    let message = data
        .as_ref()
        .and_then(|body| body.get("detail"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| error.to_string());
    match &error {
        ApiClientError::Api { status, .. } if *status == reqwest::StatusCode::BAD_REQUEST => {
            ErrorData::invalid_params(message, data)
        }
        _ => ErrorData::internal_error(message, data),
    }
}

/// A domain failure (failed/canceled job, timeout) as a tool-level error result
/// — `isError: true` with a plain-text explanation — so the calling LLM sees a
/// message it can react to, rather than a raw JSON-RPC protocol error.
fn tool_error(message: String) -> Result<CallToolResult, ErrorData> {
    Ok(CallToolResult::error(vec![ContentBlock::text(message)]))
}

/// Keep ReplayUnavailable's machine-readable reason and field intact across
/// MCP instead of turning a domain refusal into a JSON-RPC transport error.
fn replay_tool_error(error: ApiClientError) -> Result<CallToolResult, ErrorData> {
    if let ApiClientError::Api { detail, .. } = &error {
        if let Ok(value) = serde_json::from_str::<Value>(detail) {
            if value.get("code").and_then(Value::as_str) == Some("replay_unavailable") {
                return Ok(CallToolResult::error(vec![ContentBlock::json(&value)?]));
            }
        }
    }
    Err(api_error(error))
}

/// Map `generate_image` args onto the `ImageJobRequest` wire shape (camelCase).
/// Only provided fields are emitted so the API's serde defaults apply; `count`
/// deliberately defaults to 1 (see [`GenerateImageArgs`]). The tool-facing
/// `"generate"` mode maps to the API's `"text_to_image"`.
pub(crate) fn image_job_body(args: &GenerateImageArgs) -> Result<Value, String> {
    let mode = match args.mode.as_deref().map(str::trim).unwrap_or("generate") {
        "" | "generate" | "text_to_image" => "text_to_image",
        "edit_image" => "edit_image",
        other => {
            return Err(format!(
                "unsupported mode \"{other}\": use \"generate\" or \"edit_image\""
            ))
        }
    };
    if mode == "edit_image"
        && args.source_asset_id.is_none()
        && args
            .reference_asset_ids
            .as_deref()
            .is_none_or(|ids| ids.is_empty())
    {
        return Err(
            "edit_image mode requires a sourceAssetId (or referenceAssetIds for a \
             multi-reference edit)"
                .to_owned(),
        );
    }
    let mut body = Map::new();
    body.insert("projectId".to_owned(), json!(args.project_id));
    if let Some(version) = args.options_schema_version {
        body.insert("optionsSchemaVersion".to_owned(), json!(version));
    }
    body.insert("mode".to_owned(), json!(mode));
    body.insert("prompt".to_owned(), json!(args.prompt));
    body.insert("count".to_owned(), json!(args.count.unwrap_or(1)));
    let optional = [
        ("appearance", args.appearance.clone()),
        (
            "negativePrompt",
            args.negative_prompt.as_ref().map(|v| json!(v)),
        ),
        ("model", args.model.as_ref().map(|v| json!(v))),
        ("seed", args.seed.map(|v| json!(v))),
        ("width", args.width.map(|v| json!(v))),
        ("height", args.height.map(|v| json!(v))),
        ("stylePreset", args.style_preset.as_ref().map(|v| json!(v))),
        ("loras", args.loras.as_ref().map(|v| json!(v))),
        ("characterId", args.character_id.as_ref().map(|v| json!(v))),
        (
            "sourceAssetId",
            args.source_asset_id.as_ref().map(|v| json!(v)),
        ),
        (
            "referenceAssetId",
            args.reference_asset_id.as_ref().map(|v| json!(v)),
        ),
        (
            "referenceAssetIds",
            args.reference_asset_ids.as_ref().map(|v| json!(v)),
        ),
        ("maskAssetId", args.mask_asset_id.as_ref().map(|v| json!(v))),
        (
            "refModIds",
            args.ref_mod_ids.as_deref().map(ref_mod_ids_json),
        ),
        (
            "refModComposition",
            args.ref_mod_composition.clone().map(Value::Object),
        ),
        (
            "prompts",
            args.prompts
                .as_ref()
                .filter(|prompts| !prompts.is_empty())
                .map(|v| json!(v)),
        ),
    ];
    for (key, value) in optional {
        if let Some(value) = value {
            body.insert(key.to_owned(), value);
        }
    }
    let explicit = [
        ("mossImageAdvanced", args.moss_image_advanced.clone()),
        ("mossImage", args.moss_image.clone()),
        ("mossImageEdit", args.moss_image_edit.clone()),
        ("steps", args.steps.map(|v| json!(v))),
        ("guidanceScale", args.guidance_scale.map(|v| json!(v))),
        ("sampler", args.sampler.as_ref().map(|v| json!(v))),
        ("schedulerShift", args.scheduler_shift.map(|v| json!(v))),
        ("cfgInterval", args.cfg_interval.map(|v| json!(v))),
        (
            "captionOverflow",
            args.caption_overflow.as_ref().map(|v| json!(v)),
        ),
    ]
    .into_iter()
    .filter_map(|(key, value)| value.map(|value| (key.to_owned(), value)));
    let mut advanced = args.advanced.clone().unwrap_or_default();
    advanced.extend(explicit);
    if !advanced.is_empty() {
        body.insert("advanced".to_owned(), Value::Object(advanced));
    }
    // The same strict parser used by REST validates authored options and unsupported combinations.
    // It leaves omitted values for the API's model-aware defaults and never invents a receipt.
    if args.moss_image_edit.is_some() || args.moss_image_advanced.is_some() {
        sceneworks_core::moss_image::native_request(&body, &Default::default())?;
    }
    Ok(Value::Object(body))
}

/// Every `mode` string [`video_job_body`] accepts, in the order the menu presents them (sc-19576).
///
/// It exists so the unsupported-mode error can BUILD its menu instead of restating it: the
/// hand-typed menu was already one mode stale when this const was added, which is the same
/// "a message asserts what the code does not do" defect the five missing modes were.
///
/// It is NOT the source of truth for what is reachable — the `match` below is, and its arms are
/// what `video_job_body_reaches_every_mode_the_api_admits` drives to collect the emitted wire
/// modes. A name here with no arm would be an invisible lie, so that test calls the real mapper
/// for every entry rather than trusting this list.
pub(crate) const VIDEO_TOOL_MODES: &[&str] = &[
    "generate",
    "reference",
    "extend",
    "bridge",
    "person_replace",
    // sc-19576: the five wire modes `VIDEO_JOB_MODES` admitted and this tool could not reach. They
    // take their WIRE names rather than new task-level aliases — `generate` / `reference` /
    // `extend` / `bridge` / `person_replace` earned their aliases by being the shapes an agent asks
    // for in plain language, while these five have no shorter honest name than the mode itself, and
    // inventing one would put a second vocabulary between the agent and the `capabilities` array
    // `list_models` reports.
    "video_to_video",
    "reference_video_to_video",
    "multi_video_to_video",
    "ads2v",
    "animate_character",
];

/// Map `submit_video_job` args onto the `VideoJobRequest` wire shape (camelCase). The tool's
/// task-level modes map to the API's wire modes — `generate` picks `text_to_video` /
/// `image_to_video` / `first_last_frame` from the provided image assets — and the mode-specific
/// required assets are checked here so a bad call fails fast with a precise message instead of a
/// submitted-then-rejected job. Only provided optional fields are emitted so the API's serde
/// defaults stay authoritative.
///
/// Every required-asset check below mirrors the corresponding arm of `validate_video_job`
/// (`apps/rust-api/src/lib.rs`). Mirroring, not replacing: the API arm still runs, and the
/// per-model half (which media a given model actually takes, and how many) stays on the model's
/// declared caps at enqueue.
pub(crate) fn video_job_body(args: &SubmitVideoJobArgs) -> Result<Value, String> {
    let mode = match args.mode.as_deref().map(str::trim).unwrap_or("generate") {
        "" | "generate" => {
            if args.last_frame_asset_id.is_some() {
                if args.source_asset_id.is_none() {
                    return Err(
                        "generate mode with a lastFrameAssetId also needs a sourceAssetId \
                         (the first frame)"
                            .to_owned(),
                    );
                }
                "first_last_frame"
            } else if args.source_asset_id.is_some() {
                "image_to_video"
            } else {
                "text_to_video"
            }
        }
        // sc-17161 made `reference_to_video` reachable — it is Ref2VA's ONLY mode, and the mode
        // the `referenceAudioAssetIds` field sc-17160 added exists to feed, so the field was
        // reachable while the mode that consumes it was not.
        //
        // sc-19574 corrected WHICH sets are legal. sc-17161 mirrored `validate_video_job`'s
        // then-current "at least one reference of ANY kind", audio alone included. The reference
        // implementation says otherwise, in a docstring and in an assertion: diffusers `MiniMaxH3`
        // documents `MiniMaxH3AudioReference` as "never on its own … It never reaches the
        // conditioner", and `before_encoder.py` raises on `set(kinds) == {"audio"}`. An audio-only
        // set leaves the VISUAL stream unconditioned; the worker refuses it (sc-19508) and the API
        // now 400s it, so this refuses it first — which is the whole point of checking here.
        //
        // The rule is `sceneworks_core::video_request::classify_reference_set`, shared with the API
        // and the worker; only the wording is this tool's.
        "reference" => {
            let count = |ids: &Option<Vec<String>>| ids.as_deref().map_or(0, <[String]>::len);
            // SW-6060: a catalog MiniMax-H3 entry is judged by the shared composition rule below
            // (the reference entry renders text-only and keyframe compositions too).
            let h3 = args
                .model
                .as_deref()
                .is_some_and(sceneworks_core::options::h3_composition::is_minimax_h3_catalog_model);
            if !h3
                && classify_reference_set_with_ref_mods(
                    count(&args.reference_asset_ids),
                    count(&args.source_clip_asset_ids),
                    count(&args.reference_audio_asset_ids),
                    // Only RefMods the engine keeps (strength > 0, on the axis side the
                    // composition selects, with a non-zero retention) are references.
                    args.ref_mod_ids.as_deref().map_or(0, |ids| {
                        let composition = args.ref_mod_composition.clone().map(Value::Object);
                        sceneworks_core::refmod::contributing_ref_mod_count(
                            &ids.iter()
                                .map(RefModSelectionArg::selection)
                                .collect::<Vec<_>>(),
                            composition.as_ref(),
                        )
                    }),
                ) != ReferenceSetVerdict::Conditionable
            {
                return Err(
                    "reference mode requires at least one referenceAssetIds, sourceClipAssetIds \
                     or refModIds entry — an audio reference conditions the soundtrack and cannot be the only \
                     reference"
                        .to_owned(),
                );
            }
            "reference_to_video"
        }
        "extend" => {
            if args.source_clip_asset_id.is_none() {
                return Err(
                    "extend mode requires a sourceClipAssetId (the clip to continue)".to_owned(),
                );
            }
            "extend_clip"
        }
        "bridge" => {
            if args.source_clip_asset_id.is_none() || args.bridge_right_clip_asset_id.is_none() {
                return Err(
                    "bridge mode requires a sourceClipAssetId (left clip) and a \
                     bridgeRightClipAssetId (right clip)"
                        .to_owned(),
                );
            }
            "video_bridge"
        }
        "person_replace" => {
            if args.source_clip_asset_id.is_none() {
                return Err(
                    "person_replace mode requires a sourceClipAssetId (the clip to edit)"
                        .to_owned(),
                );
            }
            if args.person_track_id.is_none() {
                return Err(
                    "person_replace mode requires a personTrackId (the person to replace)"
                        .to_owned(),
                );
            }
            if args.character_id.is_none() {
                return Err(
                    "person_replace mode requires a characterId (the replacement Character)"
                        .to_owned(),
                );
            }
            "replace_person"
        }
        // ---- sc-19576: the five modes `VIDEO_JOB_MODES` admitted and this tool could not reach.
        // Each carries the required-asset check from its own `validate_video_job` arm, so the tool
        // keeps its fail-fast contract instead of shipping a name whose every payload 400s — a
        // mode you can NAME but cannot submit a valid payload for is not reachable.
        "video_to_video" => {
            if args.source_clip_asset_id.is_none() {
                return Err(
                    "video_to_video mode requires a sourceClipAssetId (the clip to edit)"
                        .to_owned(),
                );
            }
            "video_to_video"
        }
        "reference_video_to_video" => {
            if args.source_clip_asset_id.is_none() {
                return Err(
                    "reference_video_to_video mode requires a sourceClipAssetId (the clip to edit)"
                        .to_owned(),
                );
            }
            if args
                .reference_asset_ids
                .as_deref()
                .is_none_or(<[String]>::is_empty)
            {
                return Err(
                    "reference_video_to_video mode requires at least one referenceAssetIds entry"
                        .to_owned(),
                );
            }
            "reference_video_to_video"
        }
        // mv2v blends the PLURAL `sourceClipAssetIds`, not the singular slot the edit modes use —
        // two fields with confusingly similar names, and the API counts the plural one.
        "multi_video_to_video" => {
            if args
                .source_clip_asset_ids
                .as_deref()
                .map_or(0, <[String]>::len)
                < 2
            {
                return Err(
                    "multi_video_to_video mode requires at least two sourceClipAssetIds entries \
                     (the clips to blend)"
                        .to_owned(),
                );
            }
            "multi_video_to_video"
        }
        "ads2v" => {
            if args.source_clip_asset_id.is_none() {
                return Err("ads2v mode requires a sourceClipAssetId (the clip to edit)".to_owned());
            }
            if args.reference_clip_asset_id.is_none() {
                return Err(
                    "ads2v mode requires a referenceClipAssetId (the reference video)".to_owned(),
                );
            }
            if args
                .reference_asset_ids
                .as_deref()
                .is_none_or(<[String]>::is_empty)
            {
                return Err("ads2v mode requires at least one referenceAssetIds entry".to_owned());
            }
            "ads2v"
        }
        // The character is `referenceAssetIds[0]` (preferred) or the i2v `sourceAssetId`; the
        // motion is `sourceClipAssetId`. Both halves are hard engine inputs.
        "animate_character" => {
            if args.source_clip_asset_id.is_none() {
                return Err(
                    "animate_character mode requires a sourceClipAssetId (the driving video)"
                        .to_owned(),
                );
            }
            if args
                .reference_asset_ids
                .as_deref()
                .is_none_or(<[String]>::is_empty)
                && args.source_asset_id.is_none()
            {
                return Err(
                    "animate_character mode requires a reference character image \
                     (referenceAssetIds or sourceAssetId)"
                        .to_owned(),
                );
            }
            "animate_character"
        }
        other => {
            // The menu is BUILT from `VIDEO_TOOL_MODES`, never retyped: the hand-written one was
            // already a mode stale, and a caller told to use a mode set that omits the one it needs
            // is worse off than one told nothing.
            let menu = VIDEO_TOOL_MODES
                .iter()
                .map(|mode| format!("\"{mode}\""))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!("unsupported mode \"{other}\": use {menu}"));
        }
    };
    let mut body = Map::new();
    body.insert("projectId".to_owned(), json!(args.project_id));
    if let Some(version) = args.options_schema_version {
        body.insert("optionsSchemaVersion".to_owned(), json!(version));
    }
    body.insert("mode".to_owned(), json!(mode));
    body.insert("prompt".to_owned(), json!(args.prompt));
    let optional = [
        (
            "negativePrompt",
            args.negative_prompt.as_ref().map(|v| json!(v)),
        ),
        ("model", args.model.as_ref().map(|v| json!(v))),
        ("duration", args.duration.map(|v| json!(v))),
        ("fps", args.fps.map(|v| json!(v))),
        ("width", args.width.map(|v| json!(v))),
        ("height", args.height.map(|v| json!(v))),
        ("quality", args.quality.as_ref().map(|v| json!(v))),
        ("seed", args.seed.map(|v| json!(v))),
        ("loras", args.loras.as_ref().map(|v| json!(v))),
        ("characterId", args.character_id.as_ref().map(|v| json!(v))),
        (
            "sourceAssetId",
            args.source_asset_id.as_ref().map(|v| json!(v)),
        ),
        (
            "lastFrameAssetId",
            args.last_frame_asset_id.as_ref().map(|v| json!(v)),
        ),
        (
            "sourceClipAssetId",
            args.source_clip_asset_id.as_ref().map(|v| json!(v)),
        ),
        (
            "bridgeRightClipAssetId",
            args.bridge_right_clip_asset_id.as_ref().map(|v| json!(v)),
        ),
        (
            "referenceAssetIds",
            args.reference_asset_ids.as_ref().map(|v| json!(v)),
        ),
        (
            "sourceClipAssetIds",
            args.source_clip_asset_ids.as_ref().map(|v| json!(v)),
        ),
        (
            "referenceAudioAssetIds",
            args.reference_audio_asset_ids.as_ref().map(|v| json!(v)),
        ),
        (
            "refModIds",
            args.ref_mod_ids.as_deref().map(ref_mod_ids_json),
        ),
        // SW-6059: the request-level composition, unchanged.
        (
            "refModComposition",
            args.ref_mod_composition.clone().map(Value::Object),
        ),
        (
            "referenceClipAssetId",
            args.reference_clip_asset_id.as_ref().map(|v| json!(v)),
        ),
        (
            "personTrackId",
            args.person_track_id.as_ref().map(|v| json!(v)),
        ),
        (
            "replacementMode",
            args.replacement_mode.as_ref().map(|v| json!(v)),
        ),
    ];
    for (key, value) in optional {
        if let Some(value) = value {
            body.insert(key.to_owned(), value);
        }
    }
    // `steps` rides in `advanced`, which is a verbatim passthrough map — `requested_steps` reads
    // `advanced.steps` and nothing else, so a top-level key would be silently dropped. Emitted
    // only when the caller named one, so an omitted step count still means "the model's own
    // default" rather than a blanket this tool invented (the same rule the optional keys follow).
    let mut advanced = Map::new();
    if let Some(steps) = args.steps {
        advanced.insert("steps".to_owned(), json!(steps));
    }
    // SW-6060: the MiniMax-H3 continuation guide, in the `advanced` keys the API and worker read.
    if let Some(frames) = args.motion_anchor_frames {
        advanced.insert("motionAnchorFrames".to_owned(), json!(frames));
    }
    if let Some(trim) = args.trim_overlap {
        advanced.insert("trimOverlap".to_owned(), json!(trim));
    }
    // SW-7523: CFG and NAG ride in the `advanced` keys the API validates and the worker binds.
    if let Some(guidance) = args.guidance_scale {
        advanced.insert("guidanceScale".to_owned(), json!(guidance));
    }
    if let Some(nag) = args.nag.as_ref().filter(|value| !value.is_null()) {
        advanced.insert(
            sceneworks_core::options::nag::NAG_KEY.to_owned(),
            nag.clone(),
        );
    }
    if !advanced.is_empty() {
        body.insert("advanced".to_owned(), Value::Object(advanced));
    }
    // SW-6060: a catalog MiniMax-H3 request is refused here by the SAME composition rule the API,
    // the scheduler and the worker run (the frame-count half waits for the API's resolved
    // duration), so the tool never submits a request every other layer would refuse.
    if let Some(model) = args.model.as_deref() {
        if sceneworks_core::options::h3_composition::is_minimax_h3_catalog_model(model) {
            if let Some(error) =
                sceneworks_core::options::h3_composition::minimax_h3_composition_error(
                    &sceneworks_core::options::h3_composition::MinimaxH3Composition::from_payload(
                        &body, None,
                    ),
                )
            {
                return Err(error);
            }
        }
    }
    Ok(Value::Object(body))
}

/// The compact, job-type-agnostic status view of a JobSnapshot the polling
/// tools return: identity + status/stage/progress/eta plus the error when the
/// job failed. Works identically for video and image jobs.
pub(crate) fn compact_job_status(job: &Value) -> Value {
    let mut out = Map::new();
    if let Some(id) = job.get("id").filter(|id| !id.is_null()) {
        out.insert("jobId".to_owned(), id.clone());
    }
    copy_keys(
        job,
        &[
            "type",
            "status",
            "projectId",
            "stage",
            "message",
            "etaSeconds",
            "elapsedSeconds",
            "error",
            "createdAt",
            "completedAt",
        ],
        &mut out,
    );
    // Drop empty message/stage strings — they carry no information for an LLM.
    for key in ["message", "stage"] {
        if out.get(key).and_then(Value::as_str) == Some("") {
            out.remove(key);
        }
    }
    let (percent, _) = job_progress(job);
    out.insert("progressPercent".to_owned(), json!(percent));
    Value::Object(out)
}

/// A job's failure detail for error surfaces (failed status), with a stable
/// fallback when the worker recorded nothing.
pub(crate) fn job_error_detail(job: &Value) -> &str {
    job.get("error")
        .and_then(Value::as_str)
        .filter(|error| !error.is_empty())
        .unwrap_or("the worker reported no error detail")
}

/// Validate a caller-supplied job id before splicing it into a `/api/v1/jobs/…`
/// path: SceneWorks ids are `job_<hex uuid>`-shaped, so anything outside
/// `[A-Za-z0-9_-]` (path separators, query metacharacters …) is rejected.
pub(crate) fn valid_job_id(job_id: &str) -> Result<&str, String> {
    let job_id = job_id.trim();
    if !sceneworks_core::ids::is_safe_id(job_id) {
        return Err(format!(
            "\"{job_id}\" is not a valid job id (expected letters, digits, '-' or '_')"
        ));
    }
    Ok(job_id)
}

/// Best-effort mime type for a result download link: the asset sidecar's
/// recorded `file.mimeType` wins, then the file extension; `None` (omit the
/// field) when neither identifies the media — a link stays useful without one.
pub(crate) fn media_mime_type(path: &str, sidecar_mime: Option<&str>) -> Option<String> {
    if let Some(mime) = sidecar_mime.map(str::trim).filter(|mime| !mime.is_empty()) {
        return Some(mime.to_owned());
    }
    let extension = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let mime = match extension.as_str() {
        "mp4" | "m4v" => "video/mp4",
        "webm" => "video/webm",
        "mov" => "video/quicktime",
        "mkv" => "video/x-matroska",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        _ => return None,
    };
    Some(mime.to_owned())
}

/// The absolute base (`scheme://authority`) a returned ticket URL should use so
/// the CALLING client can fetch it (sc-10290): prefer what the client actually
/// used to reach `/mcp` — `X-Forwarded-Host` then `Host` for the authority (with
/// the request-target authority as a last resort), and `X-Forwarded-Proto` then
/// the request scheme (default `http`) for the scheme. Returns `None` when no
/// authority is available, so the caller falls back to the configured API base.
pub(crate) fn request_base_url(
    headers: &http::HeaderMap,
    uri: &http::Uri,
    allowed_hosts: &[String],
) -> Option<String> {
    if let Some(raw_forwarded) = header_str(headers, "x-forwarded-host") {
        let authority = first_csv(raw_forwarded);
        if !crate::forwarded_authority_is_allowed(authority, allowed_hosts) {
            // Deliberately fall back to SCENEWORKS_API_URL rather than silently
            // reflecting the proxy's internal Host when its public authority is
            // not configured.
            return None;
        }
        let scheme = header_str(headers, "x-forwarded-proto")
            .map(first_csv)
            .map(str::to_ascii_lowercase)
            .filter(|scheme| matches!(scheme.as_str(), "http" | "https"))?;
        return Some(format!("{scheme}://{authority}"));
    }

    let raw_authority = header_str(headers, "host")
        .or_else(|| uri.authority().map(http::uri::Authority::as_str))?;
    let authority = http::uri::Authority::try_from(raw_authority.trim()).ok()?;
    let scheme = uri
        .scheme_str()
        .filter(|scheme| matches!(*scheme, "http" | "https"))
        .unwrap_or("http");
    Some(format!("{scheme}://{authority}"))
}

/// A request header as a trimmed, non-empty `&str` (ASCII values only).
fn header_str<'a>(headers: &'a http::HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// The first entry of a possibly comma-separated forwarded header, trimmed — a
/// proxy chain sets e.g. `X-Forwarded-Host: client-host, inner-host`.
fn first_csv(value: &str) -> &str {
    value.split(',').next().unwrap_or(value).trim()
}

/// Keep an asset for the inline result: image-typed (or untyped legacy) records.
fn is_image_asset(asset: &Value) -> bool {
    match asset.get("type").and_then(Value::as_str) {
        Some(media_type) => media_type == "image",
        None => true,
    }
}

/// Percent-encode each segment of a project-relative media path for splicing into
/// a `/files/*relative_path` URL, preserving the `/` separators (sc-10279).
/// Generated media paths are slug-safe today, so this is byte-identical for them;
/// it defends a future path segment containing a space, `%`, `#`, or `?` from
/// silently mis-resolving. The set is the URL path percent-encode set plus `%`
/// itself (the input is a raw filesystem path, not an already-escaped URL).
pub(crate) fn encode_media_path(path: &str) -> String {
    path.split('/')
        .map(encode_path_segment)
        .collect::<Vec<_>>()
        .join("/")
}

/// Project identifiers are filesystem and URL route identifiers, not arbitrary path segments.
/// Match the core store's safe-id contract before interpolating a job-supplied id into either the
/// inline file request or a ticket-bearing result URL. Rejecting `%` also prevents a downstream
/// decoder from turning single- or double-encoded traversal into route separators.
pub(crate) fn valid_project_id(project_id: &str) -> bool {
    sceneworks_core::ids::is_safe_id(project_id)
}

/// Percent-encode one untrusted media-path segment.
fn encode_path_segment(segment: &str) -> String {
    use percent_encoding::{utf8_percent_encode, AsciiSet, CONTROLS};
    const SEGMENT: &AsciiSet = &CONTROLS
        .add(b' ')
        .add(b'"')
        .add(b'#')
        .add(b'%')
        .add(b'/')
        .add(b'<')
        .add(b'>')
        .add(b'?')
        .add(b'`')
        .add(b'{')
        .add(b'}');
    utf8_percent_encode(segment, SEGMENT).to_string()
}

/// The project-relative media path of a result asset, normalized for the
/// `/files/*relative_path` route: prefers the sidecar's `file.path`, falls back
/// to a top-level `path`, rejects absolute, parent and encoded traversal paths.
pub(crate) fn asset_media_path(asset: &Value) -> Option<String> {
    let path = asset
        .pointer("/file/path")
        .and_then(Value::as_str)
        .or_else(|| asset.get("path").and_then(Value::as_str))?;
    // Legacy Windows sidecars may use native separators; preserve relative nested filenames,
    // while refusing leading roots, drive prefixes and parent components after normalization.
    let normalized = path.replace('\\', "/");
    let path = normalized.as_str();
    sceneworks_core::safe_path::portable_relative_path_parts(path).ok()?;
    // Decode nested percent escapes with a stack: each reduction removes two bytes, so even
    // deeply encoded hostile paths are checked in linear time. Retain the original filename.
    let mut decoded = Vec::with_capacity(path.len());
    for byte in path.bytes() {
        decoded.push(byte);
        while decoded.len() >= 3 {
            let end = decoded.len();
            if decoded[end - 3] != b'%' {
                break;
            }
            let Some(high) = (decoded[end - 2] as char).to_digit(16) else {
                break;
            };
            let Some(low) = (decoded[end - 1] as char).to_digit(16) else {
                break;
            };
            decoded.truncate(end - 3);
            decoded.push((high * 16 + low) as u8);
        }
    }
    if decoded.iter().filter(|&&byte| byte == b'/').count()
        != path.bytes().filter(|&byte| byte == b'/').count()
    {
        return None;
    }
    sceneworks_core::safe_path::portable_relative_path_parts(&String::from_utf8_lossy(&decoded))
        .ok()?;
    Some(path.to_owned())
}

/// The mime type for an inline image block: the asset sidecar's recorded
/// `file.mimeType` wins, then the file extension, then the file route's
/// `Content-Type` header; `image/png` as the final fallback (the worker's own
/// default). Non-image values are skipped — an ImageContent block must be
/// renderable.
pub(crate) fn image_mime_type(
    path: &str,
    sidecar_mime: Option<&str>,
    header_mime: Option<&str>,
) -> String {
    if let Some(mime) = sidecar_mime.filter(|mime| mime.starts_with("image/")) {
        return mime.to_owned();
    }
    let extension = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let from_extension = match extension.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        "bmp" => Some("image/bmp"),
        _ => None,
    };
    if let Some(mime) = from_extension {
        return mime.to_owned();
    }
    if let Some(mime) = header_mime.filter(|mime| mime.starts_with("image/")) {
        return mime.to_owned();
    }
    "image/png".to_owned()
}

/// (percent 0..=100, human message) for a JobSnapshot poll. `progress` is the
/// contract's 0..1 fraction; the message is "stage" or "stage: message".
pub(crate) fn job_progress(job: &Value) -> (u32, String) {
    let fraction = job
        .get("progress")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let percent = (fraction * 100.0).round() as u32;
    let stage = job
        .get("stage")
        .and_then(Value::as_str)
        .filter(|stage| !stage.is_empty())
        .unwrap_or("queued");
    let message = job
        .get("message")
        .and_then(Value::as_str)
        .filter(|message| !message.is_empty());
    let message = match message {
        Some(detail) => format!("{stage}: {detail}"),
        None => stage.to_owned(),
    };
    (percent, message)
}

/// Map an API array response item-by-item; anything non-array (defensive — the
/// routes today always return arrays) passes through unchanged so a future shape
/// change degrades to "verbose" rather than "wrong".
fn compact_array(value: &Value, compact_one: impl Fn(&Value) -> Value) -> Value {
    match value.as_array() {
        Some(items) => Value::Array(items.iter().map(compact_one).collect()),
        None => value.clone(),
    }
}

/// Copy the given top-level keys, skipping absent/null ones.
fn copy_keys(item: &Value, keys: &[&str], out: &mut Map<String, Value>) {
    for key in keys {
        if let Some(value) = item.get(*key).filter(|value| !value.is_null()) {
            out.insert((*key).to_owned(), value.clone());
        }
    }
}

pub(crate) fn compact_projects(projects: &Value) -> Value {
    compact_array(projects, |project| {
        let mut out = Map::new();
        copy_keys(project, &["id", "name", "createdAt"], &mut out);
        Value::Object(out)
    })
}

pub(crate) fn compact_models(models: &Value) -> Value {
    compact_array(models, |model| {
        let mut out = Map::new();
        copy_keys(
            model,
            &[
                "id",
                "name",
                "family",
                "type",
                "capabilities",
                "installState",
                "gated",
                "defaults",
                // Usage terms (sc-22988 E2): an agent picking a model must see that it is
                // noncommercial / experimental, whether commercial use is eligible (and the
                // alternatives when it is not), where the licence lives and that the user must
                // accept it before it runs.
                "nonCommercial",
                "experimental",
                "commercialUse",
                "licenseUrl",
                "requiresLicenseAcknowledgment",
                // The imported-checkpoint product surface (sc-26687). An agent that can only see
                // `capabilities` cannot tell an imported fine-tune from a builtin, cannot see which
                // native backend will claim it, and has no way to know the assembly is incomplete
                // before submitting a job that will never run. `supportedOperations` is the
                // EXPLICIT task contract (for MiniMax-H3 it is derived from the declared
                // fl2va/ref2va/hybrid partition), which is why it travels beside `capabilities`
                // rather than being folded into it.
                "importedSource",
                "supportedOperations",
                "supportedBackends",
                "componentReadiness",
                "repairActions",
            ],
            &mut out,
        );
        // NAG capability (SW-F405): `nag` on every NAG-capable model, plus a video model's
        // per-mode `nagModes` (the capability its requests are validated against, by mode) and,
        // for a model whose checkpoint variants differ, `nagVariants` (the facts of each variant
        // the `advanced` option named by `nagVariants.field` selects).
        for key in [
            sceneworks_core::options::nag::NAG_KEY,
            sceneworks_core::options::nag::NAG_MODES_KEY,
            sceneworks_core::options::nag::NAG_VARIANTS_KEY,
        ] {
            if let Some(value) = model.get(key).filter(|value| value.is_object()) {
                out.insert(key.to_owned(), value.clone());
            }
        }
        // The menus and floors a caller needs to build a request the enqueue gate ACCEPTS.
        // Resolutions were the only one carried before sc-17161, and that was survivable while
        // every video model took a continuous duration range. MiniMax-H3 is not that shape: its
        // fourteen `17n + 5` rungs are the only renderable lengths, its fps is a one-entry menu,
        // and its step floor is 2 — so an agent that could not see them would guess "6 seconds,
        // 25 fps" and get a 400 for every call. The download/footprint blocks stay on the full API
        // response; these are the request-shaping keys. The sampler menu and the image control
        // declarations joined them with sc-25681, when `generate_image` gained `sampler` /
        // `schedulerShift` / `cfgInterval` / `captionOverflow`: an off-menu value is a 400, so the
        // menu is request-shaping too.
        for (key, pointer) in [
            ("resolutions", "/limits/resolutions"),
            ("samplers", "/limits/samplers"),
            ("imageControls", "/image"),
            ("durations", "/limits/durations"),
            ("fps", "/limits/fps"),
            ("minSteps", "/limits/hardMinSteps"),
            ("maxReferenceAssets", "/limits/maxReferenceAssets"),
            ("maxSourceClipAssets", "/limits/maxSourceClipAssets"),
            ("maxReferenceAudioAssets", "/limits/maxReferenceAudioAssets"),
            ("maxRefMods", "/limits/maxRefMods"),
            (
                "maxCombinedReferenceAssets",
                "/limits/maxCombinedReferenceAssets",
            ),
        ] {
            if let Some(value) = model.pointer(pointer) {
                out.insert(key.to_owned(), value.clone());
            }
        }
        // An imported checkpoint runs on the MOSS policy its entry names.
        let policy_model = model
            .get("policyModel")
            .or_else(|| model.get("id"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        if sceneworks_core::moss_image::is_moss(policy_model) {
            out.insert("mossImageControls".to_owned(), json!({"defaultAcceleration":"off","accelerationAvailable":policy_model == "moss_image_sft","optionsSchema":sceneworks_core::moss_image::options_schema(),"conditionalPurposes":model.get("conditionalPurposes")}));
            out.insert("mossImageEditControls".to_owned(), json!({
                "mode":"edit_image", "available":model["capabilities"].as_array().is_some_and(|modes| modes.iter().any(|mode| mode == "edit_image" || mode == "image_edit")), "maxReferenceAssets":model.pointer("/limits/maxReferenceAssets").cloned().unwrap_or(json!(1)), "optionsSchema":sceneworks_core::moss_image::edit_options_schema(),
                "defaults":{"width":512,"height":512,"steps":30,"guidanceScale":4,"schedulerShift":5},
                "conditionalPurpose":"moss_image_edit", "componentId":"moss-image-edit",
                "conditionalPurposes":model.get("conditionalPurposes"),
                "advancedSchema":sceneworks_core::moss_image_advanced::schema(),
                "artifactUpload":"POST /api/v1/projects/:projectId/assets (multipart .npy)",
                "fixedPolicy":{"transformer":"bf16","textEncoder":"bf16 GPU / fp32 CPU","vaeAndReferenceEncode":"fp32","adapterStrength":1,"arbitraryQuantization":false},
                "weightsLicense":"unspecified"
            }));
        }
        // Licence-required UI attribution (sc-17227 §IV.2 / sc-17161). An MCP client renders the
        // model it used in ITS OWN interface, so the string has to travel with the catalog entry
        // rather than living only on SceneWorks' own screens.
        if let Some(attribution) = model.pointer("/ui/attribution") {
            out.insert("attribution".to_owned(), attribution.clone());
        }
        // Where the model's prompting guidance lives. Prompt shape is not generic across video
        // families — MiniMax-H3 generates its soundtrack from the same prompt, so an unprompted
        // soundscape is invented rather than absent — and an agent has no other way to find out.
        if let Some(guide) = model.pointer("/ui/promptGuide") {
            out.insert("promptGuide".to_owned(), guide.clone());
        }
        // A trained model's task identity (Iris full-model / depth / restoration exports): which
        // tool it serves (generate_image's `model`, estimate_depth's / restore_image's `irisModel`)
        // and the engine it runs on (whose LoRAs it accepts).
        if let Some(block) = model.get("trainedCheckpoint").and_then(Value::as_object) {
            let mut trained = Map::new();
            for key in ["task", "engineModel", "baseModel"] {
                if let Some(value) = block.get(key) {
                    trained.insert(key.to_owned(), value.clone());
                }
            }
            out.insert("trainedCheckpoint".to_owned(), Value::Object(trained));
        }
        // Which LoRA families this model accepts — pairs with list_loras.
        if let Some(families) = model.pointer("/loraCompatibility/families") {
            out.insert("loraFamilies".to_owned(), families.clone());
        }
        Value::Object(out)
    })
}

/// `create_ref_mod` / `preview_ref_mod` → the API creation body, checked first with the same shared
/// rules the API and worker apply (`sceneworks_core::refmod`): the inputs/mask/load shape and every
/// recipe bound. `name` is merged into the recipe; omitted recipe fields stay omitted so the API's
/// identity preset fills them. A refusal returns the shared message.
pub(crate) fn ref_mod_request_body(
    args: &CreateRefModArgs,
    require_name: bool,
) -> Result<Value, String> {
    use sceneworks_core::refmod::{
        normalize_recipe, preview_recipe, recipe_from_value, RefModSourcesSpec,
    };
    let mut recipe = match &args.recipe {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(recipe)) => recipe.clone(),
        Some(_) => return Err("recipe must be an object of RefMod extraction settings".to_owned()),
    };
    if let Some(name) = &args.name {
        recipe.insert("name".to_owned(), json!(name));
    }
    let recipe = Value::Object(recipe);
    let parsed = recipe_from_value(Some(&recipe)).map_err(|error| error.message)?;
    if require_name {
        normalize_recipe(&parsed).map_err(|error| error.message)?;
    } else {
        preview_recipe(&parsed).map_err(|error| error.message)?;
    }
    let mut body = Map::new();
    body.insert("inputs".to_owned(), json!(args.inputs));
    for (key, value) in [("mask", &args.mask), ("load", &args.load)] {
        if let Some(value) = value.as_ref().filter(|value| !value.is_null()) {
            body.insert(key.to_owned(), value.clone());
        }
    }
    let spec: RefModSourcesSpec = serde_json::from_value(Value::Object(body.clone()))
        .map_err(|error| format!("inputs/mask/load: {error}"))?;
    spec.validate().map_err(|error| error.message)?;
    body.insert("recipe".to_owned(), recipe);
    if let Some(scope) = &args.scope {
        sceneworks_core::refmod::RefModScope::parse(Some(scope)).map_err(|error| error.message)?;
        body.insert("scope".to_owned(), json!(scope));
    }
    Ok(Value::Object(body))
}

/// The API body of a RefMod batch, refused here by the same shape rules the API applies (no
/// datasets, more than 64, a repeated dataset, a perSource mask, an invalid recipe or scope).
pub(crate) fn ref_mod_batch_request_body(args: &CreateRefModBatchArgs) -> Result<Value, String> {
    use sceneworks_core::refmod::{
        preview_recipe, recipe_from_value, validate_refmod_batch_shape, RefModMaskSpec,
    };
    let mask: Option<RefModMaskSpec> = match args.mask.as_ref().filter(|mask| !mask.is_null()) {
        Some(mask) => {
            Some(serde_json::from_value(mask.clone()).map_err(|error| format!("mask: {error}"))?)
        }
        None => None,
    };
    let dataset_ids: Vec<&str> = args
        .items
        .iter()
        .map(|item| item.dataset_id.as_str())
        .collect();
    validate_refmod_batch_shape(&dataset_ids, mask.as_ref()).map_err(|error| error.message)?;
    let recipe = match &args.recipe {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(Value::Object(recipe)) => {
            let mut recipe = recipe.clone();
            recipe.remove("name");
            Value::Object(recipe)
        }
        Some(_) => return Err("recipe must be an object of RefMod extraction settings".to_owned()),
    };
    preview_recipe(&recipe_from_value(Some(&recipe)).map_err(|error| error.message)?)
        .map_err(|error| error.message)?;
    let mut body = Map::new();
    body.insert(
        "items".to_owned(),
        Value::Array(
            args.items
                .iter()
                .map(|item| {
                    let mut entry = json!({"datasetId": item.dataset_id});
                    if let Some(item_ids) = &item.item_ids {
                        entry["itemIds"] = json!(item_ids);
                    }
                    if let Some(name) = item.name.as_deref().filter(|name| !name.trim().is_empty())
                    {
                        entry["name"] = json!(name);
                    }
                    entry
                })
                .collect(),
        ),
    );
    if let Some(mask) = args.mask.as_ref().filter(|mask| !mask.is_null()) {
        body.insert("mask".to_owned(), mask.clone());
    }
    if let Some(load) = args.load.as_ref().filter(|load| !load.is_null()) {
        body.insert("load".to_owned(), load.clone());
    }
    body.insert("recipe".to_owned(), recipe);
    if let Some(scope) = &args.scope {
        sceneworks_core::refmod::RefModScope::parse(Some(scope)).map_err(|error| error.message)?;
        body.insert("scope".to_owned(), json!(scope));
    }
    Ok(Value::Object(body))
}

/// The largest export `export_ref_mod` accepts from the API: the RefMod bound plus header room.
const REF_MOD_EXPORT_MAX_BYTES: usize =
    sceneworks_core::refmod::REFMOD_MAX_IMPORT_BYTES as usize + 2 * 1024 * 1024;

/// `/api/v1/ref-mods/<id><suffix>[?projectId=…]`, refusing anything but a RefMod id and a safe
/// project id (the shared id rules).
pub(crate) fn ref_mod_route(
    ref_mod_id: &str,
    suffix: &str,
    project_id: Option<&str>,
) -> Result<String, String> {
    sceneworks_core::refmod::validate_refmod_id(ref_mod_id).map_err(|error| error.message)?;
    let mut route = format!("/api/v1/ref-mods/{ref_mod_id}{suffix}");
    if let Some(project_id) = project_id {
        if !valid_project_id(project_id) {
            return Err("invalid projectId".to_owned());
        }
        route.push_str(&format!("?projectId={project_id}"));
    }
    Ok(route)
}

/// The export route and whether it is the sidecar, with the API's own option spellings.
pub(crate) fn ref_mod_export_route(args: &ExportRefModArgs) -> Result<(String, bool), String> {
    let sidecar = match args.format.as_deref().unwrap_or("safetensors") {
        "safetensors" => false,
        "sidecar" => true,
        other => {
            return Err(format!(
                "format must be safetensors or sidecar, got '{other}'"
            ))
        }
    };
    let provenance = if args.strip_provenance.unwrap_or(false) {
        "strip"
    } else {
        "keep"
    };
    let format = if sidecar { "sidecar" } else { "safetensors" };
    let route = ref_mod_route(&args.ref_mod_id, "/export", args.project_id.as_deref())?;
    let separator = if route.contains('?') { '&' } else { '?' };
    Ok((
        format!("{route}{separator}provenance={provenance}&format={format}"),
        sidecar,
    ))
}

/// The shared shape rule's input for one MCP source.
fn ref_mod_source_shape(
    source: &RefModImportSourceArg,
) -> sceneworks_core::refmod::RefModImportSourceShape {
    sceneworks_core::refmod::RefModImportSourceShape {
        path: source.path.is_some(),
        file_name: source
            .file_name
            .as_deref()
            .is_some_and(|name| !name.trim().is_empty()),
        content: source.content_base64.is_some(),
        sidecar: source.sidecar_base64.is_some(),
        repo: source.repo.is_some(),
        revision: source.revision.is_some(),
        files: source.files.as_ref().map(Vec::len),
        source_url: source.source_url.is_some(),
        name: source.name.is_some(),
    }
}

/// `import_ref_mods` / `relink_ref_mod` → the API's JSON import body, refusing a malformed source
/// with the shared rules (the API's own messages: the source shape, and each repo file path)
/// before any request. Content is forwarded as given; the API validates every file with the
/// inference reader.
pub(crate) fn ref_mod_import_body(sources: &[RefModImportSourceArg]) -> Result<Value, String> {
    if sources.is_empty() {
        return Err("sources must list at least one RefMod".to_owned());
    }
    let mut out = Vec::with_capacity(sources.len());
    for source in sources {
        if let Some(message) =
            sceneworks_core::refmod::refmod_import_source_shape_error(ref_mod_source_shape(source))
        {
            return Err(message.to_owned());
        }
        for file in source.files.iter().flatten() {
            if let Some(message) = sceneworks_core::refmod::refmod_repo_file_error(file.trim()) {
                return Err(message);
            }
        }
        let mut entry = Map::new();
        for (key, value) in [
            ("path", &source.path),
            ("fileName", &source.file_name),
            ("contentBase64", &source.content_base64),
            ("sidecarBase64", &source.sidecar_base64),
            ("repo", &source.repo),
            ("revision", &source.revision),
            ("sourceUrl", &source.source_url),
            ("name", &source.name),
        ] {
            if let Some(value) = value {
                entry.insert(key.to_owned(), json!(value));
            }
        }
        if let Some(files) = &source.files {
            entry.insert("files".to_owned(), json!(files));
        }
        out.push(Value::Object(entry));
    }
    Ok(json!({ "sources": out }))
}

/// The `PATCH /api/v1/ref-mod-presets/:id` body: only the fields the caller changes.
pub(crate) fn ref_mod_preset_update_body(args: &UpdateRefModPresetArgs) -> Value {
    let mut body = Map::new();
    if let Some(name) = &args.name {
        body.insert("name".to_owned(), json!(name));
    }
    if let Some(recipe) = &args.recipe {
        body.insert("recipe".to_owned(), Value::Object(recipe.clone()));
    }
    if let Some(load) = &args.load {
        body.insert("load".to_owned(), Value::Object(load.clone()));
    }
    Value::Object(body)
}

/// The `POST /api/v1/video/ref-mods/compose` body: the draft video payload's RefMod and canvas
/// fields, under the names submission reads.
/// SW-6062: `compose_ref_mods` takes `submit_video_job`'s mode names, and the API's composition
/// rule judges API mode names, so the preview translates them the way submission does —
/// `reference` → `reference_to_video`, `extend` → `extend_clip`, and `generate` (which has no
/// keyframes in a composition preview) → `text_to_video`. API names pass through unchanged, so the
/// preview refuses exactly what submission refuses.
pub(crate) fn compose_api_mode(mode: &str) -> &str {
    match mode.trim() {
        "generate" => "text_to_video",
        "reference" => "reference_to_video",
        "extend" => "extend_clip",
        other => other,
    }
}

pub(crate) fn compose_ref_mods_body(args: &ComposeRefModsArgs) -> Value {
    let mut body = Map::new();
    let selections: Vec<sceneworks_core::refmod::RefModSelection> = args
        .ref_mod_ids
        .iter()
        .map(RefModSelectionArg::selection)
        .collect();
    body.insert("refModIds".to_owned(), json!(selections));
    let fields = [
        ("projectId", args.project_id.clone().map(Value::String)),
        ("model", args.model.clone().map(Value::String)),
        (
            "mode",
            args.mode
                .as_deref()
                .map(|mode| Value::String(compose_api_mode(mode).to_owned())),
        ),
        (
            "refModComposition",
            args.ref_mod_composition.clone().map(Value::Object),
        ),
        ("width", args.width.map(|value| json!(value))),
        ("height", args.height.map(|value| json!(value))),
        ("duration", args.duration.map(|value| json!(value))),
        ("fps", args.fps.map(|value| json!(value))),
        (
            "referenceAssetIds",
            args.reference_asset_ids.clone().map(|ids| json!(ids)),
        ),
        (
            "sourceClipAssetIds",
            args.source_clip_asset_ids.clone().map(|ids| json!(ids)),
        ),
        (
            "sourceAssetId",
            args.source_asset_id.clone().map(Value::String),
        ),
        (
            "lastFrameAssetId",
            args.last_frame_asset_id.clone().map(Value::String),
        ),
        (
            "referenceAudioAssetIds",
            args.reference_audio_asset_ids.clone().map(|ids| json!(ids)),
        ),
        ("maskAssetId", args.mask_asset_id.clone().map(Value::String)),
    ];
    let mut advanced = Map::new();
    if let Some(scheduler) = &args.scheduler {
        advanced.insert("scheduler".to_owned(), json!(scheduler));
    }
    if let Some(edge) = args.reference_image_short_edge {
        advanced.insert("referenceImageShortEdge".to_owned(), json!(edge));
    }
    if let Some(mode) = &args.reference_image_resize_mode {
        advanced.insert("referenceImageResizeMode".to_owned(), json!(mode));
    }
    for (key, value) in fields {
        if let Some(value) = value {
            body.insert(key.to_owned(), value);
        }
    }
    if !advanced.is_empty() {
        body.insert("advanced".to_owned(), Value::Object(advanced));
    }
    Value::Object(body)
}

/// Compact RefMod catalog entries for `list_ref_mods` (no paths, no provenance detail).
pub(crate) fn compact_ref_mods(ref_mods: &Value) -> Value {
    Value::Array(
        ref_mods
            .as_array()
            .into_iter()
            .flatten()
            .map(|entry| {
                json!({
                    "id": entry["id"],
                    "name": entry["name"],
                    "description": entry["description"],
                    "conceptType": entry["conceptType"],
                    "tags": entry["tags"],
                    "kind": entry["kind"],
                    "tokenCount": entry["tokenCount"],
                    "mode": entry["mode"],
                    "latentShape": entry["extraction"]["latentShape"],
                    "latent": entry["latent"],
                    "installState": entry["installState"],
                    "artifactMessage": entry["artifactState"]["message"],
                    "artifactSha256": entry["artifactSha256"],
                    "scope": entry["scope"],
                    "projectId": entry["projectId"],
                    "promptHint": entry["promptHint"],
                    "origin": entry["origin"],
                    "baseModel": entry["baseModel"],
                    "createdAt": entry["createdAt"],
                })
            })
            .collect(),
    )
}

pub(crate) fn compact_loras(loras: &Value) -> Value {
    compact_array(loras, |lora| {
        let mut out = Map::new();
        copy_keys(
            lora,
            &[
                "id",
                "name",
                "family",
                "triggerWords",
                "defaultWeight",
                "installState",
                // sc-18727 — the sampling-regime marker and the recipe it carries. Without these an
                // agent listing LoRAs sees "MiniMax-H3 Turbo (4-step)" as a name and nothing else:
                // it cannot tell that selecting it takes the render from the model's `defaults.steps`
                // of 50 to 4 (a measured 2.42 h to 12.6 min), nor which of the three published
                // variants runs which schedule. That is the same class of gap sc-17161 closed for
                // `steps` — a knob reachable through `generate_video`'s `loras` field but invisible
                // in the catalog that is supposed to describe it. `role` alone is not enough,
                // because the numbers differ per adapter and no naming convention carries the shift.
                "role",
                "sampling",
                // An Iris adapter's identity (sc-25681): the task it was trained for and the base it
                // was trained on. The image-job gate refuses an adapter of another task or base, and
                // family alone cannot tell Iris generation / depth / restoration adapters apart.
                "irisTask",
                "baseModel",
                "baseRevision",
                "networkType",
            ],
            &mut out,
        );
        if let Some(families) = lora.pointer("/compatibility/families") {
            out.insert("compatibleFamilies".to_owned(), families.clone());
        }
        Value::Object(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeSet;

    #[test]
    fn raw_image_arguments_preserve_the_published_tool_schema() {
        let mut raw = serde_json::to_value(schemars::schema_for!(GenerateImageInput)).unwrap();
        let mut typed = serde_json::to_value(schemars::schema_for!(GenerateImageArgs)).unwrap();
        raw.as_object_mut().unwrap().remove("title");
        typed.as_object_mut().unwrap().remove("title");
        assert_eq!(raw, typed);
    }

    #[test]
    fn nullable_image_tool_options_match_omitted_options_before_shared_validation() {
        let bare = json!({"projectId":"p", "prompt":"tree"});
        let mut with_nulls = bare.clone();
        for key in [
            "optionsSchemaVersion",
            "appearance",
            "mossImageAdvanced",
            "mode",
            "negativePrompt",
            "model",
            "count",
            "seed",
            "width",
            "height",
            "stylePreset",
            "loras",
            "characterId",
            "sourceAssetId",
            "referenceAssetId",
            "referenceAssetIds",
            "maskAssetId",
            "refModIds",
            "refModComposition",
            "includeWorkflow",
            "advanced",
            "steps",
            "guidanceScale",
            "sampler",
            "schedulerShift",
            "cfgInterval",
            "captionOverflow",
            "prompts",
            "mossImage",
            "mossImageEdit",
        ] {
            with_nulls[key] = Value::Null;
        }
        let decode = |value: Value| GenerateImageInput(value.as_object().unwrap().clone()).decode();
        assert_eq!(
            image_job_body(&decode(with_nulls).expect("null options decode")).unwrap(),
            image_job_body(&decode(bare).expect("omitted options decode")).unwrap(),
        );
        for (key, value) in [
            ("model", json!(3)),
            ("loras", json!("bad")),
            ("referenceAssetIds", json!(7)),
        ] {
            let mut malformed = json!({"projectId":"p", "prompt":"tree"});
            malformed[key] = value;
            assert!(
                decode(malformed).is_err(),
                "malformed {key} must be refused"
            );
        }
    }

    #[test]
    fn shared_validation_refusal_preserves_machine_fields() {
        let body = json!({"code":"invalid_generation_option", "field":"advanced.steps",
            "detail":"steps exceeds the model limit", "context":{"field":"advanced.steps", "model":"flux_dev", "kind":"image"}});
        let error = api_error(ApiClientError::Api {
            status: reqwest::StatusCode::BAD_REQUEST,
            detail: body.to_string(),
        });
        assert_eq!(error.code, rmcp::model::ErrorCode::INVALID_PARAMS);
        assert_eq!(error.message, "steps exceeds the model limit");
        assert_eq!(error.data, Some(body));
    }

    #[test]
    fn other_api_client_failures_are_not_invalid_params() {
        for status in [
            reqwest::StatusCode::UNAUTHORIZED,
            reqwest::StatusCode::FORBIDDEN,
            reqwest::StatusCode::NOT_FOUND,
            reqwest::StatusCode::CONFLICT,
        ] {
            let error = api_error(ApiClientError::Api {
                status,
                detail: r#"{"detail":"upstream failure"}"#.to_owned(),
            });
            assert_eq!(
                error.code,
                ErrorData::internal_error("upstream failure".to_owned(), None).code,
                "status {status} must not be a parameter error"
            );
            assert_eq!(error.message, "upstream failure");
        }
    }

    #[test]
    fn compact_projects_keeps_only_id_name_created_at() {
        let full = json!([{
            "id": "p1",
            "name": "My Film",
            "path": "/data/projects/p1",
            "createdAt": "2026-07-07T00:00:00Z"
        }]);
        assert_eq!(
            compact_projects(&full),
            json!([{ "id": "p1", "name": "My Film", "createdAt": "2026-07-07T00:00:00Z" }])
        );
    }

    #[test]
    fn compact_models_carries_a_trained_models_task_identity() {
        let full = json!([{
            "id": "my_depth_run", "name": "My depth", "type": "image",
            "trainedCheckpoint": {
                "engineModel": "iris_3b_depth", "family": "iris", "task": "depth",
                "baseModel": "iris_3b_depth", "layout": "iris_depth_export"
            }
        }]);
        assert_eq!(
            compact_models(&full)[0]["trainedCheckpoint"],
            json!({ "task": "depth", "engineModel": "iris_3b_depth", "baseModel": "iris_3b_depth" })
        );
    }

    #[test]
    fn compact_models_keeps_job_request_fields_and_flattens_menus() {
        let full = json!([{
            "id": "z_image_turbo",
            "name": "Z-Image-Turbo",
            "family": "z-image",
            "type": "image",
            "capabilities": ["text_to_image"],
            "installState": "installed",
            "gated": false,
            "defaults": { "resolution": "1024x1024", "steps": 8, "guidanceScale": 0, "count": 4 },
            "limits": {
                "resolutions": ["768x768", "1024x1024"],
                "samplers": ["default", "euler"]
            },
            "loraCompatibility": { "families": ["z-image"], "types": ["style"] },
            // Verbose catalog fields that must be dropped:
            "downloads": [{ "repo": "SceneWorks/z-image-turbo-mlx", "files": ["q4/*"] }],
            "mlx": { "minMemoryGb": 40 },
            "candle": { "minMemoryGb": 40 }
        }]);
        assert_eq!(
            compact_models(&full),
            json!([{
                "id": "z_image_turbo",
                "name": "Z-Image-Turbo",
                "family": "z-image",
                "type": "image",
                "capabilities": ["text_to_image"],
                "installState": "installed",
                "gated": false,
                "defaults": { "resolution": "1024x1024", "steps": 8, "guidanceScale": 0, "count": 4 },
                "resolutions": ["768x768", "1024x1024"],
                "samplers": ["default", "euler"],
                "loraFamilies": ["z-image"]
            }])
        );
    }

    #[test]
    fn compact_models_keeps_the_usage_terms() {
        let commercial_use = json!({
            "eligible": false,
            "reason": "CC BY-NC 4.0",
            "alternativeFamily": "yue"
        });
        let full = json!([{
            "id": "yue2",
            "name": "YuE2",
            "type": "audio",
            "installState": "missing",
            "nonCommercial": true,
            "experimental": true,
            "commercialUse": commercial_use,
            "licenseUrl": "https://huggingface.co/m-a-p/YuE2-3B/blob/1a96eca/LICENSE",
            "requiresLicenseAcknowledgment": true,
            "licenseNotice": "a long notice that stays on the full API response"
        }]);
        // Mutation that reds this: dropping any of the five keys from `compact_models`.
        assert_eq!(
            compact_models(&full),
            json!([{
                "id": "yue2",
                "name": "YuE2",
                "type": "audio",
                "installState": "missing",
                "nonCommercial": true,
                "experimental": true,
                "commercialUse": commercial_use,
                "licenseUrl": "https://huggingface.co/m-a-p/YuE2-3B/blob/1a96eca/LICENSE",
                "requiresLicenseAcknowledgment": true
            }])
        );
    }

    /// S4: an Iris adapter's task and base survive the compaction, so an agent can pick an adapter
    /// the image-job gate accepts for the model it renders with.
    #[test]
    fn compact_loras_keeps_an_iris_adapters_task_identity() {
        let full = json!([{
            "id": "lora_iris", "name": "Iris Style", "family": "iris",
            "irisTask": "generation", "baseModel": "iris_3b", "networkType": "lokr",
            "source": { "provider": "training", "path": "loras/lora_iris" }
        }]);
        let compact = compact_loras(&full);
        assert_eq!(compact[0]["irisTask"], "generation");
        assert_eq!(compact[0]["baseModel"], "iris_3b");
        assert_eq!(compact[0]["networkType"], "lokr");
        assert!(compact[0].get("source").is_none());
    }

    #[test]
    fn compact_loras_keeps_flux3_training_revision_not_adapter_download_revision() {
        let full = json!([{"id":"base-style","family":"flux3","baseModel":"black-forest-labs/flux-3-image-klein-base","baseRevision":"1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4","networkType":"lora","defaultWeight":0.375,"source":{"revision":"0000000000000000000000000000000000000000"}}]);
        let compact = compact_loras(&full);
        assert_eq!(
            compact[0]["baseRevision"],
            "1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4"
        );
        assert_eq!(
            compact[0]["baseModel"],
            "black-forest-labs/flux-3-image-klein-base"
        );
        assert_eq!(compact[0]["networkType"], "lora");
        assert_eq!(compact[0]["defaultWeight"], 0.375);
        assert!(compact[0].get("source").is_none());
    }

    #[test]
    fn compact_loras_keeps_trigger_and_compatibility_fields() {
        let full = json!([{
            "id": "ltx_2_3_ic_hdr",
            "name": "LTX-2.3 IC-LoRA HDR",
            "family": "ltx-video",
            "triggerWords": [],
            "compatibility": { "families": ["ltx-video"] },
            "icLora": true,
            "defaultWeight": 0.8,
            "installState": "missing",
            "source": { "provider": "huggingface", "repo": "Lightricks/x", "file": "y.safetensors" }
        }]);
        assert_eq!(
            compact_loras(&full),
            json!([{
                "id": "ltx_2_3_ic_hdr",
                "name": "LTX-2.3 IC-LoRA HDR",
                "family": "ltx-video",
                "triggerWords": [],
                "defaultWeight": 0.8,
                "installState": "missing",
                "compatibleFamilies": ["ltx-video"]
            }])
        );
    }

    /// sc-18727 — a step-distill adapter's REGIME (`role`) and its RECIPE (`sampling`) survive the
    /// compaction, because an agent that cannot see them cannot tell a 4-step render from a 50-step
    /// one before submitting it.
    ///
    /// Asserted with a NON-DEFAULT recipe (4 steps at video shift 6.0, against the model's
    /// `defaults.steps: 50` and the engine's own shift 12.0) so the arm cannot pass against a
    /// mapper that emits placeholder or default values. The negative half is the arm above: a plain
    /// LoRA carries neither key and gains neither.
    #[test]
    fn compact_loras_keeps_the_accelerator_role_and_its_sampling_recipe() {
        let full = json!([{
            "id": "minimax_h3_turbo_4step_768p",
            "name": "MiniMax-H3 Turbo (4-step, 768p)",
            "family": "minimax-h3",
            "role": "accelerator",
            "sampling": { "steps": 4, "schedulerShift": 6.0, "audioSchedulerShift": 3.0 },
            "defaultWeight": 1.0,
            "installState": "installed",
            "compatibility": { "families": ["minimax-h3"] },
            "source": { "provider": "huggingface", "repo": "lightx2v/Minimax-h3-Turbo" }
        }]);
        assert_eq!(
            compact_loras(&full),
            json!([{
                "id": "minimax_h3_turbo_4step_768p",
                "name": "MiniMax-H3 Turbo (4-step, 768p)",
                "family": "minimax-h3",
                "defaultWeight": 1.0,
                "installState": "installed",
                "role": "accelerator",
                "sampling": { "steps": 4, "schedulerShift": 6.0, "audioSchedulerShift": 3.0 },
                "compatibleFamilies": ["minimax-h3"]
            }])
        );
    }

    #[test]
    fn compact_mappers_skip_absent_and_null_fields() {
        let sparse = json!([{ "id": "m1", "name": null }]);
        assert_eq!(compact_models(&sparse), json!([{ "id": "m1" }]));
        assert_eq!(compact_loras(&sparse), json!([{ "id": "m1" }]));
    }

    #[test]
    fn compact_mappers_pass_non_arrays_through() {
        // Defensive: an unexpected shape must degrade to verbose, not panic/lie.
        let detail = json!({ "detail": "unexpected" });
        assert_eq!(compact_projects(&detail), detail);
        assert_eq!(compact_models(&detail), detail);
        assert_eq!(compact_loras(&detail), detail);
    }

    // -----------------------------------------------------------------------
    // generate_image (sc-10234): args → ImageJobRequest mapping.
    // -----------------------------------------------------------------------

    #[test]
    fn image_tool_forwards_advanced_controls_with_explicit_precedence() {
        let nag = json!({"negativePrompt":"blue background","phi":5.5,"tau":3.0,"alpha":0.4});
        let future = json!({"enabled":true});
        let mut authored = json!({
            "projectId": "p",
            "model": "krea_2_turbo",
            "prompt": "a red apple",
            "negativePrompt": "ordinary CFG negative",
            "sampler": null,
            "advanced": {
                "nag": nag, "guidanceScale": 0, "steps": 6,
                "sampler": "euler", "futureSamplerOptions": future
            }
        });
        let body = |input| {
            let input: GenerateImageInput = serde_json::from_value(input).unwrap();
            image_job_body(&input.decode().unwrap()).unwrap()
        };
        let nested = body(authored.clone());
        assert_eq!(nested["negativePrompt"], "ordinary CFG negative");
        assert_eq!(nested["advanced"], authored["advanced"]);

        authored["guidanceScale"] = json!(0);
        authored["steps"] = json!(8);
        authored["advanced"]["guidanceScale"] = json!(4);
        authored["advanced"]["steps"] = json!("invalid shadowed value");
        let overridden = body(authored);
        assert_eq!(overridden["negativePrompt"], "ordinary CFG negative");
        assert_eq!(overridden["advanced"]["nag"], nag);
        assert_eq!(overridden["advanced"]["guidanceScale"], json!(0.0));
        assert_eq!(overridden["advanced"]["steps"], 8);
        assert_eq!(overridden["advanced"]["sampler"], "euler");
        assert_eq!(overridden["advanced"]["futureSamplerOptions"], future);
    }

    #[test]
    fn image_tool_uses_shared_shape_refusals_for_advanced_nag() {
        let authored = json!({
            "projectId":"p","model":"z_image_turbo","prompt":"a red apple",
            "advanced":{"nag":{"negativePrompt":"blue","phi":21}}
        });
        let expected = sceneworks_core::request_validation::validate_shape(
            "image",
            authored.as_object().unwrap(),
        )
        .unwrap_err();
        assert!(expected.field.starts_with("advanced.nag"));
        assert!(expected.detail.contains("phi"));
        let input: GenerateImageInput = serde_json::from_value(authored).unwrap();
        let error = input.decode().unwrap_err();
        assert_eq!(error.message.as_ref(), expected.detail);
        assert_eq!(error.data, Some(serde_json::to_value(expected).unwrap()));
    }

    #[test]
    fn image_tool_uses_shared_shape_refusals_for_chained_denoise_passes() {
        for payload in [
            json!({
                "projectId": "p",
                "model": "flux_dev",
                "prompt": "a lighthouse",
                "advanced": {
                    "chainedDenoisePasses": {
                        "version": 1,
                        "passes": [{ "steps": 4, "sampler": "default" }]
                    }
                }
            }),
            json!({
                "projectId": "p",
                "model": "flux_dev",
                "prompt": "a lighthouse",
                "advanced": {
                    "chainedDenoisePasses": {
                        "version": 1,
                        "passes": (0..17).map(|i| json!({ "pass_role": format!("p_{i}"), "steps": 4 })).collect::<Vec<_>>()
                    }
                }
            }),
        ] {
            let expected = sceneworks_core::request_validation::validate_shape(
                "image",
                payload.as_object().unwrap(),
            )
            .unwrap_err();
            let input: GenerateImageInput = serde_json::from_value(payload).unwrap();
            let error = input.decode().unwrap_err();
            assert_eq!(error.message.as_ref(), expected.detail);
            assert_eq!(error.data, Some(serde_json::to_value(expected).unwrap()));
        }
    }

    #[test]
    fn image_tool_discovery_publishes_advanced_and_model_specific_nag_capabilities() {
        let schema = serde_json::to_value(schemars::schema_for!(GenerateImageInput)).unwrap();
        let description = schema["properties"]["advanced"]["description"]
            .as_str()
            .unwrap();
        assert!(description.contains("negativePrompt, phi, tau, alpha"));
        assert!(schema["properties"]["guidanceScale"]["description"]
            .as_str()
            .unwrap()
            .contains("Krea 2 and Z-Image Turbo use 0"));
        let capability = json!({"cfgOffGuidance":0,"defaultGuidance":3.5});
        let models = compact_models(&json!([
            {"id":"krea_2_raw","nag":capability},
            {"id":"z_image_control"},
            {"id":"sdxl","nag":null}
        ]));
        assert_eq!(models[0]["nag"], capability);
        assert!(models[1].get("nag").is_none());
        assert!(models[2].get("nag").is_none());
        // A video model also publishes the per-mode capability its requests validate against.
        let modes = json!({"text_to_video": {"cfgOffGuidance":1,"defaultGuidance":1}});
        let video = compact_models(&json!([
            {"id":"ltx_2_5","type":"video","nag":{"cfgOffGuidance":1,"defaultGuidance":1},
             "nagModes":modes}
        ]));
        assert_eq!(video[0]["nagModes"], modes);
        // A model whose checkpoint variants differ also publishes the per-variant facts.
        let variants = json!({"field":"transformerVariant","default":"distilled",
            "variants":{"dev":{},"distilled":{"nagModes":modes}}});
        let video = compact_models(&json!([
            {"id":"ltx_2_5","type":"video","nagModes":modes,"nagVariants":variants}
        ]));
        assert_eq!(video[0]["nagVariants"], variants);
    }

    #[test]
    fn prompt_batch_schema_describes_each_models_output_order() {
        let schema = serde_json::to_value(schemars::schema_for!(GenerateImageArgs)).unwrap();
        let description = schema["properties"]["prompts"]["description"]
            .as_str()
            .expect("published prompts description");
        assert!(description.contains("Iris-3B is round-robin"));
        assert!(description.contains("prompts[k % len]"));
        assert!(description.contains("MOSS-Image is prompt-major"));
        assert!(description.contains("prompts[k / count] using integer division"));
        assert!(description.contains("Both use seed + k"));
    }

    /// SW-7523: the video tool has no checkpoint-variant argument, so its NAG description must
    /// name the default variant's facts rather than a variant option an agent cannot set.
    #[test]
    fn video_nag_schema_names_the_default_checkpoint_variant() {
        let schema = serde_json::to_value(schemars::schema_for!(SubmitVideoJobArgs)).unwrap();
        let properties = schema["properties"].as_object().expect("properties");
        assert!(
            !properties.keys().any(|key| key.contains("ariant")),
            "a checkpoint-variant argument now exists; describe how it selects nagVariants"
        );
        let description = properties["nag"]["description"]
            .as_str()
            .expect("published nag description");
        assert!(description.contains("nagVariants.default"));
        assert!(description.contains("always run the default variant"));
        assert!(!description.contains("nagVariants.field"));
    }

    #[test]
    fn moss_image_options_reach_advanced_losslessly() {
        for mode in ["off", "unmerged_bf16", "full_fp32"] {
            let options = json!({"acceleration": mode, "max_sequence_length": 1024, "uncond_skip_layers": []});
            let args = args_from(
                json!({"projectId":"p","prompt":"日本語 <tag> {\"items\":[]}","model":"moss_image_sft","mossImage":options}),
            );
            let body = image_job_body(&args).unwrap();
            assert_eq!(body["advanced"]["mossImage"], options);
            assert_eq!(body["prompt"], args.prompt);
        }
    }

    #[test]
    fn moss_edit_schema_mapping_and_discovery_use_strict_shared_options_and_runtime_capabilities() {
        let schema = serde_json::to_value(schemars::schema_for!(GenerateImageArgs)).unwrap();
        let edit = &schema["properties"]["mossImageEdit"];
        assert!(edit.to_string().contains("reference_max_edge"));
        assert!(edit.to_string().contains("use_kv_cache"));
        let strict = sceneworks_core::moss_image::edit_options_schema();
        assert_eq!(strict["additionalProperties"], false);
        assert_eq!(strict["properties"]["reference_max_edge"]["default"], 512);
        assert_eq!(strict["properties"]["use_kv_cache"]["default"], true);
        for model in ["moss_image_base", "moss_image_sft"] {
            let options = json!({"reference_max_edge":768,"use_kv_cache":false});
            let args = args_from(
                json!({"projectId":"p","model":model,"mode":"edit_image","prompt":"edit","referenceAssetIds":["owned"],"mossImageEdit":options}),
            );
            let body = image_job_body(&args).unwrap();
            assert_eq!(body["advanced"]["mossImageEdit"], options);
            assert!(body.get("width").is_none());
            for capabilities in [
                json!(["text_to_image"]),
                json!(["text_to_image", "edit_image"]),
            ] {
                let rows = compact_models(
                    &json!([{"id":model,"capabilities":capabilities,"conditionalPurposes":{"moss_image_edit":{"installState":"missing"}}}]),
                );
                assert_eq!(
                    rows[0]["mossImageEditControls"]["available"],
                    capabilities.as_array().unwrap().len() == 2
                );
                assert_eq!(
                    rows[0]["mossImageEditControls"]["weightsLicense"],
                    "unspecified"
                );
                assert_eq!(
                    rows[0]["mossImageEditControls"]["conditionalPurpose"],
                    "moss_image_edit"
                );
            }
        }
    }

    #[test]
    fn bare_moss_mcp_modes_do_not_inject_ordinary_defaults_and_reject_explicit_conflicts() {
        for mode in ["unmerged_bf16", "full_fp32"] {
            let args = args_from(
                json!({"projectId":"p","prompt":"日本語 <tag>","model":"moss_image_sft","mossImage":{"acceleration":mode}}),
            );
            let body = image_job_body(&args).unwrap();
            let native = sceneworks_core::moss_image::native_request(
                body.as_object().unwrap(),
                &Default::default(),
            )
            .unwrap()
            .unwrap();
            assert!(native.steps.is_none());
            assert!(native.guidance.is_none());
            assert!(native.scheduler_shift.is_none());
            assert!(native.negative_prompt.as_deref().is_none_or(str::is_empty));
            assert_eq!(
                native
                    .extensions
                    .moss_image
                    .unwrap()
                    .options
                    .unwrap()
                    .acceleration,
                sceneworks_core::moss_image::options(body["advanced"].as_object().unwrap())
                    .unwrap()
                    .acceleration
            );
            for (key, value) in [("guidanceScale", json!(3)), ("schedulerShift", json!(5))] {
                let mut conflict = body.clone();
                conflict["advanced"][key] = value;
                assert!(sceneworks_core::moss_image::native_request(
                    conflict.as_object().unwrap(),
                    &Default::default()
                )
                .is_err());
            }
        }
    }

    #[test]
    fn historical_mcp_builders_keep_authored_values_and_omissions() {
        use sceneworks_core::options::upgrade::{upgrade, Carrier};
        for input in [
            json!({"projectId":"p","prompt":"fox"}),
            json!({"projectId":"p","prompt":"fox","seed":0,"steps":9,"guidanceScale":0.0,"sampler":"euler","schedulerShift":3.0}),
            json!({"projectId":"p","prompt":"fox","mode":"edit_image","sourceAssetId":"old-source","referenceAssetIds":["a","b"]}),
        ] {
            let old = super::historical_builders::image_job_body(
                &serde_json::from_value(input.clone()).unwrap(),
            )
            .unwrap();
            assert_eq!(upgrade(&old, Carrier::Request).unwrap(), old);
            assert_eq!(image_job_body(&args_from(input)).unwrap(), old);
        }
        let input =
            json!({"projectId":"p","prompt":"fox","mode":"generate","seed":0,"duration":5.0});
        let old = super::historical_builders::video_job_body(
            &serde_json::from_value(input.clone()).unwrap(),
        )
        .unwrap();
        assert_eq!(upgrade(&old, Carrier::Request).unwrap(), old);
        assert_eq!(
            video_job_body(&serde_json::from_value(input).unwrap()).unwrap(),
            old
        );
        let future = image_job_body(&args_from(
            json!({"projectId":"p","prompt":"fox","optionsSchemaVersion":9}),
        ))
        .unwrap();
        assert_eq!(
            upgrade(&future, Carrier::Request).unwrap_err().code,
            "UnsupportedSchemaVersion"
        );
    }

    #[test]
    fn permissive_job_args_preserve_options_version_for_typed_api_refusal() {
        use sceneworks_core::options::upgrade::{upgrade, Carrier};
        for version in [None, Some(1), Some(9)] {
            let mut input = json!({"projectId":"p","prompt":"fox","sourceAssetId":"source"});
            if let Some(version) = version {
                input["optionsSchemaVersion"] = json!(version);
            }
            let bodies = [
                image_job_body(&serde_json::from_value(input.clone()).unwrap()).unwrap(),
                video_job_body(&serde_json::from_value(input.clone()).unwrap()).unwrap(),
                depth_job_body(&serde_json::from_value(input.clone()).unwrap()).unwrap(),
                restore_job_body(&serde_json::from_value(input).unwrap()).unwrap(),
            ];
            for body in bodies {
                let payload = body.get("payload").unwrap_or(&body);
                assert_eq!(
                    payload.get("optionsSchemaVersion"),
                    version.as_ref().map(|v| json!(v)).as_ref()
                );
                let result = upgrade(&body, Carrier::Request);
                if version == Some(9) {
                    assert_eq!(result.unwrap_err().code, "UnsupportedSchemaVersion");
                } else {
                    assert!(result.is_ok());
                }
            }
        }
    }

    fn args_from(value: Value) -> GenerateImageArgs {
        serde_json::from_value(value).expect("args deserialize")
    }

    #[test]
    fn moss_edit_body_preserves_semantic_reference_slots_for_the_shared_validator() {
        for model in ["moss_image_base", "moss_image_sft"] {
            for refs in [
                vec!["a"],
                vec!["a", "b"],
                vec!["a", "b", "a"],
                vec!["c", "a", "b", "a"],
            ] {
                let args = args_from(
                    json!({"projectId":"p","model":model,"mode":"edit_image","prompt":"edit",
                    "referenceAssetIds":refs,"sourceAssetId":refs[0],"referenceAssetId":refs[0]}),
                );
                let body = image_job_body(&args).unwrap();
                assert_eq!(body["referenceAssetIds"], json!(refs));
                assert_eq!(body["count"], 1);
                assert_eq!(
                    sceneworks_core::moss_image::edit_reference_ids(body.as_object().unwrap())
                        .unwrap(),
                    refs
                );
            }
            let empty = args_from(
                json!({"projectId":"p","model":model,"mode":"edit_image","prompt":"edit","referenceAssetIds":[]}),
            );
            assert!(image_job_body(&empty).is_err());
            let five = args_from(
                json!({"projectId":"p","model":model,"mode":"edit_image","prompt":"edit","referenceAssetIds":["a","a","a","a","a"]}),
            );
            let body = image_job_body(&five).unwrap();
            assert_eq!(body["referenceAssetIds"].as_array().unwrap().len(), 5);
            assert!(
                sceneworks_core::moss_image::edit_reference_ids(body.as_object().unwrap()).is_err()
            );
        }
    }
    #[test]
    fn appearance_recipe_ids_reach_the_typed_api_boundary() {
        let selection = json!({"camera":null,"film":"film-kodak-portra-400","looks":["look-moody-dark"],"lighting":null});
        let args = args_from(
            json!({"projectId":"p1","prompt":"a fox","model":"krea_2_turbo","appearance":selection}),
        );
        assert_eq!(image_job_body(&args).unwrap()["appearance"], selection);
        let schema = serde_json::to_value(schemars::schema_for!(GenerateImageArgs)).unwrap();
        assert!(schema["properties"].get("appearance").is_some());
    }

    #[test]
    fn image_job_body_maps_every_optional_field() {
        let args = args_from(json!({
            "projectId": "p1",
            "prompt": "a city at night",
            "mode": "edit_image",
            "negativePrompt": "blurry",
            "model": "z_image_turbo",
            "count": 3,
            "seed": 42,
            "width": 1280,
            "height": 768,
            "stylePreset": "photoreal",
            "loras": [{ "id": "lora1", "weight": 0.8 }],
            "characterId": "char1",
            "sourceAssetId": "asset_src",
            "referenceAssetId": "asset_ref",
            "referenceAssetIds": ["asset_r1", "asset_r2"],
            "maskAssetId": "asset_mask"
        }));
        assert_eq!(
            image_job_body(&args).expect("body builds"),
            json!({
                "projectId": "p1",
                "mode": "edit_image",
                "prompt": "a city at night",
                "count": 3,
                "negativePrompt": "blurry",
                "model": "z_image_turbo",
                "seed": 42,
                "width": 1280,
                "height": 768,
                "stylePreset": "photoreal",
                "loras": [{ "id": "lora1", "weight": 0.8 }],
                "characterId": "char1",
                "sourceAssetId": "asset_src",
                "referenceAssetId": "asset_ref",
                "referenceAssetIds": ["asset_r1", "asset_r2"],
                "maskAssetId": "asset_mask"
            })
        );
    }

    /// sc-25681: the sampling controls ride `advanced` (the only keys the API reads them from),
    /// verbatim, and a call that names none sends no `advanced` block at all.
    #[test]
    fn image_job_body_maps_the_sampling_controls_into_advanced() {
        let args = args_from(json!({
            "projectId": "p1",
            "prompt": "a lighthouse",
            "model": "iris_3b",
            "steps": 30,
            "guidanceScale": 4.5,
            "sampler": "euler",
            "schedulerShift": 2.5,
            "cfgInterval": [0.1, 0.9],
            "captionOverflow": "error"
        }));
        let body = image_job_body(&args).expect("body builds");
        assert_eq!(
            body["advanced"],
            json!({
                "steps": 30,
                "guidanceScale": 4.5,
                "sampler": "euler",
                "schedulerShift": 2.5,
                "cfgInterval": [0.1, 0.9],
                "captionOverflow": "error"
            })
        );
        let bare = image_job_body(&args_from(json!({ "projectId": "p1", "prompt": "x" })))
            .expect("body builds");
        assert!(bare.get("advanced").is_none(), "{bare}");
        assert!(bare.get("prompts").is_none(), "{bare}");
    }

    /// sc-25681: a native prompt batch rides the top-level `prompts` list the API reads, verbatim.
    #[test]
    fn image_job_body_forwards_a_native_prompt_batch() {
        let body = image_job_body(&args_from(json!({
            "projectId": "p1",
            "prompt": "a cat",
            "prompts": ["a cat", "a dog"],
            "model": "iris_3b",
            "count": 2
        })))
        .expect("body builds");
        assert_eq!(body["prompts"], json!(["a cat", "a dog"]));
        assert_eq!(body["prompt"], "a cat");
    }

    /// The Iris row's request-shaping surface reaches `list_models`.
    #[test]
    fn compact_models_carries_the_sampler_menu_and_image_controls() {
        let models = json!([{
            "id": "iris_3b",
            "type": "image",
            "limits": { "samplers": ["dpmpp_2m", "euler"] },
            "image": { "supportsCfgInterval": true, "captionOverflowPolicies": ["warn", "error", "silent"] }
        }]);
        let entry = &compact_models(&models)[0];
        assert_eq!(entry["samplers"], json!(["dpmpp_2m", "euler"]));
        assert_eq!(entry["imageControls"]["supportsCfgInterval"], true);
    }

    #[test]
    fn image_job_body_minimal_defaults_to_text_to_image_count_1() {
        // Absent optionals must be OMITTED (the API's serde defaults are
        // authoritative), except count where the MCP default is 1.
        let args = args_from(json!({ "projectId": "p1", "prompt": "hi" }));
        assert_eq!(
            image_job_body(&args).expect("body builds"),
            json!({
                "projectId": "p1",
                "mode": "text_to_image",
                "prompt": "hi",
                "count": 1
            })
        );
    }

    #[test]
    fn image_job_body_maps_generate_mode_to_text_to_image() {
        let args = args_from(json!({ "projectId": "p1", "prompt": "hi", "mode": "generate" }));
        let body = image_job_body(&args).expect("body builds");
        assert_eq!(body["mode"], "text_to_image");
    }

    #[test]
    fn image_job_body_rejects_unknown_mode() {
        let args =
            args_from(json!({ "projectId": "p1", "prompt": "hi", "mode": "style_variations" }));
        let error = image_job_body(&args).expect_err("unknown mode rejected");
        assert!(error.contains("style_variations"), "{error}");
    }

    #[test]
    fn image_job_body_rejects_edit_without_a_source() {
        let args = args_from(json!({ "projectId": "p1", "prompt": "hi", "mode": "edit_image" }));
        let error = image_job_body(&args).expect_err("sourceless edit rejected");
        assert!(error.contains("sourceAssetId"), "{error}");

        // ... but a multi-reference edit (no sourceAssetId) is valid.
        let args = args_from(json!({
            "projectId": "p1",
            "prompt": "hi",
            "mode": "edit_image",
            "referenceAssetIds": ["asset_r1"]
        }));
        assert!(image_job_body(&args).is_ok());
    }

    // -----------------------------------------------------------------------
    // generate_image (sc-10234): result asset → file fetch mapping.
    // -----------------------------------------------------------------------

    #[test]
    fn asset_media_path_prefers_file_path_and_confines_url_components() {
        // The persisted sidecar shape: the path lives at file.path.
        let sidecar = json!({ "id": "a1", "file": { "path": "assets/images/g1/img_0001.png" } });
        assert_eq!(
            asset_media_path(&sidecar).as_deref(),
            Some("assets/images/g1/img_0001.png")
        );
        assert_eq!(
            asset_media_path(&json!({ "path": "assets/images/nested.png" })).as_deref(),
            Some("assets/images/nested.png")
        );
        assert_eq!(
            asset_media_path(&json!({"path": "assets\\images\\nested.png"})).as_deref(),
            Some("assets/images/nested.png")
        );
        assert_eq!(
            asset_media_path(&json!({"path": "assets/50% done.png"})).as_deref(),
            Some("assets/50% done.png")
        );
        for path in [
            "../secret",
            "a/../secret",
            "a\\..\\secret",
            "/assets/x.png",
            "\\assets\\x.png",
            "C:/secret",
            "%2e%2e/secret",
            "%252e%252e/secret",
            "%25%32%65%25%32%65/secret",
            "a/%25252fsecret",
            "a/%255csecret",
            "a/%2500secret",
            "a/%2fsecret",
        ] {
            assert_eq!(asset_media_path(&json!({ "path": path })), None, "{path}");
        }
        assert_eq!(asset_media_path(&json!({ "id": "a1" })), None);
        assert_eq!(asset_media_path(&json!({ "path": "/" })), None);
    }

    #[test]
    fn image_mime_type_prefers_sidecar_then_extension_then_header() {
        // Sidecar mimeType wins.
        assert_eq!(
            image_mime_type("assets/x.png", Some("image/webp"), Some("image/gif")),
            "image/webp"
        );
        // A non-image sidecar value is ignored; extension decides.
        assert_eq!(
            image_mime_type("assets/x.jpg", Some("application/json"), None),
            "image/jpeg"
        );
        assert_eq!(image_mime_type("assets/x.PNG", None, None), "image/png");
        // No sidecar/extension signal → the response header.
        assert_eq!(
            image_mime_type("assets/x.bin", None, Some("image/webp")),
            "image/webp"
        );
        // Nothing usable → the worker's png default.
        assert_eq!(
            image_mime_type("assets/x.bin", None, Some("text/html")),
            "image/png"
        );
    }

    // -----------------------------------------------------------------------
    // submit_video_job (sc-10235): args → VideoJobRequest mapping, all four
    // tool modes + their mode-specific required fields.
    // -----------------------------------------------------------------------

    fn video_args_from(value: Value) -> SubmitVideoJobArgs {
        serde_json::from_value(value).expect("video args deserialize")
    }

    #[test]
    fn video_job_body_minimal_generate_is_text_to_video() {
        // Absent optionals must be OMITTED — the API's serde defaults
        // (duration 6, fps 25, 768x512, ltx_2_3 …) are authoritative.
        let args = video_args_from(json!({ "projectId": "p1", "prompt": "a storm" }));
        assert_eq!(
            video_job_body(&args).expect("body builds"),
            json!({ "projectId": "p1", "mode": "text_to_video", "prompt": "a storm" })
        );
    }

    /// SW-7523: video NAG and its CFG-off guidance ride in the `advanced` keys enqueue validates.
    #[test]
    fn video_job_body_threads_nag_and_guidance_into_advanced() {
        let nag = json!({"negativePrompt":"flicker","phi":4,"tau":2.5,"alpha":0.25});
        let args = video_args_from(json!({
            "projectId": "p1", "prompt": "a storm", "model": "wan_2_2",
            "guidanceScale": 1.0, "nag": nag, "steps": 20
        }));
        let body = video_job_body(&args).expect("body builds");
        assert_eq!(
            body["advanced"],
            json!({"steps": 20, "guidanceScale": 1.0, "nag": nag})
        );
        let args = video_args_from(json!({ "projectId": "p1", "prompt": "a storm", "nag": null }));
        assert!(video_job_body(&args)
            .expect("body builds")
            .get("advanced")
            .is_none());
    }

    #[test]
    fn video_job_body_generate_with_source_image_is_image_to_video() {
        let args = video_args_from(json!({
            "projectId": "p1",
            "prompt": "a storm",
            "mode": "generate",
            "sourceAssetId": "img_1"
        }));
        let body = video_job_body(&args).expect("body builds");
        assert_eq!(body["mode"], "image_to_video");
        assert_eq!(body["sourceAssetId"], "img_1");
    }

    #[test]
    fn video_job_body_generate_with_both_frames_is_first_last_frame() {
        let args = video_args_from(json!({
            "projectId": "p1",
            "prompt": "a storm",
            "sourceAssetId": "img_first",
            "lastFrameAssetId": "img_last"
        }));
        let body = video_job_body(&args).expect("body builds");
        assert_eq!(body["mode"], "first_last_frame");
        assert_eq!(body["sourceAssetId"], "img_first");
        assert_eq!(body["lastFrameAssetId"], "img_last");

        // A last frame without a first frame is ambiguous → rejected.
        let args = video_args_from(json!({
            "projectId": "p1",
            "prompt": "a storm",
            "lastFrameAssetId": "img_last"
        }));
        let error = video_job_body(&args).expect_err("last frame alone rejected");
        assert!(error.contains("sourceAssetId"), "{error}");
    }

    #[test]
    fn video_job_body_extend_requires_and_threads_the_source_clip() {
        let args =
            video_args_from(json!({ "projectId": "p1", "prompt": "keep going", "mode": "extend" }));
        let error = video_job_body(&args).expect_err("clipless extend rejected");
        assert!(error.contains("sourceClipAssetId"), "{error}");

        let args = video_args_from(json!({
            "projectId": "p1",
            "prompt": "keep going",
            "mode": "extend",
            "sourceClipAssetId": "clip_1"
        }));
        let body = video_job_body(&args).expect("body builds");
        assert_eq!(body["mode"], "extend_clip");
        assert_eq!(body["sourceClipAssetId"], "clip_1");
    }

    #[test]
    fn video_job_body_bridge_requires_both_clips() {
        let args = video_args_from(json!({
            "projectId": "p1",
            "prompt": "bridge",
            "mode": "bridge",
            "sourceClipAssetId": "clip_left"
        }));
        let error = video_job_body(&args).expect_err("one-sided bridge rejected");
        assert!(error.contains("bridgeRightClipAssetId"), "{error}");

        let args = video_args_from(json!({
            "projectId": "p1",
            "prompt": "bridge",
            "mode": "bridge",
            "sourceClipAssetId": "clip_left",
            "bridgeRightClipAssetId": "clip_right"
        }));
        let body = video_job_body(&args).expect("body builds");
        assert_eq!(body["mode"], "video_bridge");
        assert_eq!(body["sourceClipAssetId"], "clip_left");
        assert_eq!(body["bridgeRightClipAssetId"], "clip_right");
    }

    #[test]
    fn video_job_body_person_replace_requires_clip_track_and_character() {
        let base = json!({ "projectId": "p1", "prompt": "swap", "mode": "person_replace" });

        let error = video_job_body(&video_args_from(base.clone()))
            .expect_err("clipless person_replace rejected");
        assert!(error.contains("sourceClipAssetId"), "{error}");

        let mut with_clip = base.clone();
        with_clip["sourceClipAssetId"] = json!("clip_1");
        let error = video_job_body(&video_args_from(with_clip.clone()))
            .expect_err("trackless person_replace rejected");
        assert!(error.contains("personTrackId"), "{error}");

        with_clip["personTrackId"] = json!("track_1");
        let error = video_job_body(&video_args_from(with_clip.clone()))
            .expect_err("characterless person_replace rejected");
        assert!(error.contains("characterId"), "{error}");

        with_clip["characterId"] = json!("char_1");
        with_clip["replacementMode"] = json!("full_body");
        let body = video_job_body(&video_args_from(with_clip)).expect("body builds");
        assert_eq!(body["mode"], "replace_person");
        assert_eq!(body["sourceClipAssetId"], "clip_1");
        assert_eq!(body["personTrackId"], "track_1");
        assert_eq!(body["characterId"], "char_1");
        assert_eq!(body["replacementMode"], "full_body");
    }

    /// sc-17160: the audio references reach the request body verbatim, and are OMITTED when the
    /// caller names none rather than being sent as an empty array.
    ///
    /// The omission matters: `video_job_body` only inserts keys the caller supplied, and the API's
    /// DTO defaults an absent `referenceAudioAssetIds` to empty. Sending `[]` unconditionally would
    /// be indistinguishable in behaviour but would put a key on every MCP video request that names
    /// no audio, which is not what the other optional fields do.
    #[test]
    fn video_job_body_carries_reference_audio_asset_ids() {
        let args = video_args_from(json!({
            "projectId": "p1",
            "prompt": "the subject speaks",
            "referenceAudioAssetIds": ["asset_voice", "asset_music"]
        }));
        let body = video_job_body(&args).expect("body builds");
        assert_eq!(
            body["referenceAudioAssetIds"],
            json!(["asset_voice", "asset_music"])
        );

        let without = video_args_from(json!({ "projectId": "p1", "prompt": "a storm" }));
        let body = video_job_body(&without).expect("body builds");
        assert!(
            body.get("referenceAudioAssetIds").is_none(),
            "an unnamed optional field stays off the body: {body}"
        );
    }

    /// sc-17161: `reference` is a real mode, not a synonym for `generate`.
    ///
    /// `reference_to_video` is Ref2VA's ONLY mode, and the mode sc-17160's `referenceAudioAssetIds`
    /// field exists to feed — the field was on the tool while the single mode that consumes it was
    /// not, so an agent could set audio references and never render with them.
    ///
    /// All three reference kinds together is the shape the checkpoint serves; the audio kind is
    /// a COMPANION, and an audio-only set is refused (sc-19574, asserted below).
    #[test]
    fn video_job_body_reference_mode_carries_all_three_reference_kinds() {
        let args = video_args_from(json!({
            "projectId": "p1",
            "prompt": "the woman from <Picture 1> speaks with the voice from <Audio 1>",
            "mode": "reference",
            "referenceAssetIds": ["img_1", "img_2"],
            "sourceClipAssetIds": ["clip_1"],
            "referenceAudioAssetIds": ["aud_1"],
            "model": "minimax_h3_ref"
        }));
        let body = video_job_body(&args).expect("body builds");
        assert_eq!(body["mode"], "reference_to_video");
        assert_eq!(body["referenceAssetIds"], json!(["img_1", "img_2"]));
        assert_eq!(body["sourceClipAssetIds"], json!(["clip_1"]));
        assert_eq!(body["referenceAudioAssetIds"], json!(["aud_1"]));
        assert_eq!(body["model"], "minimax_h3_ref");
    }

    /// The gate is "at least one VISUAL reference" — an image or a video clip — with audio as a
    /// companion (sc-19574). It delegates to
    /// `sceneworks_core::video_request::classify_reference_set`, the same predicate
    /// `validate_video_job` and the worker read, so this asserts the tool's END of the shared rule.
    ///
    /// sc-17161 wrote this test the other way round, admitting an audio-only set, because
    /// `validate_video_job` did. The reference implementation settles it: diffusers `MiniMaxH3`
    /// documents `MiniMaxH3AudioReference` as "never on its own … It never reaches the conditioner"
    /// and `before_encoder.py` raises on `set(kinds) == {"audio"}`. An audio-only set leaves the
    /// visual stream unconditioned, so refusing it here is what stops an agent building a request
    /// the tool accepts and the worker then rejects.
    #[test]
    fn video_job_body_reference_mode_needs_a_visual_reference_not_audio_alone() {
        let empty =
            video_args_from(json!({ "projectId": "p1", "prompt": "x", "mode": "reference" }));
        let error = video_job_body(&empty).expect_err("referenceless reference mode rejected");
        assert!(error.contains("referenceAssetIds"), "{error}");
        assert!(error.contains("sourceClipAssetIds"), "{error}");

        // An explicitly EMPTY list is the same as naming none — otherwise `[]` would slip past the
        // gate here and be refused by the API instead, which is the fail-fast this check exists for.
        let blank = video_args_from(json!({
            "projectId": "p1", "prompt": "x", "mode": "reference", "referenceAssetIds": []
        }));
        assert!(
            video_job_body(&blank).is_err(),
            "an empty list is not a reference"
        );

        // THE sc-19574 SHAPE. Audio alone, no image and no clip: the tool must refuse it, and the
        // message must be the audio one — an `is_err()` here would also be satisfied by the
        // no-references-at-all arm above, which is a different (and, for this caller, wrong) reason.
        let audio_only = video_args_from(json!({
            "projectId": "p1",
            "prompt": "the voice from <Audio 1>",
            "mode": "reference",
            "model": "minimax_h3_ref",
            "referenceAudioAssetIds": ["aud_1", "aud_2"]
        }));
        let error =
            video_job_body(&audio_only).expect_err("an audio-only reference set is refused");
        // On a catalog MiniMax-H3 entry the shared composition rule (SW-6060) says so.
        assert!(
            error.contains("audio reference must be paired"),
            "the refusal must name the audio rule, not the empty-set one: {error}"
        );
        // …and the model-agnostic arm says the same for any other reference model.
        let generic = video_args_from(json!({
            "projectId": "p1", "prompt": "x", "mode": "reference",
            "referenceAudioAssetIds": ["aud_1", "aud_2"]
        }));
        let error = video_job_body(&generic).expect_err("audio alone is refused everywhere");
        assert!(error.contains("cannot be the only reference"), "{error}");
        // SW-6060: the reference entry renders text-only (zero-strength comparisons), so an
        // empty set is admitted THERE — and only there.
        let empty_h3 = video_args_from(json!({
            "projectId": "p1", "prompt": "x", "mode": "reference", "model": "minimax_h3_ref"
        }));
        assert_eq!(
            video_job_body(&empty_h3).unwrap()["mode"],
            "reference_to_video"
        );

        // Each VISUAL kind alone is enough, and audio riding along with either is fine.
        for field in ["referenceAssetIds", "sourceClipAssetIds"] {
            let mut payload = json!({ "projectId": "p1", "prompt": "x", "mode": "reference" });
            payload[field] = json!(["only_one"]);
            let body = video_job_body(&video_args_from(payload.clone()))
                .unwrap_or_else(|error| panic!("{field} alone is a valid reference set: {error}"));
            assert_eq!(body["mode"], "reference_to_video");
            assert_eq!(body[field], json!(["only_one"]));

            payload["referenceAudioAssetIds"] = json!(["aud_1"]);
            let body = video_job_body(&video_args_from(payload)).unwrap_or_else(|error| {
                panic!("{field} + audio is a valid reference set: {error}")
            });
            assert_eq!(body["referenceAudioAssetIds"], json!(["aud_1"]));
        }
    }

    /// SW-6056: `refModIds` reaches the API as `{id, strength}` objects, a RefMod alone satisfies
    /// reference mode, and the key is absent when the caller names none.
    #[test]
    fn video_job_body_carries_ref_mods_and_counts_them_as_visual_references() {
        let args: SubmitVideoJobArgs = serde_json::from_value(json!({
            "projectId": "p", "prompt": "rain", "model": "minimax_h3_ref", "mode": "reference",
            "refModIds": [{"id": "refmod_a", "strength": 0.5}, {"id": "refmod_b"}]
        }))
        .unwrap();
        let body = video_job_body(&args).unwrap();
        assert_eq!(body["mode"], "reference_to_video");
        assert_eq!(
            body["refModIds"],
            json!([{"id": "refmod_a", "strength": 0.5}, {"id": "refmod_b"}])
        );
        let bare: SubmitVideoJobArgs = serde_json::from_value(json!({
            "projectId": "p", "prompt": "rain", "model": "wan_2_2"
        }))
        .unwrap();
        assert!(video_job_body(&bare).unwrap().get("refModIds").is_none());
        // SW-6062: a contributing RefMod is a visual partner for an audio reference on the
        // reference entry (the engine's `validate_borrowed_with_refmods`, inference 971ba904f); a
        // zero-strength one is not.
        let paired: SubmitVideoJobArgs = serde_json::from_value(json!({
            "projectId": "p", "prompt": "rain", "model": "minimax_h3_ref", "mode": "reference",
            "refModIds": [{"id": "refmod_a"}], "referenceAudioAssetIds": ["aud"]
        }))
        .unwrap();
        video_job_body(&paired).expect("audio beside a contributing RefMod is accepted");
        let unpaired: SubmitVideoJobArgs = serde_json::from_value(json!({
            "projectId": "p", "prompt": "rain", "model": "minimax_h3_ref", "mode": "reference",
            "refModIds": [{"id": "refmod_a", "strength": 0}], "referenceAudioAssetIds": ["aud"]
        }))
        .unwrap();
        assert!(video_job_body(&unpaired)
            .unwrap_err()
            .contains("audio reference must be paired"));
        // RefMods ride on the base entry too, in its own modes, carrying the guide knobs.
        let base: SubmitVideoJobArgs = serde_json::from_value(json!({
            "projectId": "p", "prompt": "rain", "model": "minimax_h3", "mode": "extend",
            "sourceClipAssetId": "clip", "refModIds": [{"id": "refmod_a"}],
            "motionAnchorFrames": 39, "trimOverlap": false
        }))
        .unwrap();
        let body = video_job_body(&base).unwrap();
        assert_eq!(body["mode"], "extend_clip");
        assert_eq!(
            body["advanced"],
            json!({"motionAnchorFrames": 39, "trimOverlap": false})
        );
        assert!(serde_json::from_value::<SubmitVideoJobArgs>(json!({
            "projectId": "p", "prompt": "rain", "refModIds": [{"id": "x", "weight": 1}]
        }))
        .is_err());
    }

    /// SW-7367: `generate_image` takes the same RefMod shape as `submit_video_job`, sends it to the
    /// API unchanged, treats null as omitted, and refuses an unknown field.
    #[test]
    fn image_job_body_carries_ref_mods_and_their_composition_like_video() {
        let ref_mods = json!([
            {"id": "refmod_a", "strength": 0.5, "options": {"copies": 2}, "artifactSha256": "ab".repeat(32),
             "name": "Ada", "latentSha256": "cd".repeat(32)},
            {"id": "refmod_b"}
        ]);
        let composition = json!({"retention": 0.7, "axes": [{"id": "look", "value": -0.5}]});
        let image: GenerateImageInput = serde_json::from_value(json!({
            "projectId": "p", "prompt": "rain", "model": "minimax_h3_image",
            "refModIds": ref_mods, "refModComposition": composition
        }))
        .unwrap();
        let body = image_job_body(&image.decode().unwrap()).unwrap();
        assert_eq!(body["mode"], "text_to_image");
        assert_eq!(body["refModIds"], ref_mods);
        assert_eq!(body["refModComposition"], composition);
        let video: SubmitVideoJobArgs = serde_json::from_value(json!({
            "projectId": "p", "prompt": "rain", "model": "minimax_h3_ref", "mode": "reference",
            "refModIds": ref_mods, "refModComposition": composition
        }))
        .unwrap();
        let video = video_job_body(&video).unwrap();
        assert_eq!(video["refModIds"], body["refModIds"]);
        assert_eq!(video["refModComposition"], body["refModComposition"]);

        let none: GenerateImageInput = serde_json::from_value(json!({
            "projectId": "p", "prompt": "rain", "refModIds": null, "refModComposition": null
        }))
        .unwrap();
        let body = image_job_body(&none.decode().unwrap()).unwrap();
        assert!(body.get("refModIds").is_none() && body.get("refModComposition").is_none());

        let unknown: GenerateImageInput = serde_json::from_value(json!({
            "projectId": "p", "prompt": "rain", "refModIds": [{"id": "x", "weight": 1}]
        }))
        .unwrap();
        assert!(unknown.decode().is_err());
    }

    /// SW-6059: every case of the shared composition table reaches the API body with each RefMod's
    /// `options`, its pin and the request-level `refModComposition` exactly as authored — the tool
    /// never re-shapes them (the API types them with the engine) — and a case whose rows all
    /// contribute nothing is no reference set.
    #[test]
    fn video_job_body_carries_ref_mod_composition_unchanged() {
        let table: Value = serde_json::from_str(include_str!(
            "../../sceneworks-options/tests/fixtures/ref_mod_composition_cases.json"
        ))
        .unwrap();
        for case in table["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let mut input = json!({
                "projectId": "p", "prompt": "rain", "model": "minimax_h3_ref", "mode": "reference",
                "refModIds": case["refModIds"],
            });
            if let Some(composition) = case.get("refModComposition") {
                input["refModComposition"] = composition.clone();
            }
            let parsed = serde_json::from_value::<SubmitVideoJobArgs>(input);
            if case["expect"]["shapeOk"] != json!(true) {
                assert!(
                    parsed.is_err(),
                    "{name}: a malformed shape is refused by the tool schema"
                );
                continue;
            }
            let body =
                video_job_body(&parsed.unwrap()).unwrap_or_else(|error| panic!("{name}: {error}"));
            // Same selections (a strength authored as `1` arrives as the f64 `1.0`).
            let typed = |value: &Value| {
                serde_json::from_value::<Vec<sceneworks_core::refmod::RefModSelection>>(
                    value.clone(),
                )
                .unwrap()
            };
            assert_eq!(
                typed(&body["refModIds"]),
                typed(&case["refModIds"]),
                "{name}"
            );
            for (sent, authored) in body["refModIds"]
                .as_array()
                .unwrap()
                .iter()
                .zip(case["refModIds"].as_array().unwrap())
            {
                assert_eq!(sent.get("options"), authored.get("options"), "{name}");
            }
            assert_eq!(
                body.get("refModComposition"),
                case.get("refModComposition"),
                "{name}"
            );
        }
        let pinned: SubmitVideoJobArgs = serde_json::from_value(json!({
            "projectId": "p", "prompt": "rain", "model": "minimax_h3_ref", "mode": "reference",
            "refModIds": [{"id": "refmod_a", "artifactSha256": "ab".repeat(32)}]
        }))
        .unwrap();
        assert_eq!(
            video_job_body(&pinned).unwrap()["refModIds"][0]["artifactSha256"],
            json!("ab".repeat(32))
        );
    }

    #[test]
    fn ref_mod_body_leaves_omitted_recipe_fields_to_the_identity_preset() {
        let args: CreateRefModArgs = serde_json::from_value(json!({
            "projectId": "p",
            "inputs": [{"kind": "asset", "assetId": "a"}, {"kind": "folder", "path": "assets/refs"}],
            "mask": {"kind": "broadcast", "assetId": "m"},
            "load": {"gifFrames": "all"},
            "name": "Ada",
            "recipe": {"maxTokens": 4096, "mode": "training", "refineSteps": 0},
        }))
        .unwrap();
        assert_eq!(
            ref_mod_request_body(&args, true).unwrap(),
            json!({
                "inputs": [{"kind": "asset", "assetId": "a"}, {"kind": "folder", "path": "assets/refs"}],
                "mask": {"kind": "broadcast", "assetId": "m"},
                "load": {"gifFrames": "all"},
                "recipe": {"maxTokens": 4096, "mode": "training", "refineSteps": 0, "name": "Ada"},
            })
        );
        // Every recipe field the engine defines is accepted as authored.
        let full =
            serde_json::to_value(sceneworks_core::refmod::RefModRecipe::refined("Ada")).unwrap();
        let args: CreateRefModArgs = serde_json::from_value(json!({
            "projectId": "p", "inputs": [{"kind": "asset", "assetId": "a"}], "recipe": full,
        }))
        .unwrap();
        assert_eq!(ref_mod_request_body(&args, true).unwrap()["recipe"], full);
    }

    /// SW-6057: MCP refuses with the shared rules (the same messages the API and worker give)
    /// before calling the API.
    #[test]
    fn ref_mod_body_validation_matches_the_shared_rules() {
        let body = |value: Value, require_name: bool| {
            let args: CreateRefModArgs = serde_json::from_value(value).unwrap();
            ref_mod_request_body(&args, require_name)
        };
        let shared_recipe = |recipe: Value| {
            sceneworks_core::refmod::recipe_from_value(Some(&recipe))
                .and_then(|recipe| sceneworks_core::refmod::normalize_recipe(&recipe))
                .unwrap_err()
                .message
        };
        for (recipe, needle) in [
            (json!({"name": "x", "shortEdge": 1000}), "shortEdge"),
            (json!({"name": "x", "poolH": 3}), "poolH"),
            (json!({"name": "x", "pool": 16}), "unknown field"),
            (json!({"name": ""}), "give the RefMod a name"),
        ] {
            let message = body(
                json!({"projectId": "p", "inputs": [{"kind": "asset", "assetId": "a"}], "recipe": recipe}),
                true,
            )
            .unwrap_err();
            assert!(message.contains(needle), "{message}");
            assert_eq!(message, shared_recipe(recipe));
        }
        // Dataset subject masks take no ids.
        body(
            json!({"projectId": "p", "inputs": [{"kind": "dataset", "datasetId": "ds"}],
                   "mask": {"kind": "datasetSubjectMasks"}, "name": "x"}),
            true,
        )
        .unwrap();
        assert!(body(
            json!({"projectId": "p", "inputs": [{"kind": "dataset", "datasetId": "ds"}],
                   "mask": {"kind": "datasetSubjectMasks", "assetId": "m"}, "name": "x"}),
            true,
        )
        .is_err());
        // A preview may be unnamed.
        body(
            json!({"projectId": "p", "inputs": [{"kind": "asset", "assetId": "a"}]}),
            false,
        )
        .unwrap();
        for (value, needle) in [
            (
                json!({"projectId": "p", "inputs": [], "name": "x"}),
                "at least one",
            ),
            (
                json!({"projectId": "p", "inputs": [{"kind": "folder", "path": "../x"}], "name": "x"}),
                "project-relative folder",
            ),
            (
                json!({"projectId": "p", "inputs": [{"kind": "url", "url": "x"}], "name": "x"}),
                "inputs/mask/load",
            ),
            (
                json!({"projectId": "p", "inputs": [{"kind": "asset", "assetId": "a"}], "load": {"maxEdge": 1000}, "name": "x"}),
                "maxEdge",
            ),
            (
                json!({"projectId": "p", "inputs": [{"kind": "asset", "assetId": "a"}], "mask": {"kind": "perSource", "assetIds": []}, "name": "x"}),
                "mask",
            ),
        ] {
            let message = body(value.clone(), true).unwrap_err();
            assert!(message.contains(needle), "{value}: {message}");
        }
    }

    #[test]
    fn compact_ref_mods_keeps_the_fields_a_caller_needs() {
        let compact = compact_ref_mods(&json!([{
            "id": "refmod_a", "name": "Ada", "description": "", "conceptType": "identity",
            "tags": [], "kind": "video", "tokenCount": 8192, "installState": "installed",
            "baseModel": "minimax_h3_ref", "createdAt": "2026-11-30T00:00:00Z",
            "scope": "project", "projectId": "p1", "artifactSha256": "ab".repeat(32),
            "provenance": {"sourceAssets": []}, "source": {"path": "refmods/refmod_a/x"}
        }]));
        assert_eq!(compact[0]["id"], "refmod_a");
        assert_eq!(compact[0]["tokenCount"], 8192);
        // SW-6062: the library and the artifact identity a caller pins on a submission.
        assert_eq!(compact[0]["scope"], "project");
        assert_eq!(compact[0]["projectId"], "p1");
        assert_eq!(compact[0]["artifactSha256"], "ab".repeat(32));
        assert!(compact[0].get("provenance").is_none());
        assert!(compact[0].get("source").is_none());
    }

    /// sc-17161: `steps` rides in `advanced`, the only place `requested_steps` reads it from.
    ///
    /// Without this the tool could submit nothing but the model's `defaults.steps` — 50 for
    /// MiniMax-H3, measured in HOURS at its default canvas — so the cheap draft an agent would
    /// reach for first was unreachable through MCP. A top-level `steps` key would be accepted by
    /// the DTO's `deny_unknown_fields`-free serde and then silently ignored, which is worse than
    /// a rejection.
    #[test]
    fn video_job_body_puts_steps_in_advanced_and_omits_it_otherwise() {
        let args = video_args_from(json!({
            "projectId": "p1", "prompt": "a storm", "steps": 4
        }));
        let body = video_job_body(&args).expect("body builds");
        assert_eq!(body["advanced"], json!({ "steps": 4 }));
        assert!(
            body.get("steps").is_none(),
            "a top-level steps key would be read by nothing: {body}"
        );

        let without = video_args_from(json!({ "projectId": "p1", "prompt": "a storm" }));
        let body = video_job_body(&without).expect("body builds");
        assert!(
            body.get("advanced").is_none(),
            "an unnamed step count still means the model's own default: {body}"
        );
    }

    /// The compacted catalog carries the facts a caller needs to build an ACCEPTED request.
    ///
    /// Resolutions alone were survivable while every video model took a continuous duration range.
    /// MiniMax-H3 is not that shape — fourteen `17n + 5` rungs, a one-entry fps menu and a 2-step
    /// floor — so a caller that cannot see the menus guesses an off-menu value and is refused (an
    /// off-menu fps, an out-of-bounds duration) or silently snapped up the frame lattice (an
    /// in-range off-menu duration) — either way, not the request it made.
    /// The reference caps are here for the same reason: MiniMax-H3 Ref2VA's per-list
    /// caps sum PAST its combined ceiling, so the combined number is not derivable from the others.
    #[test]
    fn compact_models_carries_the_request_shaping_limits_and_attribution() {
        let models = json!([{
            "id": "minimax_h3_ref",
            "name": "MiniMax-H3 References",
            "family": "minimax-h3",
            "type": "video",
            "capabilities": ["reference_to_video"],
            "installState": "installed",
            "defaults": { "duration": 5.1667, "fps": 24, "resolution": "1344x768", "steps": 50 },
            "limits": {
                "durations": [5.1667, 14.375],
                "fps": [24],
                "hardMinSteps": 2,
                "resolutions": ["1344x768"],
                "maxReferenceAssets": 9,
                "maxSourceClipAssets": 3,
                "maxReferenceAudioAssets": 3,
                "maxRefMods": 8,
                "maxCombinedReferenceAssets": 12,
                "samplers": ["default"]
            },
            "ui": {
                "attribution": "Powered by MiniMax H3",
                "description": "…",
                "promptGuide": { "title": "MiniMax-H3 Prompt Guide", "path": "/prompt-guides/minimax-h3.md" }
            },
            "downloads": [{ "repo": "SceneWorks/minimax-h3-mlx" }]
        }]);
        let compacted = compact_models(&models);
        let entry = &compacted[0];

        assert_eq!(entry["durations"], json!([5.1667, 14.375]));
        assert_eq!(entry["fps"], json!([24]));
        assert_eq!(entry["minSteps"], 2);
        assert_eq!(entry["maxReferenceAssets"], 9);
        assert_eq!(entry["maxSourceClipAssets"], 3);
        assert_eq!(entry["maxReferenceAudioAssets"], 3);
        assert_eq!(entry["maxRefMods"], 8);
        assert_eq!(entry["maxCombinedReferenceAssets"], 12);
        assert_eq!(entry["attribution"], "Powered by MiniMax H3");
        assert_eq!(entry["promptGuide"]["path"], "/prompt-guides/minimax-h3.md");
        // Still compact: the verbose blocks stay on the full API response.
        assert!(entry.get("downloads").is_none(), "{entry}");
        assert!(entry.get("limits").is_none(), "{entry}");
        assert_eq!(entry["samplers"], json!(["default"]), "{entry}");

        // A model that declares none of it gains no keys — this is per-model, not a shape change.
        let bare =
            json!([{ "id": "svd", "type": "video", "limits": { "resolutions": ["1024x576"] } }]);
        let entry = &compact_models(&bare)[0];
        assert_eq!(entry["resolutions"], json!(["1024x576"]));
        for key in [
            "durations",
            "fps",
            "minSteps",
            "attribution",
            "promptGuide",
            "samplers",
            "imageControls",
        ] {
            assert!(
                entry.get(key).is_none(),
                "{key} must not be invented: {entry}"
            );
        }
    }

    #[test]
    fn video_job_body_rejects_unknown_mode() {
        let args =
            video_args_from(json!({ "projectId": "p1", "prompt": "x", "mode": "style_remix" }));
        let error = video_job_body(&args).expect_err("unknown mode rejected");
        assert!(error.contains("style_remix"), "{error}");
        // The menu the message offers must list every mode the tool actually serves, or a caller
        // is told to use a mode set that is missing the one it needs (sc-17161). It is BUILT from
        // `VIDEO_TOOL_MODES` now (sc-19576) rather than hand-typed, so this iterates the real list
        // instead of spot-checking three names — the spot check is what let it go stale.
        for mode in VIDEO_TOOL_MODES {
            assert!(
                error.contains(mode),
                "the menu omits `{mode}`, a mode the tool serves: {error}"
            );
        }
    }

    /// The minimal argument set each `VIDEO_TOOL_MODES` entry needs to build a body, so the
    /// reachability guard below drives the REAL mapper rather than asserting over a name list.
    /// `generate` appears three times because it is the one entry that picks its wire mode from the
    /// media it was handed.
    fn video_tool_mode_cases() -> Vec<(&'static str, Value)> {
        vec![
            ("generate", json!({})),
            ("generate", json!({ "sourceAssetId": "img_1" })),
            (
                "generate",
                json!({ "sourceAssetId": "img_1", "lastFrameAssetId": "img_2" }),
            ),
            ("reference", json!({ "referenceAssetIds": ["img_1"] })),
            ("extend", json!({ "sourceClipAssetId": "clip_1" })),
            (
                "bridge",
                json!({ "sourceClipAssetId": "clip_1", "bridgeRightClipAssetId": "clip_2" }),
            ),
            (
                "person_replace",
                json!({ "sourceClipAssetId": "clip_1", "personTrackId": "track_1", "characterId": "char_1" }),
            ),
            ("video_to_video", json!({ "sourceClipAssetId": "clip_1" })),
            (
                "reference_video_to_video",
                json!({ "sourceClipAssetId": "clip_1", "referenceAssetIds": ["img_1"] }),
            ),
            (
                "multi_video_to_video",
                json!({ "sourceClipAssetIds": ["clip_1", "clip_2"] }),
            ),
            (
                "ads2v",
                json!({
                    "sourceClipAssetId": "clip_1",
                    "referenceClipAssetId": "clip_2",
                    "referenceAssetIds": ["img_1"]
                }),
            ),
            (
                "animate_character",
                json!({ "sourceClipAssetId": "clip_1", "referenceAssetIds": ["img_1"] }),
            ),
        ]
    }

    /// **THE REACHABILITY GUARD (sc-19576).** Every mode the API's `VIDEO_JOB_MODES` allow-list
    /// admits is reachable from this tool, and nothing here trusts a comment or a count.
    ///
    /// Both sides are read from the real thing. The REACHABLE set is collected by CALLING
    /// `video_job_body` for every `VIDEO_TOOL_MODES` entry and recording the wire mode it actually
    /// emitted — so a name with no `match` arm, or an arm that emits the wrong string, is red. The
    /// ADMITTED set comes from the core contract consumed by the API, so refactoring
    /// or formatting an application file cannot change this reachability guard.
    ///
    /// The shipped comment that made this necessary claimed `reference_to_video` was "the ONLY one
    /// of the twelve this tool could not reach" while five others were also unreachable. A comment
    /// asserting completeness stops the next reader from checking; this does the checking.
    #[test]
    fn video_job_body_reaches_every_mode_the_api_admits() {
        let admitted: BTreeSet<String> = sceneworks_core::video_request::VIDEO_JOB_MODES
            .iter()
            .map(|mode| (*mode).to_owned())
            .collect();
        assert!(
            admitted.len() >= 12,
            "the admitted mode contract must retain every shipped mode: {admitted:?}"
        );
        assert_eq!(
            admitted.len(),
            sceneworks_core::video_request::VIDEO_JOB_MODES.len(),
            "the admitted mode contract must not contain duplicate modes"
        );

        let mut reachable: BTreeSet<String> = BTreeSet::new();
        for (mode, media) in video_tool_mode_cases() {
            let mut payload = json!({ "projectId": "p1", "prompt": "x", "mode": mode });
            payload
                .as_object_mut()
                .expect("payload object")
                .extend(media.as_object().expect("media object").clone());
            let body = video_job_body(&video_args_from(payload))
                .unwrap_or_else(|error| panic!("`{mode}` must build a body: {error}"));
            reachable.insert(
                body["mode"]
                    .as_str()
                    .expect("every body names a wire mode")
                    .to_owned(),
            );
        }

        assert_eq!(
            reachable, admitted,
            "the modes `submit_video_job` can emit no longer match the modes the API admits. A \
             mode in `admitted` and not in `reachable` is one an agent cannot ask for at all; one \
             in `reachable` and not in `admitted` would 400 on every call with \"Unsupported video \
             mode\"."
        );

        // Every entry of the tool's own menu must have produced something — a name in
        // `VIDEO_TOOL_MODES` with no case here would otherwise be silently untested.
        let covered: BTreeSet<&str> = video_tool_mode_cases()
            .into_iter()
            .map(|(mode, _)| mode)
            .collect();
        let declared: BTreeSet<&str> = VIDEO_TOOL_MODES.iter().copied().collect();
        assert_eq!(
            covered, declared,
            "every VIDEO_TOOL_MODES entry needs a case in `video_tool_mode_cases`"
        );
    }

    /// Each of the five modes sc-19576 added carries its own required-asset check, and each names
    /// the field it is missing. Asserted per-refusal rather than with `is_err()`: these calls each
    /// omit ONE field, so a coarse assertion would be satisfied by the wrong arm rejecting for the
    /// wrong reason — the exact false green this epic has already shipped once.
    #[test]
    fn the_five_added_modes_each_refuse_their_own_missing_media() {
        let cases: &[(&str, Value, &str)] = &[
            ("video_to_video", json!({}), "sourceClipAssetId"),
            (
                "reference_video_to_video",
                json!({ "referenceAssetIds": ["img_1"] }),
                "sourceClipAssetId",
            ),
            (
                "reference_video_to_video",
                json!({ "sourceClipAssetId": "clip_1" }),
                "referenceAssetIds",
            ),
            (
                "multi_video_to_video",
                json!({ "sourceClipAssetIds": ["clip_1"] }),
                "sourceClipAssetIds",
            ),
            (
                "ads2v",
                json!({ "referenceClipAssetId": "clip_2", "referenceAssetIds": ["img_1"] }),
                "sourceClipAssetId",
            ),
            (
                "ads2v",
                json!({ "sourceClipAssetId": "clip_1", "referenceAssetIds": ["img_1"] }),
                "referenceClipAssetId",
            ),
            (
                "ads2v",
                json!({ "sourceClipAssetId": "clip_1", "referenceClipAssetId": "clip_2" }),
                "referenceAssetIds",
            ),
            (
                "animate_character",
                json!({ "referenceAssetIds": ["img_1"] }),
                "sourceClipAssetId",
            ),
            (
                "animate_character",
                json!({ "sourceClipAssetId": "clip_1" }),
                "referenceAssetIds",
            ),
        ];
        for (mode, media, missing) in cases {
            let mut payload = json!({ "projectId": "p1", "prompt": "x", "mode": mode });
            payload
                .as_object_mut()
                .expect("payload object")
                .extend(media.as_object().expect("media object").clone());
            let error = match video_job_body(&video_args_from(payload)) {
                Err(error) => error,
                Ok(body) => panic!("`{mode}` without {missing} must be refused, got {body}"),
            };
            assert!(
                error.contains(missing),
                "`{mode}` must name the field it is missing ({missing}): {error}"
            );
        }

        // `animate_character` takes the character from EITHER list, so the `sourceAssetId` spelling
        // must be accepted — a check that demanded `referenceAssetIds` would refuse a shape
        // `validate_video_job` admits.
        let body = video_job_body(&video_args_from(json!({
            "projectId": "p1",
            "prompt": "x",
            "mode": "animate_character",
            "sourceClipAssetId": "clip_1",
            "sourceAssetId": "img_1"
        })))
        .expect("the i2v spelling of the character reference is accepted");
        assert_eq!(body["mode"], "animate_character");
    }

    #[test]
    fn video_job_body_maps_every_optional_field() {
        let args = video_args_from(json!({
            "projectId": "p1",
            "prompt": "a storm",
            "negativePrompt": "static",
            "model": "ltx_2_3",
            "duration": 8.5,
            "fps": 24,
            "width": 1280,
            "height": 720,
            "quality": "high",
            "seed": 42,
            "loras": [{ "id": "lora1", "weight": 0.8 }],
            "characterId": "char_1"
        }));
        assert_eq!(
            video_job_body(&args).expect("body builds"),
            json!({
                "projectId": "p1",
                "mode": "text_to_video",
                "prompt": "a storm",
                "negativePrompt": "static",
                "model": "ltx_2_3",
                "duration": 8.5,
                "fps": 24,
                "width": 1280,
                "height": 720,
                "quality": "high",
                "seed": 42,
                "loras": [{ "id": "lora1", "weight": 0.8 }],
                "characterId": "char_1"
            })
        );
    }

    // -----------------------------------------------------------------------
    // get_job_status / get_job_result (sc-10235): snapshot + result mapping.
    // -----------------------------------------------------------------------

    #[test]
    fn compact_job_status_keeps_the_generic_polling_fields() {
        let job = json!({
            "id": "job_abc",
            "type": "video_generate",
            "status": "running",
            "projectId": "p1",
            "stage": "generating",
            "message": "step 12/40",
            "progress": 0.3,
            "etaSeconds": 95,
            "elapsedSeconds": 41,
            "error": null,
            "createdAt": "2026-07-07T00:00:00Z",
            "completedAt": null,
            // Verbose snapshot fields that must be dropped:
            "payload": { "prompt": "x" },
            "result": {},
            "workerId": "w1",
            "attempts": 1
        });
        assert_eq!(
            compact_job_status(&job),
            json!({
                "jobId": "job_abc",
                "type": "video_generate",
                "status": "running",
                "projectId": "p1",
                "stage": "generating",
                "message": "step 12/40",
                "etaSeconds": 95,
                "elapsedSeconds": 41,
                "createdAt": "2026-07-07T00:00:00Z",
                "progressPercent": 30
            })
        );
    }

    #[test]
    fn compact_job_status_surfaces_the_failure_error_and_drops_empty_strings() {
        let job = json!({
            "id": "job_abc",
            "status": "failed",
            "stage": "",
            "message": "",
            "progress": 0.2,
            "error": "CUDA out of memory on gpu0"
        });
        assert_eq!(
            compact_job_status(&job),
            json!({
                "jobId": "job_abc",
                "status": "failed",
                "error": "CUDA out of memory on gpu0",
                "progressPercent": 20
            })
        );
    }

    #[test]
    fn job_error_detail_falls_back_when_the_worker_recorded_nothing() {
        assert_eq!(job_error_detail(&json!({ "error": "boom" })), "boom");
        assert_eq!(
            job_error_detail(&json!({ "error": "" })),
            "the worker reported no error detail"
        );
        assert_eq!(
            job_error_detail(&json!({})),
            "the worker reported no error detail"
        );
    }

    #[test]
    fn valid_job_id_rejects_path_and_query_metacharacters() {
        assert_eq!(valid_job_id("job_ab12cd34"), Ok("job_ab12cd34"));
        assert_eq!(valid_job_id("  job-1  "), Ok("job-1"));
        assert!(valid_job_id("").is_err());
        assert!(valid_job_id("../secrets").is_err());
        assert!(valid_job_id("job_1?x=1").is_err());
        assert!(valid_job_id("job 1").is_err());
    }

    #[test]
    fn request_base_url_accepts_only_configured_forwarded_authority() {
        use http::{HeaderMap, HeaderValue, Uri};
        let uri: Uri = "/mcp".parse().unwrap();
        let allowed = vec!["studio.example.com".to_owned()];

        // A plain Host header → http scheme by default.
        let mut headers = HeaderMap::new();
        headers.insert("host", HeaderValue::from_static("192.168.4.97:8000"));
        assert_eq!(
            request_base_url(&headers, &uri, &allowed).as_deref(),
            Some("http://192.168.4.97:8000")
        );

        // A configured reverse-proxy authority wins, and only the first CSV entry is used.
        headers.insert(
            "x-forwarded-host",
            HeaderValue::from_static("studio.example.com, inner:8000"),
        );
        headers.insert("x-forwarded-proto", HeaderValue::from_static("https"));
        assert_eq!(
            request_base_url(&headers, &uri, &allowed).as_deref(),
            Some("https://studio.example.com")
        );

        // An arbitrary forwarded authority never receives ticket-bearing URLs:
        // None deliberately selects the configured API base.
        headers.insert(
            "x-forwarded-host",
            HeaderValue::from_static("attacker.example"),
        );
        assert_eq!(request_base_url(&headers, &uri, &allowed), None);
        assert_eq!(request_base_url(&headers, &uri, &[]), None);

        headers.insert(
            "x-forwarded-host",
            HeaderValue::from_static("studio.example.com"),
        );
        headers.insert("x-forwarded-proto", HeaderValue::from_static("ftp"));
        assert_eq!(request_base_url(&headers, &uri, &allowed), None);

        // No authority anywhere → None so the caller keeps the configured base.
        assert_eq!(request_base_url(&HeaderMap::new(), &uri, &allowed), None);
    }

    #[test]
    fn encode_media_path_encodes_unsafe_segments_but_keeps_separators() {
        // The common case: slug-safe generated paths are byte-identical.
        assert_eq!(
            encode_media_path("assets/images/g1/img_0001.png"),
            "assets/images/g1/img_0001.png"
        );
        // Separators survive; space/#/% inside a segment are encoded.
        assert_eq!(
            encode_media_path("assets/my folder/a#b%c.png"),
            "assets/my%20folder/a%23b%25c.png"
        );
        // A '?' in a segment can't be mistaken for the query string.
        assert_eq!(encode_media_path("a/b?c.png"), "a/b%3Fc.png");
    }

    #[test]
    fn project_id_validation_rejects_normalization_and_encoding_escapes() {
        assert!(valid_project_id("project_123-ABC"));
        for invalid in [
            ".",
            "..",
            "..\\other",
            "../other",
            "project/other",
            "%2e%2e",
            "%252e%252e",
        ] {
            assert!(!valid_project_id(invalid), "{invalid:?} must be rejected");
        }
    }

    #[test]
    fn media_mime_type_prefers_sidecar_then_extension() {
        assert_eq!(
            media_mime_type("clips/c.mp4", Some("video/webm")).as_deref(),
            Some("video/webm")
        );
        assert_eq!(
            media_mime_type("clips/c.MP4", None).as_deref(),
            Some("video/mp4")
        );
        assert_eq!(
            media_mime_type("images/i.png", None).as_deref(),
            Some("image/png")
        );
        // Unknown extension + no sidecar → omit rather than guess.
        assert_eq!(media_mime_type("clips/c.bin", Some("")), None);
    }

    #[test]
    fn job_wait_config_clamped_enforces_invariants() {
        // Normal values pass through untouched.
        let c = JobWaitConfig::clamped(Duration::from_secs(2), Duration::from_secs(600));
        assert_eq!(c.poll_interval, Duration::from_secs(2));
        assert_eq!(c.timeout, Duration::from_secs(600));

        // A zero interval falls back to the default cadence (never sleep(0)).
        let c = JobWaitConfig::clamped(Duration::ZERO, Duration::from_secs(600));
        assert_eq!(c.poll_interval, JobWaitConfig::default().poll_interval);
        assert_eq!(c.timeout, Duration::from_secs(600));

        // A timeout below the interval is raised so the loop polls at least once.
        let c = JobWaitConfig::clamped(Duration::from_secs(10), Duration::from_secs(3));
        assert_eq!(c.poll_interval, Duration::from_secs(10));
        assert_eq!(c.timeout, Duration::from_secs(10));
    }

    #[test]
    fn poll_outage_tolerance_is_elapsed_time_based() {
        let started = tokio::time::Instant::now();
        assert!(!poll_outage_exceeded(
            started,
            started + MAX_POLL_OUTAGE - Duration::from_millis(1)
        ));
        assert!(poll_outage_exceeded(started, started + MAX_POLL_OUTAGE));
    }

    #[test]
    fn job_progress_scales_the_contract_fraction_to_percent() {
        let job = json!({ "progress": 0.375, "stage": "generating", "message": "step 3/8" });
        assert_eq!(job_progress(&job), (38, "generating: step 3/8".to_owned()));
        // Missing fields degrade to a queued zero, and out-of-range clamps.
        assert_eq!(job_progress(&json!({})), (0, "queued".to_owned()));
        assert_eq!(
            job_progress(&json!({ "progress": 7.5, "stage": "saving" })),
            (100, "saving".to_owned())
        );
    }

    /// SW-6060: the tool refuses exactly the MiniMax-H3 compositions the shared table refuses
    /// (the frame-count half waits for the API, which knows the resolved duration), so an agent
    /// never submits a request the API, scheduler or worker would refuse — and never loses one
    /// they would accept.
    #[test]
    fn video_job_body_agrees_with_the_shared_h3_composition_table() {
        use sceneworks_core::options::h3_composition::{
            minimax_h3_composition_error, MinimaxH3Composition,
        };
        let table: Value = serde_json::from_str(include_str!(
            "../../sceneworks-options/tests/fixtures/h3_composition_cases.json"
        ))
        .unwrap();
        let mut checked = 0;
        for case in table["cases"].as_array().unwrap() {
            let payload = case["payload"].as_object().unwrap();
            let wire = payload["mode"].as_str().unwrap();
            let tool_mode = match wire {
                "text_to_video" | "image_to_video" | "first_last_frame" => "generate",
                "reference_to_video" => "reference",
                "extend_clip" => "extend",
                _ => continue,
            };
            // `generate` derives its wire mode from the keyframes, so a row it cannot spell
            // (last-frame only, two keyframes under image_to_video) is not this tool's shape.
            if tool_mode == "generate" {
                let first = payload.contains_key("sourceAssetId");
                let last = payload.contains_key("lastFrameAssetId");
                let derived = match (first, last) {
                    (false, false) => "text_to_video",
                    (true, false) => "image_to_video",
                    (true, true) => "first_last_frame",
                    (false, true) => continue,
                };
                if derived != wire {
                    continue;
                }
            }
            let mut args = payload.clone();
            args.insert("projectId".into(), json!("p"));
            args.insert("prompt".into(), json!("x"));
            args.insert("mode".into(), json!(tool_mode));
            if let Some(advanced) = args.remove("advanced") {
                for (key, value) in advanced.as_object().unwrap() {
                    args.insert(key.clone(), value.clone());
                }
            }
            let shape_ok =
                minimax_h3_composition_error(&MinimaxH3Composition::from_payload(payload, None))
                    .is_none();
            let Ok(args) = serde_json::from_value::<SubmitVideoJobArgs>(Value::Object(args)) else {
                // A value the tool's typed arguments cannot carry (a negative or fractional guide
                // length, a non-boolean trim) is refused at argument parsing.
                assert!(!shape_ok, "{}", case["name"]);
                checked += 1;
                continue;
            };
            let body = video_job_body(&args);
            assert_eq!(body.is_ok(), shape_ok, "{}: {body:?}", case["name"]);
            if let Ok(body) = body {
                assert_eq!(body["mode"], json!(wire), "{}", case["name"]);
                assert_eq!(body["model"], payload["model"], "{}", case["name"]);
                if let Some(advanced) = payload.get("advanced") {
                    for (key, value) in advanced.as_object().unwrap() {
                        assert_eq!(&body["advanced"][key], value, "{}", case["name"]);
                    }
                }
            }
            checked += 1;
        }
        assert!(checked >= 20, "only {checked} rows were exercised");
    }

    /// SW-7368: an image draft reaches the API with every field submission counts slots and steps by.
    #[test]
    fn compose_ref_mods_forwards_an_image_draft() {
        let args: ComposeRefModsArgs = serde_json::from_value(json!({
            "projectId": "p1", "model": "minimax_h3_image",
            "refModIds": [{"id": "refmod_a", "options": {"copies": 2}}],
            "refModComposition": {"stepCurve": {
                "direction": "concept_at_end", "shape": "linear", "value": 1
            }},
            "sourceAssetId": "img_1", "maskAssetId": "img_2", "referenceAssetIds": ["img_3"],
            "scheduler": "beta"
        }))
        .unwrap();
        let body = compose_ref_mods_body(&args);
        for (field, value) in [
            ("model", json!("minimax_h3_image")),
            ("sourceAssetId", json!("img_1")),
            ("maskAssetId", json!("img_2")),
            ("referenceAssetIds", json!(["img_3"])),
            ("advanced", json!({"scheduler": "beta"})),
        ] {
            assert_eq!(body[field], value, "{field}");
        }
    }

    /// SW-6062: `compose_ref_mods` takes `submit_video_job`'s mode names and sends the API mode
    /// the composition rule judges, so the preview refuses what submission refuses. Every row of
    /// the shared table spelled the tool's way reaches the API as the table's wire mode.
    #[test]
    fn compose_ref_mods_sends_the_api_mode_for_the_tools_mode_names() {
        let body = |mode: &str| {
            let args: ComposeRefModsArgs = serde_json::from_value(json!({
                "model": "minimax_h3_ref", "mode": mode, "refModIds": [{"id": "refmod_a"}]
            }))
            .unwrap();
            compose_ref_mods_body(&args)["mode"].clone()
        };
        assert_eq!(body("reference"), "reference_to_video");
        assert_eq!(body(" extend "), "extend_clip");
        assert_eq!(body("generate"), "text_to_video");
        // API names pass through unchanged.
        for wire in [
            "reference_to_video",
            "extend_clip",
            "first_last_frame",
            "text_to_video",
        ] {
            assert_eq!(body(wire), wire);
        }
        // The translated draft is judged by the shared rule exactly like the submitted one: the
        // base entry serves no `reference` mode, which an untranslated name would never reveal.
        use sceneworks_core::options::h3_composition::{
            minimax_h3_composition_error, MinimaxH3Composition,
        };
        let args: ComposeRefModsArgs = serde_json::from_value(json!({
            "model": "minimax_h3", "mode": "reference",
            "refModIds": [{"id": "refmod_a"}], "referenceAssetIds": ["img_1"]
        }))
        .unwrap();
        let body = compose_ref_mods_body(&args);
        let verdict = minimax_h3_composition_error(&MinimaxH3Composition::from_payload(
            body.as_object().unwrap(),
            None,
        ));
        assert!(
            verdict.is_some(),
            "the base entry has no reference_to_video mode"
        );
    }

    #[test]
    fn compose_ref_mods_forwards_imported_h3_conditioning() {
        for (mode, conditioning) in [
            (
                "first_last_frame",
                json!({"sourceAssetId": "first", "lastFrameAssetId": "last"}),
            ),
            ("reference", json!({"referenceAudioAssetIds": ["audio_1"]})),
        ] {
            let mut draft = json!({
                "model": "imported_h3", "mode": mode, "refModIds": [{"id": "refmod_a"}]
            });
            draft
                .as_object_mut()
                .unwrap()
                .extend(conditioning.as_object().unwrap().clone());
            let args = serde_json::from_value(draft).unwrap();
            let body = compose_ref_mods_body(&args);
            assert_eq!(body["model"], "imported_h3");
            assert_eq!(body["mode"], compose_api_mode(mode));
            for (key, value) in conditioning.as_object().unwrap() {
                assert_eq!(&body[key], value, "{key}");
            }
        }
    }
}

#[cfg(test)]
#[allow(dead_code)]
#[path = "../tests/fixtures/historical_builders.rs"]
mod historical_builders;
